/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_device.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * PanVK JM queue submission is routed through the shared KBase Kmod JM
 * backend. Kmod owns the V3 base_jd_atom ABI, job-slot selection, ioctl,
 * and event decoding. PanVK retains job-chain construction, cache
 * maintenance, completion validation, and Vulkan queue sequencing.
 *
 * The KBase event stream is shared by all queues on a context. The
 * kbase_jm_lock()/unlock() pair therefore covers each complete synchronous
 * submit-and-wait transaction, preventing one queue from consuming another
 * queue's completion event.
 *
 * IMPORTANT: the kbase r54p1 JM kernel reports base_jd_event_v2.atom_number
 * as the index into jctx->atoms[], not the user-supplied atom_number. For
 * a freshly submitted atom this is frequently 0 even when the user sent
 * atom_number=1. We therefore identify our own completion events solely
 * by the udata[0] cookie, never by atom_number.
 */

#include <errno.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "util/log.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/u_printf.h"

#include "genxml/gen_macros.h"

#include "decode.h"

#include "panvk_buffer.h"
#include "panvk_cmd_buffer.h"
#include "panvk_device_memory.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_event.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_instance.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"
#include "panvk_queue.h"

#include "kmod/kbase_jm.h"

#include "vk_framebuffer.h"
#include "vk_sync.h"

#define PANVK_KBASE_IOCTL_TYPE 0x80

/* Kbase JM atom kind and ABI core_req mapping live in kbase_jm.c. */

#define PANVK_KBASE_JD_EVENT_DONE 0x01

enum panvk_kbase_atom_kind {
   PANVK_KBASE_ATOM_VERTEX_TILER,
   PANVK_KBASE_ATOM_FRAGMENT,
   PANVK_KBASE_ATOM_COMPUTE,
};

/* kbase echoes udata in the completion event. */
#define PANVK_KBASE_EVT_COOKIE 0x504b564b00000000ull /* "PKVK" */

/* Job header word 0 is the exception status the job manager writes back when
 * a job finishes: 1 == DONE (the convention pandecode_abort_on_fault()
 * checks). The `next` pointer is in words 6/7 (see pan_jc.h). */
#define PANVK_KBASE_JOB_STATUS_DONE 1u
#define PANVK_KBASE_JOB_HDR_NEXT_OFFSET 24

struct panvk_kbase_ddk_version_req {
   uint64_t version_buffer;
   uint32_t size;
   uint32_t padding;
};
#define PANVK_KBASE_IOCTL_GET_DDK_VERSION \
   _IOW(PANVK_KBASE_IOCTL_TYPE, 13, struct panvk_kbase_ddk_version_req)

/* Where the job headers live, i.e. what has to be invalidated in the CPU
 * caches before the job manager's status write-back can be read. Both NULL
 * means "uncached mapping, nothing to invalidate". */
struct panvk_kbase_inval {
   struct panvk_pool *pool;
   struct panvk_priv_bo *bo;
};

static bool
panvk_kbase_env_flag(const char *name)
{
   const char *v = os_get_option(name);
   return v && v[0] && v[0] != '0';
}

/* Verify mode: don't take a DONE event at face value, also check the job
 * headers. On with PANVK_DEBUG=trace/sync or PANVK_KBASE_VERIFY=1. */
static bool
panvk_kbase_verify_enabled(void)
{
   return PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC) ||
          panvk_kbase_env_flag("PANVK_KBASE_VERIFY");
}

/* Walk a job chain through its CPU mapping (GPU VA == CPU VA on kbase) and
 * report the first job whose exception status isn't DONE. */
static bool
panvk_kbase_chain_done(uint64_t jc, uint64_t *bad_jc, uint32_t *bad_status)
{
   uint64_t cur = jc;

   for (unsigned guard = 0; cur && guard < 4096; guard++) {
      const volatile uint8_t *hdr = (const volatile uint8_t *)(uintptr_t)cur;
      uint32_t status = *(const volatile uint32_t *)hdr;

      if (status != PANVK_KBASE_JOB_STATUS_DONE) {
         *bad_jc = cur;
         *bad_status = status;
         return false;
      }

      cur = *(const volatile uint64_t *)(hdr + PANVK_KBASE_JOB_HDR_NEXT_OFFSET);
   }

   return true;
}

/* The job headers normally live in *cached* CPU mappings, so the job
 * manager's status write-back is only visible after the CPU lines have been
 * invalidated. Re-invalidate on every poll round: a stale line makes a
 * finished job look unfinished. */
static bool
panvk_kbase_wait_chain_done(struct panvk_device *dev,
                            const struct panvk_kbase_inval *inval,
                            uint64_t jc, int wait_ms, uint64_t *bad_jc,
                            uint32_t *bad_status)
{
   int64_t end_ns = os_time_get_nano() + (int64_t)wait_ms * 1000000ll;

   for (;;) {
      if (inval && inval->pool)
         panvk_pool_invalidate_maps(inval->pool);
      if (inval && inval->bo)
         panvk_priv_bo_invalidate(inval->bo, 0, pan_kmod_bo_size(inval->bo->bo));
      pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

      if (panvk_kbase_chain_done(jc, bad_jc, bad_status))
         return true;

      if (os_time_get_nano() >= end_ns)
         return false;

      usleep(1000);
   }
}

/* Upper bound on how long we'll wait for a single JM atom to complete
 * before giving up and declaring the device lost, instead of blocking
 * vkQueueSubmit()/vkQueueWaitIdle() forever if a completion event never
 * shows up. Tunable via PANVK_KBASE_ATOM_TIMEOUT_MS for bisecting a
 * specific hang. */
static int64_t
panvk_kbase_atom_timeout_ns(void)
{
   static int64_t cached_ns = -2; /* -2: not yet computed */

   if (cached_ns != -2)
      return cached_ns;

   int64_t timeout_ms = 10000;
   const char *env = os_get_option("PANVK_KBASE_ATOM_TIMEOUT_MS");
   if (env && env[0]) {
      char *end = NULL;
      long parsed = strtol(env, &end, 10);
      if (end && *end == '\0' && parsed > 0)
         timeout_ms = parsed;
      else
         mesa_logw("panvk: ignoring invalid PANVK_KBASE_ATOM_TIMEOUT_MS=%s",
                   env);
   }

   cached_ns = timeout_ms * 1000000ll;
   return cached_ns;
}

/* Human-readable name for a JM job exception code (base_jd_event_code). */
static const char *
panvk_kbase_exception_name(uint32_t code)
{
   switch (code) {
   case 0x40: return "JOB_CONFIG_FAULT (bad job descriptor/config)";
   case 0x41: return "JOB_POWER_FAULT";
   case 0x42: return "JOB_READ_FAULT (GPU read of an unmapped VA)";
   case 0x43: return "JOB_WRITE_FAULT (GPU write to an unmapped VA)";
   case 0x44: return "JOB_AFFINITY_FAULT";
   case 0x48: return "JOB_BUS_FAULT";
   case 0x50: return "INSTR_INVALID_PC";
   case 0x51: return "INSTR_INVALID_ENC";
   case 0x52: return "INSTR_TYPE_MISMATCH";
   case 0x53: return "INSTR_OPERAND_FAULT";
   case 0x54: return "INSTR_TLS_FAULT";
   case 0x55: return "INSTR_BARRIER_FAULT";
   case 0x56: return "INSTR_ALIGN_FAULT";
   case 0x58: return "DATA_INVALID_FAULT (invalid descriptor/vertex/index data)";
   case 0x59: return "TILE_RANGE_FAULT";
   case 0x5a: return "ADDR_RANGE_FAULT";
   case 0x60: return "OUT_OF_MEMORY (tiler heap exhausted)";
   case 0x7f: return "UNKNOWN";
   case 0x80: return "DELAYED_BUS_FAULT";
   case 0x88: return "SHAREABILITY_FAULT";
   default:   return "unrecognised";
   }
}

/* seq_nr identifies a logical group of KBase atoms. A batch shares one
 * sequence number between its vertex/tiler and fragment atoms; atom_number
 * remains a separate 8-bit KBase JM allocation. */
static uint64_t
panvk_kbase_next_seq_nr(void)
{
   static uint64_t next_seq_nr;
   return __atomic_add_fetch(&next_seq_nr, 1, __ATOMIC_RELAXED);
}

/* Submit a single job chain as one kbase JM atom and block until it has
 * completed or the wait times out. Called once per batch per atom kind
 * (vertex/tiler, then fragment), always waiting out the previous atom
 * fully before the next is even constructed. That host-side ordering makes
 * a pre_dep unnecessary for the synchronous PanVK submit path.
 *
 * This is synchronous instead of returning a fence-like object: completion is
 * consumed through the shared Kmod JM event API while holding its
 * context-wide submit/wait lock.
 */
static bool
panvk_queue_jm_submit_atom(struct panvk_gpu_queue *queue,
                           const struct panvk_kbase_inval *inval,
                           enum panvk_kbase_atom_kind kind, uint64_t seq_nr,
                           uint64_t jc, bool force_verify, bool quiet,
                           int64_t timeout_ns, bool *status_ok)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct pan_kmod_dev *kdev = dev->kmod.dev;
   struct kbase_jm_atom_desc desc = {
      .seq_nr = seq_nr,
      .jc = jc,
      .udata = { 0, jc },
      .kind = kind == PANVK_KBASE_ATOM_FRAGMENT
                 ? KBASE_JM_ATOM_FRAGMENT
                 : kind == PANVK_KBASE_ATOM_COMPUTE
                      ? KBASE_JM_ATOM_COMPUTE
                      : KBASE_JM_ATOM_VERTEX_TILER,
      .priority = KBASE_JM_PRIO_MEDIUM,
      .jobslot = -1,
      .depends_on_atom = 0,
      /* No START_RENDERPASS/END_RENDERPASS core_req bits are emitted yet. */
      .renderpass_id = 0,
   };

   if (status_ok)
      *status_ok = false;

   static uint32_t submit_seq;
   const uint64_t cookie =
      PANVK_KBASE_EVT_COOKIE |
      (uint64_t)__atomic_add_fetch(&submit_seq, 1, __ATOMIC_RELAXED);
   desc.udata[0] = cookie;

   /* KBase exposes one event stream per context. Keep submit and the complete
    * event-consumption loop under the Kmod JM lock so another Vulkan queue
    * cannot steal this atom's completion event. */
   kbase_jm_lock(kdev);
#define PANVK_JM_RETURN(value) do { \
      kbase_jm_unlock(kdev);         \
      return (value);                \
   } while (0)

   int atom_number = kbase_jm_atom_submit(kdev, &desc);
   if (atom_number < 0) {
      mesa_loge("panvk: Kmod kbase_jm_atom_submit failed: %s", strerror(errno));
      PANVK_JM_RETURN(false);
   }

   int64_t deadline_ns =
      os_time_get_nano() +
      (timeout_ns > 0 ? timeout_ns : panvk_kbase_atom_timeout_ns());
   const bool verify = force_verify || panvk_kbase_verify_enabled();
   const char *wait_env = os_get_option("PANVK_KBASE_STATUS_WAIT_MS");
   const int status_wait_ms = (wait_env && wait_env[0]) ? atoi(wait_env) : 200;
   unsigned done_events = 0;

   for (;;) {
      int64_t remaining_ns = deadline_ns - os_time_get_nano();
      if (remaining_ns <= 0) {
         if (done_events) {
            if (!quiet)
               mesa_logw("panvk: kbase atom %d: %u DONE event(s) seen but "
                         "job header never reported DONE; trusting kernel",
                         atom_number, done_events);
            PANVK_JM_RETURN(true);
         }
         mesa_loge("panvk: timed out waiting for kbase JM atom %d "
                   "(job chain 0x%" PRIx64 ")", atom_number, jc);
         PANVK_JM_RETURN(false);
      }

      struct kbase_jm_event evt;
      int ret = kbase_jm_wait_event(kdev, remaining_ns, &evt);
      if (ret < 0) {
         mesa_loge("panvk: Kmod kbase_jm_wait_event failed: %s",
                   strerror(errno));
         PANVK_JM_RETURN(false);
      }
      if (ret == 0)
         continue;

      /* r54p1 kbase reports evt.atom_number as jctx->atoms[] index, not as
       * the atom_number we submitted. Identify our own event by the cookie
       * we placed in udata[0]; only fall back to "unattributed" when the
       * kernel zeroed udata. Never trust evt.atom_number. */
      const bool ours = evt.udata[0] == cookie;
      const bool unattributed = evt.udata[0] == 0 && evt.udata[1] == 0;

      if (verify && !quiet)
         mesa_logw("panvk: kbase event: code=0x%x atom=%u (submitted %d) "
                   "udata=0x%" PRIx64 ",0x%" PRIx64 " -> %s",
                   evt.event_code, evt.atom_number, atom_number,
                   evt.udata[0], evt.udata[1],
                   ours ? "ours" : unattributed ? "unattributed" : "foreign");

      if (!ours && !unattributed) {
         mesa_logw("panvk: ignoring foreign kbase event "
                   "(code=0x%x atom=%u expected=%d "
                   "udata=0x%" PRIx64 ",0x%" PRIx64 ")",
                   evt.event_code, evt.atom_number, atom_number,
                   evt.udata[0], evt.udata[1]);
         continue;
      }

      if (evt.event_code != PANVK_KBASE_JD_EVENT_DONE) {
         mesa_loge("panvk: kbase JM atom %d (job chain 0x%" PRIx64
                   ") failed: event_code=0x%x (%s)",
                   atom_number, jc, evt.event_code,
                   panvk_kbase_exception_name(evt.event_code));
         if (!dev->debug.decode_ctx)
            mesa_loge("panvk: re-run with PANVK_DEBUG=kbase_diag to dump "
                      "only the failing job chain");
         PANVK_JM_RETURN(false);
      }

      if (!verify)
         PANVK_JM_RETURN(true);

      done_events++;
      uint64_t bad_jc = 0;
      uint32_t bad_status = 0;
      if (panvk_kbase_wait_chain_done(dev, inval, jc, status_wait_ms,
                                      &bad_jc, &bad_status)) {
         if (status_ok)
            *status_ok = true;
         if (!quiet)
            mesa_logw("panvk: kbase atom %d: all jobs in chain 0x%" PRIx64
                      " report DONE", atom_number, jc);
         PANVK_JM_RETURN(true);
      }

      if (!quiet)
         mesa_logw("panvk: kbase DONE event for atom %d but job 0x%" PRIx64
                   " in chain 0x%" PRIx64 " still has exception_status=0x%x "
                   "after %d ms", atom_number, bad_jc, jc, bad_status,
                   status_wait_ms);

      if (ours)
         PANVK_JM_RETURN(true);

      int64_t grace_ns = os_time_get_nano() + 1000000000ll;
      if (grace_ns < deadline_ns)
         deadline_ns = grace_ns;
   }

#undef PANVK_JM_RETURN
}

/* ------------------------------------------------------------------------
 * Self-test: submit a NULL job through exactly the path real work takes and
 * check that the job manager marks it DONE. Splits the possible failures:
 *  - uncached buffer fails         -> the atom/submission path is broken
 *  - only cached buffers fail      -> CPU<->GPU cache maintenance is broken
 *  - everything passes             -> the draw job's own contents are suspect
 * Runs once, in verify mode (or PANVK_KBASE_SELFTEST=1); PANVK_KBASE_SELFTEST=0
 * disables it.
 * ---------------------------------------------------------------------- */

static void
panvk_kbase_log_ddk_version(int fd)
{
   char buf[160] = {0};
   struct panvk_kbase_ddk_version_req req = {
      .version_buffer = (uintptr_t)buf,
      .size = sizeof(buf) - 1,
   };

   if (ioctl(fd, PANVK_KBASE_IOCTL_GET_DDK_VERSION, &req) >= 0)
      mesa_logw("panvk: kbase DDK version: \"%s\"", buf);
   else
      mesa_logw("panvk: KBASE_IOCTL_GET_DDK_VERSION failed: %s",
                strerror(errno));
}

static bool
panvk_kbase_null_job_probe(struct panvk_gpu_queue *queue, bool cached,
                           bool quiet, const char *what)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_priv_bo *bo = NULL;

   VkResult res =
      panvk_priv_bo_create(dev, 4096, cached ? PAN_KMOD_BO_FLAG_WB_MMAP : 0,
                           VK_SYSTEM_ALLOCATION_SCOPE_DEVICE, &bo);
   if (res != VK_SUCCESS || !bo->addr.host) {
      if (!quiet)
         mesa_logw("panvk: kbase self-test (%s): can't allocate a test BO",
                   what);
      if (res == VK_SUCCESS)
         panvk_priv_bo_unref(bo);
      return false;
   }

   memset(bo->addr.host, 0, 64);
   pan_cast_and_pack(bo->addr.host, JOB_HEADER, header) {
      header.type = MALI_JOB_TYPE_NULL;
      header.index = 1;
   }

   if (cached) {
      panvk_priv_bo_flush(bo, 0, 64);
      pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
   }

   const struct panvk_kbase_inval inval = {.bo = cached ? bo : NULL};
   bool status_ok = false;
   bool ok = panvk_queue_jm_submit_atom(
      queue, &inval, PANVK_KBASE_ATOM_VERTEX_TILER,
      panvk_kbase_next_seq_nr(), bo->addr.dev, true, quiet, 2000000000ll,
      &status_ok);

   if (!quiet)
      mesa_logw("panvk: kbase self-test (%s): atom %s, job header status %s",
                what, ok ? "completed" : "FAILED",
                status_ok ? "DONE" : "NOT updated");

   panvk_priv_bo_unref(bo);
   return ok && status_ok;
}

static bool
panvk_kbase_selftest_run(struct panvk_gpu_queue *queue, bool cached,
                         const char *what)
{
   return panvk_kbase_null_job_probe(queue, cached, false, what);
}

static void
panvk_kbase_selftest(struct panvk_gpu_queue *queue)
{
   static uint32_t once;
   const char *env = os_get_option("PANVK_KBASE_SELFTEST");

   if (env && env[0] == '0')
      return;
   if (!panvk_kbase_verify_enabled() && !panvk_kbase_env_flag("PANVK_KBASE_SELFTEST"))
      return;
   if (__atomic_exchange_n(&once, 1, __ATOMIC_ACQ_REL))
      return;

   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct pan_kmod_dev *kdev = dev->kmod.dev;

   panvk_kbase_log_ddk_version(kdev->fd);

   if (!panvk_kbase_selftest_run(queue, false, "uncached CPU mapping")) {
      mesa_logw("panvk: kbase self-test: a NULL job on an UNCACHED buffer is "
                "not executed either, so the problem is the atom/submission "
                "path itself (atom layout or core_req as the kernel reads "
                "it, or kernel policy) -- not CPU caches and not the draw's "
                "descriptors. Compare the event's atom/udata fields above "
                "with what was submitted.");
      return;
   }

   const uint32_t saved_flags = kdev->flags;
   bool user_tested = false, user_ok = false;

   kdev->flags &= ~PAN_KMOD_DEV_FLAG_MMAP_SYNC_THROUGH_KERNEL;
   if (pan_kmod_can_sync_bo_map_from_userland(kdev)) {
      user_tested = true;
      user_ok = panvk_kbase_selftest_run(queue, true,
                                         "cached mapping + EL0 cache ops");
   }

   kdev->flags |= PAN_KMOD_DEV_FLAG_MMAP_SYNC_THROUGH_KERNEL;
   bool kernel_ok = panvk_kbase_selftest_run(
      queue, true, "cached mapping + KBASE_IOCTL_MEM_SYNC");

   kdev->flags = saved_flags;

   if (user_tested && user_ok) {
      mesa_logw("panvk: kbase self-test passed: atoms execute and CPU cache "
                "maintenance works. If the draw still doesn't complete, the "
                "problem is in the draw job's contents.");
   } else if (kernel_ok) {
      kdev->flags |= PAN_KMOD_DEV_FLAG_MMAP_SYNC_THROUGH_KERNEL;
      mesa_logw("panvk: kbase self-test: %s -- switching to kernel-side "
                "cache sync (KBASE_IOCTL_MEM_SYNC) for this process.",
                user_tested ? "EL0 cache ops don't make GPU writes visible"
                            : "no EL0 cache ops available");
   } else {
      mesa_logw("panvk: kbase self-test: cached mappings fail with both sync "
                "methods while uncached ones work. Run with "
                "PANVK_DEBUG=no_wb_mmap.");
   }
}

#if PAN_ARCH >= 9
/* Map `size` bytes of a buffer's memory for CPU reading, with the CPU caches
 * invalidated so that data the GPU wrote earlier is visible. Returns NULL on
 * failure. When *unmap_base is non-NULL on return, the caller has to
 * pan_kmod_bo_munmap() it once done. */
static const uint32_t *
panvk_jm_map_indirect_args(struct panvk_device *dev,
                           const struct panvk_buffer *buffer, uint64_t offset,
                           uint32_t size, void **unmap_base,
                           size_t *unmap_size)
{
   *unmap_base = NULL;
   *unmap_size = 0;

   struct panvk_device_memory *mem = buffer->mem;
   if (!mem || !mem->bo)
      return NULL;

   const uint64_t bo_size = pan_kmod_bo_size(mem->bo);
   const uint64_t bo_off = buffer->mem_offset + offset;
   if (bo_off + size > bo_size)
      return NULL;

   uint8_t *base = mem->addr.host;
   if (!base) {
      void *mapped =
         pan_kmod_bo_mmap(mem->bo, PROT_READ | PROT_WRITE, MAP_SHARED, NULL);
      if (mapped == MAP_FAILED)
         return NULL;

      base = mapped;
      *unmap_base = mapped;
      *unmap_size = bo_size;
   }

   uint8_t *ptr = base + bo_off;
   pan_kmod_queue_bo_map_sync(mem->bo, bo_off, ptr, size,
                              PAN_KMOD_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE);
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   return (const uint32_t *)ptr;
}

/* State shared by the fixups of one batch while they are resolved. */
struct panvk_jm_resolve_ctx {
   struct panvk_device *dev;
   struct panvk_cmd_buffer *cmdbuf;

   /* vkCmdDraw*IndirectCount records maxDrawCount fixups that all share the
    * same count word; read it once instead of once per recorded draw. */
   const struct panvk_buffer *count_buffer;
   uint64_t count_offset;
   uint32_t draw_count;

   /* Same for the conditional rendering predicate, which is shared by every
    * job recorded under one vkCmdBeginConditionalRenderingEXT. */
   const struct panvk_buffer *pred_buffer;
   uint64_t pred_offset;
   uint32_t pred_value;
   bool pred_valid;
};

static bool
panvk_jm_read_u32(struct panvk_device *dev, const struct panvk_buffer *buffer,
                  uint64_t offset, uint32_t *out)
{
   void *unmap_base;
   size_t unmap_size;
   const uint32_t *src = panvk_jm_map_indirect_args(
      dev, buffer, offset, sizeof(uint32_t), &unmap_base, &unmap_size);

   if (!src)
      return false;

   *out = *src;

   if (unmap_base)
      pan_kmod_bo_munmap(buffer->mem->bo, unmap_base, unmap_size);

   return true;
}

static bool
panvk_jm_write_u32(struct panvk_device *dev, const struct panvk_buffer *buffer,
                   uint64_t offset, uint32_t value)
{
   void *unmap_base;
   size_t unmap_size;
   const uint32_t *ptr = panvk_jm_map_indirect_args(
      dev, buffer, offset, sizeof(uint32_t), &unmap_base, &unmap_size);

   if (!ptr)
      return false;

   /* The mapping is read/write, panvk_jm_map_indirect_args() just hands out
    * a const pointer because most of its callers only read. */
   uint32_t *dst = (uint32_t *)(uintptr_t)ptr;
   *dst = value;

   pan_kmod_queue_bo_map_sync(buffer->mem->bo, buffer->mem_offset + offset, dst,
                              sizeof(uint32_t),
                              PAN_KMOD_BO_SYNC_CPU_CACHE_FLUSH);
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   if (unmap_base)
      pan_kmod_bo_munmap(buffer->mem->bo, unmap_base, unmap_size);

   return true;
}

/* Flip the header between NULL and the real job type. The job keeps its state
 * across re-submissions of the command buffer, so only touch it when the
 * answer changed. */
static void
panvk_jm_set_job_enabled(struct panvk_jm_indirect_fixup *f, bool run)
{
   if (run == f->enabled)
      return;

   uint32_t *hdr = f->job;

   for (unsigned i = 0; i < ARRAY_SIZE(f->type_xor); i++)
      hdr[i] ^= f->type_xor[i];

   f->enabled = run;
}

/* VK_EXT_conditional_rendering: does a job recorded under `cond` execute? */
static bool
panvk_jm_cond_passes(struct panvk_jm_resolve_ctx *ctx,
                     const struct panvk_jm_cond_ref *cond)
{
   if (!cond->buffer)
      return true;

   if (!ctx->pred_valid || ctx->pred_buffer != cond->buffer ||
       ctx->pred_offset != cond->offset) {
      ctx->pred_buffer = cond->buffer;
      ctx->pred_offset = cond->offset;
      ctx->pred_valid =
         panvk_jm_read_u32(ctx->dev, cond->buffer, cond->offset,
                           &ctx->pred_value);

      if (!ctx->pred_valid)
         mesa_loge("panvk: couldn't read back the conditional rendering "
                   "predicate; rendering unconditionally");
   }

   if (!ctx->pred_valid)
      return true;

   /* Non-inverted: execute when the value != 0. Inverted: when it's 0. */
   return (ctx->pred_value != 0) != cond->inverted;
}

/* vkCmdBeginTransformFeedbackEXT: continue from the counter buffers, or start
 * from scratch. */
static void
panvk_jm_resolve_xfb_begin(struct panvk_jm_resolve_ctx *ctx,
                           const struct panvk_jm_indirect_fixup *f)
{
   for (unsigned i = 0; i < PANVK_MAX_XFB_BUFFERS; i++) {
      uint32_t offset = 0;

      if (f->xfb_ctl.counters[i].buffer &&
          !panvk_jm_read_u32(ctx->dev, f->xfb_ctl.counters[i].buffer,
                             f->xfb_ctl.counters[i].offset, &offset)) {
         mesa_loge("panvk: couldn't read back a transform feedback counter "
                   "buffer; capturing from offset 0");
         offset = 0;
      }

      ctx->cmdbuf->xfb_cpu.running[i] = offset;
   }
}

/* vkCmdEndTransformFeedbackEXT: hand the final byte offsets to the counter
 * buffers. The capture size is known here already, it only depends on the
 * recorded draws. */
static void
panvk_jm_resolve_xfb_end(struct panvk_jm_resolve_ctx *ctx,
                         const struct panvk_jm_indirect_fixup *f)
{
   for (unsigned i = 0; i < PANVK_MAX_XFB_BUFFERS; i++) {
      if (!f->xfb_ctl.counters[i].buffer)
         continue;

      if (!panvk_jm_write_u32(ctx->dev, f->xfb_ctl.counters[i].buffer,
                              f->xfb_ctl.counters[i].offset,
                              ctx->cmdbuf->xfb_cpu.running[i]))
         mesa_loge("panvk: couldn't write a transform feedback counter "
                   "buffer");
   }

   /* What we just wrote could be a predicate or a draw count. */
   ctx->pred_valid = false;
   ctx->count_buffer = NULL;
}

/* The transform feedback compute job of a draw: tell it where in each bound
 * buffer it has to capture and move the running offsets forward. */
static void
panvk_jm_resolve_xfb_draw(struct panvk_jm_resolve_ctx *ctx,
                          struct panvk_jm_indirect_fixup *f)
{
   uint32_t *running = ctx->cmdbuf->xfb_cpu.running;
   bool run = panvk_jm_cond_passes(ctx, &f->cond);

   /* The shader writes wherever it is told to: never let it run past the end
    * of a bound range. (A capture that doesn't fit is dropped as a whole
    * instead of being truncated at a primitive boundary.) */
   for (unsigned i = 0; run && i < PANVK_MAX_XFB_BUFFERS; i++) {
      if (f->xfb_draw.bytes[i] &&
          (uint64_t)running[i] + f->xfb_draw.bytes[i] > f->xfb_draw.size[i])
         run = false;
   }

   if (run) {
      for (unsigned i = 0; i < PANVK_MAX_XFB_BUFFERS; i++) {
         f->xfb_draw.cell[i] = running[i];
         running[i] += f->xfb_draw.bytes[i];
      }
   }

   panvk_jm_set_job_enabled(f, run);
}

/* Valhall/JM has no hardware (or GPU-kernel) path to read indirect draw /
 * dispatch arguments, no predication and no command stream to move transform
 * feedback byte counters around, so all of that is resolved here, on the CPU,
 * right before the batch is handed to the kernel. Submission is synchronous:
 * every earlier atom -- including the ones that produced the indirect buffer's
 * (or the predicate's, or the counter buffer's) contents -- has completed by
 * now. The fixups are processed in the order they were recorded. See struct
 * panvk_jm_indirect_fixup. */
static void
panvk_jm_resolve_indirect(struct panvk_device *dev,
                          struct panvk_cmd_buffer *cmdbuf,
                          struct panvk_batch *batch)
{
   struct panvk_jm_resolve_ctx ctx = {.dev = dev, .cmdbuf = cmdbuf};

   util_dynarray_foreach(&batch->indirect_fixups,
                         struct panvk_jm_indirect_fixup, f) {
      switch (f->kind) {
      case PANVK_JM_XFB_BEGIN:
         panvk_jm_resolve_xfb_begin(&ctx, f);
         continue;
      case PANVK_JM_XFB_END:
         panvk_jm_resolve_xfb_end(&ctx, f);
         continue;
      case PANVK_JM_JOB_XFB:
         panvk_jm_resolve_xfb_draw(&ctx, f);
         continue;
      case PANVK_JM_JOB_PREDICATED:
         panvk_jm_set_job_enabled(f, panvk_jm_cond_passes(&ctx, &f->cond));
         continue;
      default:
         break;
      }

      /* From here on f is an indirect dispatch or draw. A job that the
       * predicate discards doesn't need its arguments read at all (they may
       * legitimately be garbage in that case). */
      if (!panvk_jm_cond_passes(&ctx, &f->cond)) {
         panvk_jm_set_job_enabled(f, false);
         continue;
      }

      uint32_t args[5] = {0};
      uint32_t nwords;

      switch (f->kind) {
      case PANVK_JM_INDIRECT_DISPATCH:
         nwords = 3;
         break;
      case PANVK_JM_INDIRECT_DRAW:
         nwords = 4;
         break;
      default:
         nwords = 5;
         break;
      }

      void *unmap_base;
      size_t unmap_size;

      /* vkCmdDraw*IndirectCount: draws past the count stored in the count
       * buffer are skipped without even looking at their arguments (those
       * may legitimately lie outside the buffer). */
      bool past_count = false;
      if (f->count_buffer) {
         if (ctx.count_buffer != f->count_buffer ||
             ctx.count_offset != f->count_offset) {
            ctx.count_buffer = f->count_buffer;
            ctx.count_offset = f->count_offset;
            ctx.draw_count = 0;

            if (!panvk_jm_read_u32(dev, f->count_buffer, f->count_offset,
                                   &ctx.draw_count))
               mesa_loge("panvk: couldn't read back the indirect draw count; "
                         "draws skipped");
         }

         past_count = f->count_index >= ctx.draw_count;
      }

      const uint32_t *src = NULL;
      if (!past_count)
         src = panvk_jm_map_indirect_args(dev, f->buffer, f->offset,
                                          nwords * sizeof(uint32_t),
                                          &unmap_base, &unmap_size);

      bool run = false;
      if (past_count) {
         /* Nothing to run. */
      } else if (src) {
         memcpy(args, src, nwords * sizeof(uint32_t));

         if (unmap_base) {
            struct panvk_device_memory *mem = f->buffer->mem;
            pan_kmod_bo_munmap(mem->bo, unmap_base, unmap_size);
         }

         run = f->kind == PANVK_JM_INDIRECT_DISPATCH
                  ? panvk_per_arch(jm_apply_indirect_dispatch)(f, args)
                  : panvk_per_arch(jm_apply_indirect_draw)(f, args);
      } else {
         mesa_loge("panvk: couldn't read back indirect command arguments; "
                   "command skipped");
      }

      panvk_jm_set_job_enabled(f, run);
   }
}
#endif /* PAN_ARCH >= 9 */

static bool
panvk_queue_submit_batch(struct panvk_gpu_queue *queue,
                         struct panvk_cmd_buffer *cmdbuf,
                         struct panvk_batch *batch)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);

   /* Reset the batch if it's already been issued */
   if (batch->issued) {
      util_dynarray_foreach(&batch->jobs, void *, job)
         memset((*job), 0, 4 * 4);

      /* Reset the tiler before re-issuing the batch */
      if (batch->tiler.ctx_descs.cpu) {
         memcpy(batch->tiler.heap_desc.cpu, &batch->tiler.heap_templ,
                sizeof(batch->tiler.heap_templ));

         struct mali_tiler_context_packed *ctxs = batch->tiler.ctx_descs.cpu;

         for (uint32_t i = 0; i < batch->fb.layer_count; i++)
            memcpy(&ctxs[i], &batch->tiler.ctx_templ, sizeof(*ctxs));
      }

#if PAN_ARCH >= 9
      /* The hardware writes the vertex array pointer / strides of every
       * MALLOC_VERTEX_JOB while it runs; put back what the CPU wrote, or the
       * job faults (DATA_INVALID_FAULT) when it's run a second time. */
      util_dynarray_foreach(&batch->draw_fixups, struct panvk_jm_draw_fixup,
                            fixup)
         memcpy(fixup->words, fixup->orig, sizeof(fixup->orig));
#endif

      /* We don't keep track of BO <-> job relationship, so let's just flush the
       * whole desc pool for now. */
      panvk_pool_flush_maps(&cmdbuf->desc_pool);
   }

#if PAN_ARCH >= 9
   if (util_dynarray_num_elements(&batch->indirect_fixups,
                                  struct panvk_jm_indirect_fixup)) {
      panvk_jm_resolve_indirect(dev, cmdbuf, batch);
      panvk_pool_flush_maps(&cmdbuf->desc_pool);
   }
#endif

   /* Flush pending synchronization requests before submitting the job, to
    * make sure things are GPU-visible. */
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   /* VTC and fragment chains in one PanVK batch are one logical KBase group. */
   const uint64_t seq_nr = panvk_kbase_next_seq_nr();

   if (batch->vtc_jc.first_job) {
      const struct panvk_kbase_inval inval = {.pool = &cmdbuf->desc_pool};
      bool ok = panvk_queue_jm_submit_atom(
         queue, &inval, batch->vtc_is_compute ? PANVK_KBASE_ATOM_COMPUTE
         : PANVK_KBASE_ATOM_VERTEX_TILER,
         seq_nr, batch->vtc_jc.first_job, false, false, 0, NULL);

      /* Decode/abort-on-fault must NOT be skipped just because this atom
       * already failed -- that's exactly the case where the dump is
       * worth the most. Run it whenever a debug flag is on, OR the atom
       * itself failed. */
      if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC) || !ok) {
         /* If we want to read the descriptors back, we need to invalidate the
          * whole desc pool, otherwise we might end up with stale data. */
         panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
         pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
      }

      /* dev->debug.decode_ctx only exists when some PANVK_DEBUG decode
       * flag was already on at device creation (that's where it's
       * allocated -- not in this file). The `!ok` half of every
       * condition above and below is unconditional: it fires on a real
       * job fault whether or not the person running this ever passed
       * PANVK_DEBUG=. Without this NULL check, that combination --
       * decode_ctx never allocated, atom genuinely fails -- calls
       * straight into pandecode_jc()/pandecode_dump_mappings()/
       * pandecode_abort_on_fault() with a NULL context, and none of the
       * three defend against that: it segfaults instead of reporting
       * the failure. Gating on decode_ctx here means a failure always
       * gets the mesa_loge() from panvk_queue_jm_submit_atom() and a
       * clean vk_queue_set_lost() either way; the extra pandecode dump
       * is a bonus when a context happens to exist, never a
       * requirement for reaching this point without crashing. */
      if ((PANVK_DEBUG(TRACE) || !ok) && dev->debug.decode_ctx)
         pandecode_jc(dev->debug.decode_ctx, batch->vtc_jc.first_job,
                      phys_dev->kmod.dev->props.gpu_id);

      if ((PANVK_DEBUG(DUMP) || !ok) && dev->debug.decode_ctx)
         pandecode_dump_mappings(dev->debug.decode_ctx);

      if (((PANVK_DEBUG(SYNC) &&
            !panvk_kbase_env_flag("PANVK_KBASE_NO_ABORT")) || !ok) &&
          dev->debug.decode_ctx)
         pandecode_abort_on_fault(dev->debug.decode_ctx,
                                  batch->vtc_jc.first_job,
                                  phys_dev->kmod.dev->props.gpu_id);

      if (!ok) {
         if (!dev->debug.decode_ctx)
            mesa_loge("panvk: re-run with PANVK_DEBUG=sync for a full "
                      "job-chain dump of this failure");
         /* VTC (or compute) part failed -- mark issued so a retry does not
          * re-run the already-executed VTC. */
         batch->issued = true;
         return false;
      }
   }

   if (batch->frag_jc.first_job) {
      const struct panvk_kbase_inval inval = {.pool = &cmdbuf->desc_pool};
      bool ok = panvk_queue_jm_submit_atom(
         queue, &inval, PANVK_KBASE_ATOM_FRAGMENT, seq_nr,
         batch->frag_jc.first_job, false, false, 0, NULL);

      if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC) || !ok) {
         panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
         pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
      }

      if ((PANVK_DEBUG(TRACE) || !ok) && dev->debug.decode_ctx)
         pandecode_jc(dev->debug.decode_ctx, batch->frag_jc.first_job,
                      phys_dev->kmod.dev->props.gpu_id);

      if ((PANVK_DEBUG(DUMP) || !ok) && dev->debug.decode_ctx)
         pandecode_dump_mappings(dev->debug.decode_ctx);

      if (((PANVK_DEBUG(SYNC) &&
            !panvk_kbase_env_flag("PANVK_KBASE_NO_ABORT")) || !ok) &&
          dev->debug.decode_ctx)
         pandecode_abort_on_fault(dev->debug.decode_ctx,
                                  batch->frag_jc.first_job,
                                  phys_dev->kmod.dev->props.gpu_id);

      if (!ok) {
         if (!dev->debug.decode_ctx)
            mesa_loge("panvk: re-run with PANVK_DEBUG=sync for a full "
                      "job-chain dump of this failure");
         /* VTC already ran; do not re-run it on retry. */
         batch->issued = true;
         return false;
      }
   }

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(dev->debug.decode_ctx);

   batch->issued = true;
   return true;
}

/* vkCmdWaitEvents2() operations recorded on this batch. There's no GPU-side
 * soft-event-wait atom we submit here, so -- same spirit as the
 * synchronous atom submission above -- we just block the CPU on the
 * host-visible event status until it's set. Because this queue only ever
 * has one batch in flight at a time, nothing downstream can race ahead of
 * this wait. */
static VkResult
panvk_queue_wait_events(struct panvk_gpu_queue *queue,
                        struct panvk_batch *batch)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const int64_t timeout_ns = 10ll * 1000000000ll; /* 10 seconds */

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      if (op->type != PANVK_EVENT_OP_WAIT)
         continue;

      const int64_t deadline_ns = os_time_get_nano() + timeout_ns;

      /* Spin briefly (the event is usually set by a previous batch or another
       * thread a few microseconds from now), then back off so a long wait
       * doesn't peg a CPU core. A hard timeout prevents an infinite hang if
       * the event is never set. */
      for (unsigned spins = 0; !panvk_event_is_set(op->event); spins++) {
         if (vk_device_is_lost(&dev->vk))
            return VK_ERROR_DEVICE_LOST;

         if (os_time_get_nano() >= deadline_ns) {
            mesa_loge("panvk: timed out waiting for event after %lld ms",
                      (long long)(timeout_ns / 1000000));
            return vk_queue_set_lost(&queue->vk,
                                     "timed out waiting for event");
         }

         if (spins < 1000)
            thrd_yield();
         else
            os_time_sleep(100);
      }
   }

   return VK_SUCCESS;
}

static VkResult
panvk_queue_signal_events(struct panvk_gpu_queue *queue,
                          struct panvk_batch *batch)
{
   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      switch (op->type) {
      case PANVK_EVENT_OP_SET:
         panvk_event_update(op->event, true);
         break;
      case PANVK_EVENT_OP_RESET:
         panvk_event_update(op->event, false);
         break;
      case PANVK_EVENT_OP_WAIT:
         /* Handled up-front in panvk_queue_wait_events(). */
         break;
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
         return VK_ERROR_UNKNOWN;
      }
   }

   return VK_SUCCESS;
}

/* Submit every batch of a command buffer in order. A batch that executed
 * secondary command buffers (vkCmdExecuteCommands) submits them right after
 * its own work and events; secondaries can't nest, so the recursion is one
 * level deep. */
static VkResult
panvk_queue_submit_cmdbuf(struct panvk_gpu_queue *queue,
                          struct panvk_cmd_buffer *cmdbuf)
{
   VkResult result;

   list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches, node) {
      result = panvk_queue_wait_events(queue, batch);
      if (result != VK_SUCCESS)
         return result;

      if (!panvk_queue_submit_batch(queue, cmdbuf, batch))
         return vk_queue_set_lost(&queue->vk,
                                  "kbase JM atom submission failed");

      result = panvk_queue_signal_events(queue, batch);
      if (result != VK_SUCCESS)
         return result;

      util_dynarray_foreach(&batch->exec_cmdbufs, struct panvk_cmd_buffer *,
                            secondary) {
         result = panvk_queue_submit_cmdbuf(queue, *secondary);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue,
                                 struct vk_queue_submit *submit)
{
   struct panvk_gpu_queue *queue =
      container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   VkResult result;

   panvk_kbase_selftest(queue);

   /* A kbase atom's pre_dep can only chain onto prior atoms *on this same
    * queue*; there's no way to hand it an external semaphore as a
    * GPU-side dependency. So wait semaphores are resolved on the CPU,
    * before we submit anything. This queue's own submissions are already
    * fully synchronous (see panvk_queue_jm_submit_atom()), so this doesn't
    * give up any pipelining we'd otherwise have had. */
   for (unsigned i = 0; i < submit->wait_count; i++) {
      result = vk_sync_wait(&dev->vk, submit->waits[i].sync,
                            submit->waits[i].wait_value,
                            VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t j = 0; j < submit->command_buffer_count; ++j) {
      struct panvk_cmd_buffer *cmdbuf = container_of(
         submit->command_buffers[j], struct panvk_cmd_buffer, vk);

      result = panvk_queue_submit_cmdbuf(queue, cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Every batch above already ran to completion by the time we get here,
    * so signalling is pure host-side bookkeeping. */
   for (unsigned i = 0; i < submit->signal_count; i++) {
      result = vk_sync_signal(&dev->vk, submit->signals[i].sync,
                              submit->signals[i].signal_value);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(create_gpu_queue)(struct panvk_device *device,
                                 const VkDeviceQueueCreateInfo *create_info,
                                 uint32_t queue_idx,
                                 struct vk_queue **out_queue)
{
   ASSERTED const VkDeviceQueueGlobalPriorityCreateInfoKHR *priority_info =
      vk_find_struct_const(create_info->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   ASSERTED const VkQueueGlobalPriorityKHR priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;

   /* XXX: struct base_jd_atom only carries a per-atom BASE_JD_PRIO_*
    * value, not a queue-wide priority negotiated at creation time, so we
    * don't plumb anything beyond MEDIUM through yet. */
   assert(priority == VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR);

   struct panvk_gpu_queue *queue =
      vk_zalloc(&device->vk.alloc, sizeof(*queue), 8,
               VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_queue_init(&queue->vk, &device->vk, create_info, queue_idx);
   if (result != VK_SUCCESS)
      goto err_free_queue;

   /* This MUST run on every successful path out of this function: it's
    * what wires panvk_per_arch(gpu_queue_submit)() into the generic
    * Vulkan-runtime queue-submission dispatcher. If it's ever skipped,
    * the very first vkQueueSubmit() calls through a NULL function
    * pointer and crashes before issuing a single ioctl. */
   queue->vk.driver_submit = panvk_per_arch(gpu_queue_submit);
   *out_queue = &queue->vk;
   return VK_SUCCESS;

err_free_queue:
   vk_free(&device->vk.alloc, queue);
   return result;
}

void
panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue =
      container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(vk_queue->base.device);

   vk_queue_finish(&queue->vk);
   vk_free(&dev->vk.alloc, queue);
}

VkResult
panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(QueueWaitIdle)(VkQueue _queue)
{
   VK_FROM_HANDLE(panvk_gpu_queue, queue, _queue);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   /* we need to use vk_common_QueueWaitIdle if we ever go threaded */
   assert(queue->vk.submit.mode != VK_QUEUE_SUBMIT_MODE_THREADED);

   if (vk_device_is_lost(&dev->vk)) {
      /* Check printf buffer one more time before exiting */
      u_printf_with_ctx(stdout, &dev->printf.ctx);
      return VK_ERROR_DEVICE_LOST;
   }

   /* panvk_per_arch(gpu_queue_submit)() already blocks until every atom it
    * submits has completed (see panvk_queue_jm_submit_atom()), so there is
    * nothing left to wait for by the time control returns to this queue's
    * caller. */
   return VK_SUCCESS;
}
