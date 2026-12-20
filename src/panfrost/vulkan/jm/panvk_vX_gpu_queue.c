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
 * ---------------------------------------------------------------------
 * kbase JM (Job Manager) queue -- asynchronous job submission
 * ---------------------------------------------------------------------
 *
 * vkQueueSubmit() turns every batch into one or two kbase JM atoms
 * (vertex/tiler or compute chain, then fragment chain), hands them to the
 * kernel with KBASE_IOCTL_JOB_SUBMIT and RETURNS: it does not wait for the
 * GPU. Completion is handled by panvk_kbase_jm.h:
 *
 *   - every atom of a queue depends (pre_dep) on the atom submitted before
 *     it, so the queue still executes strictly in order -- a batch only
 *     starts once the previous one is done. That is required, not just
 *     convenient: barriers are implemented as batch boundaries, and every
 *     batch uses the one device tiler heap. What goes away is the CPU round
 *     trip between two atoms, not the ordering.
 *   - ONE reaper thread per kbase fd is the only reader of the completion
 *     event stream. It retires jobs and runs their completion actions:
 *     signalling semaphores/fences, setting VkEvents. Nobody else touches
 *     the fd for events, so threads can no longer steal each other's
 *     completions (which used to end in a 10 s timeout and a lost device).
 *   - the engine is per fd because everything it owns is per kbase context:
 *     the atom number space, the event stream and the GPU address space (a
 *     job chain is a GPU VA of the context that allocated it, so a job can't
 *     simply be handed to some other fd).
 *
 * Things that still make a submission wait on the CPU, because they need the
 * result of earlier GPU work or touch memory the GPU may still be using:
 *   - wait semaphores/fences (vk_sync_wait);
 *   - vkCmdWaitEvents (the event is polled on the CPU);
 *   - indirect draws/dispatches (PAN_ARCH >= 9), whose arguments are read
 *     back on the CPU;
 *   - re-submitting a command buffer whose previous run is still executing
 *     (its job descriptors are rewritten in place).
 *
 * Blocking mode (the old behaviour: wait for every atom, dump the failing
 * job chain) is used automatically whenever a debug flag needs to look at a
 * job right after it ran (PANVK_DEBUG=trace/sync/dump, PANVK_KBASE_VERIFY=1),
 * and can be forced with PANVK_KBASE_SYNC=1.
 *
 * Environment: PANVK_KBASE_ATOM_LAYOUT=v2|v3, PANVK_KBASE_DEPS=0|1,
 * PANVK_KBASE_ATOM_TIMEOUT_MS, PANVK_KBASE_STATUS_WAIT_MS,
 * PANVK_KBASE_SELFTEST=0|1, PANVK_KBASE_VERIFY=1, PANVK_KBASE_SYNC=1.
 *
 * The kbase ABI facts this relies on (atom layout/stride, core_req, events)
 * are documented next to their definitions in panvk_kbase_jm.h.
 */

#include <errno.h>
#include <inttypes.h>
#include <poll.h>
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

#include "vk_framebuffer.h"
#include "vk_sync.h"

#include "util/u_thread.h"

/* Name the completion thread (shows up in ps/perfetto). */
#define PANVK_JM_SET_THREAD_NAME(name) u_thread_setname(name)
#include "panvk_kbase_jm.h"

#if defined(__has_include)
#if __has_include("vk_sync_dummy.h")
#include "vk_sync_dummy.h"
#define PANVK_HAVE_VK_SYNC_DUMMY 1
#endif
#endif

/* Job header word 0 is the exception status the job manager writes back when
 * a job finishes: 1 == DONE (the convention pandecode_abort_on_fault()
 * checks). The `next` pointer is in words 6/7 (see pan_jc.h). */
#define PANVK_KBASE_JOB_STATUS_DONE 1u
#define PANVK_KBASE_JOB_HDR_NEXT_OFFSET 24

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

/* How long the GPU may stay silent -- no completion event at all -- while
 * jobs are in flight before the device is declared lost, instead of blocking
 * vkQueueSubmit()/vkQueueWaitIdle() forever when a completion event never
 * shows up. It is also the per-atom wait limit in blocking mode. Tunable via
 * PANVK_KBASE_ATOM_TIMEOUT_MS for bisecting a specific hang. */
static int64_t
panvk_kbase_atom_timeout_ns(void)
{
   /* Read from several threads: -2 means "not computed yet". */
   static int64_t cached_ns = -2;
   int64_t cur = __atomic_load_n(&cached_ns, __ATOMIC_RELAXED);

   if (cur != -2)
      return cur;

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

   cur = timeout_ms * 1000000ll;
   __atomic_store_n(&cached_ns, cur, __ATOMIC_RELAXED);
   return cur;
}

/* ------------------------------------------------------------------------
 * Queue <-> engine glue
 * ---------------------------------------------------------------------- */

/* Blocking mode: wait for every atom right after submitting it and decode
 * failures on the spot -- what this file did before it went asynchronous.
 * The debug flags that look at a job right after it ran need it, and
 * PANVK_KBASE_SYNC=1 asks for it explicitly. Everything else is async. */
static bool
panvk_queue_wants_sync_mode(const struct panvk_device *dev)
{
   return panvk_kbase_verify_enabled() || PANVK_DEBUG(TRACE) ||
          PANVK_DEBUG(SYNC) || PANVK_DEBUG(DUMP) ||
          dev->debug.decode_ctx != NULL ||
          panvk_kbase_env_flag("PANVK_KBASE_SYNC");
}

static int
panvk_kbase_status_wait_ms(void)
{
   const char *env = os_get_option("PANVK_KBASE_STATUS_WAIT_MS");
   return (env && env[0]) ? atoi(env) : 200;
}

/* The last atom submitted on this queue. Every new atom depends on it, and
 * waiting for it is waiting for everything the queue has submitted. Protected
 * by queue->submit_lock. */
static inline struct panvk_kbase_jm_ref
panvk_queue_tail(const struct panvk_gpu_queue *queue)
{
   return (struct panvk_kbase_jm_ref){
      .seq = queue->jm_tail.seq,
      .atom = queue->jm_tail.atom,
   };
}

static inline void
panvk_queue_set_tail(struct panvk_gpu_queue *queue,
                     struct panvk_kbase_jm_ref ref)
{
   queue->jm_tail.seq = ref.seq;
   queue->jm_tail.atom = ref.atom;
}

/* Submit one job chain as a kbase JM atom that runs after the queue's
 * previous atom. Does not wait for it to run. keep_result: the caller will
 * collect the event code with panvk_kbase_jm_wait() (blocking mode). */
static bool
panvk_queue_submit_atom(struct panvk_gpu_queue *queue,
                        enum panvk_kbase_atom_kind kind, uint64_t jc,
                        bool keep_result, struct panvk_kbase_jm_ref *out)
{
   struct panvk_kbase_jm *jm = queue->jm;
   struct panvk_kbase_jm_ref deps[2] = {panvk_queue_tail(queue), {0}};

   if (!jm->deps_ok) {
      /* This kernel does not honour atom dependencies the way the engine
       * needs them (see panvk_kbase_resolve_deps()): keep a single atom in
       * flight by letting the previous one finish first. The application
       * still doesn't wait for the atom it is submitting. */
      if (!panvk_kbase_jm_wait(jm, deps[0], -1, NULL)) {
         mesa_loge("panvk: kbase JM engine is lost, can't submit");
         return false;
      }
      deps[0] = (struct panvk_kbase_jm_ref){0};
   }

   int r = panvk_kbase_jm_submit(jm, jm->layout,
                                 panvk_kbase_core_req_for_kind(kind), jc, deps,
                                 keep_result, out);
   if (r) {
      if (r == -ECANCELED)
         mesa_loge("panvk: kbase JM engine is lost, can't submit");
      else
         mesa_loge("panvk: KBASE_IOCTL_JOB_SUBMIT failed: %s", strerror(-r));
      return false;
   }

   panvk_queue_set_tail(queue, *out);
   return true;
}

/* Submit one job chain of a batch.
 *
 * Async mode: that's all; a failure is reported later, by the completion
 * thread (and turns into a lost device on the next call into the queue).
 *
 * Blocking mode: wait for the atom, check its result and dump/decode the
 * chain when a debug flag asks for it or when it failed, like the old
 * synchronous path did. */
static bool
panvk_queue_submit_chain(struct panvk_gpu_queue *queue,
                         struct panvk_cmd_buffer *cmdbuf,
                         enum panvk_kbase_atom_kind kind, uint64_t jc)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   const bool sync = queue->jm_sync;
   struct panvk_kbase_jm_ref ref = {0};

   bool ok = panvk_queue_submit_atom(queue, kind, jc, sync, &ref);

   if (!sync)
      return ok;

   if (ok) {
      uint32_t code = 0;

      if (!panvk_kbase_jm_wait(queue->jm, ref, panvk_kbase_atom_timeout_ns(),
                               &code)) {
         mesa_loge("panvk: timed out waiting for kbase JM atom (job chain "
                   "0x%" PRIx64 ") to complete -- device is either stuck or "
                   "its watchdog didn't fire; treating this queue as lost "
                   "instead of hanging forever", jc);
         ok = false;
      } else if (code != PANVK_KBASE_JD_EVENT_DONE) {
         mesa_loge("panvk: kbase JM atom (job chain 0x%" PRIx64 ") reported "
                   "failure (event_code 0x%x: %s)", jc, code,
                   panvk_kbase_exception_name(code));
         if (!dev->debug.decode_ctx)
            mesa_loge("panvk: re-run with PANVK_DEBUG=kbase_diag to dump "
                      "only the failing job chain");
         ok = false;
      } else if (panvk_kbase_verify_enabled()) {
         /* Don't take a DONE event at face value: the job headers must also
          * show the hardware's DONE status. */
         const struct panvk_kbase_inval inval = {.pool = &cmdbuf->desc_pool};
         uint64_t bad_jc = 0;
         uint32_t bad_status = 0;
         const int wait_ms = panvk_kbase_status_wait_ms();

         if (panvk_kbase_wait_chain_done(dev, &inval, jc, wait_ms, &bad_jc,
                                         &bad_status))
            mesa_logw("panvk: kbase atom: every job in chain 0x%" PRIx64
                      " reports DONE", jc);
         else
            mesa_logw("panvk: kbase reported DONE for job chain 0x%" PRIx64
                      " but job 0x%" PRIx64 " still has exception_status=0x%x "
                      "after %d ms (CPU caches invalidated). Either the atom "
                      "never reached the GPU or the GPU's write-back isn't "
                      "visible to the CPU.", jc, bad_jc, bad_status, wait_ms);
      }
   }

   /* Decode/abort-on-fault must NOT be skipped just because this atom
    * already failed -- that's exactly the case where the dump is worth the
    * most. Run it whenever a debug flag is on, OR the atom itself failed. */
   if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC) || !ok) {
      /* If we want to read the descriptors back, we need to invalidate the
       * whole desc pool, otherwise we might end up with stale data. */
      panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
      pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
   }

   /* dev->debug.decode_ctx only exists when some PANVK_DEBUG decode flag was
    * already on at device creation. The `!ok` half of every condition below
    * is unconditional: without the NULL check, a real job fault in a run
    * without PANVK_DEBUG= would call straight into pandecode with a NULL
    * context and segfault instead of reporting the failure. */
   if ((PANVK_DEBUG(TRACE) || !ok) && dev->debug.decode_ctx)
      pandecode_jc(dev->debug.decode_ctx, jc, phys_dev->kmod.dev->props.gpu_id);

   if ((PANVK_DEBUG(DUMP) || !ok) && dev->debug.decode_ctx)
      pandecode_dump_mappings(dev->debug.decode_ctx);

   if (((PANVK_DEBUG(SYNC) && !panvk_kbase_env_flag("PANVK_KBASE_NO_ABORT")) ||
        !ok) && dev->debug.decode_ctx)
      pandecode_abort_on_fault(dev->debug.decode_ctx, jc,
                               phys_dev->kmod.dev->props.gpu_id);

   if (!ok && !dev->debug.decode_ctx)
      mesa_loge("panvk: re-run with PANVK_DEBUG=sync for a full job-chain "
                "dump of this failure");

   return ok;
}

/* ------------------------------------------------------------------------
 * Probes. Everything below runs once per kbase fd, on the first submission
 * (panvk_queue_jm_ready()), before any real work is queued:
 *  1. which atom shape the kernel executes (v2/v3);
 *  2. whether atom dependencies are honoured the way the queue uses them;
 *  3. optionally (verify mode / PANVK_KBASE_SELFTEST=1) a self-test that
 *     splits the possible failures:
 *      - uncached buffer fails     -> the atom/submission path is broken
 *      - only cached buffers fail  -> CPU<->GPU cache maintenance is broken
 *      - everything passes         -> the draw job's own contents are suspect
 *     PANVK_KBASE_SELFTEST=0 disables it.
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

/* Submit a NULL job through exactly the path real work takes and check that
 * the job manager both reports it and marks its header DONE. Returns true
 * only if both happened. A job that never completes is abandoned (its atom
 * number is never reused) and its buffer is deliberately leaked: the GPU may
 * still own it. */
static bool
panvk_kbase_null_job_probe(struct panvk_gpu_queue *queue,
                           enum panvk_kbase_atom_layout layout, bool cached,
                           bool quiet, const char *what)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_kbase_jm *jm = queue->jm;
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
   struct panvk_kbase_jm_ref ref = {0};
   bool ok = false, status_ok = false, abandoned = false;

   /* A wrongly shaped atom is echoed back with an atom_number/udata the
    * kernel made up: attribute it to the one job in flight. */
   panvk_kbase_jm_set_lenient(jm, true);

   int r = panvk_kbase_jm_submit(
      jm, layout, panvk_kbase_core_req_for_kind(PANVK_KBASE_ATOM_VERTEX_TILER),
      bo->addr.dev, NULL, true, &ref);
   if (r == 0) {
      uint32_t code = 0;

      if (panvk_kbase_jm_wait(jm, ref, 2000000000ll, &code)) {
         ok = code == PANVK_KBASE_JD_EVENT_DONE;
         if (ok) {
            uint64_t bad_jc = 0;
            uint32_t bad_status = 0;

            status_ok = panvk_kbase_wait_chain_done(
               dev, &inval, bo->addr.dev, panvk_kbase_status_wait_ms(),
               &bad_jc, &bad_status);
         }
      } else {
         panvk_kbase_jm_abandon(jm, ref);
         abandoned = true;
      }
   } else if (!quiet) {
      mesa_logw("panvk: kbase self-test (%s): JOB_SUBMIT failed: %s", what,
                r == -ECANCELED ? "engine lost" : strerror(-r));
   }

   panvk_kbase_jm_set_lenient(jm, false);

   if (!quiet)
      mesa_logw("panvk: kbase self-test (%s): atom %s, job header status %s",
                what, ok ? "completed" : "FAILED",
                status_ok ? "DONE" : "NOT updated");

   if (!abandoned)
      panvk_priv_bo_unref(bo);
   return ok && status_ok;
}

static const char *
panvk_kbase_layout_name(enum panvk_kbase_atom_layout layout)
{
   switch (layout) {
   case PANVK_KBASE_ATOM_LAYOUT_V2:
      return "v2 (base_jd_atom_v2 bytes, jc at offset 0, stride 64)";
   case PANVK_KBASE_ATOM_LAYOUT_V3:
      return "v3 (seq_nr first, jc at offset 8, stride 64)";
   default:
      return "unknown";
   }
}

/* Find the atom shape this kernel actually executes: submit a NULL job in
 * each candidate shape (on an UNCACHED buffer, so no CPU cache maintenance
 * is involved) and keep the first one whose job header the job manager marks
 * DONE. A wrong shape is harmless: the kernel reads zeros where core_req
 * should be and completes the atom as a dependency-only one. */
static enum panvk_kbase_atom_layout
panvk_kbase_detect_atom_layout(struct panvk_gpu_queue *queue, bool quiet)
{
   static const enum panvk_kbase_atom_layout candidates[] = {
      PANVK_KBASE_ATOM_LAYOUT_V2,
      PANVK_KBASE_ATOM_LAYOUT_V3,
   };

   for (unsigned i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
      if (panvk_kbase_null_job_probe(queue, candidates[i], false, quiet,
                                     panvk_kbase_layout_name(candidates[i])))
         return candidates[i];
   }

   mesa_logw("panvk: kbase: neither atom shape executed a NULL job; assuming "
             "v2 (the shape verified on r54p1). Set PANVK_KBASE_ATOM_LAYOUT="
             "v2|v3 to force one.");
   return PANVK_KBASE_ATOM_LAYOUT_V2;
}

/* The atom shape used for every real submission. PANVK_KBASE_ATOM_LAYOUT=
 * v2|v3 forces one (v3 is accepted by JOB_SUBMIT too, it just isn't executed
 * by r54p1 -- see panvk_kbase_jm.h), anything else auto-detects. */
static enum panvk_kbase_atom_layout
panvk_kbase_resolve_layout(struct panvk_gpu_queue *queue)
{
   const char *env = os_get_option("PANVK_KBASE_ATOM_LAYOUT");
   const bool verbose = panvk_kbase_verify_enabled();
   bool forced = true;
   enum panvk_kbase_atom_layout layout;

   if (env && !strcmp(env, "v2")) {
      layout = PANVK_KBASE_ATOM_LAYOUT_V2;
   } else if (env && !strcmp(env, "v3")) {
      layout = PANVK_KBASE_ATOM_LAYOUT_V3;
   } else {
      forced = false;
      layout = panvk_kbase_detect_atom_layout(queue, !verbose);
   }

   if (verbose || forced)
      mesa_logw("panvk: kbase atom layout: %s%s",
                panvk_kbase_layout_name(layout), forced ? " [forced]" : "");

   return layout;
}

struct panvk_kbase_probe_ctx {
   struct panvk_device *dev;
   int status_wait_ms;
};

/* Did the GPU really run this (NULL) job chain? Its header status says so. */
static bool
panvk_kbase_null_job_executed(void *ctx, uint64_t jc)
{
   struct panvk_kbase_probe_ctx *c = ctx;
   const struct panvk_kbase_inval inval = {0}; /* uncached probe buffer */
   uint64_t bad_jc = 0;
   uint32_t bad_status = 0;

   return panvk_kbase_wait_chain_done(c->dev, &inval, jc, c->status_wait_ms,
                                      &bad_jc, &bad_status);
}

/* Does this kernel honour atom dependencies (pre_dep), both on an atom still
 * in flight and on one the GPU already finished but userspace hasn't read
 * yet? The asynchronous queue chains every atom to the previous one, so if it
 * does not, the queue falls back to one atom in flight (see
 * panvk_queue_submit_atom()). PANVK_KBASE_DEPS=0|1 overrides the probe. */
static bool
panvk_kbase_resolve_deps(struct panvk_gpu_queue *queue,
                         enum panvk_kbase_atom_layout layout)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const bool verbose = panvk_kbase_verify_enabled();

   const char *env = os_get_option("PANVK_KBASE_DEPS");
   if (env && env[0]) {
      const bool on = env[0] != '0';

      mesa_logw("panvk: kbase atom dependencies %s [forced]",
                on ? "enabled" : "disabled");
      return on;
   }

   struct panvk_priv_bo *bo = NULL;
   VkResult res = panvk_priv_bo_create(dev, 4096, 0,
                                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE, &bo);
   if (res != VK_SUCCESS || !bo->addr.host) {
      mesa_logw("panvk: kbase dependency probe: can't allocate a test BO; "
                "submitting one atom at a time");
      if (res == VK_SUCCESS)
         panvk_priv_bo_unref(bo);
      return false;
   }

   /* Four independent NULL job chains, one per probe atom. */
   uint64_t jcs[4];
   memset(bo->addr.host, 0, 4096);
   for (unsigned i = 0; i < 4; i++) {
      pan_cast_and_pack((uint8_t *)bo->addr.host + i * 256, JOB_HEADER, header) {
         header.type = MALI_JOB_TYPE_NULL;
         header.index = 1;
      }
      jcs[i] = bo->addr.dev + i * 256;
   }
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   struct panvk_kbase_probe_ctx ctx = {
      .dev = dev,
      .status_wait_ms = panvk_kbase_status_wait_ms(),
   };
   const bool ok = panvk_kbase_jm_probe_deps(
      queue->jm, layout, jcs, panvk_kbase_null_job_executed, &ctx,
      2000000000ll);

   /* On failure the GPU may still own the buffer: leak 4 KiB, not a UAF. */
   if (ok)
      panvk_priv_bo_unref(bo);

   if (!ok)
      mesa_logw("panvk: kbase: this kernel doesn't honour atom dependencies "
                "as the queue needs them; submitting one atom at a time "
                "(still asynchronous for the application). "
                "PANVK_KBASE_DEPS=1 forces them on.");
   else if (verbose)
      mesa_logw("panvk: kbase atom dependencies: OK");

   return ok;
}

static bool
panvk_kbase_selftest_run(struct panvk_gpu_queue *queue, bool cached,
                         const char *what)
{
   return panvk_kbase_null_job_probe(queue, queue->jm->layout, cached, false,
                                     what);
}

static void
panvk_kbase_selftest(struct panvk_gpu_queue *queue)
{
   const char *env = os_get_option("PANVK_KBASE_SELFTEST");

   if (env && env[0] == '0')
      return;
   if (!panvk_kbase_verify_enabled() && !panvk_kbase_env_flag("PANVK_KBASE_SELFTEST"))
      return;

   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct pan_kmod_dev *kdev = dev->kmod.dev;

   panvk_kbase_log_ddk_version(kdev->fd);

   if (!panvk_kbase_selftest_run(queue, false, "uncached CPU mapping")) {
      mesa_logw("panvk: kbase self-test: a NULL job on an UNCACHED buffer is "
                "not executed either, so the problem is the atom/submission "
                "path itself (atom layout or core_req as the kernel reads "
                "it, or kernel policy) -- not CPU caches and not the draw's "
                "descriptors.");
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

/* Make sure the engine of this queue's kbase fd has been probed. Cheap after
 * the first call; the first caller probes while everybody else waits, so no
 * real atom is ever submitted with an unverified layout. */
static void
panvk_queue_jm_ready(struct panvk_gpu_queue *queue)
{
   struct panvk_kbase_jm *jm = queue->jm;

   if (__atomic_load_n(&jm->ready, __ATOMIC_ACQUIRE))
      return;

   pthread_mutex_lock(&jm->init_lock);
   if (!jm->ready) {
      jm->layout = panvk_kbase_resolve_layout(queue);
      jm->deps_ok = panvk_kbase_resolve_deps(queue, jm->layout);
      panvk_kbase_selftest(queue);
      __atomic_store_n(&jm->ready, 1, __ATOMIC_RELEASE);
   }
   pthread_mutex_unlock(&jm->init_lock);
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

/* Valhall/JM has no hardware (or GPU-kernel) path to read indirect draw /
 * dispatch arguments, so they are resolved here, on the CPU, right before the
 * batch is handed to the kernel. Submission is asynchronous: every earlier
 * atom -- including the ones that produced the indirect buffer's contents --
 * has completed by now. See struct panvk_jm_indirect_fixup. */
static void
panvk_jm_resolve_indirect(struct panvk_device *dev, struct panvk_batch *batch)
{
   /* vkCmdDraw*IndirectCount records maxDrawCount fixups that all share the
    * same count word; read it once instead of once per recorded draw. */
   const struct panvk_buffer *cached_count_buffer = NULL;
   uint64_t cached_count_offset = 0;
   uint32_t cached_draw_count = 0;

   util_dynarray_foreach(&batch->indirect_fixups,
                         struct panvk_jm_indirect_fixup, f) {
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
         if (cached_count_buffer != f->count_buffer ||
             cached_count_offset != f->count_offset) {
            const uint32_t *csrc = panvk_jm_map_indirect_args(
               dev, f->count_buffer, f->count_offset, sizeof(uint32_t),
               &unmap_base, &unmap_size);

            cached_count_buffer = f->count_buffer;
            cached_count_offset = f->count_offset;
            cached_draw_count = 0;

            if (csrc) {
               cached_draw_count = *csrc;

               if (unmap_base) {
                  struct panvk_device_memory *cmem = f->count_buffer->mem;
                  pan_kmod_bo_munmap(cmem->bo, unmap_base, unmap_size);
               }
            } else {
               mesa_loge("panvk: couldn't read back the indirect draw count; "
                         "draws skipped");
            }
         }

         past_count = f->count_index >= cached_draw_count;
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

      /* Flip the header between NULL and the real job type. The job keeps
       * its state across re-submissions of the command buffer, so only touch
       * it when the answer changed. */
      if (run != f->enabled) {
         uint32_t *hdr = f->job;

         for (unsigned i = 0; i < ARRAY_SIZE(f->type_xor); i++)
            hdr[i] ^= f->type_xor[i];

         f->enabled = run;
      }
   }
}
#endif /* PAN_ARCH >= 9 */

static bool
panvk_queue_submit_batch(struct panvk_gpu_queue *queue,
                         struct panvk_cmd_buffer *cmdbuf,
                         struct panvk_batch *batch)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_kbase_jm *jm = queue->jm;

   /* A batch is re-issued by rewriting its job descriptors in place, so the
    * previous run of this very batch has to be over. Normally it is (the
    * application waited for the fence before re-submitting); with
    * VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT it may not be. */
   const struct panvk_kbase_jm_ref last = {
      .seq = batch->jm_last_seq,
      .atom = batch->jm_last_atom,
   };
   if (last.seq && !panvk_kbase_jm_wait(jm, last, -1, NULL))
      return false;
   batch->jm_last_seq = 0;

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
      /* The arguments are read back on the CPU, so every atom submitted
       * before this one -- the ones that wrote the indirect buffers -- has to
       * be complete. */
      if (!panvk_kbase_jm_wait(jm, panvk_queue_tail(queue), -1, NULL))
         return false;

      panvk_jm_resolve_indirect(dev, batch);
      panvk_pool_flush_maps(&cmdbuf->desc_pool);
   }
#endif

   /* Flush pending synchronization requests before submitting the job, to
    * make sure things are GPU-visible. */
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   if (batch->vtc_jc.first_job &&
       !panvk_queue_submit_chain(queue, cmdbuf,
                                 batch->vtc_is_compute
                                    ? PANVK_KBASE_ATOM_COMPUTE
                                    : PANVK_KBASE_ATOM_VERTEX_TILER,
                                 batch->vtc_jc.first_job))
      return false;

   if (batch->frag_jc.first_job &&
       !panvk_queue_submit_chain(queue, cmdbuf, PANVK_KBASE_ATOM_FRAGMENT,
                                 batch->frag_jc.first_job))
      return false;

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(dev->debug.decode_ctx);

   /* The last atom of this batch: the next re-issue of the batch waits for
    * it. */
   const struct panvk_kbase_jm_ref tail = panvk_queue_tail(queue);
   batch->jm_last_seq = tail.seq;
   batch->jm_last_atom = tail.atom;

   batch->issued = true;
   return true;
}

/* vkCmdWaitEvents2() operations recorded on this batch. There's no GPU-side
 * soft-event-wait atom submitted here, so the CPU blocks on the host-visible
 * event status until it is set, before the batch is submitted. The event can
 * be set by an earlier batch of this queue (the completion thread does that
 * the moment the batch finishes, see panvk_queue_signal_events()), by another
 * queue or by the host.
 *
 * Known limitation (unchanged from the synchronous implementation): an event
 * that the host only sets AFTER vkQueueSubmit() returned blocks the
 * submitting thread until then. Fixing that needs a per-queue submit thread
 * or a GPU-side soft-event atom. */
static VkResult
panvk_queue_wait_events(struct panvk_gpu_queue *queue,
                        struct panvk_batch *batch)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      if (op->type != PANVK_EVENT_OP_WAIT)
         continue;

      /* Spin briefly (the event is usually set by a previous batch or another
       * thread a few microseconds from now), then back off so a long wait
       * doesn't peg a CPU core. */
      for (unsigned spins = 0; !panvk_event_is_set(op->event); spins++) {
         /* A failed device never sets the event it was supposed to. */
         if (vk_device_is_lost(&dev->vk) || panvk_kbase_jm_failed(queue->jm))
            return VK_ERROR_DEVICE_LOST;

         if (spins < 1000)
            thrd_yield();
         else
            os_time_sleep(100);
      }
   }

   return VK_SUCCESS;
}

/* The SET/RESET operations of a batch, applied by the completion thread when
 * the batch's last atom completes. Events are updated even if the device was
 * lost, so that nobody keeps spinning on an event that will never be set. */
struct panvk_queue_event_action {
   uint32_t count;
   struct panvk_cmd_event_op ops[];
};

static void
panvk_queue_event_action_run(void *data, bool ok)
{
   struct panvk_queue_event_action *act = data;

   (void)ok;
   for (uint32_t i = 0; i < act->count; i++) {
      switch (act->ops[i].type) {
      case PANVK_EVENT_OP_SET:
         panvk_event_update(act->ops[i].event, true);
         break;
      case PANVK_EVENT_OP_RESET:
         panvk_event_update(act->ops[i].event, false);
         break;
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
      }
   }

   free(act);
}

static VkResult
panvk_queue_signal_events(struct panvk_gpu_queue *queue,
                          struct panvk_batch *batch)
{
   uint32_t count = 0;

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      if (op->type != PANVK_EVENT_OP_WAIT)
         count++; /* WAITs were handled up-front in panvk_queue_wait_events() */
   }
   if (!count)
      return VK_SUCCESS;

   const struct panvk_kbase_jm_ref tail = panvk_queue_tail(queue);
   struct panvk_queue_event_action *act =
      malloc(sizeof(*act) + count * sizeof(act->ops[0]));

   if (act) {
      act->count = 0;
      util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
         if (op->type != PANVK_EVENT_OP_WAIT)
            act->ops[act->count++] = *op;
      }

      /* Runs on the completion thread when the batch's last atom completes,
       * or right here if it already has (always the case in blocking mode). */
      panvk_kbase_jm_add_action(queue->jm, tail, panvk_queue_event_action_run,
                                act);
      return VK_SUCCESS;
   }

   /* Out of memory: do it the slow way. */
   if (!panvk_kbase_jm_wait(queue->jm, tail, -1, NULL))
      return VK_ERROR_DEVICE_LOST;

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      if (op->type == PANVK_EVENT_OP_SET)
         panvk_event_update(op->event, true);
      else if (op->type == PANVK_EVENT_OP_RESET)
         panvk_event_update(op->event, false);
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

/* The semaphores/fences a submission signals, signalled by the completion
 * thread once everything the queue has submitted so far (this submission
 * included) is done. Holds the device, not the queue: the queue may already be
 * gone if the application destroyed it right after waiting for the fence. */
struct panvk_queue_signal_action {
   struct vk_device *dev;
   uint32_t count;
   struct {
      struct vk_sync *sync;
      uint64_t value;
   } s[];
};

static void
panvk_queue_signal_action_run(void *data, bool ok)
{
   struct panvk_queue_signal_action *act = data;

   /* Signal even on failure so that whoever waits on these wakes up and sees
    * the lost device, instead of waiting for a signal that never comes. */
   if (!ok)
      vk_device_set_lost(act->dev, "kbase JM job failed or the GPU stopped "
                                   "answering");

   for (uint32_t i = 0; i < act->count; i++) {
      VkResult result =
         vk_sync_signal(act->dev, act->s[i].sync, act->s[i].value);
      if (result != VK_SUCCESS)
         mesa_logw("panvk: vk_sync_signal() failed in the kbase completion "
                   "thread (VkResult %d)", result);
   }

   free(act);
}

/* A dummy sync can't be signalled "later": its waits return at once, so it
 * only works if the work it stands for is already done when
 * vkQueueSubmit() returns. */
static bool
panvk_queue_sync_can_signal_later(const struct vk_sync *sync)
{
#ifdef PANVK_HAVE_VK_SYNC_DUMMY
   if (sync->type == &vk_sync_dummy_type)
      return false;
#endif
   return true;
}

static VkResult
panvk_queue_signal_syncs(struct panvk_gpu_queue *queue,
                         struct vk_queue_submit *submit)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   if (!submit->signal_count)
      return VK_SUCCESS;

   const struct panvk_kbase_jm_ref tail = panvk_queue_tail(queue);
   bool later = !queue->jm_sync;

   for (unsigned i = 0; later && i < submit->signal_count; i++)
      later = panvk_queue_sync_can_signal_later(submit->signals[i].sync);

   if (later) {
      struct panvk_queue_signal_action *act =
         malloc(sizeof(*act) + submit->signal_count * sizeof(act->s[0]));

      if (act) {
         act->dev = &dev->vk;
         act->count = submit->signal_count;
         for (unsigned i = 0; i < submit->signal_count; i++) {
            act->s[i].sync = submit->signals[i].sync;
            act->s[i].value = submit->signals[i].signal_value;
         }

         /* If everything is already done this runs right here. */
         panvk_kbase_jm_add_action(queue->jm, tail,
                                   panvk_queue_signal_action_run, act);
         return VK_SUCCESS;
      }
   }

   /* Blocking mode, a sync that can't be signalled later, or out of memory:
    * wait for everything the queue has submitted, then signal right here. */
   if (!panvk_kbase_jm_wait(queue->jm, tail, -1, NULL) ||
       panvk_kbase_jm_failed(queue->jm))
      return vk_queue_set_lost(&queue->vk,
                               "kbase JM job failed or timed out");

   for (unsigned i = 0; i < submit->signal_count; i++) {
      VkResult result = vk_sync_signal(&dev->vk, submit->signals[i].sync,
                                       submit->signals[i].signal_value);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult
panvk_queue_report_failure(struct panvk_gpu_queue *queue)
{
   static uint32_t hinted;

   if (!__atomic_exchange_n(&hinted, 1, __ATOMIC_RELAXED))
      mesa_loge("panvk: a GPU job failed or the GPU stopped answering "
                "(details above). Re-run with PANVK_KBASE_SYNC=1 or "
                "PANVK_DEBUG=sync to dump the failing job chain.");

   return vk_queue_set_lost(&queue->vk, "kbase JM job failed or the device "
                                        "was lost");
}

VkResult
panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue,
                                 struct vk_queue_submit *submit)
{
   struct panvk_gpu_queue *queue =
      container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   VkResult result;

   panvk_queue_jm_ready(queue);

   /* Something that ran earlier failed: report it here instead of feeding
    * more work to a dead GPU. */
   if (panvk_kbase_jm_failed(queue->jm))
      return panvk_queue_report_failure(queue);

   /* A kbase atom's pre_dep can only chain onto prior atoms *on this same
    * queue*; there's no way to hand it an external semaphore as a GPU-side
    * dependency. So wait semaphores are resolved on the CPU, before anything
    * is submitted. If they are signalled by this queue's own earlier
    * submissions, the completion thread signals them as those finish. */
   for (unsigned i = 0; i < submit->wait_count; i++) {
      result = vk_sync_wait(&dev->vk, submit->waits[i].sync,
                            submit->waits[i].wait_value,
                            VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      if (result != VK_SUCCESS)
         return result;
   }

   /* queue->jm_tail and the batches' re-issue state are only ever touched
    * under this lock. (The application must externally synchronise a queue,
    * but the WSI may submit on it too.) */
   pthread_mutex_lock(&queue->submit_lock);

   result = VK_SUCCESS;
   for (uint32_t j = 0; j < submit->command_buffer_count; ++j) {
      struct panvk_cmd_buffer *cmdbuf = container_of(
         submit->command_buffers[j], struct panvk_cmd_buffer, vk);

      result = panvk_queue_submit_cmdbuf(queue, cmdbuf);
      if (result != VK_SUCCESS)
         break;
   }

   if (result == VK_SUCCESS)
      result = panvk_queue_signal_syncs(queue, submit);

   pthread_mutex_unlock(&queue->submit_lock);
   return result;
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

   /* The completion engine of this device's kbase fd (shared with any other
    * queue that uses the same fd: atom numbers and the event stream belong to
    * the fd, not to the queue). */
   queue->jm = panvk_kbase_jm_get(device->kmod.dev->fd, NULL);
   if (!queue->jm) {
      result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_finish_queue;
   }
   panvk_kbase_jm_set_watchdog(queue->jm, panvk_kbase_atom_timeout_ns());
   queue->jm_sync = panvk_queue_wants_sync_mode(device);
   pthread_mutex_init(&queue->submit_lock, NULL);

   /* This MUST run on every successful path out of this function: it's
    * what wires panvk_per_arch(gpu_queue_submit)() into the generic
    * Vulkan-runtime queue-submission dispatcher. If it's ever skipped,
    * the very first vkQueueSubmit() calls through a NULL function
    * pointer and crashes before issuing a single ioctl. */
   queue->vk.driver_submit = panvk_per_arch(gpu_queue_submit);
   *out_queue = &queue->vk;
   return VK_SUCCESS;

err_finish_queue:
   vk_queue_finish(&queue->vk);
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

   /* Nothing this queue submitted may still be running (or about to run a
    * completion action) once the queue is gone. The application is supposed
    * to have waited already; this only bounds the damage if it didn't. */
   pthread_mutex_lock(&queue->submit_lock);
   const struct panvk_kbase_jm_ref tail = panvk_queue_tail(queue);
   pthread_mutex_unlock(&queue->submit_lock);
   panvk_kbase_jm_wait(queue->jm, tail, 5000000000ll, NULL);

   /* The last reference stops and joins the completion thread. This has to
    * happen before the kbase fd is closed. */
   panvk_kbase_jm_put(queue->jm, 2000000000ll);
   queue->jm = NULL;
   pthread_mutex_destroy(&queue->submit_lock);

   vk_queue_finish(&queue->vk);
   vk_free(&dev->vk.alloc, queue);
}

VkResult
panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue =
      container_of(vk_queue, struct panvk_gpu_queue, vk);

   if (queue->jm && panvk_kbase_jm_failed(queue->jm))
      return VK_ERROR_DEVICE_LOST;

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

   /* Submissions are asynchronous: wait for the last atom this queue
    * submitted. Every atom depends on the one before it and the completion
    * thread runs a job's actions (signalling fences/semaphores, setting
    * events) before it reports the job as done, so when this returns
    * everything the queue was given is finished and visible to the
    * application. */
   pthread_mutex_lock(&queue->submit_lock);
   const struct panvk_kbase_jm_ref tail = panvk_queue_tail(queue);
   pthread_mutex_unlock(&queue->submit_lock);

   if (!panvk_kbase_jm_wait(queue->jm, tail, -1, NULL) ||
       panvk_kbase_jm_failed(queue->jm)) {
      /* Check printf buffer one more time before exiting */
      u_printf_with_ctx(stdout, &dev->printf.ctx);
      return panvk_queue_report_failure(queue);
   }

   return VK_SUCCESS;
}
