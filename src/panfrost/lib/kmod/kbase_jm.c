/*
 * SPDX-License-Identifier: MIT
 *
 * kbase_jm.c — Job Manager (JM) command-submission backend for the ARM Mali
 * kbase kmod driver (/dev/mali*).
 */

#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <inttypes.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <sched.h>

#include "util/log.h"
#include "util/macros.h"

#include "mali_kbase_ioctl.h"
#include "mali_base_kernel.h"
#include "mali_base_jm_kernel.h"
#include "mali_kbase_jm_ioctl.h"

#include "kbase_kmod.h"
#include "kbase_jm.h"

#include "pan_kmod.h"

/*
 * R54P1 / JM uAPI 11.46 ABI checks.
 *
 * Atom submission uses base_jd_atom (V3) exclusively.
 * R54P1 completion events still use base_jd_event_v2.
 */
_Static_assert(sizeof(struct kbase_ioctl_version_check) == 4,
               "KBase version-check ABI mismatch");
_Static_assert(sizeof(struct kbase_ioctl_job_submit) == 16,
               "KBase job-submit ioctl ABI mismatch");
_Static_assert(sizeof(struct kbase_ioctl_mem_exec_init) == 8,
               "KBase EXEC_INIT ABI mismatch");
_Static_assert(sizeof(struct kbase_ioctl_mem_jit_init) == 24,
               "KBase JIT_INIT ABI mismatch");
_Static_assert(sizeof(struct kbase_ioctl_soft_event_update) == 16,
               "KBase soft-event ioctl ABI mismatch");
_Static_assert(sizeof(base_jd_atom) == 64,
               "KBase JM V3 atom ABI mismatch");
_Static_assert(offsetof(base_jd_atom, seq_nr) == 0,
               "KBase JM V3 seq_nr offset mismatch");
_Static_assert(offsetof(base_jd_atom, jc) == 8,
               "KBase JM V3 jc offset mismatch");
_Static_assert(offsetof(base_jd_atom, udata) == 16,
               "KBase JM V3 udata offset mismatch");
_Static_assert(offsetof(base_jd_atom, atom_number) == 48,
               "KBase JM V3 atom_number offset mismatch");
_Static_assert(offsetof(base_jd_atom, core_req) == 52,
               "KBase JM V3 core_req offset mismatch");
_Static_assert(offsetof(base_jd_atom, renderpass_id) == 56,
               "KBase JM V3 renderpass_id offset mismatch");
_Static_assert(sizeof(struct base_jd_event_v2) == 24,
               "KBase JM event ABI mismatch");

extern const struct pan_kmod_ops kbase_kmod_ops;

enum kbase_gfx_dev_kind
kbase_gfx_dev_kind(const struct pan_kmod_dev *dev)
{
   if (!dev || dev->ops != &kbase_kmod_ops)
      return KBASE_GFX_DEV_UNKNOWN;

   if (dev->driver.version.major == 1)
      return KBASE_GFX_DEV_CSF;

   if (dev->driver.version.major >= 11)
      return KBASE_GFX_DEV_JM;

   return KBASE_GFX_DEV_UNKNOWN;
}

#define KBASE_JM_REQUIRE_JM_DEVICE(dev, ret_on_fail)                        \
   do {                                                                     \
      if (kbase_gfx_dev_kind(dev) != KBASE_GFX_DEV_JM) {                    \
         mesa_loge("kbase_jm: refusing to run a JM-only operation on a "    \
                   "non-JM (CSF or unrecognised) device");                 \
         errno = ENOTSUP;                                                   \
         return (ret_on_fail);                                              \
      }                                                                     \
   } while (0)

static uint64_t
kbase_jm_gpuprop_get(const uint8_t *buf, size_t buf_size,
                     uint32_t target_key, uint64_t default_val)
{
   size_t offset = 0;

   while (offset + 4 <= buf_size) {
      uint32_t hdr;
      memcpy(&hdr, buf + offset, 4);
      offset += 4;

      uint32_t key = hdr >> 2;
      uint32_t size_code = hdr & 0x3;
      uint32_t val_size = 1u << size_code;

      if (offset + val_size > buf_size)
         break;

      if (key == target_key) {
         uint64_t val = 0;
         memcpy(&val, buf + offset, val_size);
         return val;
      }

      offset += val_size;
   }

   return default_val;
}

static uint8_t *
kbase_jm_get_gpuprops(int fd, size_t *out_size)
{
   struct kbase_ioctl_get_gpuprops req = { 0 };
   int ret = ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &req);
   if (ret < 0) {
      mesa_loge("kbase_jm: KBASE_IOCTL_GET_GPUPROPS (probe) failed: %s",
                strerror(errno));
      return NULL;
   }

   size_t size = (size_t)ret;
   if (size == 0 || size > UINT32_MAX) {
      mesa_loge("kbase_jm: invalid GPU properties size %zu", size);
      errno = EOVERFLOW;
      return NULL;
   }

   uint8_t *buf = malloc(size);
   if (!buf)
      return NULL;

   req.buffer = (uintptr_t)buf;
   req.size = (uint32_t)size;

   if (ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &req) < 0) {
      mesa_loge("kbase_jm: KBASE_IOCTL_GET_GPUPROPS (fill) failed: %s",
                strerror(errno));
      free(buf);
      return NULL;
   }

   *out_size = size;
   return buf;
}

#define KBASE_JM_GPUPROP_RAW_JS_PRESENT      34
#define KBASE_JM_GPUPROP_RAW_JS_FEATURES_0   35

int
kbase_jm_query_job_slots(struct pan_kmod_dev *dev,
                         struct kbase_jm_job_slot_info *out)
{
   KBASE_JM_REQUIRE_JM_DEVICE(dev, -1);

   if (!out) {
      errno = EINVAL;
      return -1;
   }

   memset(out, 0, sizeof(*out));

   /*
    * Reuse job-slot properties fetched during device creation.
    * Fall back to KBASE_IOCTL_GET_GPUPROPS if no cached properties exist.
    */
   if (!kbase_kmod_get_jm_job_slots(dev, &out->slot_count, out->slot_ids,
                                    out->features)) {
      size_t props_size = 0;
      uint8_t *props = kbase_jm_get_gpuprops(dev->fd, &props_size);
      if (!props)
         return -1;

      uint32_t js_present =
         (uint32_t)kbase_jm_gpuprop_get(props, props_size,
                                        KBASE_JM_GPUPROP_RAW_JS_PRESENT, 0);

      for (uint32_t slot = 0; slot < KBASE_JM_MAX_JOB_SLOTS; slot++) {
         if (!(js_present & (1u << slot)))
            continue;

         const uint32_t i = out->slot_count++;
         out->slot_ids[i] = slot;
         out->features[i] = (uint32_t)kbase_jm_gpuprop_get(
            props, props_size, KBASE_JM_GPUPROP_RAW_JS_FEATURES_0 + slot, 0);
      }

      free(props);
   }

   if (out->slot_count == 0) {
      mesa_loge("kbase_jm: JS_PRESENT reported zero job slots");
      errno = EIO;
      return -1;
   }

   mesa_logd("kbase_jm: %u job slot(s)", out->slot_count);

   for (uint32_t i = 0; i < out->slot_count; i++)
      mesa_logd("kbase_jm:   JS%u features=0x%08x%s%s%s%s",
                out->slot_ids[i],
                out->features[i],
                (out->features[i] & KBASE_JM_JSn_FEATURE_VERTEX) ? " VERTEX" : "",
                (out->features[i] & KBASE_JM_JSn_FEATURE_TILER) ? " TILER" : "",
                (out->features[i] & KBASE_JM_JSn_FEATURE_FRAGMENT) ? " FRAGMENT" : "",
                (out->features[i] & KBASE_JM_JSn_FEATURE_COMPUTE) ? " COMPUTE" : "");

   return 0;
}

static uint32_t next_atom_id = 1;
static volatile int jm_event_lock;

void
kbase_jm_lock(struct pan_kmod_dev *dev)
{
   KBASE_JM_REQUIRE_JM_DEVICE(dev, (void)0);

   while (__atomic_test_and_set(&jm_event_lock, __ATOMIC_ACQUIRE))
      sched_yield();
}

void
kbase_jm_unlock(struct pan_kmod_dev *dev)
{
   (void)dev;
   __atomic_clear(&jm_event_lock, __ATOMIC_RELEASE);
}

static uint8_t
kbase_jm_alloc_atom_id(void)
{
   uint32_t id = __atomic_fetch_add(&next_atom_id, 1, __ATOMIC_RELAXED);
   uint8_t atom_id = (uint8_t)id;

   if (atom_id == 0) {
      id = __atomic_fetch_add(&next_atom_id, 1, __ATOMIC_RELAXED);
      atom_id = (uint8_t)id;
   }

   return atom_id;
}

static base_jd_core_req
kbase_jm_core_req_for_kind(enum kbase_jm_atom_kind kind)
{
   switch (kind) {
   case KBASE_JM_ATOM_VERTEX_TILER:
      return BASE_JD_REQ_CS | BASE_JD_REQ_T;
   case KBASE_JM_ATOM_FRAGMENT:
      return BASE_JD_REQ_FS;
   case KBASE_JM_ATOM_COMPUTE:
      return BASE_JD_REQ_CS | BASE_JD_REQ_ONLY_COMPUTE;
   }

   UNREACHABLE("invalid kbase_jm_atom_kind");
}

static uint32_t
kbase_jm_required_js_features(enum kbase_jm_atom_kind kind)
{
   switch (kind) {
   case KBASE_JM_ATOM_VERTEX_TILER:
      return KBASE_JM_JSn_FEATURE_COMPUTE | KBASE_JM_JSn_FEATURE_TILER;
   case KBASE_JM_ATOM_FRAGMENT:
      return KBASE_JM_JSn_FEATURE_FRAGMENT;
   case KBASE_JM_ATOM_COMPUTE:
      return KBASE_JM_JSn_FEATURE_COMPUTE;
   }

   UNREACHABLE("invalid kbase_jm_atom_kind");
}

static base_jd_prio
kbase_jm_base_prio(enum kbase_jm_atom_priority prio)
{
   switch (prio) {
   case KBASE_JM_PRIO_REALTIME: return BASE_JD_PRIO_REALTIME;
   case KBASE_JM_PRIO_HIGH:     return BASE_JD_PRIO_HIGH;
   case KBASE_JM_PRIO_MEDIUM:   return BASE_JD_PRIO_MEDIUM;
   case KBASE_JM_PRIO_LOW:      return BASE_JD_PRIO_LOW;
   }

   UNREACHABLE("invalid kbase_jm_atom_priority");
}

int
kbase_jm_atom_submit(struct pan_kmod_dev *dev,
                     const struct kbase_jm_atom_desc *desc)
{
   KBASE_JM_REQUIRE_JM_DEVICE(dev, -1);

   if (!desc || !desc->jc || desc->jobslot < -1) {
      mesa_loge("kbase_jm: invalid atom descriptor");
      errno = EINVAL;
      return -1;
   }

   switch (desc->kind) {
   case KBASE_JM_ATOM_VERTEX_TILER:
   case KBASE_JM_ATOM_FRAGMENT:
   case KBASE_JM_ATOM_COMPUTE:
      break;
   default:
      mesa_loge("kbase_jm: invalid atom kind %d", desc->kind);
      errno = EINVAL;
      return -1;
   }

   switch (desc->priority) {
   case KBASE_JM_PRIO_REALTIME:
   case KBASE_JM_PRIO_HIGH:
   case KBASE_JM_PRIO_MEDIUM:
   case KBASE_JM_PRIO_LOW:
      break;
   default:
      mesa_loge("kbase_jm: invalid atom priority %d", desc->priority);
      errno = EINVAL;
      return -1;
   }

   /*
    * jobslot == -1 leaves slot selection to the KBase scheduler.
    * Query and validate slot capabilities only for an explicitly pinned slot.
    */
   int jobslot = desc->jobslot;

   if (jobslot >= 0) {
      if (jobslot >= KBASE_JM_MAX_JOB_SLOTS) {
         mesa_loge("kbase_jm: invalid job slot %d", jobslot);
         errno = EINVAL;
         return -1;
      }

      struct kbase_jm_job_slot_info slots;
      if (kbase_jm_query_job_slots(dev, &slots))
         return -1;

      const uint32_t required_features =
         kbase_jm_required_js_features(desc->kind);
      bool found = false;

      for (uint32_t i = 0; i < slots.slot_count; i++) {
         if (slots.slot_ids[i] != (uint8_t)jobslot)
            continue;

         found = true;

         if ((slots.features[i] & required_features) != required_features) {
            mesa_loge("kbase_jm: job slot %d lacks features 0x%x required "
                      "by atom kind %d",
                      jobslot, required_features, desc->kind);
            errno = ENOTSUP;
            return -1;
         }

         break;
      }

      if (!found) {
         mesa_loge("kbase_jm: job slot %d is not present", jobslot);
         errno = EINVAL;
         return -1;
      }
   }

   const uint8_t atom_id = kbase_jm_alloc_atom_id();

   base_jd_atom atom = {
      .seq_nr = atom_id,
      .jc = desc->jc,
      .udata = {
         .blob = {
            desc->udata[0],
            desc->udata[1],
         },
      },
      .core_req = kbase_jm_core_req_for_kind(desc->kind),
      .atom_number = atom_id,
      .prio = kbase_jm_base_prio(desc->priority),
      .jobslot = jobslot >= 0 ? (uint8_t)jobslot : 0,
   };

   if (jobslot >= 0)
      atom.core_req |= BASE_JD_REQ_JOB_SLOT;

   if (desc->depends_on_atom != 0) {
      atom.pre_dep[0].atom_id = desc->depends_on_atom;
      atom.pre_dep[0].dependency_type = BASE_JD_DEP_TYPE_DATA;
   }

       /*
    * R54P1's JM ioctl uses bit 3 of stride as the atom-version selector.
    * kbase_jd_submit accepts (stride & ~8) == 64:
    *   64 = V2 layout
    *   72 = V3 layout (base_jd_atom with seq_nr)
    *
    * sizeof(base_jd_atom) is 64 bytes, but passing 64 selects the V2 parser.
    * The kernel then reads seq_nr as jc, jc as udata[0], and nr_extres as
    * atom_number -- producing atom=0 and udata[0]=job-chain-address.
    * Keep the V3 payload layout and set the V3 selector bit explicitly.
     */
   const uint32_t atom_stride = sizeof(base_jd_atom) | (1u << 3);

   struct kbase_ioctl_job_submit submit = {
      .addr = (uintptr_t)&atom,
      .nr_atoms = 1,
      .stride = atom_stride,
   };

   mesa_logd("kbase_jm: V3 submit sizeof=%zu stride=%u seq=%" PRIu64
             " atom=%u jc=0x%" PRIx64,
             sizeof(atom), atom_stride, (uint64_t)atom.seq_nr,
             atom.atom_number, (uint64_t)atom.jc);

   if (ioctl(dev->fd, KBASE_IOCTL_JOB_SUBMIT, &submit)) {
      mesa_loge("kbase_jm: KBASE_IOCTL_JOB_SUBMIT failed: %s",
                strerror(errno));
      return -1;
   }

   mesa_logd("kbase_jm: submitted V3 atom %u (kind=%d, prio=%d, slot=%d, "
             "dep=%u)",
             atom_id, desc->kind, desc->priority, jobslot,
             desc->depends_on_atom);

   return atom_id;
}

int
kbase_jm_wait_event(struct pan_kmod_dev *dev, int64_t timeout_ns,
                    struct kbase_jm_event *out_event)
{
   KBASE_JM_REQUIRE_JM_DEVICE(dev, -1);

   struct pollfd pfd = {
      .fd = dev->fd,
      .events = POLLIN,
   };

   int timeout_ms = -1;

   if (timeout_ns >= 0) {
      uint64_t timeout_ms_ceil =
         ((uint64_t)timeout_ns + 999999ull) / 1000000ull;

      timeout_ms = timeout_ms_ceil > INT_MAX
                      ? INT_MAX
                      : (int)timeout_ms_ceil;
   }

   int pret;

   do {
      pret = poll(&pfd, 1, timeout_ms);
   } while (pret < 0 && errno == EINTR);

   if (pret < 0) {
      mesa_loge("kbase_jm: poll() failed: %s", strerror(errno));
      return -1;
   }

   if (pret == 0)
      return 0;

   if (!(pfd.revents & POLLIN)) {
      mesa_loge("kbase_jm: poll() returned unexpected revents 0x%x",
                pfd.revents);
      errno = (pfd.revents & POLLNVAL) ? EBADF : EIO;
      return -1;
   }

   struct base_jd_event_v2 event;
   ssize_t n;

   do {
      n = read(dev->fd, &event, sizeof(event));
   } while (n < 0 && errno == EINTR);

   if (n < 0) {
      mesa_loge("kbase_jm: read() of JM event failed: %s", strerror(errno));
      return -1;
   }

   if (n != sizeof(event)) {
      mesa_loge("kbase_jm: short read of JM event (%zd of %zu bytes)",
                n, sizeof(event));
      errno = EIO;
      return -1;
   }

   if (out_event) {
      memset(out_event, 0, sizeof(*out_event));
      out_event->event_code = event.event_code;
      out_event->atom_number = event.atom_number;
      out_event->udata[0] = event.udata.blob[0];
      out_event->udata[1] = event.udata.blob[1];
   }

   mesa_logd("kbase_jm: atom %u completed, event_code=0x%x, "
             "udata=0x%" PRIx64 ",0x%" PRIx64,
             event.atom_number, event.event_code,
             (uint64_t)event.udata.blob[0],
             (uint64_t)event.udata.blob[1]);

   return 1;
}

int
kbase_jm_soft_event_update(struct pan_kmod_dev *dev, uint64_t event_gpu_va,
                           enum kbase_jm_soft_event_status status)
{
   KBASE_JM_REQUIRE_JM_DEVICE(dev, -1);

   if (event_gpu_va & 0x7) {
      mesa_loge("kbase_jm: soft-event address 0x%" PRIx64 " is not aligned",
                event_gpu_va);
      errno = EINVAL;
      return -1;
   }

   if (status != KBASE_JM_SOFT_EVENT_SET &&
       status != KBASE_JM_SOFT_EVENT_RESET) {
      mesa_loge("kbase_jm: invalid soft-event status %d", status);
      errno = EINVAL;
      return -1;
   }

   struct kbase_ioctl_soft_event_update update = {
      .event = event_gpu_va,
      .new_status = (status == KBASE_JM_SOFT_EVENT_SET)
                       ? BASE_JD_SOFT_EVENT_SET
                       : BASE_JD_SOFT_EVENT_RESET,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_SOFT_EVENT_UPDATE, &update)) {
      mesa_loge("kbase_jm: KBASE_IOCTL_SOFT_EVENT_UPDATE failed: %s",
                strerror(errno));
      return -1;
   }

   mesa_logd("kbase_jm: soft-event 0x%" PRIx64 " -> %s", event_gpu_va,
             status == KBASE_JM_SOFT_EVENT_SET ? "SET" : "RESET");

   return 0;
}

int
kbase_jm_post_term(struct pan_kmod_dev *dev)
{
   KBASE_JM_REQUIRE_JM_DEVICE(dev, -1);

   if (ioctl(dev->fd, KBASE_IOCTL_POST_TERM)) {
      mesa_loge("kbase_jm: KBASE_IOCTL_POST_TERM failed: %s",
                strerror(errno));
      return -1;
   }

   mesa_logd("kbase_jm: posted context termination, any blocked "
             "kbase_jm_wait_event() should now return");

   return 0;
}
