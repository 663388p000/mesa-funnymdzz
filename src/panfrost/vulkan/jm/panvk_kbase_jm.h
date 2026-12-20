/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/*
 * kbase JM (Job Manager) asynchronous job engine.
 *
 * One engine exists per kbase file descriptor (= per kbase context, "kctx").
 * That is the unit the kernel itself uses for everything this file cares
 * about, so it is also the unit that has to own it:
 *
 *   - the atom number space (BASE_JD_ATOM_COUNT == 256, 0 == "no dep"):
 *     two submitters that both pick "atom 5" on the same fd corrupt each
 *     other;
 *   - the completion event stream (read()/poll() on the fd): there is ONE
 *     stream, every event is delivered exactly once, and whoever read()s it
 *     first consumes it -- if that is not the thread that submitted the atom
 *     the event is lost to its real owner, which then times out;
 *   - the GPU address space: a job chain's `jc` is a GPU VA of *this* kctx.
 *
 * Design:
 *
 *   - Submitters never read the fd. They allocate an atom slot, submit with
 *     KBASE_IOCTL_JOB_SUBMIT and return immediately (vkQueueSubmit does not
 *     wait for the GPU).
 *   - ONE reaper thread per engine is the only reader of the event stream.
 *     It attributes each event to the job that owns it (by udata cookie, then
 *     by atom_number), records the result, runs the job's completion actions
 *     (signal semaphores/fences, set events, ...) and frees the slot.
 *   - Every job has its own completion state, so any number of threads can
 *     wait for "their" job independently (panvk_kbase_jm_wait()) without ever
 *     touching the fd.
 *   - Ordering between jobs is expressed with kbase atom dependencies
 *     (pre_dep), only ever on jobs that are still in flight.
 *   - A watchdog (no event for `watchdog_ns` while jobs are in flight) turns a
 *     silent hang into "device lost" and wakes every waiter, instead of
 *     blocking forever.
 *
 * Locking: `lock` protects every field of the engine. It is held across the
 * JOB_SUBMIT ioctl and across the reaper's read(): that makes "this atom is
 * still in flight" (checked under the lock when a dependency is built) and
 * "the kernel has not yet released that atom's slot" (the kernel releases it
 * when the event is read) the same fact -- a dependency can never name an
 * atom the kernel already forgot.
 *
 * This header is self-contained (no mesa headers besides util/log.h) and is
 * meant to be included from exactly one translation unit per PAN_ARCH. The
 * engine registry is a per-TU static; that is fine because one device only
 * ever runs one arch's code.
 */

#ifndef PANVK_KBASE_JM_H
#define PANVK_KBASE_JM_H

#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#ifndef PANVK_JM_LOGE
#include "util/log.h"
#define PANVK_JM_LOGE(...) mesa_loge(__VA_ARGS__)
#define PANVK_JM_LOGW(...) mesa_logw(__VA_ARGS__)
#endif

/* Optional: name the reaper thread (the driver maps this to
 * u_thread_setname()). */
#ifndef PANVK_JM_SET_THREAD_NAME
#define PANVK_JM_SET_THREAD_NAME(name) ((void)0)
#endif

/* ------------------------------------------------------------------------
 * kbase uAPI, DDK r54p1 (UAPI 11.46)
 *
 * Only what the JM path needs is declared here, under a "panvk_kbase_"
 * prefix that cannot collide with any other kbase header in the same
 * translation unit.
 *
 * IMPORTANT -- layout and stride are two different things on this DDK.
 * The atom the kernel parses is `struct base_jd_atom_v2` byte for byte
 * (`jc` at offset 0, `atom_number` at 40, `core_req` at 44), but
 * KBASE_IOCTL_JOB_SUBMIT insists on `stride == 64`. Submitting the "v3"
 * shape (seq_nr first) makes the ioctl succeed but the kernel then reads
 * every field from the wrong offset (atom_number 0, core_req 0 -> a
 * dependency-only atom that completes at once with DONE and never reaches
 * the GPU). The shape is therefore detected at run time with a NULL job
 * (see panvk_vX_gpu_queue.c); PANVK_KBASE_ATOM_LAYOUT=v2|v3 forces one.
 * ------------------------------------------------------------------------ */

#define PANVK_KBASE_IOCTL_TYPE 0x80

struct panvk_kbase_version_check {
   uint16_t major;
   uint16_t minor;
};
#define PANVK_KBASE_IOCTL_VERSION_CHECK \
   _IOWR(PANVK_KBASE_IOCTL_TYPE, 0, struct panvk_kbase_version_check)

struct panvk_kbase_job_submit {
   uint64_t addr;
   uint32_t nr_atoms;
   uint32_t stride;
};
#define PANVK_KBASE_IOCTL_JOB_SUBMIT \
   _IOW(PANVK_KBASE_IOCTL_TYPE, 2, struct panvk_kbase_job_submit)

struct panvk_kbase_ddk_version_req {
   uint64_t version_buffer;
   uint32_t size;
   uint32_t padding;
};
#define PANVK_KBASE_IOCTL_GET_DDK_VERSION \
   _IOW(PANVK_KBASE_IOCTL_TYPE, 13, struct panvk_kbase_ddk_version_req)

struct panvk_kbase_dependency {
   uint8_t atom_id;
   uint8_t dependency_type;
};
/* BASE_JD_DEP_TYPE_DATA: if the dependency fails, so does this atom (the
 * kernel cancels it with the same event code). BASE_JD_DEP_TYPE_ORDER (2) is
 * "run after it whatever happens"; nothing here wants that. */
#define PANVK_KBASE_DEP_TYPE_DATA 1

/* struct base_jd_atom_v2, byte for byte (56 bytes), padded to the 64-byte
 * stride this kernel's JOB_SUBMIT requires. Do NOT put anything in front of
 * `jc`: the kernel reads `jc` from offset 0. */
struct panvk_kbase_atom {
   uint64_t jc;                              /* offset 0  */
   uint64_t udata[2];                        /* offset 8  (base_jd_udata) */
   uint64_t extres_list;                     /* offset 24 */
   uint16_t nr_extres;                       /* offset 32 */
   uint8_t jit_id[2];                        /* offset 34 */
   struct panvk_kbase_dependency pre_dep[2]; /* offset 36 */
   uint8_t atom_number;                      /* offset 40 */
   uint8_t prio;                             /* offset 41 */
   uint8_t device_nr;                        /* offset 42 */
   uint8_t jobslot;                          /* offset 43: left 0, the kernel
                                              * routes the atom from core_req */
   uint32_t core_req;                        /* offset 44 */
   uint8_t padding[16];                      /* offset 48 */
};                                           /* size 64 */
_Static_assert(sizeof(struct panvk_kbase_atom) == 64,
               "JOB_SUBMIT stride on this kernel is 64");
_Static_assert(offsetof(struct panvk_kbase_atom, jc) == 0 &&
               offsetof(struct panvk_kbase_atom, pre_dep) == 36 &&
               offsetof(struct panvk_kbase_atom, atom_number) == 40 &&
               offsetof(struct panvk_kbase_atom, core_req) == 44,
               "must match struct base_jd_atom_v2");

/* The two atom shapes a JOB_SUBMIT(stride = 64) may be asked to parse. */
enum panvk_kbase_atom_layout {
   PANVK_KBASE_ATOM_LAYOUT_UNKNOWN = 0,
   PANVK_KBASE_ATOM_LAYOUT_V2, /* jc at offset 0 (verified on r54p1) */
   PANVK_KBASE_ATOM_LAYOUT_V3, /* seq_nr first, jc at offset 8 */
};

struct panvk_kbase_atom_v3 {
   uint64_t seq_nr;                          /* offset 0  */
   uint64_t jc;                              /* offset 8  */
   uint64_t udata[2];                        /* offset 16 */
   uint64_t extres_list;                     /* offset 32 */
   uint16_t nr_extres;                       /* offset 40 */
   uint8_t jit_id[2];                        /* offset 42 */
   struct panvk_kbase_dependency pre_dep[2]; /* offset 44 */
   uint8_t atom_number;                      /* offset 48 */
   uint8_t prio;                             /* offset 49 */
   uint8_t device_nr;                        /* offset 50 */
   uint8_t jobslot;                          /* offset 51 */
   uint32_t core_req;                        /* offset 52 */
   uint8_t renderpass_id;                    /* offset 56 */
   uint8_t padding[7];                       /* offset 57 */
};                                           /* size 64 */
_Static_assert(sizeof(struct panvk_kbase_atom_v3) == 64,
               "base_jd_atom (v3) is 64 bytes");

union panvk_kbase_atom_u {
   struct panvk_kbase_atom v2;
   struct panvk_kbase_atom_v3 v3;
};
_Static_assert(sizeof(union panvk_kbase_atom_u) == 64,
               "JOB_SUBMIT stride on this kernel is 64");

/* struct base_jd_event_v2, byte for byte: 24 bytes. */
struct panvk_kbase_event_v2 {
   uint32_t event_code;
   uint8_t atom_number;
   uint8_t padding[3];
   uint64_t udata[2];
};
_Static_assert(sizeof(struct panvk_kbase_event_v2) == 24,
               "base_jd_event_v2 is 24 bytes");

#define PANVK_KBASE_JD_EVENT_DONE 0x01

/* kbase hands an atom's `udata` back verbatim in its completion event, so it
 * is the one reliable way to tell *our* completion events apart. High word: a
 * tag; low word: the engine-wide job sequence number. */
#define PANVK_KBASE_EVT_COOKIE      0x504b564b00000000ull /* "PKVK" */
#define PANVK_KBASE_EVT_COOKIE_MASK 0xffffffff00000000ull

#define PANVK_KBASE_JD_PRIO_MEDIUM 0

/* base_jd_core_req (JM). Only the bits panvk issues are listed; the layout
 * is frozen since the r5p0-era UAPI. The *kernel* job scheduler (never
 * userspace) picks the job slot from these bits (JS0 = fragment, JS1/JS2 =
 * vertex/tiler/compute). */
#define PANVK_KBASE_JD_REQ_FS ((uint32_t)1 << 0) /* fragment job */
#define PANVK_KBASE_JD_REQ_CS ((uint32_t)1 << 1) /* vertex/geometry/compute */
#define PANVK_KBASE_JD_REQ_T ((uint32_t)1 << 2)  /* tiler job */
/* Do NOT set EVENT_COALESCE (1 << 5), EVENT_ONLY_ON_FAILURE (1 << 12) or
 * EVENT_NEVER (1 << 14): the engine needs exactly one completion event per
 * atom to retire it. */
#define PANVK_KBASE_JD_REQ_ONLY_COMPUTE ((uint32_t)1 << 10)

enum panvk_kbase_atom_kind {
   PANVK_KBASE_ATOM_VERTEX_TILER,
   PANVK_KBASE_ATOM_FRAGMENT,
   PANVK_KBASE_ATOM_COMPUTE,
};

static inline uint32_t
panvk_kbase_core_req_for_kind(enum panvk_kbase_atom_kind kind)
{
   switch (kind) {
   case PANVK_KBASE_ATOM_FRAGMENT:
      return PANVK_KBASE_JD_REQ_FS;
   case PANVK_KBASE_ATOM_COMPUTE:
      return PANVK_KBASE_JD_REQ_CS | PANVK_KBASE_JD_REQ_ONLY_COMPUTE;
   case PANVK_KBASE_ATOM_VERTEX_TILER:
   default:
      return PANVK_KBASE_JD_REQ_CS | PANVK_KBASE_JD_REQ_T;
   }
}

/* Human-readable name for a JM job event code (base_jd_event_code). */
static inline const char *
panvk_kbase_exception_name(uint32_t code)
{
   switch (code) {
   case 0x01: return "DONE";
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
   case 0x4003: return "JOB_INVALID (rejected by the kernel before the GPU)";
   default:   return "unrecognised";
   }
}

static inline void
panvk_kbase_atom_fill(union panvk_kbase_atom_u *out,
                      enum panvk_kbase_atom_layout layout, uint64_t jc,
                      uint64_t cookie, uint32_t core_req, uint8_t atom_number,
                      const uint8_t dep_atoms[2])
{
   struct panvk_kbase_dependency deps[2];

   memset(out, 0, sizeof(*out));
   memset(deps, 0, sizeof(deps));
   for (unsigned i = 0; i < 2; i++) {
      if (dep_atoms[i]) {
         deps[i].atom_id = dep_atoms[i];
         deps[i].dependency_type = PANVK_KBASE_DEP_TYPE_DATA;
      }
   }

   /* .jobslot stays 0 (automatic routing). */
   if (layout == PANVK_KBASE_ATOM_LAYOUT_V3) {
      out->v3.seq_nr = atom_number;
      out->v3.jc = jc;
      out->v3.udata[0] = cookie;
      out->v3.udata[1] = jc;
      out->v3.core_req = core_req;
      out->v3.atom_number = atom_number;
      out->v3.prio = PANVK_KBASE_JD_PRIO_MEDIUM;
      memcpy(out->v3.pre_dep, deps, sizeof(deps));
   } else {
      out->v2.jc = jc;
      out->v2.udata[0] = cookie;
      out->v2.udata[1] = jc;
      out->v2.core_req = core_req;
      out->v2.atom_number = atom_number;
      out->v2.prio = PANVK_KBASE_JD_PRIO_MEDIUM;
      memcpy(out->v2.pre_dep, deps, sizeof(deps));
   }
}

/* ------------------------------------------------------------------------
 * Engine
 * ------------------------------------------------------------------------ */

#define PANVK_KBASE_JM_NUM_ATOMS 256 /* BASE_JD_ATOM_COUNT; slot 0 unused */
#define PANVK_KBASE_JM_POLL_SLICE_MS 50
#define PANVK_KBASE_JM_DEFAULT_WATCHDOG_NS (10000000000ll)

enum panvk_kbase_jm_state {
   PANVK_KBASE_JM_FREE = 0,
   /* Submitted; the kernel has not reported its completion yet. */
   PANVK_KBASE_JM_INFLIGHT,
   /* Event consumed; completion actions are being run by the reaper. The job
    * still counts as pending for waiters, so that "wait returned" implies
    * "every action ran" (a fence signalled by an action is signalled once
    * vkQueueWaitIdle returns). It is no longer a valid dependency target: as
    * far as the kernel is concerned the atom is gone. */
   PANVK_KBASE_JM_RETIRING,
   /* keep_result job: finished, result held until its waiter collects it. */
   PANVK_KBASE_JM_DONE,
   /* A probe gave up on it. The slot is never reused (the kernel may still
    * own the atom); a late event for it just frees the slot. */
   PANVK_KBASE_JM_ABANDONED,
};

/* Runs on the reaper thread (or inline, see panvk_kbase_jm_add_action()),
 * never with the engine lock held. `ok` is false if the job failed or the
 * device was lost. */
struct panvk_kbase_jm_action {
   struct panvk_kbase_jm_action *next;
   void (*fn)(void *data, bool ok);
   void *data;
};

struct panvk_kbase_jm_job {
   uint64_t seq; /* 0 while FREE; unique, never reused */
   uint64_t cookie;
   uint64_t jc;
   uint32_t event_code;
   uint8_t state; /* enum panvk_kbase_jm_state */
   bool keep_result;
   struct panvk_kbase_jm_action *actions;
};

/* A reference to a submitted job. seq == 0 is the null reference ("nothing";
 * counts as complete). A reference to a job that is gone (slot freed or
 * reused) simply reads as complete -- seq is never reused. */
struct panvk_kbase_jm_ref {
   uint64_t seq;
   uint8_t atom;
};

/* The three syscalls the engine makes, so a test can stand in for the kernel.
 * submit/read follow the libc convention (-1 + errno). poll returns the
 * poll() result and the revents of the single fd. */
struct panvk_kbase_jm_ops {
   int (*submit)(int fd, struct panvk_kbase_job_submit *req);
   int (*poll)(int fd, int timeout_ms, short *revents);
   ssize_t (*read)(int fd, void *buf, size_t size);
};

struct panvk_kbase_jm {
   struct panvk_kbase_jm *next; /* registry list */
   unsigned refcnt;             /* registry lock */

   int fd;
   const struct panvk_kbase_jm_ops *ops;

   pthread_mutex_t lock;
   /* Broadcast: a job retired, a slot was freed, the engine got lost/stopped.*/
   pthread_cond_t cond;
   /* Signalled: the reaper has something to do (first job in flight, stop). */
   pthread_cond_t work_cond;

   struct panvk_kbase_jm_job jobs[PANVK_KBASE_JM_NUM_ATOMS];
   uint32_t inflight; /* INFLIGHT + RETIRING */
   uint32_t cursor;   /* round-robin slot allocation, maximises slot reuse
                       * distance */
   uint64_t next_seq;
   int64_t last_event_ns;
   int64_t watchdog_ns;

   bool stop;    /* shutting down */
   uint32_t lost;    /* atomic: device is dead (watchdog / fd error) */
   uint32_t faulted; /* atomic: a (non-keep_result) job reported a failure */
   uint32_t first_fault_code;
   uint32_t fault_logs;
   bool lenient; /* probes only: attribute an unmatched event to the only job
                  * in flight (a wrongly shaped atom is echoed back with
                  * atom_number/udata the kernel made up) */

   pthread_t reaper;
   bool reaper_started;

   /* One-time device probing, owned by the queue code (layout detection,
    * dependency probe, self-test). `ready` is published with release
    * semantics once layout/deps_ok are final. */
   pthread_mutex_t init_lock;
   uint32_t ready;
   enum panvk_kbase_atom_layout layout;
   bool deps_ok;
};

static inline int64_t
panvk_kbase_jm_now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec;
}

/* deadline_ns is absolute CLOCK_MONOTONIC; INT64_MAX waits forever. */
static inline int
panvk_kbase_jm_cond_wait(pthread_cond_t *cv, pthread_mutex_t *m,
                         int64_t deadline_ns)
{
   if (deadline_ns == INT64_MAX)
      return pthread_cond_wait(cv, m);

   struct timespec ts = {
      .tv_sec = (time_t)(deadline_ns / 1000000000ll),
      .tv_nsec = (long)(deadline_ns % 1000000000ll),
   };
   return pthread_cond_timedwait(cv, m, &ts);
}

static inline bool
panvk_kbase_jm_is_lost(const struct panvk_kbase_jm *eng)
{
   return __atomic_load_n(&eng->lost, __ATOMIC_ACQUIRE) != 0;
}

/* The device can no longer be trusted: lost, or a job reported a fault. */
static inline bool
panvk_kbase_jm_failed(const struct panvk_kbase_jm *eng)
{
   return __atomic_load_n(&eng->lost, __ATOMIC_ACQUIRE) != 0 ||
          __atomic_load_n(&eng->faulted, __ATOMIC_ACQUIRE) != 0;
}

static inline bool
panvk_kbase_jm_job_pending(const struct panvk_kbase_jm *eng,
                           struct panvk_kbase_jm_ref ref)
{
   if (!ref.seq)
      return false;

   const struct panvk_kbase_jm_job *job = &eng->jobs[ref.atom];
   return job->seq == ref.seq && (job->state == PANVK_KBASE_JM_INFLIGHT ||
                                  job->state == PANVK_KBASE_JM_RETIRING);
}

static inline void
panvk_kbase_jm_run_actions(struct panvk_kbase_jm_action *list, bool ok)
{
   while (list) {
      struct panvk_kbase_jm_action *next = list->next;
      list->fn(list->data, ok);
      free(list);
      list = next;
   }
}

/* Detach every action of every job still in flight (they will never run
 * normally once the engine is lost). Engine lock held. */
static inline struct panvk_kbase_jm_action *
panvk_kbase_jm_take_all_actions_locked(struct panvk_kbase_jm *eng)
{
   struct panvk_kbase_jm_action *all = NULL;

   for (unsigned i = 1; i < PANVK_KBASE_JM_NUM_ATOMS; i++) {
      struct panvk_kbase_jm_job *job = &eng->jobs[i];

      if (job->state != PANVK_KBASE_JM_INFLIGHT || !job->actions)
         continue;

      struct panvk_kbase_jm_action *tail = job->actions;
      while (tail->next)
         tail = tail->next;
      tail->next = all;
      all = job->actions;
      job->actions = NULL;
   }

   return all;
}

/* Mark the engine dead and return the actions that must now be run with
 * ok == false (by the caller, after dropping the lock). Engine lock held. */
static inline struct panvk_kbase_jm_action *
panvk_kbase_jm_declare_lost_locked(struct panvk_kbase_jm *eng, const char *why)
{
   if (!panvk_kbase_jm_is_lost(eng)) {
      PANVK_JM_LOGE("panvk: kbase JM engine lost: %s (%u job(s) in flight)",
                    why, eng->inflight);
      __atomic_store_n(&eng->lost, 1, __ATOMIC_RELEASE);
   }

   struct panvk_kbase_jm_action *actions =
      panvk_kbase_jm_take_all_actions_locked(eng);

   pthread_cond_broadcast(&eng->cond);
   pthread_cond_broadcast(&eng->work_cond);
   return actions;
}

/* Find the in-flight job an event belongs to. Engine lock held. */
static inline struct panvk_kbase_jm_job *
panvk_kbase_jm_find_job_locked(struct panvk_kbase_jm *eng,
                               const struct panvk_kbase_event_v2 *evt)
{
   const bool tagged =
      (evt->udata[0] & PANVK_KBASE_EVT_COOKIE_MASK) == PANVK_KBASE_EVT_COOKIE;
   const bool unattributed = evt->udata[0] == 0 && evt->udata[1] == 0;
   const unsigned a = evt->atom_number;

   if (tagged) {
      /* The cookie is authoritative; atom_number is only a hint. */
      if (a && a < PANVK_KBASE_JM_NUM_ATOMS &&
          eng->jobs[a].cookie == evt->udata[0] &&
          (eng->jobs[a].state == PANVK_KBASE_JM_INFLIGHT ||
           eng->jobs[a].state == PANVK_KBASE_JM_ABANDONED))
         return &eng->jobs[a];

      for (unsigned i = 1; i < PANVK_KBASE_JM_NUM_ATOMS; i++) {
         if (eng->jobs[i].cookie == evt->udata[0] &&
             (eng->jobs[i].state == PANVK_KBASE_JM_INFLIGHT ||
              eng->jobs[i].state == PANVK_KBASE_JM_ABANDONED))
            return &eng->jobs[i];
      }
      return NULL;
   }

   /* A kernel that doesn't echo udata: trust atom_number. */
   if (unattributed && a && a < PANVK_KBASE_JM_NUM_ATOMS &&
       eng->jobs[a].state == PANVK_KBASE_JM_INFLIGHT)
      return &eng->jobs[a];

   if (eng->lenient) {
      struct panvk_kbase_jm_job *only = NULL;
      for (unsigned i = 1; i < PANVK_KBASE_JM_NUM_ATOMS; i++) {
         if (eng->jobs[i].state == PANVK_KBASE_JM_INFLIGHT) {
            if (only)
               return NULL;
            only = &eng->jobs[i];
         }
      }
      return only;
   }

   return NULL;
}

/* Retire the job an event belongs to. Called by the reaper, engine lock held;
 * the lock is dropped while the completion actions run and re-taken. */
static inline void
panvk_kbase_jm_retire_event_locked(struct panvk_kbase_jm *eng,
                                   const struct panvk_kbase_event_v2 *evt)
{
   struct panvk_kbase_jm_job *job = panvk_kbase_jm_find_job_locked(eng, evt);

   if (!job) {
      PANVK_JM_LOGW("panvk: ignoring kbase event that belongs to no job in "
                    "flight (code=0x%x atom=%u udata=0x%" PRIx64 ",0x%" PRIx64
                    ")", evt->event_code, evt->atom_number, evt->udata[0],
                    evt->udata[1]);
      return;
   }

   eng->last_event_ns = panvk_kbase_jm_now_ns();

   if (job->state == PANVK_KBASE_JM_ABANDONED) {
      /* The kernel finally let go of an atom a probe gave up on. */
      memset(job, 0, sizeof(*job));
      pthread_cond_broadcast(&eng->cond);
      return;
   }

   const uint32_t code = evt->event_code;
   const bool ok = code == PANVK_KBASE_JD_EVENT_DONE;

   job->event_code = code;
   job->state = PANVK_KBASE_JM_RETIRING;

   if (!ok && !job->keep_result) {
      if (!__atomic_load_n(&eng->faulted, __ATOMIC_RELAXED)) {
         eng->first_fault_code = code;
         __atomic_store_n(&eng->faulted, 1, __ATOMIC_RELEASE);
      }
      /* The first failure is the interesting one; its dependents are
       * cancelled by the kernel and report a code of their own. */
      if (eng->fault_logs++ < 8)
         PANVK_JM_LOGE("panvk: kbase JM atom %u (job chain 0x%" PRIx64
                       ") reported failure (event_code 0x%x: %s)",
                       evt->atom_number, job->jc, code,
                       panvk_kbase_exception_name(code));
   }

   /* Run the actions with the lock dropped. Actions can be added while we do
    * (RETIRING still accepts them), so drain until the list stays empty --
    * that also keeps the actions of one job in the order they were added. */
   while (job->actions) {
      struct panvk_kbase_jm_action *list = job->actions;
      job->actions = NULL;
      pthread_mutex_unlock(&eng->lock);
      panvk_kbase_jm_run_actions(list, ok);
      pthread_mutex_lock(&eng->lock);
   }

   if (job->keep_result) {
      job->state = PANVK_KBASE_JM_DONE;
   } else {
      memset(job, 0, sizeof(*job));
   }
   eng->inflight--;
   pthread_cond_broadcast(&eng->cond);
}

static inline void *
panvk_kbase_jm_reaper_main(void *arg)
{
   struct panvk_kbase_jm *eng = arg;
   unsigned bad_reads = 0;

   PANVK_JM_SET_THREAD_NAME("panvk-jm-reap");

   pthread_mutex_lock(&eng->lock);

   for (;;) {
      /* Idle (nothing in flight) or dead: sleep until there is news. */
      while (!eng->stop &&
             (eng->inflight == 0 || panvk_kbase_jm_is_lost(eng)))
         pthread_cond_wait(&eng->work_cond, &eng->lock);

      if (eng->stop && (eng->inflight == 0 || panvk_kbase_jm_is_lost(eng)))
         break;

      pthread_mutex_unlock(&eng->lock);
      short revents = 0;
      int pr = eng->ops->poll(eng->fd, PANVK_KBASE_JM_POLL_SLICE_MS, &revents);
      const int poll_errno = errno;
      pthread_mutex_lock(&eng->lock);

      if (pr < 0) {
         if (poll_errno == EINTR)
            continue;
         struct panvk_kbase_jm_action *dead =
            panvk_kbase_jm_declare_lost_locked(eng, "poll() on the kbase fd "
                                                    "failed");
         pthread_mutex_unlock(&eng->lock);
         panvk_kbase_jm_run_actions(dead, false);
         pthread_mutex_lock(&eng->lock);
         continue;
      }

      if (pr > 0 && (revents & (POLLERR | POLLHUP | POLLNVAL)) &&
          !(revents & POLLIN)) {
         struct panvk_kbase_jm_action *dead =
            panvk_kbase_jm_declare_lost_locked(eng, "kbase fd reported "
                                                    "POLLERR/POLLHUP");
         pthread_mutex_unlock(&eng->lock);
         panvk_kbase_jm_run_actions(dead, false);
         pthread_mutex_lock(&eng->lock);
         continue;
      }

      if (pr > 0 && (revents & POLLIN)) {
         /* We are the only reader of this fd and it just said POLLIN, so
          * this read() does not block. */
         struct panvk_kbase_event_v2 evt;
         ssize_t n = eng->ops->read(eng->fd, &evt, sizeof(evt));

         if (n == (ssize_t)sizeof(evt)) {
            bad_reads = 0;
            panvk_kbase_jm_retire_event_locked(eng, &evt);
         } else if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
            /* nothing to read after all */
         } else if (++bad_reads >= 16) {
            struct panvk_kbase_jm_action *dead =
               panvk_kbase_jm_declare_lost_locked(eng, "read() on the kbase "
                                                       "fd keeps failing");
            pthread_mutex_unlock(&eng->lock);
            panvk_kbase_jm_run_actions(dead, false);
            pthread_mutex_lock(&eng->lock);
            continue;
         }
      }

      /* Watchdog: events stopped coming although jobs are in flight. */
      if (eng->inflight > 0 && !panvk_kbase_jm_is_lost(eng) &&
          eng->watchdog_ns > 0 &&
          panvk_kbase_jm_now_ns() - eng->last_event_ns >= eng->watchdog_ns) {
         struct panvk_kbase_jm_action *dead = panvk_kbase_jm_declare_lost_locked(
            eng, "no completion event from the GPU within the watchdog "
                 "timeout (device is stuck or its own watchdog did not fire)");
         pthread_mutex_unlock(&eng->lock);
         panvk_kbase_jm_run_actions(dead, false);
         pthread_mutex_lock(&eng->lock);
      }
   }

   pthread_mutex_unlock(&eng->lock);
   return NULL;
}

/* Take a free atom slot (1..255), round-robin. Engine lock held. */
static inline bool
panvk_kbase_jm_alloc_slot_locked(struct panvk_kbase_jm *eng, uint8_t *out)
{
   for (unsigned i = 0; i < PANVK_KBASE_JM_NUM_ATOMS - 1; i++) {
      unsigned a = 1 + (eng->cursor + i) % (PANVK_KBASE_JM_NUM_ATOMS - 1);

      if (eng->jobs[a].state == PANVK_KBASE_JM_FREE) {
         eng->cursor = a % (PANVK_KBASE_JM_NUM_ATOMS - 1);
         *out = (uint8_t)a;
         return true;
      }
   }
   return false;
}

/* Submit one atom. Engine lock held (it may be dropped while waiting for a
 * free slot). Returns 0, -ECANCELED (the engine is lost/stopping) or -errno
 * from the ioctl. `deps` are optional; a dependency that is no longer in
 * flight is dropped (it has completed).
 *
 * keep_result: the job's result is kept after it completes until
 * panvk_kbase_jm_wait() collects it (probes, debug mode). Such a job never
 * marks the engine as faulted: its waiter decides what a failure means. */
static inline int
panvk_kbase_jm_submit_locked(struct panvk_kbase_jm *eng,
                             enum panvk_kbase_atom_layout layout,
                             uint32_t core_req, uint64_t jc,
                             const struct panvk_kbase_jm_ref deps[2],
                             bool keep_result,
                             struct panvk_kbase_jm_ref *out)
{
   uint8_t atom = 0;

   for (;;) {
      if (panvk_kbase_jm_is_lost(eng) || eng->stop)
         return -ECANCELED;
      if (panvk_kbase_jm_alloc_slot_locked(eng, &atom))
         break;
      /* All 255 atoms are in flight: back-pressure. The reaper frees slots
       * as events arrive, the watchdog ends the wait if they never do. */
      pthread_cond_wait(&eng->cond, &eng->lock);
   }

   uint8_t dep_atoms[2] = {0, 0};
   unsigned ndeps = 0;
   for (unsigned i = 0; deps && i < 2; i++) {
      if (!deps[i].seq || deps[i].atom == atom)
         continue;

      const struct panvk_kbase_jm_job *dj = &eng->jobs[deps[i].atom];
      /* Only INFLIGHT: a RETIRING/DONE atom has been read by userspace, so
       * the kernel already forgot it. */
      if (dj->seq == deps[i].seq && dj->state == PANVK_KBASE_JM_INFLIGHT &&
          (ndeps == 0 || dep_atoms[0] != deps[i].atom))
         dep_atoms[ndeps++] = deps[i].atom;
   }

   struct panvk_kbase_jm_job *job = &eng->jobs[atom];
   const uint64_t seq = eng->next_seq++;
   const uint64_t cookie =
      PANVK_KBASE_EVT_COOKIE | (seq & ~PANVK_KBASE_EVT_COOKIE_MASK);

   union panvk_kbase_atom_u buf;
   panvk_kbase_atom_fill(&buf, layout, jc, cookie, core_req, atom, dep_atoms);

   struct panvk_kbase_job_submit req = {
      .addr = (uintptr_t)&buf,
      .nr_atoms = 1,
      .stride = sizeof(buf), /* == 64 */
   };

   memset(job, 0, sizeof(*job));
   job->seq = seq;
   job->cookie = cookie;
   job->jc = jc;
   job->keep_result = keep_result;
   job->state = PANVK_KBASE_JM_INFLIGHT;

   int r;
   do {
      r = eng->ops->submit(eng->fd, &req);
   } while (r < 0 && errno == EINTR);

   if (r < 0) {
      const int err = errno;
      memset(job, 0, sizeof(*job));
      return -err;
   }

   if (eng->inflight++ == 0)
      eng->last_event_ns = panvk_kbase_jm_now_ns();
   pthread_cond_signal(&eng->work_cond);

   out->seq = seq;
   out->atom = atom;
   return 0;
}

static inline int
panvk_kbase_jm_submit(struct panvk_kbase_jm *eng,
                      enum panvk_kbase_atom_layout layout, uint32_t core_req,
                      uint64_t jc, const struct panvk_kbase_jm_ref deps[2],
                      bool keep_result, struct panvk_kbase_jm_ref *out)
{
   pthread_mutex_lock(&eng->lock);
   int r = panvk_kbase_jm_submit_locked(eng, layout, core_req, jc, deps,
                                        keep_result, out);
   pthread_mutex_unlock(&eng->lock);
   return r;
}

/* Wait until the job has completed (and every action of it has run).
 * timeout_ns < 0 waits without a deadline (the watchdog still bounds it).
 * Returns false on timeout or when the engine is lost with the job still
 * pending. For keep_result jobs *code receives the event code and the slot is
 * released; for the others *code is set to DONE and the caller must look at
 * panvk_kbase_jm_failed(). */
static inline bool
panvk_kbase_jm_wait(struct panvk_kbase_jm *eng, struct panvk_kbase_jm_ref ref,
                    int64_t timeout_ns, uint32_t *code)
{
   if (code)
      *code = PANVK_KBASE_JD_EVENT_DONE;
   if (!ref.seq)
      return true;

   const int64_t deadline = timeout_ns < 0
                               ? INT64_MAX
                               : panvk_kbase_jm_now_ns() + timeout_ns;

   pthread_mutex_lock(&eng->lock);
   while (panvk_kbase_jm_job_pending(eng, ref)) {
      if (panvk_kbase_jm_is_lost(eng) ||
          (deadline != INT64_MAX && panvk_kbase_jm_now_ns() >= deadline)) {
         pthread_mutex_unlock(&eng->lock);
         return false;
      }
      panvk_kbase_jm_cond_wait(&eng->cond, &eng->lock, deadline);
   }

   struct panvk_kbase_jm_job *job = &eng->jobs[ref.atom];
   if (job->seq == ref.seq && job->state == PANVK_KBASE_JM_DONE) {
      if (code)
         *code = job->event_code;
      memset(job, 0, sizeof(*job));
      pthread_cond_broadcast(&eng->cond);
   }

   pthread_mutex_unlock(&eng->lock);
   return true;
}

/* A probe gave up on a job: stop counting it as in flight (so the watchdog
 * does not hold it against the device) but never reuse its atom number. */
static inline void
panvk_kbase_jm_abandon(struct panvk_kbase_jm *eng,
                       struct panvk_kbase_jm_ref ref)
{
   struct panvk_kbase_jm_action *actions = NULL;

   pthread_mutex_lock(&eng->lock);
   struct panvk_kbase_jm_job *job = &eng->jobs[ref.atom];
   if (ref.seq && job->seq == ref.seq &&
       job->state == PANVK_KBASE_JM_INFLIGHT) {
      actions = job->actions;
      job->actions = NULL;
      job->state = PANVK_KBASE_JM_ABANDONED;
      eng->inflight--;
      pthread_cond_broadcast(&eng->cond);
   }
   pthread_mutex_unlock(&eng->lock);

   panvk_kbase_jm_run_actions(actions, false);
}

/* Run `fn(data, ok)` once `ref` has completed: on the reaper thread, in the
 * order actions were added, before any waiter is released. If the job has
 * already completed (or ref is null) fn runs right now, on the calling
 * thread, and false is returned. Never fails: if the action cannot be
 * allocated the call waits for the job instead. */
static inline bool
panvk_kbase_jm_add_action(struct panvk_kbase_jm *eng,
                          struct panvk_kbase_jm_ref ref,
                          void (*fn)(void *data, bool ok), void *data)
{
   struct panvk_kbase_jm_action *act = calloc(1, sizeof(*act));

   if (!act) {
      panvk_kbase_jm_wait(eng, ref, -1, NULL);
      fn(data, !panvk_kbase_jm_failed(eng));
      return false;
   }
   act->fn = fn;
   act->data = data;

   pthread_mutex_lock(&eng->lock);
   if (panvk_kbase_jm_job_pending(eng, ref) && !panvk_kbase_jm_is_lost(eng)) {
      struct panvk_kbase_jm_job *job = &eng->jobs[ref.atom];
      struct panvk_kbase_jm_action **link = &job->actions;
      while (*link)
         link = &(*link)->next;
      *link = act;
      pthread_mutex_unlock(&eng->lock);
      return true;
   }
   pthread_mutex_unlock(&eng->lock);

   /* Already complete: run it here. `ok` can only say whether the device as a
    * whole is still healthy. */
   panvk_kbase_jm_run_actions(act, !panvk_kbase_jm_failed(eng));
   return false;
}

/* The GPU may stay silent (no completion event at all) this long while jobs
 * are in flight before the engine declares the device lost. */
static inline void
panvk_kbase_jm_set_watchdog(struct panvk_kbase_jm *eng, int64_t ns)
{
   pthread_mutex_lock(&eng->lock);
   eng->watchdog_ns = ns;
   pthread_mutex_unlock(&eng->lock);
}

/* Probes only: attribute an event that matches no job to the single job in
 * flight (see `lenient`). */
static inline void
panvk_kbase_jm_set_lenient(struct panvk_kbase_jm *eng, bool lenient)
{
   pthread_mutex_lock(&eng->lock);
   eng->lenient = lenient;
   pthread_mutex_unlock(&eng->lock);
}

static inline bool
panvk_kbase_jm_probe_collect(struct panvk_kbase_jm *eng,
                             struct panvk_kbase_jm_ref ref, int64_t timeout_ns,
                             uint64_t jc,
                             bool (*executed)(void *ctx, uint64_t jc),
                             void *ctx, const char *what)
{
   uint32_t code = 0;

   if (!panvk_kbase_jm_wait(eng, ref, timeout_ns, &code)) {
      panvk_kbase_jm_abandon(eng, ref);
      PANVK_JM_LOGW("panvk: kbase dependency probe (%s): no completion event",
                    what);
      return false;
   }
   if (code != PANVK_KBASE_JD_EVENT_DONE) {
      PANVK_JM_LOGW("panvk: kbase dependency probe (%s): atom failed with "
                    "event_code 0x%x (%s)", what, code,
                    panvk_kbase_exception_name(code));
      return false;
   }
   if (executed && !executed(ctx, jc)) {
      PANVK_JM_LOGW("panvk: kbase dependency probe (%s): DONE event but the "
                    "job never ran", what);
      return false;
   }
   return true;
}

/* Does this kernel accept (and honour) atom dependencies the way the engine
 * uses them? jc[0..3] are four independent NULL job chains; `executed` says
 * whether the GPU really ran one (its header status was written).
 *
 *   1. B depends on A while A is still queued/running;
 *   2. D depends on C although the GPU already finished C and userspace has
 *      not read C's event yet. The reaper cannot read while this thread holds
 *      the lock, so sleeping here reproduces that state deterministically --
 *      it is the state a fast GPU puts any dependency in.
 *
 * (A dependency on an atom whose event was already read is never emitted:
 * the engine drops dependencies that are no longer in flight.)
 *
 * false => the caller must not rely on pre_dep; it serialises on the CPU
 * instead (one atom in flight, still asynchronous for the application). */
static inline bool
panvk_kbase_jm_probe_deps(struct panvk_kbase_jm *eng,
                          enum panvk_kbase_atom_layout layout,
                          const uint64_t jc[4],
                          bool (*executed)(void *ctx, uint64_t jc), void *ctx,
                          int64_t timeout_ns)
{
   const uint32_t req = PANVK_KBASE_JD_REQ_CS | PANVK_KBASE_JD_REQ_T;
   struct panvk_kbase_jm_ref a = {0}, b = {0}, c = {0}, d = {0};
   bool ok = true;

   panvk_kbase_jm_set_lenient(eng, true);

   /* Case 1: dependency on an atom still in flight. */
   pthread_mutex_lock(&eng->lock);
   int r = panvk_kbase_jm_submit_locked(eng, layout, req, jc[0], NULL, true, &a);
   if (r == 0) {
      struct panvk_kbase_jm_ref deps[2] = {a, {0}};
      r = panvk_kbase_jm_submit_locked(eng, layout, req, jc[1], deps, true, &b);
   }
   pthread_mutex_unlock(&eng->lock);
   if (r != 0) {
      PANVK_JM_LOGW("panvk: kbase dependency probe: submit failed (%d)", r);
      ok = false;
   }
   if (a.seq)
      ok &= panvk_kbase_jm_probe_collect(eng, a, timeout_ns, jc[0], executed,
                                         ctx, "atom A");
   if (b.seq)
      ok &= panvk_kbase_jm_probe_collect(eng, b, timeout_ns, jc[1], executed,
                                         ctx, "B after in-flight A");

   /* Case 2: dependency on a completed-but-unread atom. */
   if (ok) {
      pthread_mutex_lock(&eng->lock);
      r = panvk_kbase_jm_submit_locked(eng, layout, req, jc[2], NULL, true, &c);
      if (r == 0) {
         struct timespec ts = {.tv_sec = 0, .tv_nsec = 30 * 1000 * 1000};
         nanosleep(&ts, NULL);
         struct panvk_kbase_jm_ref deps[2] = {c, {0}};
         r = panvk_kbase_jm_submit_locked(eng, layout, req, jc[3], deps, true,
                                          &d);
      }
      pthread_mutex_unlock(&eng->lock);
      if (r != 0) {
         PANVK_JM_LOGW("panvk: kbase dependency probe: submit failed (%d)", r);
         ok = false;
      }
      if (c.seq)
         ok &= panvk_kbase_jm_probe_collect(eng, c, timeout_ns, jc[2],
                                            executed, ctx, "atom C");
      if (d.seq)
         ok &= panvk_kbase_jm_probe_collect(eng, d, timeout_ns, jc[3],
                                            executed, ctx,
                                            "D after completed-unread C");
   }

   panvk_kbase_jm_set_lenient(eng, false);
   return ok;
}

/* ------------------------------------------------------------------------
 * Engine registry: one engine per kbase fd, shared by every queue/device
 * that uses that fd.
 * ------------------------------------------------------------------------ */

static inline int
panvk_kbase_jm_sys_submit(int fd, struct panvk_kbase_job_submit *req)
{
   return ioctl(fd, PANVK_KBASE_IOCTL_JOB_SUBMIT, req);
}

static inline int
panvk_kbase_jm_sys_poll(int fd, int timeout_ms, short *revents)
{
   struct pollfd pfd = {.fd = fd, .events = POLLIN};
   int r = poll(&pfd, 1, timeout_ms);

   *revents = r > 0 ? pfd.revents : 0;
   return r;
}

static inline ssize_t
panvk_kbase_jm_sys_read(int fd, void *buf, size_t size)
{
   return read(fd, buf, size);
}

static const struct panvk_kbase_jm_ops panvk_kbase_jm_sys_ops = {
   .submit = panvk_kbase_jm_sys_submit,
   .poll = panvk_kbase_jm_sys_poll,
   .read = panvk_kbase_jm_sys_read,
};

/* What a NULL `ops` means. Tests build the driver against a fake kernel by
 * defining this before including the header. */
#ifndef PANVK_KBASE_JM_DEFAULT_OPS
#define PANVK_KBASE_JM_DEFAULT_OPS (&panvk_kbase_jm_sys_ops)
#endif

static pthread_mutex_t panvk_kbase_jm_registry_lock = PTHREAD_MUTEX_INITIALIZER;
static struct panvk_kbase_jm *panvk_kbase_jm_registry;

static inline struct panvk_kbase_jm *
panvk_kbase_jm_get(int fd, const struct panvk_kbase_jm_ops *ops)
{
   pthread_mutex_lock(&panvk_kbase_jm_registry_lock);

   for (struct panvk_kbase_jm *e = panvk_kbase_jm_registry; e; e = e->next) {
      if (e->fd == fd) {
         e->refcnt++;
         pthread_mutex_unlock(&panvk_kbase_jm_registry_lock);
         return e;
      }
   }

   struct panvk_kbase_jm *eng = calloc(1, sizeof(*eng));
   if (!eng)
      goto err_unlock;

   eng->fd = fd;
   eng->ops = ops ? ops : PANVK_KBASE_JM_DEFAULT_OPS;
   eng->next_seq = 1;
   eng->cursor = 0;
   eng->watchdog_ns = PANVK_KBASE_JM_DEFAULT_WATCHDOG_NS;
   eng->refcnt = 1;

   pthread_condattr_t attr;
   pthread_condattr_init(&attr);
   pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
   pthread_mutex_init(&eng->lock, NULL);
   pthread_mutex_init(&eng->init_lock, NULL);
   pthread_cond_init(&eng->cond, &attr);
   pthread_cond_init(&eng->work_cond, &attr);
   pthread_condattr_destroy(&attr);

   /* The reaper runs the completion actions (vk_sync_signal(), logging...): a
    * small stack is plenty, a tiny one is asking for trouble. */
   pthread_attr_t tattr;
   pthread_attr_init(&tattr);
   pthread_attr_setstacksize(&tattr, 256 * 1024);
   int err = pthread_create(&eng->reaper, &tattr, panvk_kbase_jm_reaper_main,
                            eng);
   pthread_attr_destroy(&tattr);
   if (err) {
      PANVK_JM_LOGE("panvk: can't start the kbase completion thread: %s",
                    strerror(err));
      pthread_cond_destroy(&eng->work_cond);
      pthread_cond_destroy(&eng->cond);
      pthread_mutex_destroy(&eng->init_lock);
      pthread_mutex_destroy(&eng->lock);
      free(eng);
      goto err_unlock;
   }
   eng->reaper_started = true;

   eng->next = panvk_kbase_jm_registry;
   panvk_kbase_jm_registry = eng;
   pthread_mutex_unlock(&panvk_kbase_jm_registry_lock);
   return eng;

err_unlock:
   pthread_mutex_unlock(&panvk_kbase_jm_registry_lock);
   return NULL;
}

/* Drop a reference. The last one drains the engine (bounded), stops and joins
 * the reaper and frees everything. Must be called before the fd is closed. */
static inline void
panvk_kbase_jm_put(struct panvk_kbase_jm *eng, int64_t drain_timeout_ns)
{
   pthread_mutex_lock(&panvk_kbase_jm_registry_lock);
   if (--eng->refcnt > 0) {
      pthread_mutex_unlock(&panvk_kbase_jm_registry_lock);
      return;
   }
   for (struct panvk_kbase_jm **link = &panvk_kbase_jm_registry; *link;
        link = &(*link)->next) {
      if (*link == eng) {
         *link = eng->next;
         break;
      }
   }
   pthread_mutex_unlock(&panvk_kbase_jm_registry_lock);

   const int64_t deadline = panvk_kbase_jm_now_ns() + drain_timeout_ns;
   struct panvk_kbase_jm_action *dead = NULL;

   pthread_mutex_lock(&eng->lock);
   while (eng->inflight > 0 && !panvk_kbase_jm_is_lost(eng)) {
      if (panvk_kbase_jm_now_ns() >= deadline) {
         dead = panvk_kbase_jm_declare_lost_locked(
            eng, "jobs still in flight at shutdown");
         break;
      }
      panvk_kbase_jm_cond_wait(&eng->cond, &eng->lock, deadline);
   }
   eng->stop = true;
   pthread_cond_broadcast(&eng->work_cond);
   pthread_cond_broadcast(&eng->cond);
   pthread_mutex_unlock(&eng->lock);

   panvk_kbase_jm_run_actions(dead, false);

   if (eng->reaper_started)
      pthread_join(eng->reaper, NULL);

   pthread_cond_destroy(&eng->work_cond);
   pthread_cond_destroy(&eng->cond);
   pthread_mutex_destroy(&eng->init_lock);
   pthread_mutex_destroy(&eng->lock);
   free(eng);
}

#endif /* PANVK_KBASE_JM_H */
