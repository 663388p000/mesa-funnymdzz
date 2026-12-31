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
 * kbase JM (Job Manager) job submission -- self-contained, no shared
 * mesa/kbase headers
 * ---------------------------------------------------------------------
 *
 * Earlier versions of this file pulled the kbase ioctl definitions in
 * from shared headers (kbase_jm.h / kbase_kmod.h / mali_base_jm_kernel.h
 * / mali_base_csf_kernel.h, ...). In this tree those headers step on each
 * other in ways that are very sensitive to include order and to exactly
 * which other file in the same binary pulled which one in first (macro
 * and struct-tag collisions between the JM and CSF variants, a header
 * that silently produced no declarations for reasons we couldn't pin
 * down, etc). Chasing that across several rounds of CI cost more time
 * than the kbase ioctl surface used here is actually worth: this file
 * only needs 2 ioctls (VERSION_CHECK, JOB_SUBMIT) and reads one small,
 * fixed-layout event struct.
 *
 * So: everything this file needs from the kbase uAPI is declared right
 * here, under a "panvk_kbase_" prefix that cannot collide with anything
 * any other header in this translation unit defines. No external kbase
 * header is included.
 *
 * IMPORTANT -- layout and stride are two different things on this DDK
 * (r54p1, UAPI 11.46). The atom that the kernel parses is
 * `struct base_jd_atom_v2`, byte for byte (56 bytes, `jc` at offset 0,
 * `atom_number` at 40, `core_req` at 44) -- but KBASE_IOCTL_JOB_SUBMIT
 * insists on `stride == 64`. An earlier revision of this file passed the
 * 56-byte struct with stride 56, got EINVAL, and concluded that the
 * kernel wants the 64-byte "v3" layout with `seq_nr` first. It doesn't:
 * the fix for the EINVAL is the stride, not the layout. Submitting the v3
 * layout makes the ioctl succeed (stride 64) but the kernel then reads
 * every field from the wrong offset: `atom_number` comes out as 0 (it
 * reads our `nr_extres`), `core_req` comes out as 0 (it reads our
 * `pre_dep`), i.e. a dependency-only atom, which completes at once with
 * BASE_JD_EVENT_DONE without ever reaching the GPU. That is exactly the
 * "DONE, event atom_number 0, job header exception_status still 0"
 * symptom. Verified on the same GPU/DDK (Mali-G57 MC2, r54p1) by a raw
 * WRITE_VALUE harness: v2 layout + stride 64 executes, and
 * panvk-g99-jm's raw-jm-progress.md documents the same 56/64 finding.
 *
 * Because that shape is a property of the DDK and not something to hard-code,
 * the layout actually used is detected at run time: a NULL job is submitted
 * in the v2 shape and then in the v3 (seq_nr-first) shape, and the first one
 * the job manager executes wins (see panvk_kbase_atom_layout_get()).
 * PANVK_KBASE_ATOM_LAYOUT=v2|v3 forces one. The shape makes no difference to
 * performance: `seq_nr` is only a grouping label for tracing, and both shapes
 * go through the same JOB_SUBMIT path with the same single atom per ioctl.
 *
 * IMPORTANT #2 -- there is no per-atom job-slot override, don't invent one:
 * with the (wrongly v3-shaped, see above) atom, JOB_SUBMIT was *accepted*
 * but the submitted atom then sat forever with no completion event and no
 * fault event either, until our own watchdog timed it out ("device is
 * either stuck or its watchdog didn't fire"). An earlier revision of
 * this file "fixed" that by adding a `jobslot` byte to the atom (right
 * after `device_nr`, before `core_req`) plus a made-up
 * BASE_JD_REQ_JOB_SLOT core_req bit (1 << 17), on the theory that
 * automatic slot routing was unreliable for a combined vertex+tiler
 * (CS|T) atom on this device/kernel, and that reading per-slot
 * JS_FEATURES via KBASE_IOCTL_GET_GPUPROPS and pinning the atom to a
 * matching slot would fix it.
 *
 * That theory doesn't hold up. Cross-checked against several real
 * kbase UAPI trees (mali_base_kernel.h / mali_base_jm_kernel.h across
 * multiple driver vintages, plus mali_kbase_js.c), there is no
 * per-atom job-slot-override field or flag anywhere in the JM ABI.
 * The byte the earlier revision repurposed as `jobslot` is, in every
 * real copy of this struct, reserved padding between `device_nr` and
 * `core_req` that must stay zero; no core_req bit at position 17 (or
 * anywhere past BASE_JD_REQ_SKIP_CACHE_END at bit 16) is defined
 * either. Job-slot assignment (JS0 = fragment, JS1/JS2 = vertex/
 * tiler/compute) is done entirely inside the kernel's own job
 * scheduler from the FS/CS/T/ONLY_COMPUTE bits of `core_req` -- that's
 * the only lever userspace actually has, and it's the one every other
 * kbase-based driver relies on. So the "pin to a slot" write was a
 * no-op at best (the kernel ignores both the unknown core_req bit and
 * the reserved byte) and an ABI violation (nonzero reserved field) at
 * worst -- either way it could never have changed which slot the
 * kernel picked. That's exactly consistent with the identical
 * silent-timeout symptom coming back unchanged after this "fix" was
 * added: it never did anything.
 *
 * The actual fix is to submit only the real FS / (CS|T) requirement
 * bits, leave the reserved byte at 0, and let the kernel's scheduler
 * route the atom -- the same as every other kbase client does. If
 * jobs still don't complete after that, the cause is elsewhere (jc
 * pointing at unmapped/incoherent memory, a job chain the shader
 * cores genuinely fault on that this DDK/kernel combo fails to
 * report, a GPU power-domain issue, etc.) and needs fresh on-device
 * triage rather than another guess at slot routing.
 *
 * CORRECTION to the above (kept in place rather than deleted, since
 * the "don't invent an ABI field" instinct that prompted it was
 * right even though the specific conclusion wasn't): the claim that
 * there is no per-atom job-slot override anywhere in the kbase ABI is
 * wrong. The current upstream GPL kbase UAPI header
 * (mali_base_jm_kernel.h, ARM copyright 2019-2021, fetched and
 * checked directly against this file's struct) defines both a real
 * `jobslot` field at the exact offset this file used to call
 * `reserved0` (see the struct definition below) and a real
 * BASE_JD_REQ_JOB_SLOT core_req bit (1 << 17) that selects it. The
 * trees this was cross-checked against before (a b_r10p0-era one
 * among them) simply predate that field's addition to the ABI --
 * absent in a 2017 tree doesn't mean absent in this device's
 * R54P1-era one, which postdates the 2019-2021 header above. That
 * doesn't retroactively make the old per-atom "jobslot" hack this
 * comment originally describes correct -- it wrote to the right byte
 * for the wrong reason, with a made-up core_req bit (1 << 17
 * genuinely is BASE_JD_REQ_JOB_SLOT, but nothing else about that
 * revision's reasoning was checked against a real header either) --
 * and it's not what fixed the silent-timeout symptom described
 * above. What actually explained this file's most recent failure
 * (event_code 0x4003, decoded elsewhere in this file to
 * BASE_JD_EVENT_JOB_INVALID) was unrelated: a stale pre_dep on an
 * already-fully-completed atom, removed in
 * panvk_queue_jm_submit_atom() below.
 *
 * A later look at that same symptom points at the atom *shape* rather than
 * at the dependency (a reading, not something that was proven on the
 * device): that revision still sent the v3 shape, which this kernel parses as
 * v2, so the pre_dep bytes of a batch's second atom landed in core_req
 * (atom id | EXTERNAL_RESOURCES, i.e. a nonsense requirement set), while the
 * first atom, having no pre_dep, read as a dependency-only atom and
 * "completed" at once. A DATA pre_dep in the right shape is what every kbase
 * client sends; panvk_queue_jm_submit_pair() below uses one, behind a
 * start-up probe, see IMPORTANT #3.
 *
 * IMPORTANT #3 -- submission policy, aligned with kmod/kbase_jm.c. That
 * file is this tree's reference for how an atom is described to kbase: job
 * slot picked from the slot's JS_FEATURES (compute|tiler for vertex/tiler
 * work, fragment for fragment work) and requested with
 * BASE_JD_REQ_JOB_SLOT, a dependency in pre_dep[0] (DATA), an explicit
 * BASE_JD_PRIO_*, atom numbers wrapping 255 -> 1. Its atom *shape* is the
 * v3 one, which this kernel does not execute (see above), so its submit
 * function can't simply be called from here. This file keeps the shape it
 * detects at run time and takes the policy instead, every non-default piece
 * of it validated by a NULL-job probe first and dropped if the kernel
 * doesn't take it (panvk_kbase_policy_resolve()):
 *
 *   PANVK_KBASE_JOB_SLOT=auto|features   (default: features)
 *      Slot per atom kind from the JS_FEATURES table kbase_kmod caches at
 *      device creation. On a G57 that is JS0 = fragment, JS1 = vertex/tiler/
 *      compute, the same routing the kernel's automatic mode produces.
 *   PANVK_KBASE_PIPELINE=0|1             (default: 1)
 *      A batch's fragment atom is submitted right behind its vertex/tiler
 *      atom with a DATA dependency on it, and the CPU waits once for both,
 *      instead of waking up between the two atoms.
 *   PANVK_KBASE_PRIO=low|medium|high|realtime   (default: medium)
 *      BASE_JD_PRIO_* written into every atom. The kernel may clamp it.
 *
 * Both of the first two are off while PANVK_DEBUG=trace/sync or
 * PANVK_KBASE_VERIFY are on, so those keep their one-atom-at-a-time
 * behaviour.
 *
 *   - KBASE_IOCTL_VERSION_CHECK   = _IOWR(0x80, 0, {u16 major, u16 minor})
 *   - KBASE_IOCTL_JOB_SUBMIT      = _IOW (0x80, 2, {u64 addr, u32 nr_atoms, u32 stride})
 *   - struct base_jd_atom_v2 (56 bytes) padded to the 64-byte stride -- what
 *     we submit (layout below)
 *   - struct base_jd_event_v2 (24 bytes: u32 event_code, u8 atom_number,
 *     u8 pad[3], u64 udata[2])
 *   - BASE_JD_EVENT_DONE = 0x01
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

/* Only the JS_FEATURES bit names and KBASE_JM_MAX_JOB_SLOTS are used from
 * here (job-slot selection mirrors kbase_jm_pick_slot()); this header is
 * plain declarations and doesn't pull any kernel uAPI header in, so it
 * can't cause the collisions described above. */
#include "kmod/kbase_jm.h"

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
#include "panvk_query_pool.h"
#include "panvk_queue.h"

#include "vk_framebuffer.h"
#include "vk_sync.h"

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

struct panvk_kbase_dependency {
   uint8_t atom_id;
   uint8_t dependency_type;
};
#define PANVK_KBASE_DEP_TYPE_DATA 1

/* struct base_jd_atom_v2, byte for byte (56 bytes), padded to the 64-byte
 * stride this kernel's JOB_SUBMIT requires -- see the big comment at the
 * top of this file. Do NOT put anything in front of `jc`: the kernel reads
 * `jc` from offset 0. Every field sits on its natural alignment boundary,
 * so no __attribute__((packed)) is needed. */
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
   /* Job slot to use when PANVK_KBASE_JD_REQ_JOB_SLOT is set. Left at 0
    * (automatic routing, a vertex+tiler (CS|T) atom and a fragment (FS) atom
    * are routed by core_req alone) unless the submission policy picked a
    * slot for this atom kind from JS_FEATURES -- see
    * panvk_kbase_policy_resolve(). */
   uint8_t jobslot;                          /* offset 43 */
   uint32_t core_req;                        /* offset 44 */
   /* v2 ends here with padding[8] (56 bytes); the extra 8 bytes bring the
    * element to the 64-byte stride. All zero. */
   uint8_t padding[16];                      /* offset 48 */
};                                           /* size 64 */
_Static_assert(sizeof(struct panvk_kbase_atom) == 64,
               "JOB_SUBMIT stride on this kernel is 64");
_Static_assert(offsetof(struct panvk_kbase_atom, jc) == 0 &&
               offsetof(struct panvk_kbase_atom, atom_number) == 40 &&
               offsetof(struct panvk_kbase_atom, core_req) == 44,
               "must match struct base_jd_atom_v2");

/* Request the atom be executed on a specific job slot (the `jobslot`
 * field above), instead of letting the kernel's scheduler pick one
 * from core_req alone. Set by panvk_kbase_atom_fill() only when the
 * submission policy resolved a slot for the atom kind (JS_FEATURES based,
 * the way kbase_jm_atom_submit() in kmod/kbase_jm.c does, and only after a
 * NULL-job probe showed this kernel executes such atoms). */
#define PANVK_KBASE_JD_REQ_JOB_SLOT ((uint32_t)1 << 17)


/* --------------------------------------------------------------------- *
 * base_jd_core_req (JM) -- every bit this field defines, not just the
 * three panvk currently issues.
 *
 * This layout has been stable since the r5p0-era kbase UAPI (bits 5-8
 * were reserved BASE_MEM_HINT_* placeholders back then; they were
 * reused for EVENT_COALESCE/COHERENT_GROUP/PERMON/EXTERNAL_RESOURCES
 * once MEM_HINT was dropped) straight through every later JM release,
 * this "R54P1"-era one included: JM stopped gaining job-chain features
 * once ARM's active development moved to the CSF path for Valhall, so
 * these bit assignments are frozen, not just "current for this driver
 * version". Verified against ARM's own GPL kbase UAPI headers across
 * several driver vintages (a b_r10p0 tree, and JS/JD/JM sources from a
 * modern Android GKI tree that still ships the `#if !MALI_USE_CSF` JM
 * path alongside CSF) -- not against an r54p1 tree directly, since
 * ARM's kbase source isn't public past what OEM kernel drops mirror.
 *
 * core_req is a plain OR-able u32 bitmask; the *kernel* job scheduler
 * (never userspace) uses it to choose a job slot -- see IMPORTANT #2
 * above -- so nothing below ever selects a slot directly.
 */

/* --- HW job-type bits. Together with BASE_JD_REQ_SOFT_JOB, these are
 * mutually exclusive "what kind of atom is this" bits -- see
 * PANVK_KBASE_JD_REQ_ATOM_TYPE below. --- */
#define PANVK_KBASE_JD_REQ_DEP ((uint32_t)0)
   /* No requirement: dependency-only atom, runs nothing on the GPU.
    * Exists so a pure ordering edge can still be expressed as an atom. */
#define PANVK_KBASE_JD_REQ_FS ((uint32_t)1 << 0) /* fragment job */
#define PANVK_KBASE_JD_REQ_CS ((uint32_t)1 << 1)
   /* Vertex, geometry, *or* compute job -- "CS" here is a Midgard-era
    * job-type name and predates, and is unrelated to, Vulkan's
    * VK_QUEUE_COMPUTE_BIT. Compare PANVK_KBASE_JD_REQ_ONLY_COMPUTE
    * below, which narrows this to just the compute case. */
#define PANVK_KBASE_JD_REQ_T ((uint32_t)1 << 2) /* tiler job */
#define PANVK_KBASE_JD_REQ_CF ((uint32_t)1 << 3)
   /* HW cache-flush job -- a distinct job *type*, unrelated to the
    * SW SKIP_CACHE_START/END bits further down. Unused by panvk. */
#define PANVK_KBASE_JD_REQ_V ((uint32_t)1 << 4)
   /* HW value-writeback job. Unused by panvk. */

/* --- SW-only bits: interpreted by the kbase driver: the job-slot HW
 * itself never sees them. --- */
#define PANVK_KBASE_JD_REQ_EVENT_COALESCE ((uint32_t)1 << 5)
   /* Suppress this atom's own completion event; it's folded into
    * whichever later atom completes without this bit set. MUST stay
    * unset here: panvk_queue_jm_submit_atom() submits one atom and
    * blocks reading *that atom's own* event (see the poll/read loop
    * above) -- coalescing it away would make that read wait for some
    * later atom's event instead, which on a queue with only ever one
    * atom in flight may never come. Also mutually exclusive with
    * EXTERNAL_RESOURCES per the kbase UAPI. */
#define PANVK_KBASE_JD_REQ_COHERENT_GROUP ((uint32_t)1 << 6)
   /* "Needs some coherent core group, don't care which." A scheduler
    * fairness hint for compute atoms sharing the GPU with other
    * contexts (see kbase_js_defs.h's coherent-group-contention
    * tracking) -- irrelevant to correctness on this single-context,
    * one-atom-in-flight queue. Not set. */
#define PANVK_KBASE_JD_REQ_PERMON ((uint32_t)1 << 7)
   /* Enable HW performance counters only around this atom, to save
    * power otherwise. Also what keeps the GPU timestamp counter running:
    * without it a WRITE_VALUE SYSTEM_TIMESTAMP job stores a stale value.
    * Set on the vertex/tiler/compute atom of every batch that holds a
    * vkCmdWriteTimestamp2() (panvk_batch::timestamps). The performance
    * counter capture path itself still doesn't use it. */
#define PANVK_KBASE_JD_REQ_EXTERNAL_RESOURCES ((uint32_t)1 << 8)
   /* Atom's extres_list/nr_extres (see struct panvk_kbase_atom above)
    * carry external resources needing residency tracking. This is a
    * derived bit, not a free choice: required exactly when
    * nr_extres > 0, which this file currently never populates -- see
    * panvk_kbase_core_req_build() below. */
#define PANVK_KBASE_JD_REQ_SOFT_JOB ((uint32_t)1 << 9)
   /* Software-defined job: never touches the GPU, just tells kbase to
    * perform some bookkeeping action (fence signal/wait, JIT
    * alloc/free, event set/reset/wait, ...). panvk's own
    * PANVK_EVENT_OP_* handling is done entirely in userspace (see
    * panvk_event_is_set()/panvk_event_update()), not
    * through a kbase soft job, so none of the SOFT_* subtypes below
    * are ever issued by this file today; listed because the user asked
    * for every case core_req's value space defines, not just the ones
    * in current use. */
#define PANVK_KBASE_JD_REQ_SOFT_JOB_TYPE (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x1f)
   /* Mask to recover a soft job's exact subtype: AND core_req against
    * this, then compare for equality against one of the SOFT_*
    * defines below (each already includes the SOFT_JOB bit itself). */
#define PANVK_KBASE_JD_REQ_SOFT_DUMP_CPU_GPU_TIME (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x1)
#define PANVK_KBASE_JD_REQ_SOFT_FENCE_TRIGGER     (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x2)
#define PANVK_KBASE_JD_REQ_SOFT_FENCE_WAIT        (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x3)
#define PANVK_KBASE_JD_REQ_SOFT_REPLAY            (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x4)
#define PANVK_KBASE_JD_REQ_SOFT_EVENT_WAIT        (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x5)
#define PANVK_KBASE_JD_REQ_SOFT_EVENT_SET         (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x6)
#define PANVK_KBASE_JD_REQ_SOFT_EVENT_RESET       (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x7)
#define PANVK_KBASE_JD_REQ_SOFT_DEBUG_COPY        (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x8)
#define PANVK_KBASE_JD_REQ_SOFT_JIT_ALLOC         (PANVK_KBASE_JD_REQ_SOFT_JOB | 0x9)
#define PANVK_KBASE_JD_REQ_SOFT_JIT_FREE          (PANVK_KBASE_JD_REQ_SOFT_JOB | 0xa)
#define PANVK_KBASE_JD_REQ_SOFT_EXT_RES_MAP       (PANVK_KBASE_JD_REQ_SOFT_JOB | 0xb)
#define PANVK_KBASE_JD_REQ_SOFT_EXT_RES_UNMAP     (PANVK_KBASE_JD_REQ_SOFT_JOB | 0xc)
#define PANVK_KBASE_JD_REQ_ONLY_COMPUTE ((uint32_t)1 << 10)
   /* HW: job chain is Compute-Shader jobs *only*, as opposed to the
    * broader CS bit above which also covers Vertex/Geometry. panvk
    * only ever issues combined vertex+tiler chains (CS|T, see
    * PANVK_KBASE_ATOM_VERTEX_TILER below) or fragment chains (FS),
    * never a compute-only chain, so this stays unset; kept as an
    * extension point for a future compute-only JM queue. */
#define PANVK_KBASE_JD_REQ_SPECIFIC_COHERENT_GROUP ((uint32_t)1 << 11)
   /* HW: pin to the core group named by the atom's device_nr, instead
    * of "any" (COHERENT_GROUP above); only guaranteed meaningful for
    * ONLY_COMPUTE atoms, and takes priority if both are set. Not
    * used; device_nr is left at its zero-initialized value. */
#define PANVK_KBASE_JD_REQ_EVENT_ONLY_ON_FAILURE ((uint32_t)1 << 12)
   /* SW: suppress the completion event on success, still send it on
    * failure. Not set, for the same reason as EVENT_COALESCE: this
    * driver's wait loop needs the event on every completion, success
    * or not, to know when to stop polling. */
#define PANVK_KBASE_JD_REQ_FS_AFBC ((uint32_t)1 << 13)
   /* SW: this fragment job's colour output targets an AFBC-encoded
    * surface. Only meaningful together with FS. This file has no
    * visibility into the batch's framebuffer image layout/modifier,
    * so it's derived from a caller-supplied flag rather than guessed
    * here -- see fb_targets_afbc in panvk_kbase_core_req_build(). */
#define PANVK_KBASE_JD_REQ_EVENT_NEVER ((uint32_t)1 << 14)
   /* SW: never send a completion event, success or failure. Never
    * set, for the same reason EVENT_COALESCE isn't: this driver's own
    * wait loop is the only consumer of that event. */
#define PANVK_KBASE_JD_REQ_SKIP_CACHE_START ((uint32_t)1 << 15)
#define PANVK_KBASE_JD_REQ_SKIP_CACHE_END   ((uint32_t)1 << 16)
   /* SW: skip the GPU-side cache clean/invalidate the job-manager HW
    * would otherwise do before/after this atom. Neither is set: the
    * fragment atom consumes the vertex/tiler atom's output (and BOs
    * are shared across batches on this queue), so every atom needs
    * the HW's normal inter-job cache maintenance to actually run.
    * (Separate mechanism from the CPU-side
    * pan_kmod_flush_bo_map_syncs() calls elsewhere in this file, which
    * manage CPU/GPU mapping coherency, not the GPU's own L2.)
    *
    * Bit 17 is BASE_JD_REQ_JOB_SLOT (PANVK_KBASE_JD_REQ_JOB_SLOT below,
    * mali_base_jm_kernel.h in this tree; see the CORRECTION in the header
    * comment). It is only ever added by panvk_kbase_atom_fill() when the
    * submission policy (panvk_kbase_policy_resolve()) has validated explicit
    * job slots on this kernel. Bits 18 and up are reserved. */

/* Mask of the bits that select the atom's *type*; dependency-only
 * atoms are still allowed to carry the rest of core_req around them. */
#define PANVK_KBASE_JD_REQ_ATOM_TYPE                                       \
   (PANVK_KBASE_JD_REQ_FS | PANVK_KBASE_JD_REQ_CS | PANVK_KBASE_JD_REQ_T | \
    PANVK_KBASE_JD_REQ_CF | PANVK_KBASE_JD_REQ_V |                        \
    PANVK_KBASE_JD_REQ_SOFT_JOB | PANVK_KBASE_JD_REQ_ONLY_COMPUTE)

#define PANVK_KBASE_JD_PRIO_MEDIUM 0
#define PANVK_KBASE_JD_PRIO_HIGH 1
#define PANVK_KBASE_JD_PRIO_LOW 2
#define PANVK_KBASE_JD_PRIO_REALTIME 3

/* struct base_jd_event_v2, byte-for-byte: 24 bytes. */
struct panvk_kbase_event_v2 {
   uint32_t event_code;
   uint8_t atom_number;
   uint8_t padding[3];
   uint64_t udata[2];
};

#define PANVK_KBASE_JD_EVENT_DONE 0x01

/* --------------------------------------------------------------------- */

enum panvk_kbase_atom_kind {
   PANVK_KBASE_ATOM_VERTEX_TILER,
   PANVK_KBASE_ATOM_FRAGMENT,
   PANVK_KBASE_ATOM_COMPUTE,
};

/* The two atom shapes a kbase JOB_SUBMIT(stride = 64) may be asked to parse.
 * Which one a given kernel honours is detected at run time (see
 * panvk_kbase_atom_layout_get()), because getting it wrong is silent: the
 * kernel just sees a dependency-only atom and completes it with DONE.
 *   V2: base_jd_atom_v2 bytes (jc at offset 0), padded to 64 -- what r54p1
 *       was verified to execute.
 *   V3: base_jd_atom as shipped in older DDKs: `seq_nr` first, `jc` at 8. */
enum panvk_kbase_atom_layout {
   PANVK_KBASE_ATOM_LAYOUT_UNKNOWN = 0,
   PANVK_KBASE_ATOM_LAYOUT_V2,
   PANVK_KBASE_ATOM_LAYOUT_V3,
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

/* Same atom, same fields as kbase_jm_atom_submit() in kmod/kbase_jm.c builds
 * (core_req, atom_number, prio, jobslot + BASE_JD_REQ_JOB_SLOT, pre_dep[0] as
 * a DATA dependency) -- but in whichever of the two shapes the kernel really
 * executes, see the top of this file.
 *
 *   jobslot  < 0: leave the slot to the kernel scheduler (jobslot stays 0 and
 *                 BASE_JD_REQ_JOB_SLOT stays clear: the shape this queue has
 *                 always used)
 *   dep_atom != 0: pre_dep[0] = DATA dependency on that atom number */
static void
panvk_kbase_atom_fill(union panvk_kbase_atom_u *out,
                      enum panvk_kbase_atom_layout layout, uint64_t jc,
                      uint64_t cookie, uint32_t core_req, uint8_t atom_number,
                      uint8_t prio, int jobslot, uint8_t dep_atom)
{
   memset(out, 0, sizeof(*out));

   if (jobslot >= 0)
      core_req |= PANVK_KBASE_JD_REQ_JOB_SLOT;

   if (layout == PANVK_KBASE_ATOM_LAYOUT_V3) {
      out->v3.seq_nr = atom_number;
      out->v3.jc = jc;
      out->v3.udata[0] = cookie;
      out->v3.udata[1] = jc;
      out->v3.core_req = core_req;
      out->v3.atom_number = atom_number;
      out->v3.prio = prio;
      if (jobslot >= 0)
         out->v3.jobslot = (uint8_t)jobslot;
      if (dep_atom) {
         out->v3.pre_dep[0].atom_id = dep_atom;
         out->v3.pre_dep[0].dependency_type = PANVK_KBASE_DEP_TYPE_DATA;
      }
   } else {
      out->v2.jc = jc;
      out->v2.udata[0] = cookie;
      out->v2.udata[1] = jc;
      out->v2.core_req = core_req;
      out->v2.atom_number = atom_number;
      out->v2.prio = prio;
      if (jobslot >= 0)
         out->v2.jobslot = (uint8_t)jobslot;
      if (dep_atom) {
         out->v2.pre_dep[0].atom_id = dep_atom;
         out->v2.pre_dep[0].dependency_type = PANVK_KBASE_DEP_TYPE_DATA;
      }
   }
}

/* kbase hands the atom's `udata` back verbatim in the completion event, so it
 * is the one reliable way to tell *our* completion event from any other event
 * on this fd (the `atom_number` echo has been reported to be unreliable, see
 * the note in panvk_queue_jm_submit_atom()). High word: a tag; low word: a
 * per-process submission counter. */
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

/* The core_req bits that name an atom's job type; the same three sets
 * kbase_jm_core_req_for_kind() in kmod/kbase_jm.c uses. */
static uint32_t
panvk_kbase_core_req_for_kind(enum panvk_kbase_atom_kind kind)
{
   switch (kind) {
   case PANVK_KBASE_ATOM_FRAGMENT:
      return PANVK_KBASE_JD_REQ_FS;
   case PANVK_KBASE_ATOM_COMPUTE:
      return PANVK_KBASE_JD_REQ_CS | PANVK_KBASE_JD_REQ_ONLY_COMPUTE;
   case PANVK_KBASE_ATOM_VERTEX_TILER:
      break;
   }
   return PANVK_KBASE_JD_REQ_CS | PANVK_KBASE_JD_REQ_T;
}

/* One counter for every atom this process submits, so two atoms that are in
 * flight at the same time can never carry the same cookie. */
static uint64_t
panvk_kbase_next_cookie(void)
{
   static uint32_t submit_seq;
   return PANVK_KBASE_EVT_COOKIE |
          (uint64_t)__atomic_add_fetch(&submit_seq, 1, __ATOMIC_RELAXED);
}

/* Nothing of ours is in flight when a submission starts, so any event that
 * is waiting on the fd belongs to nothing we are about to submit: reading it
 * as "our" completion would make every later submission consume the previous
 * atom's event. Drain and report it. */
static void
panvk_kbase_drain_stale_events(int fd)
{
   for (;;) {
      struct pollfd stale_pfd = {.fd = fd, .events = POLLIN};
      if (poll(&stale_pfd, 1, 0) <= 0 || !(stale_pfd.revents & POLLIN))
         break;

      struct panvk_kbase_event_v2 stale;
      if (read(fd, &stale, sizeof(stale)) != (ssize_t)sizeof(stale))
         break;

      mesa_logw("panvk: discarding stale kbase event before submit: "
                "code=0x%x atom=%u udata=0x%" PRIx64 ",0x%" PRIx64,
                stale.event_code, stale.atom_number, stale.udata[0],
                stale.udata[1]);
   }
}

/* Submit a single job chain as one kbase JM atom and block until it has
 * completed or the wait times out. Called once per batch per atom kind
 * (vertex/tiler, then fragment), always waiting out the previous atom
 * fully before the next is even constructed -- see the correction note
 * inside this function for why that, not a pre_dep, is what actually
 * orders a batch's fragment atom after its vertex/tiler atom.
 *
 * See the big comment on panvk_gpu_queue::jm_last_atom for why this is
 * synchronous instead of returning a fence-like object: completion is
 * only observable by draining a shared poll()+read() base_jd_event_v2
 * stream on the device fd -- there's nothing DRM-syncobj-shaped to
 * export or wait on from outside this function.
 */
static bool
panvk_queue_jm_submit_atom(struct panvk_gpu_queue *queue,
                           const struct panvk_kbase_inval *inval,
                           enum panvk_kbase_atom_kind kind,
                           uint32_t extra_core_req, int jobslot,
                           enum panvk_kbase_atom_layout layout, uint64_t jc,
                           bool force_verify, bool quiet, int64_t timeout_ns,
                           bool *status_ok)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   int fd = dev->kmod.dev->fd;

   if (status_ok)
      *status_ok = false;

   /* Atom numbers are a u8 (BASE_JD_ATOM_COUNT == 256) and 0 is reserved
    * to mean "no dependency" in pre_dep, so cycle through 1..255. Whatever
    * is in flight (nothing here; at most a batch's two atoms in
    * panvk_queue_jm_submit_pair()) was submitted after the previous 255
    * atoms had all been awaited, so there is no risk of colliding with an
    * atom that's still outstanding. */
   uint8_t atom_number = queue->jm_last_atom + 1;
   if (atom_number == 0)
      atom_number = 1;

   /* Which job slot this atom lands on (JS0 = fragment, JS1/JS2 =
    * vertex/tiler/compute) is either left to the kernel job scheduler's
    * automatic routing, made from the job-type requirement bits alone
    * (jobslot < 0), or requested explicitly (jobslot >= 0, chosen from
    * JS_FEATURES by panvk_kbase_policy_resolve()). Requirements the caller
    * adds on top of the job type, e.g. PERMON for a chain that reads the GPU
    * timestamp counter, are OR'ed in. */
   const uint32_t core_req =
      panvk_kbase_core_req_for_kind(kind) | extra_core_req;

   const uint64_t cookie = panvk_kbase_next_cookie();

   union panvk_kbase_atom_u atom;
   panvk_kbase_atom_fill(&atom, layout, jc, cookie, core_req, atom_number,
                         queue->jm_policy.prio, jobslot, 0);

   /* CORRECTION -- an earlier revision of this function set
    * atom.pre_dep[0] here, pointing at queue->jm_last_atom whenever
    * this wasn't the first atom submitted on the queue (e.g. the
    * fragment atom of a batch pointing at that same batch's
    * vertex/tiler atom). That is what was producing the
    * event_code 0x4003 failure this correction responds to:
    * decoded against the kbase job-event bit layout (bit 14 = SW
    * event, bits 12:11 = type, bits 10:0 = subtype -- see
    * mali_base_jm_kernel.h's base_jd_event_code), 0x4003 is exactly
    * BASE_JD_SW_EVENT | BASE_JD_SW_EVENT_JOB | 0x003, i.e.
    * BASE_JD_EVENT_JOB_INVALID ("raised for many reasons, including
    * invalid data in the atom") -- a kernel-side rejection of the
    * submitted atom's own fields, before the GPU ever saw it, not a
    * shader/hardware fault. That it only ever hit the second atom of
    * a batch (the one that carried a pre_dep) and never the first
    * (which never did) was the tell.
    *
    * Why a pre_dep here is invalid rather than merely redundant:
    * panvk_queue_jm_submit_atom() is fully synchronous -- by the time
    * this function is called for the fragment atom, the vertex/tiler
    * atom it would point at has already been submitted, awaited, and
    * had its completion event read out to completion, several
    * function calls earlier. There is nothing left in flight for a
    * pre_dep to order against, and nothing in the kbase UAPI docs
    * promises that an atom_number remains a valid pre_dep target
    * after userspace has already drained its completion event; this
    * DDK appears to reject that as malformed input instead of
    * silently ignoring it. The ordering pre_dep would have expressed
    * is already fully established by this function's own blocking
    * wait, host-side, before the next atom is even constructed -- so
    * dropping it costs nothing and removes the one field that
    * differed between an atom that succeeded and one that didn't.
    *
    * (See IMPORTANT #3 at the top of the file: that 0x4003 may well have
    * been the atom shape and not the dependency. This function still
    * submits exactly one atom with no dependency, the path that is known to
    * work; the dependency-carrying path is panvk_queue_jm_submit_pair().) */

   struct panvk_kbase_job_submit submit = {
      .addr = (uintptr_t)&atom,
      .nr_atoms = 1,
      .stride = sizeof(atom), /* == 64, see the struct definition */
   };

   /* Nothing of ours is in flight here, so there must be no event waiting on
    * the fd at this point. */
   panvk_kbase_drain_stale_events(fd);

   if (ioctl(fd, PANVK_KBASE_IOCTL_JOB_SUBMIT, &submit)) {
      mesa_loge("panvk: KBASE_IOCTL_JOB_SUBMIT failed: %s", strerror(errno));
      return false;
   }

   queue->jm_last_atom = atom_number;

   /* Only one atom is ever in flight at a time in this submission model,
    * so the next event for *this atom_number* is the one we're waiting
    * for; anything else read off the stream first (there shouldn't be
    * anything else, but the ABI doesn't promise it) is skipped. The whole
    * loop is bounded by an absolute deadline instead of giving poll() a
    * fresh full timeout every round, so a device that keeps handing us
    * events for other atom numbers can't turn this into an unbounded
    * wait -- this is what fixes vkQueueSubmit()/vkQueueWaitIdle() hanging
    * forever when a completion event never arrives. */
   int64_t deadline_ns =
      os_time_get_nano() +
      (timeout_ns > 0 ? timeout_ns : panvk_kbase_atom_timeout_ns());

   /* In verify mode a DONE event isn't taken at face value: the job headers
    * must also show the hardware's DONE status. An event that doesn't line up
    * with the headers is reported, and an unattributed one is skipped in
    * favour of the next. */
   const bool verify = force_verify || panvk_kbase_verify_enabled();
   const char *wait_env = os_get_option("PANVK_KBASE_STATUS_WAIT_MS");
   const int status_wait_ms = (wait_env && wait_env[0]) ? atoi(wait_env) : 200;
   unsigned done_events = 0;

   for (;;) {
      int64_t now_ns = os_time_get_nano();
      int64_t remaining_ns = deadline_ns - now_ns;
      if (remaining_ns <= 0) {
         if (done_events) {
            if (!quiet)
               mesa_logw("panvk: kbase atom %u: %u DONE event(s) seen but no job "
                      "header ever reported DONE; trusting the kernel (see "
                      "the warnings above)", atom_number, done_events);
            return true;
         }
         mesa_loge("panvk: timed out waiting for kbase JM atom %u (job "
                   "chain 0x%" PRIx64 ") to complete -- device is either "
                   "stuck or its watchdog didn't fire; treating this "
                   "queue as lost instead of hanging forever",
                   atom_number, jc);
         return false;
      }

      struct pollfd pfd = {.fd = fd, .events = POLLIN};
      int pret = poll(&pfd, 1, (int)(remaining_ns / 1000000));
      if (pret < 0) {
         if (errno == EINTR)
            continue;
         mesa_loge("panvk: poll() on kbase fd failed: %s", strerror(errno));
         return false;
      }
      if (pret == 0)
         continue; /* timed out this round; deadline check above catches
                     * the overall timeout on the next iteration */

      struct panvk_kbase_event_v2 evt;
      ssize_t n = read(fd, &evt, sizeof(evt));
      if (n < 0) {
         if (errno == EINTR || errno == EAGAIN)
            continue;
         mesa_loge("panvk: read() on kbase fd failed: %s", strerror(errno));
         return false;
      }
      if (n == 0 || (size_t)n < sizeof(evt))
         continue;

      /* Match the event to *this* atom by its udata cookie. An earlier
       * revision of this file concluded from an on-device test that the DDK
       * doesn't echo atom_number back (submitted 1, got 0) and accepted the
       * first event it read, whatever it was. kbase reports the index of the
       * atom slot, so that observation is suspect: an event for slot 0 means
       * the kernel put the atom in slot 0, i.e. it did not read our
       * atom_number -- and then it did not read core_req either, so it would
       * treat the atom as a pure dependency atom that completes at once with
       * DONE without ever touching the GPU. That matches "DONE, but the job
       * header status never changes". udata is echoed verbatim, so use it
       * to tell the cases apart; an all-zero udata is treated as
       * "unattributed" (a kernel that doesn't echo it) and is still
       * accepted unless the job headers contradict it. */
      const bool ours = evt.udata[0] == cookie;
      const bool unattributed = evt.udata[0] == 0 && evt.udata[1] == 0;

      if (verify && !quiet)
         mesa_logw("panvk: kbase event: code=0x%x atom=%u (submitted %u) "
                   "udata=0x%" PRIx64 ",0x%" PRIx64 " (sent 0x%" PRIx64
                   ") -> %s",
                   evt.event_code, evt.atom_number, atom_number,
                   evt.udata[0], evt.udata[1], cookie,
                   ours ? "ours" : unattributed ? "unattributed" : "foreign");

      if (!ours && !unattributed) {
         /* A probe (force_verify) that gets back a udata it never sent has
          * its answer: the kernel parsed the atom from other offsets than
          * the ones used, i.e. the wrong atom shape. Don't sit out the
          * timeout for an event that will never carry our cookie. */
         if (force_verify) {
            if (!quiet)
               mesa_logw("panvk: kbase atom came back with a foreign udata "
                         "(0x%" PRIx64 ",0x%" PRIx64 "): wrong atom shape",
                         evt.udata[0], evt.udata[1]);
            return true;
         }

         mesa_logw("panvk: ignoring kbase event that carries another cookie "
                   "(code=0x%x atom=%u)", evt.event_code, evt.atom_number);
         continue;
      }

      if (evt.event_code != PANVK_KBASE_JD_EVENT_DONE) {
         mesa_loge("panvk: kbase JM atom %u (job chain 0x%" PRIx64
                   ") reported failure (event_code 0x%x: %s)",
                   atom_number, jc, evt.event_code,
                   panvk_kbase_exception_name(evt.event_code));
         if (!dev->debug.decode_ctx)
            mesa_loge("panvk: re-run with PANVK_DEBUG=kbase_diag to dump "
                      "only the failing job chain");
         return false;
      }

      if (!verify)
         return true;

      done_events++;

      uint64_t bad_jc = 0;
      uint32_t bad_status = 0;
      if (panvk_kbase_wait_chain_done(dev, inval, jc, status_wait_ms,
                                      &bad_jc, &bad_status)) {
         if (status_ok)
            *status_ok = true;
         if (!quiet)
            mesa_logw("panvk: kbase atom %u: every job in chain 0x%" PRIx64
                      " reports DONE", atom_number, jc);
         return true;
      }

      if (!quiet)
         mesa_logw("panvk: kbase reported DONE for atom %u (%s event) but job "
                "0x%" PRIx64 " in chain 0x%" PRIx64 " still has "
                "exception_status=0x%x after %d ms (CPU caches "
                "invalidated). Either the atom never reached the GPU or "
                "the GPU's write-back isn't visible to the CPU.",
                atom_number, ours ? "matching" : "unattributed", bad_jc, jc,
                bad_status, status_wait_ms);

      if (ours)
         return true; /* The kernel says our atom completed: believe it. */

      /* Unattributed and contradicted by the headers: it may be a stray
       * event, so give the real one a short grace period. */
      int64_t grace_ns = os_time_get_nano() + 1000000000ll;
      if (grace_ns < deadline_ns)
         deadline_ns = grace_ns;
   }
}

/* ------------------------------------------------------------------------
 * Two atoms, one wait: a batch's vertex/tiler atom followed by its fragment
 * atom, which carries a DATA dependency on it.
 *
 * panvk_queue_jm_submit_atom() wakes the CPU up between the two atoms of a
 * batch only to submit the second one straight away. Here both are handed to
 * the kernel back to back -- the kernel starts the fragment atom as soon as
 * the vertex/tiler one has completed, which is what pre_dep is for and what
 * the Arm userspace driver does -- and the CPU waits once, for both events.
 * The batch is still fully awaited before the next one is built, so the CPU
 * fixups that read GPU-written indirect arguments / XFB counters at submit
 * time (panvk_jm_resolve_indirect() and friends) see exactly what they saw
 * before.
 *
 * Events are matched to atoms by their udata cookie only (an unattributed
 * event can't be told apart here); the start-up probe that enables this path
 * checks that the kernel echoes the cookie and honours the dependency.
 * ---------------------------------------------------------------------- */

/* An atom that has been handed to the kernel and whose completion event has
 * not been read yet. */
struct panvk_kbase_pending {
   uint64_t cookie;
   uint64_t jc;
   uint8_t atom_number;
   bool done;
   bool ok;
};

/* Hand one atom to the kernel without waiting for it: build it in the
 * detected shape, route it (jobslot < 0: let the kernel pick), give it an
 * optional DATA dependency on `dep_atom` and JOB_SUBMIT it. */
static bool
panvk_kbase_post_atom(struct panvk_gpu_queue *queue,
                      enum panvk_kbase_atom_layout layout,
                      enum panvk_kbase_atom_kind kind, uint32_t extra_core_req,
                      int jobslot, uint64_t jc, uint8_t dep_atom,
                      struct panvk_kbase_pending *out)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   int fd = dev->kmod.dev->fd;

   uint8_t atom_number = queue->jm_last_atom + 1;
   if (atom_number == 0)
      atom_number = 1;

   const uint64_t cookie = panvk_kbase_next_cookie();

   union panvk_kbase_atom_u atom;
   panvk_kbase_atom_fill(&atom, layout, jc, cookie,
                         panvk_kbase_core_req_for_kind(kind) | extra_core_req,
                         atom_number, queue->jm_policy.prio, jobslot,
                         dep_atom);

   struct panvk_kbase_job_submit submit = {
      .addr = (uintptr_t)&atom,
      .nr_atoms = 1,
      .stride = sizeof(atom), /* == 64, see the struct definition */
   };

   if (ioctl(fd, PANVK_KBASE_IOCTL_JOB_SUBMIT, &submit)) {
      mesa_loge("panvk: KBASE_IOCTL_JOB_SUBMIT failed: %s", strerror(errno));
      return false;
   }

   queue->jm_last_atom = atom_number;

   *out = (struct panvk_kbase_pending){
      .cookie = cookie,
      .jc = jc,
      .atom_number = atom_number,
   };
   return true;
}

/* Read completion events until every atom in pend[0..count) has had its own.
 * Bounded by one absolute deadline for the whole wait. Returns true when all
 * of them completed with DONE; pend[i].ok says how each one ended. */
static bool
panvk_kbase_wait_pending(struct panvk_gpu_queue *queue,
                         struct panvk_kbase_pending *pend, unsigned count,
                         int64_t timeout_ns, bool quiet)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   int fd = dev->kmod.dev->fd;

   int64_t deadline_ns =
      os_time_get_nano() +
      (timeout_ns > 0 ? timeout_ns : panvk_kbase_atom_timeout_ns());

   unsigned outstanding = 0;
   for (unsigned i = 0; i < count; i++) {
      if (!pend[i].done)
         outstanding++;
   }

   bool all_ok = true;

   while (outstanding) {
      int64_t remaining_ns = deadline_ns - os_time_get_nano();
      if (remaining_ns <= 0) {
         for (unsigned i = 0; i < count; i++) {
            if (pend[i].done || quiet)
               continue;
            mesa_loge("panvk: timed out waiting for kbase JM atom %u (job "
                      "chain 0x%" PRIx64 ") to complete -- device is either "
                      "stuck or its watchdog didn't fire; treating this "
                      "queue as lost instead of hanging forever",
                      pend[i].atom_number, pend[i].jc);
         }
         return false;
      }

      struct pollfd pfd = {.fd = fd, .events = POLLIN};
      int pret = poll(&pfd, 1, (int)(remaining_ns / 1000000));
      if (pret < 0) {
         if (errno == EINTR)
            continue;
         mesa_loge("panvk: poll() on kbase fd failed: %s", strerror(errno));
         return false;
      }
      if (pret == 0)
         continue;

      struct panvk_kbase_event_v2 evt;
      ssize_t n = read(fd, &evt, sizeof(evt));
      if (n < 0) {
         if (errno == EINTR || errno == EAGAIN)
            continue;
         mesa_loge("panvk: read() on kbase fd failed: %s", strerror(errno));
         return false;
      }
      if (n == 0 || (size_t)n < sizeof(evt))
         continue;

      unsigned i;
      for (i = 0; i < count; i++) {
         if (!pend[i].done && evt.udata[0] == pend[i].cookie)
            break;
      }
      if (i == count) {
         mesa_logw("panvk: ignoring kbase event that carries another cookie "
                   "(code=0x%x atom=%u udata=0x%" PRIx64 ",0x%" PRIx64 ")",
                   evt.event_code, evt.atom_number, evt.udata[0],
                   evt.udata[1]);
         continue;
      }

      pend[i].done = true;
      pend[i].ok = evt.event_code == PANVK_KBASE_JD_EVENT_DONE;
      outstanding--;

      if (!pend[i].ok) {
         all_ok = false;

         /* A start-up probe failing is an answer, not an error. */
         if (!quiet)
            mesa_loge("panvk: kbase JM atom %u (job chain 0x%" PRIx64
                      ") reported failure (event_code 0x%x: %s)",
                      pend[i].atom_number, pend[i].jc, evt.event_code,
                      panvk_kbase_exception_name(evt.event_code));

         /* The kernel completes everything that depends on a failed atom
          * with the same failure, so the other event(s) are on their way;
          * don't sit out the whole timeout for them. */
         int64_t grace_ns = os_time_get_nano() + 250000000ll;
         if (grace_ns < deadline_ns)
            deadline_ns = grace_ns;
      }
   }

   return all_ok;
}

struct panvk_kbase_pair_result {
   bool a_ok;     /* the first atom completed with DONE */
   bool b_posted; /* the second atom reached the kernel */
   bool b_ok;     /* ... and completed with DONE */
};

/* Submit atom A, then atom B with a DATA dependency on A, then wait for both.
 * Returns true when both completed with DONE. When B was refused by the
 * kernel at submit time (b_posted == false) A has been awaited on its own and
 * the caller is expected to submit B the old way. */
static bool
panvk_queue_jm_submit_pair(struct panvk_gpu_queue *queue,
                           enum panvk_kbase_atom_layout layout,
                           enum panvk_kbase_atom_kind kind_a,
                           uint32_t extra_core_req_a, int jobslot_a,
                           uint64_t jc_a, enum panvk_kbase_atom_kind kind_b,
                           uint32_t extra_core_req_b, int jobslot_b,
                           uint64_t jc_b, int64_t timeout_ns, bool quiet,
                           struct panvk_kbase_pair_result *res)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   *res = (struct panvk_kbase_pair_result){0};

   panvk_kbase_drain_stale_events(dev->kmod.dev->fd);

   struct panvk_kbase_pending pend[2] = {0};

   if (!panvk_kbase_post_atom(queue, layout, kind_a, extra_core_req_a,
                              jobslot_a, jc_a, 0, &pend[0]))
      return false;

   if (!panvk_kbase_post_atom(queue, layout, kind_b, extra_core_req_b,
                              jobslot_b, jc_b, pend[0].atom_number, &pend[1])) {
      /* A is already queued: reap it so its event doesn't linger on the fd. */
      res->a_ok =
         panvk_kbase_wait_pending(queue, &pend[0], 1, timeout_ns, quiet);
      return false;
   }

   res->b_posted = true;

   const bool ok =
      panvk_kbase_wait_pending(queue, pend, 2, timeout_ns, quiet);
   res->a_ok = pend[0].ok;
   res->b_ok = pend[1].ok;
   return ok;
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
panvk_kbase_null_job_probe(struct panvk_gpu_queue *queue,
                           enum panvk_kbase_atom_layout layout, bool cached,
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
   bool ok = panvk_queue_jm_submit_atom(queue, &inval,
                                        PANVK_KBASE_ATOM_VERTEX_TILER, 0, -1,
                                        layout, bo->addr.dev, true, quiet,
                                        2000000000ll, &status_ok);

   if (!quiet)
      mesa_logw("panvk: kbase self-test (%s): atom %s, job header status %s",
                what, ok ? "completed" : "FAILED",
                status_ok ? "DONE" : "NOT updated");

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

/* The atom shape used for every real submission. Resolved once per process:
 * PANVK_KBASE_ATOM_LAYOUT=v2|v3 forces one (v3 is accepted by JOB_SUBMIT too,
 * it just isn't executed by r54p1 -- see the top of this file), anything else
 * auto-detects. */
static enum panvk_kbase_atom_layout
panvk_kbase_atom_layout_get(struct panvk_gpu_queue *queue)
{
   static uint32_t resolved;
   uint32_t cur = __atomic_load_n(&resolved, __ATOMIC_ACQUIRE);
   if (cur != PANVK_KBASE_ATOM_LAYOUT_UNKNOWN)
      return (enum panvk_kbase_atom_layout)cur;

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

   __atomic_store_n(&resolved, (uint32_t)layout, __ATOMIC_RELEASE);

   if (verbose || forced)
      mesa_logw("panvk: kbase atom layout: %s%s",
                panvk_kbase_layout_name(layout), forced ? " [forced]" : "");

   return layout;
}

/* ------------------------------------------------------------------------
 * Submission policy: job slots, VT -> FS dependency, priority. IMPORTANT #3
 * at the top of the file says what each piece is; the code here decides which
 * of them this kernel takes.
 * ---------------------------------------------------------------------- */

_Static_assert(PANVK_KBASE_ATOM_COMPUTE == 2,
               "panvk_gpu_queue::jm_policy.slot[] has one entry per atom kind");

/* The JS_FEATURES bits a slot has to advertise for an atom of this kind; the
 * same sets kbase_jm_required_js_features() in kmod/kbase_jm.c asks for. */
static uint32_t
panvk_kbase_required_js_features(enum panvk_kbase_atom_kind kind)
{
   switch (kind) {
   case PANVK_KBASE_ATOM_FRAGMENT:
      return KBASE_JM_JSn_FEATURE_FRAGMENT;
   case PANVK_KBASE_ATOM_COMPUTE:
      return KBASE_JM_JSn_FEATURE_COMPUTE;
   case PANVK_KBASE_ATOM_VERTEX_TILER:
      break;
   }
   return KBASE_JM_JSn_FEATURE_COMPUTE | KBASE_JM_JSn_FEATURE_TILER;
}

/* First slot whose JS_FEATURES cover `kind` (kbase_jm_pick_slot() in
 * kmod/kbase_jm.c), read from the table kbase_kmod cached at device
 * creation, or -1. */
static int
panvk_kbase_pick_slot(const struct panvk_device *dev,
                      enum panvk_kbase_atom_kind kind)
{
   uint32_t count = 0;
   uint8_t ids[KBASE_JM_MAX_JOB_SLOTS];
   uint32_t features[KBASE_JM_MAX_JOB_SLOTS];

   if (!kbase_kmod_get_jm_job_slots(dev->kmod.dev, &count, ids, features) ||
       count > KBASE_JM_MAX_JOB_SLOTS)
      return -1;

   const uint32_t required = panvk_kbase_required_js_features(kind);
   for (uint32_t i = 0; i < count; i++) {
      if ((features[i] & required) == required)
         return ids[i];
   }

   return -1;
}

/* Run NULL jobs through the exact submission shape under test and report
 * whether the kernel executed them: atom A (kind_a on slot_a, slot < 0 = the
 * kernel's own routing) and, when `pair`, atom B (kind_b on slot_b) with a
 * DATA dependency on A, submitted back to back and awaited together. A
 * verdict needs both the completion events (matched by cookie) and every job
 * header showing DONE, so an atom that was taken for a dependency-only one
 * doesn't pass. An uncached buffer keeps CPU cache maintenance out of it. */
static bool
panvk_kbase_policy_probe(struct panvk_gpu_queue *queue,
                         enum panvk_kbase_atom_layout layout,
                         enum panvk_kbase_atom_kind kind_a, int slot_a,
                         bool pair, enum panvk_kbase_atom_kind kind_b,
                         int slot_b)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_priv_bo *bo = NULL;

   VkResult res = panvk_priv_bo_create(dev, 4096, 0,
                                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE, &bo);
   if (res != VK_SUCCESS || !bo->addr.host) {
      if (res == VK_SUCCESS)
         panvk_priv_bo_unref(bo);
      return false;
   }

   /* Two standalone chains of one NULL job each. Every chain the driver ever
    * submits starts at job index 1 (pan_jc_add_job() counts up from there), so
    * both of these do too: an index of 2 on the first job of a chain is not a
    * shape the job manager is known to take, and the first version of this
    * probe, which used one, got a DATA_INVALID_FAULT on its second atom at
    * every start-up. */
   uint8_t *host = bo->addr.host;
   memset(host, 0, 128);
   for (unsigned i = 0; i < 2; i++) {
      pan_cast_and_pack(host + 64 * i, JOB_HEADER, header) {
         header.type = MALI_JOB_TYPE_NULL;
         header.index = 1;
      }
   }

   const struct panvk_kbase_inval inval = {.bo = NULL};
   const uint64_t jc_a = bo->addr.dev;
   const uint64_t jc_b = bo->addr.dev + 64;
   const int64_t timeout_ns = 1000000000ll;
   uint64_t bad_jc = 0;
   uint32_t bad_status = 0;
   bool ok;

   if (!pair) {
      bool status_ok = false;
      ok = panvk_queue_jm_submit_atom(queue, &inval, kind_a, 0, slot_a, layout,
                                      jc_a, true, true, timeout_ns,
                                      &status_ok) &&
           status_ok;
   } else {
      struct panvk_kbase_pair_result r;
      ok = panvk_queue_jm_submit_pair(queue, layout, kind_a, 0, slot_a, jc_a,
                                      kind_b, 0, slot_b, jc_b, timeout_ns, true,
                                      &r) &&
           panvk_kbase_wait_chain_done(dev, &inval, jc_a, 200, &bad_jc,
                                       &bad_status) &&
           panvk_kbase_wait_chain_done(dev, &inval, jc_b, 200, &bad_jc,
                                       &bad_status);
   }

   panvk_priv_bo_unref(bo);
   return ok;
}

static const char *
panvk_kbase_kind_name(enum panvk_kbase_atom_kind kind)
{
   switch (kind) {
   case PANVK_KBASE_ATOM_VERTEX_TILER:
      return "vertex/tiler";
   case PANVK_KBASE_ATOM_FRAGMENT:
      return "fragment";
   case PANVK_KBASE_ATOM_COMPUTE:
      return "compute";
   }
   return "?";
}

/* Decide, once per queue, which parts of the policy this kernel takes. Every
 * step that deviates from the verified default (one atom per ioctl, kernel
 * routing, medium priority, one atom awaited at a time) is probed first and
 * silently stays on the default if the probe doesn't pass. */
static void
panvk_kbase_policy_resolve(struct panvk_gpu_queue *queue)
{
   if (queue->jm_policy.resolved)
      return;

   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const bool verbose = panvk_kbase_verify_enabled();

   queue->jm_policy.resolved = true;
   queue->jm_policy.pipeline = false;
   queue->jm_policy.prio = PANVK_KBASE_JD_PRIO_MEDIUM;
   for (unsigned k = 0; k <= PANVK_KBASE_ATOM_COMPUTE; k++)
      queue->jm_policy.slot[k] = -1;

   const enum panvk_kbase_atom_layout layout =
      panvk_kbase_atom_layout_get(queue);

   /* Priority: just a field in the atom, no probe needed; the kernel clamps
    * what the context isn't allowed. */
   const char *prio_env = os_get_option("PANVK_KBASE_PRIO");
   if (prio_env && prio_env[0]) {
      if (!strcmp(prio_env, "low"))
         queue->jm_policy.prio = PANVK_KBASE_JD_PRIO_LOW;
      else if (!strcmp(prio_env, "medium"))
         queue->jm_policy.prio = PANVK_KBASE_JD_PRIO_MEDIUM;
      else if (!strcmp(prio_env, "high"))
         queue->jm_policy.prio = PANVK_KBASE_JD_PRIO_HIGH;
      else if (!strcmp(prio_env, "realtime"))
         queue->jm_policy.prio = PANVK_KBASE_JD_PRIO_REALTIME;
      else
         mesa_logw("panvk: ignoring invalid PANVK_KBASE_PRIO=%s", prio_env);
   }

   /* Job slots from JS_FEATURES. All three kinds need a slot (the kernel
    * routes by kind, so a table that can't serve one of them isn't one to
    * trust), and one NULL job per distinct slot has to execute. */
   const char *slot_env = os_get_option("PANVK_KBASE_JOB_SLOT");
   if (!slot_env || strcmp(slot_env, "auto")) {
      int cand[PANVK_KBASE_ATOM_COMPUTE + 1];
      bool have_all = true;

      for (unsigned k = 0; k <= PANVK_KBASE_ATOM_COMPUTE; k++) {
         cand[k] = panvk_kbase_pick_slot(dev, (enum panvk_kbase_atom_kind)k);
         have_all = have_all && cand[k] >= 0;
      }

      if (!have_all) {
         if (verbose)
            mesa_logw("panvk: kbase: JS_FEATURES name no job slot for every "
                      "atom kind (vertex/tiler %d, fragment %d, compute %d); "
                      "slot routing stays with the kernel",
                      cand[PANVK_KBASE_ATOM_VERTEX_TILER],
                      cand[PANVK_KBASE_ATOM_FRAGMENT],
                      cand[PANVK_KBASE_ATOM_COMPUTE]);
      } else {
         bool ok = true;

         for (unsigned k = 0; k <= PANVK_KBASE_ATOM_COMPUTE && ok; k++) {
            bool probed = false;
            for (unsigned j = 0; j < k; j++)
               probed = probed || cand[j] == cand[k];
            if (probed)
               continue;

            ok = panvk_kbase_policy_probe(queue, layout,
                                          (enum panvk_kbase_atom_kind)k,
                                          cand[k], false,
                                          PANVK_KBASE_ATOM_VERTEX_TILER, -1);
            if (!ok)
               mesa_logw("panvk: kbase: an explicit job slot (%s atom on JS%d) "
                         "was not executed; slot routing stays with the "
                         "kernel (PANVK_KBASE_JOB_SLOT=auto silences this)",
                         panvk_kbase_kind_name((enum panvk_kbase_atom_kind)k),
                         cand[k]);
         }

         if (ok) {
            for (unsigned k = 0; k <= PANVK_KBASE_ATOM_COMPUTE; k++)
               queue->jm_policy.slot[k] = (int8_t)cand[k];
         }
      }
   }

   /* VT -> FS dependency. The probe has the exact shape of a batch: a
    * vertex/tiler atom on its slot, then a fragment atom on the fragment slot
    * with a DATA dependency on it, each a NULL job. (An earlier probe put both
    * atoms on the vertex/tiler slot, a shape no batch ever has, and answered
    * "no" because of it.) Failing is not an error: the batch then goes out one
    * atom at a time, which is what it always did. Only a user who forced the
    * feature on with PANVK_KBASE_PIPELINE=1 is told that it didn't take. */
   const char *pipe_env = os_get_option("PANVK_KBASE_PIPELINE");
   if (!(pipe_env && pipe_env[0] == '0') && !verbose) {
      queue->jm_policy.pipeline = panvk_kbase_policy_probe(
         queue, layout, PANVK_KBASE_ATOM_VERTEX_TILER,
         queue->jm_policy.slot[PANVK_KBASE_ATOM_VERTEX_TILER], true,
         PANVK_KBASE_ATOM_FRAGMENT,
         queue->jm_policy.slot[PANVK_KBASE_ATOM_FRAGMENT]);

      if (!queue->jm_policy.pipeline && pipe_env && pipe_env[0] == '1')
         mesa_logw("panvk: kbase: a dependent vertex/tiler -> fragment atom "
                   "pair was not executed; atoms are submitted one at a time");
   }

   const int vt_slot = queue->jm_policy.slot[PANVK_KBASE_ATOM_VERTEX_TILER];
   const int fs_slot = queue->jm_policy.slot[PANVK_KBASE_ATOM_FRAGMENT];
   const int cs_slot = queue->jm_policy.slot[PANVK_KBASE_ATOM_COMPUTE];
   const char *pipe = queue->jm_policy.pipeline ? "on" : "off";

   if (verbose)
      mesa_logw("panvk: kbase submission policy: slots vertex/tiler=%d "
                "fragment=%d compute=%d (-1: kernel routing), VT->FS "
                "pipelining %s, prio %u",
                vt_slot, fs_slot, cs_slot, pipe, queue->jm_policy.prio);
   else
      mesa_logi("panvk: kbase submission policy: slots vertex/tiler=%d "
                "fragment=%d compute=%d (-1: kernel routing), VT->FS "
                "pipelining %s, prio %u",
                vt_slot, fs_slot, cs_slot, pipe, queue->jm_policy.prio);
}

static bool
panvk_kbase_selftest_run(struct panvk_gpu_queue *queue, bool cached,
                         const char *what)
{
   return panvk_kbase_null_job_probe(queue, panvk_kbase_atom_layout_get(queue),
                                     cached, false, what);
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
panvk_jm_write_bytes(struct panvk_device *dev, const struct panvk_buffer *buffer,
                     uint64_t offset, const void *data, uint32_t size)
{
   void *unmap_base;
   size_t unmap_size;
   const uint32_t *ptr = panvk_jm_map_indirect_args(
      dev, buffer, offset, size, &unmap_base, &unmap_size);

   if (!ptr)
      return false;

   /* The mapping is read/write, panvk_jm_map_indirect_args() just hands out
    * a const pointer because most of its callers only read. */
   void *dst = (void *)(uintptr_t)ptr;
   memcpy(dst, data, size);

   pan_kmod_queue_bo_map_sync(buffer->mem->bo, buffer->mem_offset + offset, dst,
                              size, PAN_KMOD_BO_SYNC_CPU_CACHE_FLUSH);
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   if (unmap_base)
      pan_kmod_bo_munmap(buffer->mem->bo, unmap_base, unmap_size);

   return true;
}

static bool
panvk_jm_write_u32(struct panvk_device *dev, const struct panvk_buffer *buffer,
                   uint64_t offset, uint32_t value)
{
   return panvk_jm_write_bytes(dev, buffer, offset, &value, sizeof(value));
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

   ctx->cmdbuf->query_cpu.xfb_draw_seen = false;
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

   ctx->cmdbuf->query_cpu.xfb_draw_seen = false;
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

   /* The PANVK_JM_QUERY_DRAW recorded for this draw, if a query counts it,
    * follows right after: it needs to know whether the capture ran (the
    * "primitives written" of a transform feedback query). */
   ctx->cmdbuf->query_cpu.xfb_draw_seen = true;
   ctx->cmdbuf->query_cpu.xfb_draw_ran = run;
}

/* Transform feedback and primitives generated queries (see
 * jm/panvk_vX_cmd_query.c). The query being counted is in
 * cmdbuf->query_cpu; its values are stored in the pool when it ends. */

static bool
panvk_jm_query_is_available(struct panvk_query_pool *pool, uint32_t query)
{
   bool available = false;

   panvk_priv_mem_readback(pool->available_mem,
                           panvk_query_available_offset(pool, query),
                           struct panvk_query_available_obj, obj) {
      available = obj->value != 0;
   }

   return available;
}

/* Store the values of a query (all zero for NULL) and its availability. */
static void
panvk_jm_query_store(struct panvk_query_pool *pool, uint32_t query,
                     const uint64_t *value, bool available)
{
   const uint32_t count = panvk_query_pool_cpu_value_count(pool);

   panvk_priv_mem_write_array(pool->mem, panvk_query_offset(pool, query),
                              struct panvk_query_report, count, report) {
      for (uint32_t i = 0; i < count; i++)
         report[i].value = value ? value[i] : 0;
   }

   panvk_priv_mem_write_array(pool->available_mem,
                              panvk_query_available_offset(pool, query),
                              struct panvk_query_available_obj, 1, obj) {
      obj->value = available;
   }
}

static void
panvk_jm_resolve_query_begin(struct panvk_jm_resolve_ctx *ctx,
                             const struct panvk_jm_indirect_fixup *f)
{
   struct panvk_query_pool *pool = f->query.pool;
   struct panvk_cmd_buffer *cmdbuf = ctx->cmdbuf;
   const enum panvk_jm_cpu_query slot =
      panvk_jm_cpu_query_slot(pool->vk.query_type);

   cmdbuf->query_cpu.active[slot].pool = pool;
   cmdbuf->query_cpu.active[slot].query = f->query.first;
   memset(cmdbuf->query_cpu.active[slot].value, 0,
          sizeof(cmdbuf->query_cpu.active[slot].value));

   /* The counts start from zero, which is also what a partial result read
    * before the query ends has to see; and the query isn't available until it
    * ends. */
   panvk_jm_query_store(pool, f->query.first, NULL, false);

   cmdbuf->query_cpu.xfb_draw_seen = false;
}

static void
panvk_jm_resolve_query_end(struct panvk_jm_resolve_ctx *ctx,
                           const struct panvk_jm_indirect_fixup *f)
{
   struct panvk_query_pool *pool = f->query.pool;
   struct panvk_cmd_buffer *cmdbuf = ctx->cmdbuf;
   const enum panvk_jm_cpu_query slot =
      panvk_jm_cpu_query_slot(pool->vk.query_type);

   /* An End without its Begin in this command buffer is invalid usage; give
    * the query an all-zero result rather than leave it unavailable forever. */
   const bool matches = cmdbuf->query_cpu.active[slot].pool == pool &&
                        cmdbuf->query_cpu.active[slot].query == f->query.first;

   panvk_jm_query_store(pool, f->query.first,
                        matches ? cmdbuf->query_cpu.active[slot].value : NULL,
                        true);

   if (matches)
      cmdbuf->query_cpu.active[slot].pool = NULL;
}

static void
panvk_jm_resolve_query_reset(struct panvk_jm_resolve_ctx *ctx,
                             const struct panvk_jm_indirect_fixup *f)
{
   for (uint32_t i = 0; i < f->query.count; i++)
      panvk_jm_query_store(f->query.pool, f->query.first + i, NULL, false);
}

/* Encode one query result word: 64 bits with VK_QUERY_RESULT_64_BIT, else the
 * low 32 bits. Returns the size of the word. */
static uint32_t
panvk_jm_query_word(uint8_t *out, VkQueryResultFlags flags, uint64_t value)
{
   if (flags & VK_QUERY_RESULT_64_BIT) {
      memcpy(out, &value, sizeof(value));
      return sizeof(value);
   }

   const uint32_t value32 = (uint32_t)value;

   memcpy(out, &value32, sizeof(value32));
   return sizeof(value32);
}

/* vkCmdCopyQueryPoolResults() of a CPU counted pool. */
static void
panvk_jm_resolve_query_copy(struct panvk_jm_resolve_ctx *ctx,
                            const struct panvk_jm_indirect_fixup *f)
{
   struct panvk_query_pool *pool = f->query.pool;
   const VkQueryResultFlags flags = f->query.flags;
   const uint32_t value_count = panvk_query_pool_cpu_value_count(pool);
   const uint32_t word = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
   bool failed = false;

   for (uint32_t i = 0; i < f->query.count; i++) {
      const uint32_t query = f->query.first + i;
      const uint64_t dst_offset =
         f->query.dst_offset + (uint64_t)i * f->query.dst_stride;
      const bool available = panvk_jm_query_is_available(pool, query);
      uint64_t value[2] = {0};

      panvk_priv_mem_readback_array(pool->mem, panvk_query_offset(pool, query),
                                    struct panvk_query_report, value_count,
                                    report) {
         for (uint32_t v = 0; v < value_count; v++)
            value[v] = report[v].value;
      }

      /* A query that isn't available yet can't be waited for here (everything
       * is resolved in recording order, nothing will make it available any
       * later): what it has counted so far is as good as it gets. */
      if (available ||
          (flags & (VK_QUERY_RESULT_PARTIAL_BIT | VK_QUERY_RESULT_WAIT_BIT))) {
         uint8_t out[2 * sizeof(uint64_t)];
         uint32_t size = 0;

         for (uint32_t v = 0; v < value_count; v++)
            size += panvk_jm_query_word(out + size, flags, value[v]);

         failed |= !panvk_jm_write_bytes(ctx->dev, f->query.dst, dst_offset, out,
                                         size);
      }

      /* The availability word follows the values, written or not. */
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         uint8_t out[sizeof(uint64_t)];

         panvk_jm_query_word(out, flags, available);
         failed |= !panvk_jm_write_bytes(ctx->dev, f->query.dst,
                                         dst_offset + value_count * word, out,
                                         word);
      }
   }

   if (failed)
      mesa_loge("panvk: couldn't write the results of a query copy");

   /* What we just wrote could be a predicate or a draw count. */
   ctx->pred_valid = false;
   ctx->count_buffer = NULL;
}

/* The number of primitives a draw of `vertex_count` vertices makes. Indexed
 * draws with primitive restart have to look at the indices: they say where the
 * primitives start over. */
static uint64_t
panvk_jm_count_prims(struct panvk_jm_resolve_ctx *ctx, enum mesa_prim prim,
                     uint32_t vertex_count, const struct panvk_buffer *index_buffer,
                     uint64_t index_offset, uint32_t index_size)
{
   const int plain = MIN2(vertex_count, (uint32_t)INT32_MAX);

   if (!index_size || !index_buffer)
      return u_decomposed_prims_for_vertices(prim, plain);

   void *unmap_base = NULL;
   size_t unmap_size = 0;
   const uint64_t bytes = (uint64_t)vertex_count * index_size;
   const uint8_t *indices =
      bytes <= UINT32_MAX
         ? (const uint8_t *)panvk_jm_map_indirect_args(
              ctx->dev, index_buffer, index_offset, bytes, &unmap_base,
              &unmap_size)
         : NULL;

   if (!indices) {
      mesa_loge("panvk: couldn't read back the index buffer of a primitive "
                "restart draw; counting its primitives as if no index "
                "restarted them");
      return u_decomposed_prims_for_vertices(prim, plain);
   }

   const uint32_t restart = index_size == 1   ? 0xffu
                            : index_size == 2 ? 0xffffu
                                              : 0xffffffffu;
   uint64_t prims = 0;
   uint32_t run = 0;

   for (uint32_t i = 0; i < vertex_count; i++) {
      uint32_t index;

      if (index_size == 1) {
         index = indices[i];
      } else if (index_size == 2) {
         uint16_t index16;

         memcpy(&index16, indices + i * 2, sizeof(index16));
         index = index16;
      } else {
         memcpy(&index, indices + (uint64_t)i * 4, sizeof(index));
      }

      if (index == restart) {
         prims += u_decomposed_prims_for_vertices(prim, MIN2(run, INT32_MAX));
         run = 0;
      } else {
         run++;
      }
   }

   prims += u_decomposed_prims_for_vertices(prim, MIN2(run, INT32_MAX));

   if (unmap_base)
      pan_kmod_bo_munmap(index_buffer->mem->bo, unmap_base, unmap_size);

   return prims;
}

/* Add the primitives of a draw to the queries that count it. `prims` is what
 * one view of the draw makes. */
static void
panvk_jm_query_count_draw(struct panvk_jm_resolve_ctx *ctx, uint8_t mask,
                          uint64_t prims, uint32_t view_count, bool captured)
{
   struct panvk_cmd_buffer *cmdbuf = ctx->cmdbuf;

   if ((mask & BITFIELD_BIT(PANVK_JM_CPU_QUERY_PGQ)) &&
       cmdbuf->query_cpu.active[PANVK_JM_CPU_QUERY_PGQ].pool)
      cmdbuf->query_cpu.active[PANVK_JM_CPU_QUERY_PGQ].value[0] +=
         prims * view_count;

   /* The vertex shader outputs are captured once, whatever the number of
    * views. */
   if ((mask & BITFIELD_BIT(PANVK_JM_CPU_QUERY_XFB)) &&
       cmdbuf->query_cpu.active[PANVK_JM_CPU_QUERY_XFB].pool) {
      uint64_t *value = cmdbuf->query_cpu.active[PANVK_JM_CPU_QUERY_XFB].value;

      /* Written first, needed second. */
      if (captured)
         value[0] += prims;
      value[1] += prims;
   }
}

static void
panvk_jm_resolve_query_draw(struct panvk_jm_resolve_ctx *ctx,
                            const struct panvk_jm_indirect_fixup *f)
{
   struct panvk_cmd_buffer *cmdbuf = ctx->cmdbuf;
   const bool captured =
      cmdbuf->query_cpu.xfb_draw_seen && cmdbuf->query_cpu.xfb_draw_ran;

   cmdbuf->query_cpu.xfb_draw_seen = false;

   /* A draw the predicate discards doesn't make any primitive. */
   if (!panvk_jm_cond_passes(ctx, &f->cond))
      return;

   const uint64_t prims =
      panvk_jm_count_prims(ctx, f->query_draw.prim, f->query_draw.vertex_count,
                           f->query_draw.index_buffer,
                           f->query_draw.index_offset,
                           f->query_draw.index_size) *
      f->query_draw.instance_count;

   panvk_jm_query_count_draw(ctx, f->query_draw.mask, prims,
                             f->query_draw.view_count, captured);
}

/* The same for an indirect draw, once its arguments are known. The caller
 * has checked that the predicate and the draw count let it through. Indirect
 * draws are not captured by transform feedback. */
static void
panvk_jm_query_count_indirect_draw(struct panvk_jm_resolve_ctx *ctx,
                                   const struct panvk_jm_indirect_fixup *f,
                                   const uint32_t *args)
{
   const bool indexed = f->kind == PANVK_JM_INDIRECT_DRAW_INDEXED;
   const bool restart = indexed && f->draw.primitive_restart;

   /* args[2] is firstIndex of an indexed draw. */
   const uint64_t prims =
      panvk_jm_count_prims(
         ctx, f->draw.query_prim, args[0],
         restart ? f->draw.index_buffer : NULL,
         f->draw.index_buffer_offset +
            (uint64_t)args[2] * f->draw.index_size,
         restart ? f->draw.index_size : 0) *
      args[1];

   panvk_jm_query_count_draw(ctx, f->draw.query_mask, prims, 1, false);
}

/* fillModeNonSolid: the draw was recorded with VK_POLYGON_MODE_LINE as the
 * line list of the edges of its triangles. Work the edges out of the indices
 * the application's index buffer holds now, and give the job their number.
 * The expanded indices go to the draw's private buffer, which is flushed
 * together with the rest of the descriptor pool once everything is
 * resolved. */
static void
panvk_jm_resolve_poly_draw(struct panvk_jm_resolve_ctx *ctx,
                           struct panvk_jm_indirect_fixup *f)
{
   const struct panvk_jm_poly_draw *p = &f->poly;

   if (!panvk_jm_cond_passes(ctx, &f->cond)) {
      panvk_jm_set_job_enabled(f, false);
      return;
   }

   uint32_t count = 0;
   const uint64_t bytes = (uint64_t)p->src_count * p->src_index_size;
   void *unmap_base = NULL;
   size_t unmap_size = 0;
   const void *src = NULL;

   if (p->src_buffer && bytes <= UINT32_MAX)
      src = panvk_jm_map_indirect_args(ctx->dev, p->src_buffer, p->src_offset,
                                       bytes, &unmap_base, &unmap_size);

   if (src) {
      count = panvk_per_arch(jm_poly_expand_lines)(
         p->src_prim, src, p->src_index_size, p->src_count, p->restart,
         p->dst);
      assert(count <= p->dst_capacity);

      if (unmap_base)
         pan_kmod_bo_munmap(p->src_buffer->mem->bo, unmap_base, unmap_size);
   } else {
      mesa_loge("panvk: couldn't read back the indices of a wireframe draw; "
                "draw skipped");
   }

   panvk_jm_set_job_enabled(f, panvk_per_arch(jm_apply_poly_draw)(f, count));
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
      case PANVK_JM_QUERY_BEGIN:
         panvk_jm_resolve_query_begin(&ctx, f);
         continue;
      case PANVK_JM_QUERY_END:
         panvk_jm_resolve_query_end(&ctx, f);
         continue;
      case PANVK_JM_QUERY_RESET:
         panvk_jm_resolve_query_reset(&ctx, f);
         continue;
      case PANVK_JM_QUERY_COPY:
         panvk_jm_resolve_query_copy(&ctx, f);
         continue;
      case PANVK_JM_QUERY_DRAW:
         panvk_jm_resolve_query_draw(&ctx, f);
         continue;
      case PANVK_JM_POLY_DRAW:
         panvk_jm_resolve_poly_draw(&ctx, f);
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

         /* The queries that count this draw (an empty draw makes no
          * primitive, it just adds zero). */
         if (f->kind != PANVK_JM_INDIRECT_DISPATCH && f->draw.query_mask)
            panvk_jm_query_count_indirect_draw(&ctx, f, args);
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

   panvk_kbase_policy_resolve(queue);

   const enum panvk_kbase_atom_kind vtc_kind =
      batch->vtc_is_compute ? PANVK_KBASE_ATOM_COMPUTE
                            : PANVK_KBASE_ATOM_VERTEX_TILER;
   const int vtc_slot = queue->jm_policy.slot[vtc_kind];
   const int frag_slot = queue->jm_policy.slot[PANVK_KBASE_ATOM_FRAGMENT];

   /* Without PERMON kbase leaves the GPU timestamp counter stopped, and a
    * WRITE_VALUE SYSTEM_TIMESTAMP job stores a stale value. The fragment
    * atom never reads the counter, so only the vertex/tiler/compute atom
    * needs it. */
   const uint32_t vtc_extra_core_req =
      batch->timestamps ? PANVK_KBASE_JD_REQ_PERMON : 0;

   /* A batch with both chains hands them to the kernel together, the
    * fragment atom depending on the vertex/tiler one, and waits once (see
    * panvk_queue_jm_submit_pair()). The two blocks below then only look at
    * the outcome. Compute-only batches have no fragment chain, and a failed
    * dependency submit leaves the fragment atom to the one-atom path. */
   struct panvk_kbase_pair_result pair = {0};
   bool pipelined = false;
   if (queue->jm_policy.pipeline && batch->vtc_jc.first_job &&
       batch->frag_jc.first_job && !batch->vtc_is_compute) {
      pipelined = true;
      panvk_queue_jm_submit_pair(
         queue, panvk_kbase_atom_layout_get(queue), vtc_kind,
         vtc_extra_core_req, vtc_slot, batch->vtc_jc.first_job,
         PANVK_KBASE_ATOM_FRAGMENT, 0, frag_slot, batch->frag_jc.first_job, 0,
         false, &pair);

      if (!pair.b_posted && pair.a_ok) {
         mesa_logw("panvk: kbase refused a dependent fragment atom; "
                   "submitting vertex/tiler and fragment atoms one at a "
                   "time from now on");
         queue->jm_policy.pipeline = false;
      }
   }

   if (batch->vtc_jc.first_job) {
      const struct panvk_kbase_inval inval = {.pool = &cmdbuf->desc_pool};
      bool ok = pipelined ? pair.a_ok
                          : panvk_queue_jm_submit_atom(
                               queue, &inval, vtc_kind, vtc_extra_core_req,
                               vtc_slot, panvk_kbase_atom_layout_get(queue),
                               batch->vtc_jc.first_job, false, false, 0, NULL);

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
         return false;
      }
   }

   if (batch->frag_jc.first_job) {
      const struct panvk_kbase_inval inval = {.pool = &cmdbuf->desc_pool};
      bool ok = (pipelined && pair.b_posted)
                   ? pair.b_ok
                   : panvk_queue_jm_submit_atom(
                        queue, &inval, PANVK_KBASE_ATOM_FRAGMENT, 0, frag_slot,
                        panvk_kbase_atom_layout_get(queue),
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

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      if (op->type != PANVK_EVENT_OP_WAIT)
         continue;

      /* Spin briefly (the event is usually set by a previous batch or another
       * thread a few microseconds from now), then back off so a long wait
       * doesn't peg a CPU core. */
      for (unsigned spins = 0; !panvk_event_is_set(op->event); spins++) {
         if (vk_device_is_lost(&dev->vk))
            return VK_ERROR_DEVICE_LOST;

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

#if PAN_ARCH >= 9
   /* Nothing a previous submission of this command buffer left behind counts:
    * every query starts at its Begin. */
   memset(&cmdbuf->query_cpu, 0, sizeof(cmdbuf->query_cpu));
#endif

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
