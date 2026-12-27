/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_QUEUE_H
#define PANVK_QUEUE_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdbool.h>
#include <stdint.h>

#include "panvk_device.h"

#include "vk_queue.h"

struct panvk_gpu_queue {
   struct vk_queue vk;
   uint32_t sync;

   /* Last kbase JM atom_number submitted on this queue (0 = none yet).
    * atom_number identifies one atom (1..255, wraps; 0 means "no dependency"
    * and is skipped). Submission is still synchronous per *batch*: every
    * batch is awaited before the next one is built, so at most two atoms
    * (a batch's vertex/tiler atom and its fragment atom, the latter with a
    * DATA pre_dep on the former, see jm_policy.pipeline) are ever in flight
    * and atom numbers can't collide. See panvk_queue_jm_submit_atom() and
    * panvk_queue_jm_submit_pair() in panvk_vX_gpu_queue.c. */
   uint8_t jm_last_atom;

   /* kbase JM submission policy, the panvk counterpart of what
    * kmod/kbase_jm.c's kbase_jm_atom_submit() decides per atom. Resolved
    * lazily on the first submit by panvk_kbase_policy_resolve(): every
    * non-default setting is validated with NULL-job probes first and falls
    * back to the kernel's own routing / the fully synchronous path if the
    * kernel doesn't take it. */
   struct {
      bool resolved;
      /* Submit a batch's fragment atom right behind its vertex/tiler atom
       * (DATA dependency) and wait once, instead of one CPU round trip
       * between the two. */
      bool pipeline;
      /* Job slot (JS_FEATURES based, BASE_JD_REQ_JOB_SLOT) per atom kind
       * (enum panvk_kbase_atom_kind: VERTEX_TILER, FRAGMENT, COMPUTE);
       * -1 = let the kernel scheduler route the atom from core_req. */
      int8_t slot[3];
      /* BASE_JD_PRIO_* written into every atom. */
      uint8_t prio;
   } jm_policy;

   /* Last base_jd_atom::seq_nr ("sequence number of logical grouping of
    * atoms") handed out on this queue (0 = none yet). One value per batch:
    * a batch's vertex/tiler atom opens a new group and its fragment atom
    * joins it. 64-bit and strictly increasing, so unlike atom_number it
    * never wraps or repeats. See panvk_kbase_seq_nr_assign() in
    * panvk_vX_gpu_queue.c. */
   uint64_t jm_seq_nr;
};

VK_DEFINE_HANDLE_CASTS(panvk_gpu_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

VkResult panvk_per_arch(create_gpu_queue)(
   struct panvk_device *device, const VkDeviceQueueCreateInfo *create_info,
   uint32_t queue_idx, struct vk_queue **out_queue);
void panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue);
VkResult panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue,
                                          struct vk_queue_submit *vk_submit);
VkResult panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue);

#endif
