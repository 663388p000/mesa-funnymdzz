/*
 * Copyright © 2026 Mesa contributors
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_conditional_rendering for the Valhall job manager (PAN_ARCH == 9).
 *
 * The CSF backend predicates draws and dispatches in the command stream. A job
 * chain has nothing like that, so we use the machinery the indirect commands
 * already rely on (see struct panvk_jm_indirect_fixup): the jobs recorded under
 * a predicate are registered in their batch, and when the batch is submitted
 * -- every earlier atom has completed by then -- the queue reads the 32-bit
 * predicate back and turns the registered jobs into NULL jobs if the predicate
 * says "skip" (see panvk_jm_resolve_indirect() in panvk_vX_gpu_queue.c).
 *
 * That is exact as long as the predicate is produced by an earlier batch, i.e.
 * as long as there is a pipeline barrier between the producer and the render
 * pass (or dispatch) that consumes it, which the spec requires anyway and
 * which closes the batch on this backend. A predicate written by a job of the
 * very batch that consumes it is not observed.
 *
 * Only draws and dispatches are predicated, as on CSF: meta operations (copies,
 * fills, resolves...) disable `cond_render.enabled` while they run.
 */

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_dispatch.h"
#include "panvk_entrypoints.h"

#include "util/log.h"

static void
begin_cond_render(struct panvk_cmd_buffer *cmdbuf, struct panvk_buffer *buffer,
                  uint64_t offset, VkConditionalRenderingFlagsEXT flags)
{
   assert(!cmdbuf->state.cond_render.enabled);

   cmdbuf->state.cond_render.enabled = true;
   cmdbuf->state.cond_render.inherited = false;
   cmdbuf->state.cond_render.ref = (struct panvk_jm_cond_ref){
      .buffer = buffer,
      .offset = offset,
      /* Non-inverted: execute when the value != 0.
       * Inverted: execute when the value == 0. */
      .inverted = (flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0,
   };
}

/* The predicate is read on the CPU, so we need the VkBuffer and not only its
 * device address: this is the legacy entrypoint, which the common runtime would
 * otherwise turn into CmdBeginConditionalRendering2EXT (address only). */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginConditionalRenderingEXT)(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, pConditionalRenderingBegin->buffer);

   begin_cond_render(cmdbuf, buffer, pConditionalRenderingBegin->offset,
                     pConditionalRenderingBegin->flags);
}

/* VK_KHR_device_address_commands is not exposed, so nobody should get here.
 * Without a VkBuffer the predicate can't be read at submit time: run the
 * commands unconditionally rather than guessing. */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginConditionalRendering2EXT)(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   mesa_logw("panvk: vkCmdBeginConditionalRendering2EXT is not supported on "
             "the job manager backend, rendering unconditionally");
   assert(!cmdbuf->state.cond_render.enabled);
   (void)pConditionalRenderingBegin;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndConditionalRenderingEXT)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   /* The 2EXT stub above leaves the state disabled. */
   cmdbuf->state.cond_render.enabled = false;
   cmdbuf->state.cond_render.ref = (struct panvk_jm_cond_ref){0};
}

void
panvk_per_arch(jm_cond_render_track_job)(struct panvk_cmd_buffer *cmdbuf,
                                         void *job, unsigned real_type)
{
   if (!cmdbuf->state.cond_render.enabled)
      return;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   assert(batch);

   struct panvk_jm_indirect_fixup fixup = {
      .kind = PANVK_JM_JOB_PREDICATED,
      .job = job,
      /* The job was recorded with its real type. */
      .enabled = true,
      .cond = cmdbuf->state.cond_render.ref,
   };
   panvk_per_arch(jm_job_type_xor)(fixup.type_xor, MALI_JOB_TYPE_NULL,
                                   real_type);

   util_dynarray_append(&batch->indirect_fixups, fixup);
}
