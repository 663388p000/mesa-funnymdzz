/*
 * Copyright © 2026 Mesa contributors
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_transform_feedback for the Valhall job manager (PAN_ARCH == 9).
 *
 * Same software scheme as the CSF backend (csf/panvk_vX_cmd_xfb.c): the vertex
 * shader has an XFB variant that stores the captured outputs to global memory,
 * and every draw is preceded by a compute job that runs it (launch_xfb_v9() in
 * panvk_vX_cmd_draw.c).
 *
 * What differs is the bookkeeping of the capture byte offsets. CSF keeps them
 * in GPU memory and moves them around with command stream loads and stores. A
 * job chain has nothing like that, so the offsets are tracked on the CPU when
 * the batch is submitted, with the same machinery as indirect draws and
 * predication (struct panvk_jm_indirect_fixup, panvk_jm_resolve_indirect() in
 * panvk_vX_gpu_queue.c):
 *
 *  - vkCmdBeginTransformFeedbackEXT records a PANVK_JM_XFB_BEGIN fixup. At
 *    submit time the queue reads the counter buffers (written by the End of an
 *    earlier capture, whose batches have completed by then) and starts the
 *    running offsets from there, or from 0.
 *  - every captured draw records a PANVK_JM_JOB_XFB fixup holding how many
 *    bytes it appends to each buffer; the queue hands the running offset to the
 *    draw's compute job through a small memory cell and advances it.
 *  - vkCmdEndTransformFeedbackEXT records a PANVK_JM_XFB_END fixup: the queue
 *    stores the final offsets to the counter buffers.
 *
 * The counter buffers are accessed by the CPU, so we need the VkBuffers and not
 * only their device addresses: Begin/End are the legacy entrypoints, which the
 * common runtime would otherwise turn into the "2EXT" address-only variants.
 *
 * VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT queries (primitives written and
 * needed, stream 0) are counted by the same machinery, on the CPU: see
 * jm/panvk_vX_cmd_query.c. They count the draws recorded while a capture is
 * running, and "written" follows what the PANVK_JM_JOB_XFB fixups above
 * decide to run.
 */

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_buffer.h"
#include "panvk_entrypoints.h"

#include "util/log.h"

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBindTransformFeedbackBuffers2EXT)(
   VkCommandBuffer commandBuffer, uint32_t firstBinding,
   uint32_t bindingCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   assert(firstBinding + bindingCount <= PANVK_MAX_XFB_BUFFERS);

   for (uint32_t i = 0; i < bindingCount; i++) {
      const uint32_t binding = firstBinding + i;
      cmdbuf->state.gfx.xfb.buffers[binding].address =
         pBindingInfos[i].addressRange.address;
      cmdbuf->state.gfx.xfb.buffers[binding].size =
         pBindingInfos[i].addressRange.size;
   }
}

/* Record a Begin/End fixup in the current batch. Begin/End are only valid
 * inside a render pass, where a batch is always open; opening one is only a
 * safety net. A batch that only holds such a fixup is not dropped when it is
 * closed (see cmd_close_batch()). */
static void
record_xfb_ctl(struct panvk_cmd_buffer *cmdbuf,
               enum panvk_jm_indirect_kind kind, uint32_t first_counter,
               uint32_t counter_count, const VkBuffer *counter_buffers,
               const VkDeviceSize *counter_offsets)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   if (!batch)
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);

   struct panvk_jm_indirect_fixup fixup = {.kind = kind};

   for (uint32_t i = 0; i < counter_count; i++) {
      VK_FROM_HANDLE(panvk_buffer, buffer,
                     counter_buffers ? counter_buffers[i] : VK_NULL_HANDLE);

      if (!buffer)
         continue;

      fixup.xfb_ctl.counters[first_counter + i].buffer = buffer;
      fixup.xfb_ctl.counters[first_counter + i].offset =
         counter_offsets ? counter_offsets[i] : 0;
   }

   util_dynarray_append(&batch->indirect_fixups, fixup);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
   uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   assert(!cmdbuf->state.gfx.xfb.enabled);
   assert(firstCounterBuffer + counterBufferCount <= PANVK_MAX_XFB_BUFFERS);

   record_xfb_ctl(cmdbuf, PANVK_JM_XFB_BEGIN, firstCounterBuffer,
                  counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
   cmdbuf->state.gfx.xfb.enabled = true;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
   uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   assert(cmdbuf->state.gfx.xfb.enabled);
   assert(firstCounterBuffer + counterBufferCount <= PANVK_MAX_XFB_BUFFERS);

   record_xfb_ctl(cmdbuf, PANVK_JM_XFB_END, firstCounterBuffer,
                  counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
   cmdbuf->state.gfx.xfb.enabled = false;
}

/* The address-only variants come from VK_KHR_device_address_commands, which
 * this driver doesn't expose, so nothing should call them. Counter buffers
 * given by address can't be read or written by the CPU at submit time: capture
 * without them (every capture then starts from offset 0 and doesn't report its
 * final size). */
static void
warn_counter_ranges(uint32_t count,
                    const VkBindTransformFeedbackBuffer2InfoEXT *infos)
{
   for (uint32_t i = 0; infos && i < count; i++) {
      if (infos[i].addressRange.address) {
         mesa_logw("panvk: transform feedback counter buffers given by "
                   "device address are not supported on the job manager "
                   "backend, ignoring them");
         return;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginTransformFeedback2EXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterRange,
   uint32_t counterRangeCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   warn_counter_ranges(counterRangeCount, pCounterInfos);
   panvk_per_arch(CmdBeginTransformFeedbackEXT)(
      commandBuffer, firstCounterRange, 0, NULL, NULL);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndTransformFeedback2EXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterRange,
   uint32_t counterRangeCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   warn_counter_ranges(counterRangeCount, pCounterInfos);
   panvk_per_arch(CmdEndTransformFeedbackEXT)(
      commandBuffer, firstCounterRange, 0, NULL, NULL);
}
