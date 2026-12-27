/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "util/bitscan.h"
#include "util/log.h"
#include "util/os_time.h"

#include "libpan_dgc.h"
#include "nir_builder.h"

#include "vk_log.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_meta.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_macros.h"
#include "panvk_query_pool.h"

#include "libpan.h"

static nir_def *
panvk_nir_query_report_dev_addr(nir_builder *b, nir_def *pool_addr,
                                nir_def *query_stride, nir_def *query)
{
   return nir_iadd(b, pool_addr, nir_umul_2x32_64(b, query, query_stride));
}

static nir_def *
panvk_nir_available_dev_addr(nir_builder *b, nir_def *available_addr,
                             nir_def *query)
{
   nir_def *offset = nir_imul_imm(b, query, sizeof(uint32_t));
   return nir_iadd(b, available_addr, nir_u2u64(b, offset));
}

static void
panvk_emit_write_job(struct panvk_cmd_buffer *cmd, struct panvk_batch *batch,
                     enum mali_write_value_type type, uint64_t addr,
                     uint64_t value)
{
   struct pan_ptr job =
      pan_pool_alloc_desc(&cmd->desc_pool.base, WRITE_VALUE_JOB);

   pan_section_pack(job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
      payload.type = type;
      payload.address = addr;
      payload.immediate_value = value;
   };

   pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, true, false, 0, 0,
                  &job, false);
   util_dynarray_append(&batch->jobs, job.cpu);
}

static struct panvk_batch *
open_batch(struct panvk_cmd_buffer *cmd, bool *had_batch)
{
   bool res = cmd->cur_batch != NULL;

   if (!res)
      panvk_per_arch(cmd_open_batch)(cmd);

   *had_batch = res;

   return cmd->cur_batch;
}

static void
close_batch(struct panvk_cmd_buffer *cmd, bool had_batch)
{
   if (!had_batch)
      panvk_per_arch(cmd_close_batch)(cmd);
}

#if PAN_ARCH == 9
/* Transform feedback and primitives generated queries of the Valhall job
 * manager backend.
 *
 * A job chain can neither count primitives nor accumulate anything in memory,
 * but how many primitives a draw makes only depends on its topology and its
 * counts, which are known when it is recorded (or, for an indirect draw, once
 * the queue has read its arguments back). So none of it goes through the GPU:
 * Begin, End, Reset, CopyQueryPoolResults and every draw record a fixup (see
 * PANVK_JM_QUERY_* in panvk_cmd_buffer.h), and when the batch is submitted the
 * queue replays them in recording order, adding up the primitives in
 * panvk_cmd_buffer::query_cpu and storing the results in the pool's memory.
 * Reset and copy can't be left to the GPU kernels the other query types use:
 * those would run after the CPU wrote its results, and undo them.
 *
 * What counts, as on the CSF backend:
 *  - primitives generated: the primitives every draw makes, whether or not a
 *    transform feedback capture is running, and also with rasterizer discard;
 *  - transform feedback: during a capture only. "Needed" is what the draws make
 *    (indirect ones included), "written" is what the captures of those draws
 *    actually stored: indirect draws aren't captured, and a capture that
 *    doesn't fit the bound buffers is dropped as a whole (see
 *    panvk_jm_resolve_xfb_draw()). */

/* The fixups go to the batch being recorded. With none (a query command
 * outside of a render pass, right after a barrier), one is opened and closed
 * around the fixup, which then runs in order like any other batch. */
static void
record_cpu_query_fixup(struct panvk_cmd_buffer *cmd,
                       const struct panvk_jm_indirect_fixup *fixup)
{
   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);

   util_dynarray_append(&batch->indirect_fixups, *fixup);

   close_batch(cmd, had_batch);
}

static void
cpu_query_begin_end(struct panvk_cmd_buffer *cmd, struct panvk_query_pool *pool,
                    uint32_t query, bool begin)
{
   const struct panvk_jm_indirect_fixup fixup = {
      .kind = begin ? PANVK_JM_QUERY_BEGIN : PANVK_JM_QUERY_END,
      .query = {.pool = pool, .first = query, .count = 1},
   };

   record_cpu_query_fixup(cmd, &fixup);

   if (panvk_jm_cpu_query_slot(pool->vk.query_type) == PANVK_JM_CPU_QUERY_XFB)
      cmd->state.gfx.jm_query.xfb = begin;
   else
      cmd->state.gfx.jm_query.pgq = begin;
}

uint8_t
panvk_per_arch(jm_query_draw_mask)(const struct panvk_cmd_buffer *cmd)
{
   const struct panvk_cmd_graphics_state *gfx = &cmd->state.gfx;

   /* The draws of meta operations (clears, blits, resolves...) are the
    * driver's own: no query sees them. */
   if (gfx->vk_meta)
      return 0;

   uint8_t mask = 0;

   if (gfx->jm_query.pgq)
      mask |= BITFIELD_BIT(PANVK_JM_CPU_QUERY_PGQ);

   /* A transform feedback query counts while a capture is running. */
   if (gfx->jm_query.xfb && gfx->xfb.enabled)
      mask |= BITFIELD_BIT(PANVK_JM_CPU_QUERY_XFB);

   return mask;
}

void
panvk_per_arch(jm_query_track_draw)(struct panvk_cmd_buffer *cmd,
                                    const struct panvk_draw_info *draw)
{
   const uint8_t mask = panvk_per_arch(jm_query_draw_mask)(cmd);

   if (!mask)
      return;

   struct panvk_batch *batch = cmd->cur_batch;
   assert(batch);

   const uint32_t view_mask = cmd->state.gfx.render.view_mask;
   struct panvk_jm_indirect_fixup fixup = {
      .kind = PANVK_JM_QUERY_DRAW,
      .cond = panvk_per_arch(jm_cond_render_ref)(cmd),
      .query_draw = {
         .mask = mask,
         .prim = draw->prim,
         .vertex_count = draw->vertex.count,
         .instance_count = draw->instance.count,
         .view_count = view_mask ? util_bitcount(view_mask) : 1,
      },
   };

   /* Where a primitive ends depends on the restart indices. */
   if (draw->index.index_size && draw->index.restart_enable &&
       cmd->state.gfx.ib.buffer) {
      fixup.query_draw.index_buffer = cmd->state.gfx.ib.buffer;
      fixup.query_draw.index_offset =
         cmd->state.gfx.ib.offset +
         (uint64_t)draw->index.offset * draw->index.index_size;
      fixup.query_draw.index_size = draw->index.index_size;
   }

   util_dynarray_append(&batch->indirect_fixups, fixup);
}
#endif /* PAN_ARCH == 9 */

static void
panvk_emit_clear_queries(struct panvk_cmd_buffer *cmd,
                         struct panvk_query_pool *pool, bool availaible,
                         uint32_t first_query, uint32_t query_count)
{
   const struct panlib_clear_query_result_args push = {
      .pool_addr = panvk_priv_mem_dev_addr(pool->mem),
      .available_addr = panvk_priv_mem_dev_addr(pool->available_mem),
      .query_stride = pool->query_stride,
      .first_query = first_query,
      .query_count = query_count,
      .report_count = pool->reports_per_query,
      .availaible_value = availaible,
   };

   bool had_batch;
   open_batch(cmd, &had_batch);
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
   panlib_clear_query_result_struct(&precomp_ctx, panlib_1d(query_count),
                                    PANLIB_BARRIER_NONE, push);
   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdResetQueryPool)(VkCommandBuffer commandBuffer,
                                  VkQueryPool queryPool, uint32_t firstQuery,
                                  uint32_t queryCount)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   if (queryCount == 0)
      return;

#if PAN_ARCH == 9
   if (panvk_query_pool_is_cpu_counted(pool)) {
      const struct panvk_jm_indirect_fixup fixup = {
         .kind = PANVK_JM_QUERY_RESET,
         .query = {.pool = pool, .first = firstQuery, .count = queryCount},
      };

      record_cpu_query_fixup(cmd, &fixup);
      return;
   }
#endif

   panvk_emit_clear_queries(cmd, pool, false, firstQuery, queryCount);
}

#if PAN_ARCH >= 9
/* Stages that are over once the vertex/tiler/compute chain of a batch has run.
 * A timestamp at one of them doesn't have to wait for the fragment job of the
 * batch, which only runs after the chain (see panvk_queue_submit_batch()), so
 * it can be written in place without splitting a render pass in two. */
#define PANVK_TS_CHAIN_STAGES                                                  \
   (VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |                                      \
    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |                                    \
    VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |                                     \
    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |                                      \
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |                           \
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |                                    \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |                      \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |                   \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)

/* A timestamp is two WRITE_VALUE jobs on the vertex/tiler/compute chain: the
 * GPU system timestamp into the query's report slot, then the availability
 * flag. Every job of the chain has the barrier bit set, so the timestamp is
 * taken once everything recorded before it on the chain has finished, and the
 * flag only becomes visible after the timestamp.
 *
 * What the chain can't order is the fragment job, which runs after it. A
 * timestamp that has to see the fragment work recorded so far in the batch
 * (BOTTOM_OF_PIPE, ALL_COMMANDS, ...) therefore closes the batch first, which
 * emits and runs that fragment job, and is written at the start of a new one.
 * That is the only case where a render pass is split; a timestamp with no
 * pending fragment work (outside a render pass, before the first draw, or at
 * a geometry/compute stage) costs two jobs and nothing else. */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                   VkPipelineStageFlags2 stage,
                                   VkQueryPool queryPool, uint32_t query)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   assert(pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP);
   assert(query < pool->vk.query_count);

   /* Inside a multiview render pass instance a timestamp takes one query per
    * view; the view mask means nothing outside of one. */
   const struct panvk_rendering_state *render = &cmd->state.gfx.render;
   const uint32_t view_mask = render->active ? render->view_mask : 0;
   const uint32_t count =
      MIN2(view_mask ? util_bitcount(view_mask) : 1u,
           pool->vk.query_count - query);

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);

   const bool needs_fragment_work =
      stage == 0 || (stage & ~PANVK_TS_CHAIN_STAGES) != 0;

   /* The job index of a chain is 16 bits wide, same guard as the draws. */
   if ((needs_fragment_work && batch->fb.desc.gpu) ||
       batch->vtc_jc.job_index + 2 * count >= UINT16_MAX) {
      /* Only reachable with a batch that was already open: a batch we just
       * opened is empty. When this is a render pass the new batch carries it
       * on, exactly like vkCmdEndQuery() does. */
      panvk_per_arch(cmd_close_batch)(cmd);
      batch = panvk_per_arch(cmd_open_batch)(cmd);
   }

   batch->timestamps = true;

   for (uint32_t i = 0; i < count; i++) {
      panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_SYSTEM_TIMESTAMP,
                           panvk_query_report_dev_addr(pool, query + i), 0);
      panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_32,
                           panvk_query_available_dev_addr(pool, query + i), 1);
   }

   close_batch(cmd, had_batch);
}
#else /* PAN_ARCH < 9 */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                   VkPipelineStageFlags2 stage,
                                   VkQueryPool queryPool, uint32_t query)
{
   UNUSED VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   UNUSED VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   /* Timestamp queries are not exposed by the Bifrost Job Manager backend:
    * timestampValidBits is 0 on its queue family, timestampComputeAndGraphics
    * is false and vkCreateQueryPool() doesn't accept
    * VK_QUERY_TYPE_TIMESTAMP, so a conforming application never gets here.
    * Don't abort (panvk_stub() asserts) if a misbehaving one does: warn once
    * and drop the write. */
   static bool warned;

   if (!warned) {
      warned = true;
      mesa_logw("panvk: vkCmdWriteTimestamp2() is not supported on the Bifrost "
                "Job Manager backend (timestampValidBits == 0); ignored");
   }
}
#endif /* PAN_ARCH */

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                        VkQueryPool queryPool, uint32_t query,
                                        VkQueryControlFlags flags,
                                        uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   /* Only stream 0 exists (maxTransformFeedbackStreams is 1). */
   assert(index == 0);

#if PAN_ARCH == 9
   /* Transform feedback and primitives generated queries are counted by the
    * queue, see above. */
   if (panvk_query_pool_is_cpu_counted(pool)) {
      cpu_query_begin_end(cmd, pool, query, true);
      return;
   }
#endif

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);
   uint64_t report_addr = panvk_query_report_dev_addr(pool, query);

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      cmd->state.gfx.occlusion_query.ptr = report_addr;
      cmd->state.gfx.occlusion_query.mode = flags & VK_QUERY_CONTROL_PRECISE_BIT
                                               ? MALI_OCCLUSION_MODE_COUNTER
                                               : MALI_OCCLUSION_MODE_PREDICATE;
      gfx_state_set_dirty(cmd, OQ);

      /* From the Vulkan spec:
       *
       *   "When an occlusion query begins, the count of passing samples
       *    always starts at zero."
       *
       */
      for (unsigned i = 0; i < pool->reports_per_query; i++) {
         panvk_emit_write_job(
            cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64,
            report_addr + i * sizeof(struct panvk_query_report), 0);
      }
      break;
   }
   default:
      UNREACHABLE("Unsupported query type");
   }

   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                      VkQueryPool queryPool, uint32_t query,
                                      uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   /* Only stream 0 exists (maxTransformFeedbackStreams is 1). */
   assert(index == 0);

#if PAN_ARCH == 9
   if (panvk_query_pool_is_cpu_counted(pool)) {
      cpu_query_begin_end(cmd, pool, query, false);
      return;
   }
#endif

   bool end_sync = cmd->cur_batch != NULL;

   /* Close to ensure we are sync and flush caches */
   if (end_sync)
      panvk_per_arch(cmd_close_batch)(cmd);

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);
   had_batch |= end_sync;

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      cmd->state.gfx.occlusion_query.ptr = 0;
      cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_DISABLED;
      gfx_state_set_dirty(cmd, OQ);
      break;
   }
   default:
      UNREACHABLE("Unsupported query type");
   }

   uint64_t available_addr = panvk_query_available_dev_addr(pool, query);
   panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_32,
                        available_addr, 1);

   close_batch(cmd, had_batch);
}

static void
panvk_meta_copy_query_pool_results(struct panvk_cmd_buffer *cmd,
                                   struct panvk_query_pool *pool,
                                   uint32_t first_query, uint32_t query_count,
                                   uint64_t dst_addr, uint64_t dst_stride,
                                   VkQueryResultFlags flags)
{
   VkQueryType query_type = pool->vk.query_type;

#if PAN_ARCH == 9
   /* A Valhall JM timestamp query is one plain 64-bit report, which is what the
    * occlusion path of the copy kernel produces for report_count == 1 (it sums
    * the reports of a query). Use it rather than depend on the kernel knowing
    * about timestamps. */
   if (query_type == VK_QUERY_TYPE_TIMESTAMP) {
      assert(pool->reports_per_query == 1);
      query_type = VK_QUERY_TYPE_OCCLUSION;
   }
#endif

   const struct panlib_copy_query_result_args push = {
      .pool_addr = panvk_priv_mem_dev_addr(pool->mem),
      .available_addr = panvk_priv_mem_dev_addr(pool->available_mem),
      .query_stride = pool->query_stride,
      .first_query = first_query,
      .query_count = query_count,
      .dst_addr = dst_addr,
      .dst_stride = dst_stride,
      .query_type = query_type,
      .flags = flags,
      .report_count = pool->reports_per_query,
   };

   bool had_batch;
   open_batch(cmd, &had_batch);
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
   panlib_copy_query_result_struct(&precomp_ctx, panlib_1d(query_count),
                                   PANLIB_BARRIER_NONE, push);
   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdCopyQueryPoolResults)(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, VkBuffer dstBuffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(panvk_buffer, dst_buffer, dstBuffer);

#if PAN_ARCH == 9
   /* The results of these pools are CPU data, and so is the copy. Like the
    * indirect arguments and the conditional rendering predicates, the
    * destination is written when the batch is submitted: a barrier between
    * whatever else writes it and this command closes the batch, as the spec
    * requires anyway. Waiting for a query is moot, everything the queue has
    * counted is final. */
   if (panvk_query_pool_is_cpu_counted(pool)) {
      const struct panvk_jm_indirect_fixup fixup = {
         .kind = PANVK_JM_QUERY_COPY,
         .query = {.pool = pool,
                   .first = firstQuery,
                   .count = queryCount,
                   .dst = dst_buffer,
                   .dst_offset = dstOffset,
                   .dst_stride = stride,
                   .flags = flags},
      };

      record_cpu_query_fixup(cmd, &fixup);
      return;
   }
#endif

   /* XXX: Do we really need that barrier when EndQuery already handle it? */
   if ((flags & VK_QUERY_RESULT_WAIT_BIT) && cmd->cur_batch != NULL) {
      close_batch(cmd, true);
   }

   uint64_t dst_addr = panvk_buffer_gpu_ptr(dst_buffer, dstOffset);
   panvk_meta_copy_query_pool_results(cmd, pool, firstQuery, queryCount,
                                      dst_addr, stride, flags);
}
