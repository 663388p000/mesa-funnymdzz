/*
 * Copyright © 2024 Collabora Ltd.
 * Copyright © 2026 NXP
 *
 * Derived from tu_cmd_buffer.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_meta.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_image.h"
#include "panvk_image_view.h"

/* PATCH (UPDATED): seluruh jalur draw grafis (vertex/tiler/fragment) di file
 * ini awalnya ditulis untuk Bifrost (RENDERER_STATE/rsd, dst). Untuk
 * PAN_ARCH >= 9 (lihat #else di akhir file) jalur ini SEKARANG SUDAH
 * diadaptasi: draw non-indirect (CmdDraw/CmdDrawIndexed) dikodekan lewat
 * MALI_JOB_TYPE_MALLOC_VERTEX (IDVS) satu job per draw, disubmit sebagai
 * atom vertex/tiler kbase JM (lihat panvk_vX_gpu_queue.c, DDK "R54P1" --
 * struct base_jd_atom v3/64-byte, tanpa pre_dep antar-atom) -- BUKAN lagi
 * stub kosong. Untuk v9 sekarang juga sudah ada: CmdDrawIndirect* (argumen
 * dibaca balik di CPU saat batch disubmit, lihat struct
 * panvk_jm_indirect_fixup), termasuk firstInstance != 0 (sysval base_instance
 * dan offset atribut per-instance di-patch saat argumen sudah terbaca, lihat
 * record_inst_attrib() dan jm_apply_indirect_draw(); drawIndirectFirstInstance
 * = true di v9) serta multiDrawIndirect / drawIndirectCount. */
#include "panvk_instance.h"
#include "panvk_meta.h"
#include "panvk_priv_bo.h"
#include "panvk_shader.h"

#include "draw_helper.h"
#include "pan_desc.h"
#include "pan_earlyzs.h"
#include "pan_encoder.h"
#include "pan_format.h"
#include "pan_jc.h"
#include "pan_props.h"
#include "pan_shader.h"

#include "vk_format.h"
#include "vk_meta.h"
#include "vk_pipeline_layout.h"

struct panvk_draw_data {
   struct panvk_draw_info info;
   unsigned vertex_range;
   unsigned padded_vertex_count;
#if PAN_ARCH < 9
   struct mali_invocation_packed invocation;
#endif
   struct {
      uint64_t varyings;
      uint64_t attributes;
      uint64_t attribute_bufs;
   } vs;
   struct {
      uint64_t rsd;
      uint64_t varyings;
   } fs;
   uint64_t varying_bufs;
   uint64_t position;
   union {
      uint64_t psiz;
      float line_width;
   };
   uint64_t tls;
   uint64_t fb;
   /* CPU pointer of the VS push-uniform block (v9 indirect draws patch the
    * first_vertex / base_instance sysvals in it when the batch is submitted). */
   void *vs_push_cpu;
   /* Per-instance attribute descriptors of an indirect draw (v9). See
    * struct panvk_jm_inst_attrib. */
   uint32_t inst_attrib_count;
   struct panvk_jm_inst_attrib inst_attribs[MAX_VS_ATTRIBS];
   const struct pan_tiler_context *tiler_ctx;
   uint64_t viewport;
   struct {
      struct pan_ptr vertex_copy_desc;
      struct pan_ptr frag_copy_desc;
      union {
         struct {
            struct pan_ptr vertex;
            struct pan_ptr tiler;
         };
         struct pan_ptr idvs;
      };
   } jobs;
   struct {
      uint64_t attribs;
      uint64_t attrib_bufs;
      uint64_t varying_bufs;
   } indirect_info;
#if PAN_ARCH == 9
   /* fillModeNonSolid: when what is drawn is not what the application
    * recorded (VK_POLYGON_MODE_POINT / _LINE), the draw as recorded. The
    * transform feedback and primitives generated queries count the primitives
    * of that one. */
   const struct panvk_draw_info *query_info;
   /* An indexed draw in VK_POLYGON_MODE_LINE: the job is rewritten when the
    * batch is submitted (PANVK_JM_POLY_DRAW), `poly` says how. */
   bool poly_deferred;
   struct panvk_jm_poly_draw poly;
#endif
};

static bool
is_indirect_draw(const struct panvk_draw_data *draw)
{
   return draw->info.indirect.buffer_dev_addr != 0 ||
          draw->info.index.index_size != 0;
}

#if PAN_ARCH < 9 /* PATCH: guard digeser ke sini, struct+includes di atas jadi unconditional */

static bool
has_depth_att(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_DEPTH_BIT) != 0;
}

static bool
has_stencil_att(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_STENCIL_BIT) != 0;
}

static bool
writes_depth(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_depth_att(cmdbuf) && ds->depth.test_enable &&
          ds->depth.write_enable && ds->depth.compare_op != VK_COMPARE_OP_NEVER;
}

static bool
writes_stencil(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_stencil_att(cmdbuf) && ds->stencil.test_enable &&
          ((ds->stencil.front.write_mask &&
            (ds->stencil.front.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.depth_fail != VK_STENCIL_OP_KEEP)) ||
           (ds->stencil.back.write_mask &&
            (ds->stencil.back.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.depth_fail != VK_STENCIL_OP_KEEP)));
}

static bool
ds_test_always_passes(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   if (!has_depth_att(cmdbuf))
      return true;

   if (ds->depth.test_enable && ds->depth.compare_op != VK_COMPARE_OP_ALWAYS)
      return false;

   if (ds->stencil.test_enable &&
       (ds->stencil.front.op.compare != VK_COMPARE_OP_ALWAYS ||
        ds->stencil.back.op.compare != VK_COMPARE_OP_ALWAYS))
      return false;

   return true;
}

static inline enum mali_func
translate_compare_func(VkCompareOp comp)
{
   STATIC_ASSERT(VK_COMPARE_OP_NEVER == (VkCompareOp)MALI_FUNC_NEVER);
   STATIC_ASSERT(VK_COMPARE_OP_LESS == (VkCompareOp)MALI_FUNC_LESS);
   STATIC_ASSERT(VK_COMPARE_OP_EQUAL == (VkCompareOp)MALI_FUNC_EQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_LESS_OR_EQUAL == (VkCompareOp)MALI_FUNC_LEQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_GREATER == (VkCompareOp)MALI_FUNC_GREATER);
   STATIC_ASSERT(VK_COMPARE_OP_NOT_EQUAL == (VkCompareOp)MALI_FUNC_NOT_EQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_GREATER_OR_EQUAL ==
                 (VkCompareOp)MALI_FUNC_GEQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_ALWAYS == (VkCompareOp)MALI_FUNC_ALWAYS);

   return (enum mali_func)comp;
}

static enum mali_stencil_op
translate_stencil_op(VkStencilOp in)
{
   switch (in) {
   case VK_STENCIL_OP_KEEP:
      return MALI_STENCIL_OP_KEEP;
   case VK_STENCIL_OP_ZERO:
      return MALI_STENCIL_OP_ZERO;
   case VK_STENCIL_OP_REPLACE:
      return MALI_STENCIL_OP_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_INCR_SAT;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_DECR_SAT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:
      return MALI_STENCIL_OP_INCR_WRAP;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:
      return MALI_STENCIL_OP_DECR_WRAP;
   case VK_STENCIL_OP_INVERT:
      return MALI_STENCIL_OP_INVERT;
   default:
      UNREACHABLE("Invalid stencil op");
   }
}

static VkResult
panvk_draw_prepare_fs_rsd(struct panvk_cmd_buffer *cmdbuf,
                          struct panvk_draw_data *draw)
{
   bool dirty = dyn_gfx_state_dirty(cmdbuf, RS_RASTERIZER_DISCARD_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLAMP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLIP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_BIAS_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_BIAS_FACTORS) ||
                dyn_gfx_state_dirty(cmdbuf, RS_LINE_MODE) ||
                /* line mode needs primitive topology */
                dyn_gfx_state_dirty(cmdbuf, IA_PRIMITIVE_TOPOLOGY) ||
                dyn_gfx_state_dirty(cmdbuf, CB_LOGIC_OP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, CB_LOGIC_OP) ||
                dyn_gfx_state_dirty(cmdbuf, CB_ATTACHMENT_COUNT) ||
                dyn_gfx_state_dirty(cmdbuf, CB_COLOR_WRITE_ENABLES) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_ENABLES) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_EQUATIONS) ||
                dyn_gfx_state_dirty(cmdbuf, CB_WRITE_MASKS) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_CONSTANTS) ||
                dyn_gfx_state_dirty(cmdbuf, COLOR_ATTACHMENT_MAP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_TEST_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_WRITE_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_COMPARE_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_COMPARE_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_TEST_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_COMPARE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_WRITE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_REFERENCE) ||
                dyn_gfx_state_dirty(cmdbuf, MS_RASTERIZATION_SAMPLES) ||
                dyn_gfx_state_dirty(cmdbuf, MS_SAMPLE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, MS_ALPHA_TO_COVERAGE_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, MS_ALPHA_TO_ONE_ENABLE) ||
                gfx_state_dirty(cmdbuf, FS) || gfx_state_dirty(cmdbuf, OQ) ||
                gfx_state_dirty(cmdbuf, RENDER_STATE);

   if (!dirty) {
      draw->fs.rsd = cmdbuf->state.gfx.fs.rsd;
      return VK_SUCCESS;
   }

   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_rasterization_state *rs = &dyns->rs;
   const struct vk_depth_stencil_state *ds = &dyns->ds;
   const struct vk_input_assembly_state *ia = &dyns->ia;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct pan_shader_info *fs_info = fs ? &fs->info : NULL;
   uint32_t bd_count = cmdbuf->state.gfx.render.fb.layout.rt_count;
   bool test_s = has_stencil_att(cmdbuf) && ds->stencil.test_enable;
   bool test_z = has_depth_att(cmdbuf) && ds->depth.test_enable;
   bool writes_z = writes_depth(cmdbuf);
   bool writes_s = writes_stencil(cmdbuf);

   bool msaa = dyns->ms.rasterization_samples > 1;
   if ((ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
        ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP) &&
       rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM) {
      /* we need to disable MSAA when rendering bresenham lines.
       *
       * From the Vulkan spec:
       *   "When Bresenham lines are being rasterized, sample locations may
       *    all be treated as being at the pixel center (this may affect
       *    attribute and depth interpolation).""
       */
      msaa = false;
   }

   struct pan_ptr ptr = panvk_cmd_alloc_desc_aggregate(
      cmdbuf, PAN_DESC(RENDERER_STATE), PAN_DESC_ARRAY(bd_count, BLEND));
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct mali_renderer_state_packed *rsd = ptr.cpu;
   struct mali_blend_packed *bds = ptr.cpu + pan_size(RENDERER_STATE);
   struct panvk_blend_info *binfo = &cmdbuf->state.gfx.cb.info;

   uint64_t fs_code = panvk_shader_variant_get_dev_addr(fs);

   if (fs_info != NULL) {
      panvk_per_arch(blend_emit_descs)(cmdbuf, bds);
   } else {
      for (unsigned i = 0; i < bd_count; i++) {
         pan_pack(&bds[i], BLEND, cfg) {
            cfg.enable = false;
            cfg.internal.mode = MALI_BLEND_MODE_OFF;
         }
      }
   }

   pan_pack(rsd, RENDERER_STATE, cfg) {
      bool alpha_to_coverage = dyns->ms.alpha_to_coverage_enable;

      if (fs) {
         pan_shader_prepare_rsd(fs_info, fs_code, &cfg);

         uint8_t rt_mask = cmdbuf->state.gfx.render.bound_attachments &
                           MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;
         uint8_t rt_written = color_attachment_written_mask(
            fs, &cmdbuf->vk.dynamic_graphics_state.cal);
         uint8_t rt_read = color_attachment_read_mask(fs, &dyns->ial, rt_mask);
         enum pan_earlyzs_zs_tilebuf_read zs_read =
            (z_attachment_read(fs, &dyns->ial) ||
             s_attachment_read(fs, &dyns->ial))
               ? PAN_EARLYZS_ZS_TILEBUF_READ_NO_OPT
               : PAN_EARLYZS_ZS_TILEBUF_NOT_READ;

         cfg.properties.allow_forward_pixel_to_kill =
            fs_info->fs.can_fpk && !(rt_mask & ~rt_written) &&
            !(rt_read & rt_written) && !alpha_to_coverage &&
            !binfo->any_dest_read;

         bool writes_zs = writes_z || writes_s;
         bool zs_always_passes = ds_test_always_passes(cmdbuf);
         bool oq = cmdbuf->state.gfx.occlusion_query.mode !=
                   MALI_OCCLUSION_MODE_DISABLED;

         struct pan_earlyzs_state earlyzs =
            pan_earlyzs_get(fs->fs.earlyzs_lut, writes_zs || oq,
                            alpha_to_coverage, zs_always_passes, zs_read);

         /* early ZS check for FPK is performed by HW on v7+ */
         cfg.properties.allow_forward_pixel_to_be_killed =
            !fs->info.writes_global &&
            ((PAN_ARCH > 6) || earlyzs.kill != MALI_PIXEL_KILL_FORCE_LATE);

         cfg.properties.pixel_kill_operation = earlyzs.kill;
         cfg.properties.zs_update_operation = earlyzs.update;
         cfg.multisample_misc.evaluate_per_sample =
            (fs->info.fs.sample_shading && dyns->ms.rasterization_samples > 1);
      } else {
         cfg.properties.depth_source = MALI_DEPTH_SOURCE_FIXED_FUNCTION;
         cfg.properties.allow_forward_pixel_to_kill = true;
         cfg.properties.allow_forward_pixel_to_be_killed = true;
         cfg.properties.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;
      }

      cfg.multisample_misc.multisample_enable = msaa;
      cfg.multisample_misc.sample_mask = dyns->ms.sample_mask;

      cfg.multisample_misc.depth_function =
         test_z ? translate_compare_func(ds->depth.compare_op)
                : MALI_FUNC_ALWAYS;

      cfg.multisample_misc.depth_write_mask = writes_z;
      cfg.multisample_misc.fixed_function_near_discard =
      cfg.multisample_misc.fixed_function_far_discard =
         vk_rasterization_state_depth_clip_enable(rs);
      cfg.multisample_misc.fixed_function_depth_range_fixed =
         !rs->depth_clamp_enable;
      cfg.multisample_misc.shader_depth_range_fixed = true;

      cfg.stencil_mask_misc.stencil_enable = test_s;
      cfg.stencil_mask_misc.alpha_to_coverage = alpha_to_coverage;
      cfg.stencil_mask_misc.alpha_test_compare_function = MALI_FUNC_ALWAYS;
      cfg.stencil_mask_misc.front_facing_depth_bias = rs->depth_bias.enable;
      cfg.stencil_mask_misc.back_facing_depth_bias = rs->depth_bias.enable;

      if (rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM)
         cfg.stencil_mask_misc.aligned_line_ends = true;

      cfg.depth_units = rs->depth_bias.constant_factor;
      cfg.depth_factor = rs->depth_bias.slope_factor;
      cfg.depth_bias_clamp = rs->depth_bias.clamp;

      cfg.stencil_front.mask = ds->stencil.front.compare_mask;
      cfg.stencil_back.mask = ds->stencil.back.compare_mask;

      cfg.stencil_mask_misc.stencil_mask_front = ds->stencil.front.write_mask;
      cfg.stencil_mask_misc.stencil_mask_back = ds->stencil.back.write_mask;

      cfg.stencil_front.reference_value = ds->stencil.front.reference;
      cfg.stencil_back.reference_value = ds->stencil.back.reference;

      if (test_s) {
         cfg.stencil_front.compare_function =
            translate_compare_func(ds->stencil.front.op.compare);
         cfg.stencil_front.stencil_fail =
            translate_stencil_op(ds->stencil.front.op.fail);
         cfg.stencil_front.depth_fail =
            translate_stencil_op(ds->stencil.front.op.depth_fail);
         cfg.stencil_front.depth_pass =
            translate_stencil_op(ds->stencil.front.op.pass);
         cfg.stencil_back.compare_function =
            translate_compare_func(ds->stencil.back.op.compare);
         cfg.stencil_back.stencil_fail =
            translate_stencil_op(ds->stencil.back.op.fail);
         cfg.stencil_back.depth_fail =
            translate_stencil_op(ds->stencil.back.op.depth_fail);
         cfg.stencil_back.depth_pass =
            translate_stencil_op(ds->stencil.back.op.pass);
      }
   }

   cmdbuf->state.gfx.fs.rsd = ptr.gpu;
   draw->fs.rsd = cmdbuf->state.gfx.fs.rsd;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_tiler_context(struct panvk_cmd_buffer *cmdbuf,
                                 struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   VkResult result =
      panvk_per_arch(cmd_prepare_tiler_context)(cmdbuf, draw->info.layer_id);
   if (result != VK_SUCCESS)
      return result;

   draw->tiler_ctx = &batch->tiler.ctx;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_varyings(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_link *link = &cmdbuf->state.gfx.link;
   struct pan_ptr bufs = panvk_cmd_alloc_desc_array(
      cmdbuf, PANVK_VARY_BUF_MAX + 1, ATTRIBUTE_BUFFER);
   if (!bufs.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct mali_attribute_buffer_packed *buf_descs = bufs.cpu;
   const struct vk_input_assembly_state *ia =
      &cmdbuf->vk.dynamic_graphics_state.ia;
   bool writes_point_size =
      vs->info.vs.writes_point_size &&
      ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   uint64_t psiz_buf = 0;

   if (is_indirect_draw(draw) &&
       !cmdbuf->state.gfx.vs.indirect_varying_bufs_infos) {
      struct pan_ptr bufs_info_storage = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, sizeof(struct libpan_draw_helper_varying_buf_info), 8);

      if (!bufs_info_storage.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      cmdbuf->state.gfx.vs.indirect_varying_bufs_infos = bufs_info_storage.gpu;

      struct libpan_draw_helper_varying_buf_info *vary_bufs_info =
         bufs_info_storage.cpu;
      vary_bufs_info->address = dev->indirect_varying_buffer->addr.dev;
      vary_bufs_info->size = PANVK_JM_MAX_PER_VTX_ATTRIBUTES_INDIRECT_SIZE *
                             PANVK_JM_MAX_VERTICES_INDIRECT;
      vary_bufs_info->offset = 0;
   }

   for (unsigned i = 0; i < PANVK_VARY_BUF_MAX; i++) {
      uint32_t buf_size;
      uint64_t buf_addr;
      if (is_indirect_draw(draw)) {
         buf_addr = dev->indirect_varying_buffer->addr.dev;
         buf_size = 0;
      } else {
         buf_size = draw->padded_vertex_count * draw->info.instance.count *
                    link->buf_strides[i];
         buf_addr =
            buf_size
               ? panvk_cmd_alloc_dev_mem(cmdbuf, varying, buf_size, 64).gpu
               : 0;

         if (buf_size && !buf_addr)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }

      pan_pack(&buf_descs[i], ATTRIBUTE_BUFFER, cfg) {
         cfg.stride = link->buf_strides[i];
         cfg.size = buf_size;
         cfg.pointer = buf_addr;
      }

      if (i == PANVK_VARY_BUF_POSITION)
         draw->position = buf_addr;

      if (i == PANVK_VARY_BUF_PSIZ)
         psiz_buf = buf_addr;
   }

   /* We need an empty entry to stop prefetching on Bifrost */
   memset(bufs.cpu + (pan_size(ATTRIBUTE_BUFFER) * PANVK_VARY_BUF_MAX), 0,
          pan_size(ATTRIBUTE_BUFFER));

   if (writes_point_size)
      draw->psiz = psiz_buf;
   else if (ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
            ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP)
      draw->line_width = cmdbuf->vk.dynamic_graphics_state.rs.line.width;
   else
      draw->line_width = 1.0f;

   draw->varying_bufs = bufs.gpu;
   draw->indirect_info.varying_bufs =
      cmdbuf->state.gfx.vs.indirect_varying_bufs_infos;
   draw->vs.varyings = panvk_priv_mem_dev_addr(link->vs.attribs);
   draw->fs.varyings = panvk_priv_mem_dev_addr(link->fs.attribs);
   return VK_SUCCESS;
}

static void
panvk_draw_emit_attrib_buf(
   const struct panvk_draw_data *draw,
   const struct vk_vertex_binding_state *buf_info, uint32_t stride,
   const struct panvk_attrib_buf *buf,
   struct mali_attribute_buffer_packed *desc,
   struct libpan_draw_helper_attrib_buf_info *helper_buf_info)
{
   uint64_t addr = buf->address & ~63ULL;
   unsigned size = buf->size + (buf->address & 63);
   unsigned divisor = draw->padded_vertex_count * buf_info->divisor;
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   struct mali_attribute_buffer_packed *buf_ext = &desc[1];

   /* In case of indirect draw, the descriptor will be patched at runtime */
   if (helper_buf_info != NULL) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.pointer = addr;
         cfg.size = size;
      }

      helper_buf_info->divisor = buf_info->divisor;
      helper_buf_info->stride = stride;
      helper_buf_info->per_instance = per_instance;
   } else if (draw->info.instance.count <= 1) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = per_instance ? 0 : stride;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (!per_instance) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_MODULUS;
         cfg.divisor = draw->padded_vertex_count;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (!divisor) {
      /* instance_divisor == 0 means all instances share the same value.
       * Make it a 1D array with a zero stride.
       */
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = 0;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (util_is_power_of_two_or_zero(divisor)) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
         cfg.divisor_r = __builtin_ctz(divisor);
      }
   } else {
      unsigned divisor_r = 0, divisor_e = 0;
      unsigned divisor_d =
         pan_compute_npot_divisor(divisor, &divisor_r, &divisor_e);
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
         cfg.divisor_r = divisor_r;
         cfg.divisor_e = divisor_e;
      }

      pan_cast_and_pack(buf_ext, ATTRIBUTE_BUFFER_CONTINUATION_NPOT, cfg) {
         cfg.divisor_numerator = divisor_d;
         cfg.divisor = buf_info->divisor;
      }

      buf_ext = NULL;
   }

   /* If the buffer extension wasn't used, memset(0) */
   if (buf_ext)
      memset(buf_ext, 0, pan_size(ATTRIBUTE_BUFFER));
}

static void
panvk_draw_emit_attrib(const struct panvk_draw_data *draw,
                       const struct vk_vertex_attribute_state *attrib_info,
                       const struct vk_vertex_binding_state *buf_info,
                       const struct panvk_attrib_buf *buf,
                       struct mali_attribute_packed *desc,
                       struct libpan_draw_helper_attrib_info *helper_attrib_info)
{
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   enum pipe_format f = vk_format_to_pipe_format(attrib_info->format);
   unsigned buf_idx = attrib_info->binding;

   pan_pack(desc, ATTRIBUTE, cfg) {
      cfg.buffer_index = buf_idx * 2;
      cfg.offset_enable = true;
      cfg.format = GENX(pan_format_from_pipe_format)(f)->hw;

      uint32_t offset = attrib_info->offset + (buf->address & 63);

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (helper_attrib_info != NULL) {
         helper_attrib_info->base_offset = offset;
         helper_attrib_info->stride = per_instance ? buf_info->stride : 0;
      } else {
         cfg.offset = offset;
         if (per_instance)
            cfg.offset += draw->info.instance.base * buf_info->stride;
      }
   }
}

static VkResult
panvk_draw_prepare_vs_attribs(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   const struct panvk_shader *vs = cmdbuf->state.gfx.vs.shader;
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   unsigned num_imgs = vs->desc_info.others.count[PANVK_BIFROST_DESC_TABLE_IMG];
   unsigned num_vs_attribs = util_last_bit(vi->attributes_valid);
   unsigned num_vbs = util_last_bit(vi->bindings_valid);
   unsigned attrib_count =
      num_imgs ? MAX_VS_ATTRIBS + num_imgs : num_vs_attribs;
   bool dirty =
      dyn_gfx_state_dirty(cmdbuf, VI) ||
      dyn_gfx_state_dirty(cmdbuf, VI_BINDINGS_VALID) ||
      dyn_gfx_state_dirty(cmdbuf, VI_BINDING_STRIDES) ||
      gfx_state_dirty(cmdbuf, VB) || gfx_state_dirty(cmdbuf, DESC_STATE) ||
      is_indirect_draw(draw) != cmdbuf->state.gfx.vs.previous_draw_was_indirect;

   if (!dirty)
      return VK_SUCCESS;

   unsigned attrib_buf_count = (num_vbs + num_imgs) * 2;
   struct pan_ptr bufs = panvk_cmd_alloc_desc_array(
      cmdbuf, attrib_buf_count + 1, ATTRIBUTE_BUFFER);
   struct mali_attribute_buffer_packed *attrib_buf_descs = bufs.cpu;
   struct pan_ptr attribs =
      panvk_cmd_alloc_desc_array(cmdbuf, attrib_count, ATTRIBUTE);
   struct mali_attribute_packed *attrib_descs = attribs.cpu;

   if (!bufs.gpu || (attrib_count && !attribs.gpu))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct libpan_draw_helper_attrib_buf_info *bufs_infos = NULL;
   struct libpan_draw_helper_attrib_info *attribs_infos = NULL;

   if (is_indirect_draw(draw)) {
      struct pan_ptr bufs_infos_storage = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         num_vbs * sizeof(struct libpan_draw_helper_attrib_buf_info), 8);
      struct pan_ptr attribs_infos_storage = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         num_vs_attribs * sizeof(struct libpan_draw_helper_attrib_info), 8);

      if (!bufs_infos_storage.gpu ||
          (num_vs_attribs && !attribs_infos_storage.gpu))
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      cmdbuf->state.gfx.vs.indirect_attrib_bufs_infos = bufs_infos_storage.gpu;
      cmdbuf->state.gfx.vs.indirect_attribs_infos = attribs_infos_storage.gpu;
      bufs_infos = bufs_infos_storage.cpu;
      attribs_infos = attribs_infos_storage.cpu;
   }

   for (unsigned i = 0; i < num_vbs; i++) {
      if (vi->bindings_valid & BITFIELD_BIT(i)) {
         struct libpan_draw_helper_attrib_buf_info *helper_buf_info =
            bufs_infos ? &bufs_infos[i] : NULL;
         panvk_draw_emit_attrib_buf(draw, &vi->bindings[i],
                                    dyns->vi_binding_strides[i],
                                    &cmdbuf->state.gfx.vb.bufs[i],
                                    &attrib_buf_descs[i * 2], helper_buf_info);
      } else {
         memset(&attrib_buf_descs[i * 2], 0, sizeof(*attrib_buf_descs) * 2);
      }
   }

   for (unsigned i = 0; i < num_vs_attribs; i++) {
      if (vi->attributes_valid & BITFIELD_BIT(i)) {
         unsigned buf_idx = vi->attributes[i].binding;
         struct libpan_draw_helper_attrib_info *helper_attrib_info =
            attribs_infos ? &attribs_infos[i] : NULL;
         panvk_draw_emit_attrib(draw, &vi->attributes[i],
                                &vi->bindings[buf_idx],
                                &cmdbuf->state.gfx.vb.bufs[buf_idx],
                                &attrib_descs[i], helper_attrib_info);
      } else {
         memset(&attrib_descs[i], 0, sizeof(attrib_descs[0]));
      }
   }

   /* A NULL entry is needed to stop prefecting on Bifrost */
   memset(bufs.cpu + (pan_size(ATTRIBUTE_BUFFER) * attrib_buf_count), 0,
          pan_size(ATTRIBUTE_BUFFER));

   cmdbuf->state.gfx.vs.attrib_bufs = bufs.gpu;
   cmdbuf->state.gfx.vs.attribs = attribs.gpu;

   if (num_imgs) {
      cmdbuf->state.gfx.vs.desc.img_attrib_table =
         attribs.gpu + (MAX_VS_ATTRIBS * pan_size(ATTRIBUTE));
      cmdbuf->state.gfx.vs.desc.tables[PANVK_BIFROST_DESC_TABLE_IMG] =
         bufs.gpu + (num_vbs * pan_size(ATTRIBUTE_BUFFER) * 2);
   }

   return VK_SUCCESS;
}

static void
panvk_draw_prepare_attributes(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   panvk_draw_prepare_vs_attribs(cmdbuf, draw);
   draw->vs.attributes = cmdbuf->state.gfx.vs.attribs;
   draw->vs.attribute_bufs = cmdbuf->state.gfx.vs.attrib_bufs;
   draw->indirect_info.attribs = cmdbuf->state.gfx.vs.indirect_attribs_infos;
   draw->indirect_info.attrib_bufs =
      cmdbuf->state.gfx.vs.indirect_attrib_bufs_infos;
}

static void
panvk_emit_viewport(struct panvk_cmd_buffer *cmdbuf,
                    struct mali_viewport_packed *vpd)
{
   const struct vk_viewport_state *vp = &cmdbuf->vk.dynamic_graphics_state.vp;

   if (vp->viewport_count < 1)
      return;

   const VkViewport *viewport = &vp->viewports[0];
   const VkRect2D *scissor = &vp->scissors[0];
   float minz, maxz;
   panvk_depth_range(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state.vp,
                     &minz, &maxz);

   /* The spec says "width must be greater than 0.0" */
   assert(viewport->width >= 0);
   int minx = (int)viewport->x;
   int maxx = (int)(viewport->x + viewport->width);

   /* Viewport height can be negative */
   int miny = MIN2((int)viewport->y, (int)(viewport->y + viewport->height));
   int maxy = MAX2((int)viewport->y, (int)(viewport->y + viewport->height));

   assert(scissor->offset.x >= 0 && scissor->offset.y >= 0);
   minx = MAX2(scissor->offset.x, minx);
   miny = MAX2(scissor->offset.y, miny);
   maxx = MIN2(scissor->offset.x + scissor->extent.width, maxx);
   maxy = MIN2(scissor->offset.y + scissor->extent.height, maxy);

   /* Make sure we don't end up with a max < min when width/height is 0 */
   maxx = maxx > minx ? maxx - 1 : maxx;
   maxy = maxy > miny ? maxy - 1 : maxy;

   /* Clamp viewport scissor to valid range */
   minx = CLAMP(minx, 0, UINT16_MAX);
   maxx = CLAMP(maxx, 0, UINT16_MAX);
   miny = CLAMP(miny, 0, UINT16_MAX);
   maxy = CLAMP(maxy, 0, UINT16_MAX);

   pan_pack(vpd, VIEWPORT, cfg) {
      cfg.scissor_minimum_x = minx;
      cfg.scissor_minimum_y = miny;
      cfg.scissor_maximum_x = maxx;
      cfg.scissor_maximum_y = maxy;
      cfg.minimum_z = minz;
      cfg.maximum_z = maxz;
   }
}

static VkResult
panvk_draw_prepare_viewport(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   /* When rasterizerDiscardEnable is active, it is allowed to have viewport and
    * scissor disabled.
    * As a result, we define an empty one.
    */
   if (!cmdbuf->state.gfx.vpd || dyn_gfx_state_dirty(cmdbuf, VP_VIEWPORTS) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
       dyn_gfx_state_dirty(cmdbuf, VP_SCISSORS) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLIP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLAMP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLAMP_RANGE)) {
      struct pan_ptr vp = panvk_cmd_alloc_desc(cmdbuf, VIEWPORT);
      if (!vp.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      panvk_emit_viewport(cmdbuf, vp.cpu);
      cmdbuf->state.gfx.vpd = vp.gpu;
   }

   draw->viewport = cmdbuf->state.gfx.vpd;
   return VK_SUCCESS;
}

static void
panvk_emit_vertex_dcd(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_draw_data *draw,
                      struct mali_draw_packed *dcd)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_desc_state *vs_desc_state =
      &cmdbuf->state.gfx.vs.desc;

   pan_pack(dcd, DRAW, cfg) {
      cfg.state = panvk_priv_mem_dev_addr(vs->rsd);
      cfg.attributes = draw->vs.attributes;
      cfg.attribute_buffers = draw->vs.attribute_bufs;
      cfg.varyings = draw->vs.varyings;
      cfg.varying_buffers = draw->varying_bufs;
      cfg.thread_storage = draw->tls;

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (!is_indirect_draw(draw)) {
         cfg.offset_start = draw->info.vertex.raw_offset;
         cfg.instance_size =
            draw->info.instance.count > 1 ? draw->padded_vertex_count : 1;
      }

      cfg.uniform_buffers = vs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = cmdbuf->state.gfx.vs.push_uniforms;
      cfg.textures = vs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = vs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];
   }
}

static VkResult
panvk_draw_prepare_vertex_job(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, COMPUTE_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.vertex = ptr;

   memcpy(pan_section_ptr(ptr.cpu, COMPUTE_JOB, INVOCATION), &draw->invocation,
          pan_size(INVOCATION));

   pan_section_pack(ptr.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = 5;
   }

   panvk_emit_vertex_dcd(cmdbuf, draw,
                         pan_section_ptr(ptr.cpu, COMPUTE_JOB, DRAW));
   return VK_SUCCESS;
}

static enum mali_draw_mode
translate_prim(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return MALI_DRAW_MODE_POINTS;
   case MESA_PRIM_LINES:
      return MALI_DRAW_MODE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return MALI_DRAW_MODE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return MALI_DRAW_MODE_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return MALI_DRAW_MODE_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return MALI_DRAW_MODE_TRIANGLE_FAN;
#if PAN_ARCH >= 9
   case MESA_PRIM_LINES_ADJACENCY:
      return MALI_DRAW_MODE_LINES_ADJACENCY;
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_LINE_STRIP_ADJACENCY;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLES_ADJACENCY;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLE_STRIP_ADJACENCY;
#endif
   default:
      UNREACHABLE("Invalid primitive type");
   }
}

static void
panvk_emit_tiler_primitive(struct panvk_cmd_buffer *cmdbuf,
                           const struct panvk_draw_data *draw,
                           struct mali_primitive_packed *prim)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_input_assembly_state *ia = &dyns->ia;
   const struct vk_rasterization_state *rs = &dyns->rs;
   bool writes_point_size =
      vs->info.vs.writes_point_size &&
      ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   bool secondary_shader = vs->info.vs.secondary_enable && fs != NULL;
   assert(!(vs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID));
   bool fs_reads_primitive_id = fs ? fs->info.fs.reads_primitive_id : false;

   pan_pack(prim, PRIMITIVE, cfg) {
      cfg.draw_mode = translate_prim(draw->info.prim);
      if (writes_point_size)
         cfg.point_size_array_format = MALI_POINT_SIZE_ARRAY_FORMAT_FP16;
      cfg.primitive_index_enable = fs_reads_primitive_id;
      cfg.primitive_index_writeback = fs_reads_primitive_id;

      cfg.first_provoking_vertex =
         cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO;

      if (draw->info.index.restart_enable)
         cfg.primitive_restart = MALI_PRIMITIVE_RESTART_IMPLICIT;
      cfg.job_task_split = 6;

      if (draw->info.index.index_size) {
         switch (draw->info.index.index_size) {
         case 4:
            cfg.index_type = MALI_INDEX_TYPE_UINT32;
            break;
         case 2:
            cfg.index_type = MALI_INDEX_TYPE_UINT16;
            break;
         case 1:
            cfg.index_type = MALI_INDEX_TYPE_UINT8;
            break;
         default:
            UNREACHABLE("Invalid index size");
         }
      }

      /* In case of indirect draw, the descriptor will be patched at runtime */
      cfg.index_count = is_indirect_draw(draw) ? 1 : draw->info.vertex.count;

      cfg.low_depth_cull = cfg.high_depth_cull =
         vk_rasterization_state_depth_clip_enable(rs);

      cfg.secondary_shader = secondary_shader;
   }
}

static void
panvk_emit_tiler_primitive_size(struct panvk_cmd_buffer *cmdbuf,
                                const struct panvk_draw_data *draw,
                                struct mali_primitive_size_packed *primsz)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const bool writes_point_size =
      vs->info.vs.writes_point_size && draw->info.prim == MESA_PRIM_POINTS;

   pan_pack(primsz, PRIMITIVE_SIZE, cfg) {
      if (writes_point_size) {
         cfg.size_array = draw->psiz;
      } else {
         cfg.fixed_sized = draw->line_width;
      }
   }
}

static void
panvk_emit_tiler_dcd(struct panvk_cmd_buffer *cmdbuf,
                     const struct panvk_draw_data *draw,
                     struct mali_draw_packed *dcd)
{
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;

   enum mesa_prim reduced_prim = u_reduced_prim(draw->info.prim);
   const bool non_polygon = reduced_prim != MESA_PRIM_TRIANGLES;

   pan_pack(dcd, DRAW, cfg) {
      cfg.front_face_ccw = rs->front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      cfg.cull_front_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
      cfg.cull_back_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_BACK_BIT) != 0;

      cfg.position = draw->position;
      cfg.state = draw->fs.rsd;
      cfg.attributes = fs_desc_state->img_attrib_table;
      cfg.attribute_buffers =
         fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_IMG];
      cfg.viewport = draw->viewport;
      cfg.varyings = draw->fs.varyings;
      cfg.varying_buffers = cfg.varyings ? draw->varying_bufs : 0;
      cfg.thread_storage = draw->tls;

      /* For all primitives but lines DRAW.flat_shading_vertex must
       * be set to 0 and the provoking vertex is selected with the
       * PRIMITIVE.first_provoking_vertex field.
       */
      if (reduced_prim == MESA_PRIM_LINES)
         cfg.flat_shading_vertex = true;

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (!is_indirect_draw(draw)) {
         cfg.offset_start = draw->info.vertex.raw_offset;
         cfg.instance_size =
            draw->info.instance.count > 1 ? draw->padded_vertex_count : 1;
         uint32_t primitives_per_instance =
            DIV_ROUND_UP(draw->padded_vertex_count,
                         mesa_vertices_per_prim(draw->info.prim));
         /* instance_primitive_size has the same restrictions as
          * padded_vertex_count, so we can use pan_padded_vertex_count here. */
         cfg.instance_primitive_size =
            pan_padded_vertex_count(primitives_per_instance);
      }

      cfg.uniform_buffers = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = cmdbuf->state.gfx.fs.push_uniforms;
      cfg.textures = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];

      cfg.occlusion_query = cmdbuf->state.gfx.occlusion_query.mode;
      cfg.occlusion = cmdbuf->state.gfx.occlusion_query.ptr;
#if PAN_ARCH == 9
      cfg.scissor_to_bounding_box = true;
#endif
   }
}

static void
set_provoking_vertex_mode(struct panvk_cmd_buffer *cmdbuf,
                          enum u_tristate first_provoking_vertex)
{
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;

   if (first_provoking_vertex != U_TRISTATE_UNSET) {
      /* If this is not the first draw, first_provoking_vertex should match
       * the one from the previous draws. Unfortunately, we can't check it
       * when the render pass is inherited. */
      assert(state->render.first_provoking_vertex == U_TRISTATE_UNSET ||
             state->render.first_provoking_vertex == first_provoking_vertex);
      state->render.first_provoking_vertex = first_provoking_vertex;
   }

   /* Once we emit the first FBDs/TDs, we need to commit to a state. If we
    * choose the wrong one, we will fail the assert when the next application
    * draw happens (with a different state). Use PROVOKING_VERTEX_MODE_FIRST
    * because it's the vulkan default, and so likely to be right more often.
    *
    * TODO: handle this case better */
   if (state->render.first_provoking_vertex == U_TRISTATE_UNSET)
      state->render.first_provoking_vertex = U_TRISTATE_YES;
}

static VkResult
panvk_draw_prepare_tiler_job(struct panvk_cmd_buffer *cmdbuf,
                             struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr;

   if (cmdbuf->state.gfx.fs.required) {
      const struct panvk_shader_desc_info *fs_desc_info =
         &cmdbuf->state.gfx.fs.shader->desc_info;
      struct panvk_shader_desc_state *fs_desc_state =
         &cmdbuf->state.gfx.fs.desc;
      VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
         cmdbuf, fs_desc_info, &cmdbuf->state.gfx.desc_state,
         fs_desc_state, 0, &ptr);
      if (result != VK_SUCCESS)
         return result;
   }

   if (ptr.cpu)
      util_dynarray_append(&batch->jobs, ptr.cpu);

   draw->jobs.frag_copy_desc = ptr;

   ptr = panvk_cmd_alloc_desc(cmdbuf, TILER_JOB);
   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.tiler = ptr;

   memcpy(pan_section_ptr(ptr.cpu, TILER_JOB, INVOCATION), &draw->invocation,
          pan_size(INVOCATION));

   panvk_emit_tiler_primitive(cmdbuf, draw,
                              pan_section_ptr(ptr.cpu, TILER_JOB, PRIMITIVE));

   panvk_emit_tiler_primitive_size(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, TILER_JOB, PRIMITIVE_SIZE));

   panvk_emit_tiler_dcd(cmdbuf, draw,
                        pan_section_ptr(ptr.cpu, TILER_JOB, DRAW));

   pan_section_pack(ptr.cpu, TILER_JOB, TILER, cfg) {
      cfg.address = PAN_ARCH >= 9 ? draw->tiler_ctx->valhall.desc
                                  : draw->tiler_ctx->bifrost.desc;
   }

   pan_section_pack(ptr.cpu, TILER_JOB, PADDING, padding)
      ;

   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_idvs_job(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, INDEXED_VERTEX_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.idvs = ptr;

   memcpy(pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, INVOCATION),
          &draw->invocation, pan_size(INVOCATION));

   panvk_emit_tiler_primitive(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, PRIMITIVE));

   panvk_emit_tiler_primitive_size(
      cmdbuf, draw,
      pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, PRIMITIVE_SIZE));

   pan_section_pack(ptr.cpu, INDEXED_VERTEX_JOB, TILER, cfg) {
      cfg.address = PAN_ARCH >= 9 ? draw->tiler_ctx->valhall.desc
                                  : draw->tiler_ctx->bifrost.desc;
   }

   pan_section_pack(ptr.cpu, INDEXED_VERTEX_JOB, PADDING, _) {
   }

   panvk_emit_tiler_dcd(
      cmdbuf, draw,
      pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, FRAGMENT_DRAW));

   panvk_emit_vertex_dcd(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, VERTEX_DRAW));
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_vs_copy_desc_job(struct panvk_cmd_buffer *cmdbuf,
                                    struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   const struct panvk_shader_desc_state *vs_desc_state =
      &cmdbuf->state.gfx.vs.desc;
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;
   unsigned num_vbs = util_last_bit(vi->bindings_valid);
   struct pan_ptr ptr;

   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, vs_desc_info, &cmdbuf->state.gfx.desc_state, vs_desc_state,
      num_vbs * pan_size(ATTRIBUTE_BUFFER) * 2, &ptr);
   if (result != VK_SUCCESS)
      return result;

   if (ptr.cpu) {
      util_dynarray_append(&batch->jobs, ptr.cpu);
   }

   draw->jobs.vertex_copy_desc = ptr;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_fs_copy_desc_job(struct panvk_cmd_buffer *cmdbuf,
                                    struct panvk_draw_data *draw)
{
   const struct panvk_shader_desc_info *fs_desc_info =
      &cmdbuf->state.gfx.fs.shader->desc_info;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr;

   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, fs_desc_info, &cmdbuf->state.gfx.desc_state,
      fs_desc_state, 0, &ptr);
   if (result != VK_SUCCESS)
      return result;

   if (ptr.cpu) {
      util_dynarray_append(&batch->jobs, ptr.cpu);
   }

   draw->jobs.frag_copy_desc = ptr;
   return VK_SUCCESS;
}

static VkResult
panvk_cmd_prepare_draw_link_shaders(struct panvk_cmd_buffer *cmd)
{
   struct panvk_cmd_graphics_state *gfx = &cmd->state.gfx;

   if (!gfx_state_dirty(cmd, VS) && !gfx_state_dirty(cmd, FS))
      return VK_SUCCESS;

   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmd->state.gfx.vs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmd));

   VkResult result =
      panvk_per_arch(link_shaders)(&cmd->desc_pool, vs, fs, &gfx->link);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return result;
   }

   return VK_SUCCESS;
}

static VkResult
prepare_draw(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   struct panvk_shader_desc_state *vs_desc_state = &cmdbuf->state.gfx.vs.desc;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   struct panvk_descriptor_state *desc_state = &cmdbuf->state.gfx.desc_state;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;
   VkResult result;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));

   /* There are only 16 bits in the descriptor for the job ID. Each job has a
    * pilot shader dealing with descriptor copies, and we need one
    * <vertex,tiler> pair per draw.
    */
   if (batch->vtc_jc.job_index + (4 * cmdbuf->state.gfx.render.layer_count) >=
       UINT16_MAX) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
   }

   if (fs_user_dirty(cmdbuf)) {
      result = panvk_cmd_prepare_draw_link_shaders(cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   if (cmdbuf->state.gfx.vk_meta) {
      /* vk_meta doesn't care about the provoking vertex mode, we should use
       * the same mode that the application uses. */
      set_provoking_vertex_mode(cmdbuf, U_TRISTATE_UNSET);
   } else {
      enum u_tristate first_provoking_vertex = u_tristate_make(
         cmdbuf->vk.dynamic_graphics_state.rs.provoking_vertex ==
         VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
      set_provoking_vertex_mode(cmdbuf, first_provoking_vertex);
   }

   if (!rs->rasterizer_discard_enable) {
      ASSERTED const struct pan_fb_layout *fb =
         &cmdbuf->state.gfx.render.fb.layout;
      uint32_t *nr_samples = &cmdbuf->state.gfx.render.fb.nr_samples;
      uint32_t rasterization_samples =
         cmdbuf->vk.dynamic_graphics_state.ms.rasterization_samples;

      /* If there's no attachment, and the FB descriptor hasn't been allocated
       * yet, we patch nr_samples to match rasterization_samples, otherwise, we
       * make sure those two numbers match. */
      if (!batch->fb.desc.gpu && !cmdbuf->state.gfx.render.bound_attachments) {
         assert(rasterization_samples > 0);
         *nr_samples = rasterization_samples;
      } else {
         assert(rasterization_samples == *nr_samples);
      }

      /* In case we already emitted tiler/framebuffer descriptors, we ensure
       * that the sample count didn't change
       * XXX: This currently can happen in case we resume a render pass with no
       * attachements and without any draw as the FBD is emitted when suspending.
       */
      assert(fb->sample_count == 0 ||
             fb->sample_count == cmdbuf->state.gfx.render.fb.nr_samples);

      result = panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   panvk_per_arch(cmd_select_tile_size)(cmdbuf);

   result = panvk_per_arch(cmd_alloc_tls_desc)(cmdbuf, true);
   if (result != VK_SUCCESS)
      return result;

   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   const struct panvk_shader_desc_info *fs_desc_info =
      fs ? &cmdbuf->state.gfx.fs.shader->desc_info : NULL;

   uint32_t used_set_mask =
      vs_desc_info->used_set_mask | (fs ? fs_desc_info->used_set_mask : 0);

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS) ||
       gfx_state_dirty(cmdbuf, FS)) {
      result = panvk_per_arch(cmd_prepare_push_descs)(cmdbuf, desc_state,
                                                      used_set_mask);
      if (result != VK_SUCCESS)
         return result;
   }

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS)) {
      result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
         cmdbuf, desc_state, vs_desc_info, false, vs_desc_state);
      if (result != VK_SUCCESS)
         return result;

      result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
         cmdbuf, desc_state, vs_desc_info, vs_desc_state);
      if (result != VK_SUCCESS)
         return result;
   }

   /* This allocates and initializes the image table, which we need before we
    * can copy descriptors.
    */
   panvk_draw_prepare_attributes(cmdbuf, draw);

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS)) {
      result = panvk_draw_prepare_vs_copy_desc_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;
   }

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, FS)) {
      if (fs == NULL) {
         /* No need to setup the FS desc tables if the FS is not executed. */
         memset(fs_desc_state, 0, sizeof(*fs_desc_state));
      } else {
         result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
            cmdbuf, desc_state, fs_desc_info, true, fs_desc_state);
         if (result != VK_SUCCESS)
            return result;

         result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
            cmdbuf, desc_state, fs_desc_info, fs_desc_state);
         if (result != VK_SUCCESS)
            return result;

         result = panvk_draw_prepare_fs_copy_desc_job(cmdbuf, draw);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   draw->tls = batch->tls.gpu;
   draw->fb = batch->fb.desc.gpu;

   result = panvk_draw_prepare_fs_rsd(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   batch->tlsinfo.tls.size = MAX3(vs->info.tls_size, fs ? fs->info.tls_size : 0,
                                  batch->tlsinfo.tls.size);

   panvk_per_arch(cmd_prepare_draw_sysvals)(cmdbuf, &draw->info, fs);

   /* Viewport emission requires up-to-date {scale,offset}.z for min/max Z,
    * so we need to call it after calling cmd_prepare_draw_sysvals(), but
    * viewports are the same for all layers, so we only emit when layer_id=0.
    */
   result = panvk_draw_prepare_viewport(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

static VkResult
prepare_draw_layer(struct panvk_cmd_buffer *cmdbuf,
                   struct panvk_draw_data *draw, uint32_t layer)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   VkResult result;

   result = panvk_draw_prepare_varyings(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   draw->info.layer_id = layer;
   if (draw->info.layer_id > 0) {
      cmdbuf->state.gfx.sysvals.layer_id = draw->info.layer_id;
      gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);
   }

   struct pan_ptr vs_push_uniforms;
   result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, vs, &vs_push_uniforms, 1);
   if (result != VK_SUCCESS)
      return result;
   cmdbuf->state.gfx.vs.push_uniforms = vs_push_uniforms.gpu;

   if (fs) {
      struct pan_ptr fs_push_uniforms;
      result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
         cmdbuf, fs, &fs_push_uniforms, 1);
      if (result != VK_SUCCESS)
         return result;
      cmdbuf->state.gfx.fs.push_uniforms = fs_push_uniforms.gpu;
   }

   result = panvk_draw_prepare_tiler_context(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   if (vs->info.vs.idvs) {
      result = panvk_draw_prepare_idvs_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;
   } else {
      result = panvk_draw_prepare_vertex_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;

      bool needs_tiling =
         !cmdbuf->vk.dynamic_graphics_state.rs.rasterizer_discard_enable ||
         cmdbuf->state.gfx.occlusion_query.mode !=
            MALI_OCCLUSION_MODE_DISABLED;

      if (needs_tiling) {
         result = panvk_draw_prepare_tiler_job(cmdbuf, draw);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

static void
panvk_cmd_draw(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   const struct panvk_shader_variant *vs = panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   VkResult result;

   /* If there's no vertex shader, we can skip the draw. */
   if (!panvk_priv_mem_check_alloc(vs->rsd))
      return;

   /* Needs to be done before get_fs() is called because it depends on
    * fs.required being initialized. */
   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return;

   pan_pack_work_groups_compute(&draw->invocation, 1, draw->vertex_range,
                                draw->info.instance.count, 1, 1, 1, true,
                                false);

   struct panvk_batch *batch = cmdbuf->cur_batch;

   unsigned copy_desc_job_id =
      draw->jobs.vertex_copy_desc.gpu
         ? pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false,
                          0, 0, &draw->jobs.vertex_copy_desc, false)
         : 0;

   if (draw->jobs.frag_copy_desc.gpu) {
      /* We don't need to add frag_copy_desc as a dependency because the
       * tiler job doesn't execute the fragment shader, the fragment job
       * will, and the tiler/fragment synchronization happens at the batch
       * level. */
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0, 0,
                     &draw->jobs.frag_copy_desc, false);
   }

   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
   assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
   uint32_t enabled_layer_count = view_mask
                                     ? util_bitcount(view_mask)
                                     : cmdbuf->state.gfx.render.layer_count;

   for (uint32_t i = 0; i < enabled_layer_count; i++) {
      const uint32_t layer = (view_mask != 0) ? u_bit_scan(&view_mask) : i;
      result = prepare_draw_layer(cmdbuf, draw, layer);
      if (result != VK_SUCCESS)
         return;

      if (vs->info.vs.idvs) {
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_INDEXED_VERTEX, false,
                        false, 0, copy_desc_job_id, &draw->jobs.idvs, false);
      } else {
         unsigned vjob_id =
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_VERTEX, false, false,
                           0, copy_desc_job_id, &draw->jobs.vertex, false);

         if (draw->jobs.tiler.gpu != 0) {
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                           vjob_id, 0, &draw->jobs.tiler, false);
         }
      }
   }

   clear_dirty_after_draw(cmdbuf);
   cmdbuf->state.gfx.vs.previous_draw_was_indirect = false;
}

static void
panvk_cmd_draw_indirect(struct panvk_cmd_buffer *cmdbuf,
                        struct panvk_draw_data *draw)
{
   const struct panvk_shader_variant *vs = panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   VkResult result;

   /* If there's no vertex shader, we can skip the draw. */
   if (!panvk_priv_mem_check_alloc(vs->rsd))
      return;

   /* Needs to be done before get_fs() is called because it depends on
    * fs.required being initialized. */
   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;

   unsigned copy_desc_job_id =
      draw->jobs.vertex_copy_desc.gpu
         ? pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false,
                          0, 0, &draw->jobs.vertex_copy_desc, false)
         : 0;

   if (draw->jobs.frag_copy_desc.gpu) {
      /* We don't need to add frag_copy_desc as a dependency because the
       * tiler job doesn't execute the fragment shader, the fragment job
       * will, and the tiler/fragment synchronization happens at the batch
       * level. */
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0, 0,
                     &draw->jobs.frag_copy_desc, false);
   }

   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
   assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
   uint32_t enabled_layer_count = view_mask
                                     ? util_bitcount(view_mask)
                                     : cmdbuf->state.gfx.render.layer_count;

   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   uint64_t index_min_max_res_ptr = 0;
   uint32_t job_before_indirect_helper = copy_desc_job_id;
   if (draw->info.index.index_size) {
      index_min_max_res_ptr =
         panvk_cmd_alloc_dev_mem(
            cmdbuf, desc,
            sizeof(struct libpan_draw_helper_index_min_max_result), 8)
            .gpu;
      const struct panlib_draw_index_minmax_search_helper_args args = {
         .index_buffer_ptr = draw->info.index.buffer_dev_addr,
         .cmd = draw->info.indirect.buffer_dev_addr,
         .min_ptr =
            index_min_max_res_ptr +
            offsetof(struct libpan_draw_helper_index_min_max_result, min),
         .max_ptr =
            index_min_max_res_ptr +
            offsetof(struct libpan_draw_helper_index_min_max_result, max),
      };

      struct libpan_draw_helper_index_min_max_result val = {
         .min = ((uint64_t)1 << (draw->info.index.index_size * 8)) - 1,
         .max = 0,
      };
      uint64_t *raw_val = (uint64_t *)&val;

      struct pan_ptr write_job =
         pan_pool_alloc_desc(&cmdbuf->desc_pool.base, WRITE_VALUE_JOB);

      pan_section_pack(write_job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
         payload.type = MALI_WRITE_VALUE_TYPE_IMMEDIATE_64;
         payload.address = index_min_max_res_ptr;
         payload.immediate_value = *raw_val;
      };

      unsigned write_job_id =
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, false, false,
                        0, copy_desc_job_id, &write_job, false);
      util_dynarray_append(&batch->jobs, write_job.cpu);

      const uint32_t index_count =
         draw->info.index.buffer_size / draw->info.index.index_size;
      uint32_t wg_count = DIV_ROUND_UP(index_count, 65536);
      assert(wg_count <= 65536);

      panlib_draw_index_minmax_search_helper_struct(
         &precomp_ctx, panlib_1d_with_jm_deps(wg_count, 0, write_job_id),
         PANLIB_BARRIER_NONE, args, util_logbase2(draw->info.index.index_size),
         draw->info.index.restart_enable);
      job_before_indirect_helper = batch->vtc_jc.job_index;
   }

   for (uint32_t i = 0; i < enabled_layer_count; i++) {
      const uint32_t layer = (view_mask != 0) ? u_bit_scan(&view_mask) : i;

      /* Force a new push uniform block to be allocated */
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

      result = prepare_draw_layer(cmdbuf, draw, layer);
      if (result != VK_SUCCESS)
         return;

      assert(draw->info.indirect.buffer_dev_addr != 0 ||
             draw->info.index.index_size);

      uint32_t attrib_bufs_valid = vi->bindings_valid;
      uint32_t attribs_valid = vi->attributes_valid;
      uint64_t first_vertex_sysval = 0x8ull << 60;
      uint64_t first_instance_sysval = 0x8ull << 60;
      uint64_t raw_vertex_offset_sysval = 0x8ull << 60;
      if (shader_uses_sysval(vs, graphics, vs.first_vertex)) {
         first_vertex_sysval = cmdbuf->state.gfx.vs.push_uniforms +
                               shader_remapped_sysval_offset(
                                  vs, sysval_offset(graphics, vs.first_vertex));
      }

      if (shader_uses_sysval(vs, graphics, vs.base_instance)) {
         first_instance_sysval =
            cmdbuf->state.gfx.vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.base_instance));
      }

      if (shader_uses_sysval(vs, graphics, vs.raw_vertex_offset)) {
         raw_vertex_offset_sysval =
            cmdbuf->state.gfx.vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.raw_vertex_offset));
      }

      enum panlib_barrier indirect_barrier =
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH;
      struct panlib_precomp_grid indirect_grid =
         panlib_1d_with_jm_deps(1, 0, job_before_indirect_helper);

      if (draw->info.indirect.buffer_dev_addr != 0 &&
          draw->info.index.index_size) {
         const struct panlib_draw_indexed_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .index_buffer_ptr = draw->info.index.buffer_dev_addr,
            .index_min_max_res = index_min_max_res_ptr,
            .index_size = draw->info.index.index_size,
            .primitive_vertex_count =
               mesa_vertices_per_prim(draw->info.prim),
            .varying_bufs_descs = draw->varying_bufs,
            .varying_bufs_info = draw->indirect_info.varying_bufs,
            .attrib_bufs_descs = draw->vs.attribute_bufs,
            .attrib_bufs_infos = draw->indirect_info.attrib_bufs,
            .attrib_bufs_valid = attrib_bufs_valid,
            .attribs_valid = attribs_valid,
            .attribs_descs = draw->vs.attributes,
            .attribs_infos = draw->indirect_info.attribs,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .raw_vertex_offset_sysval = raw_vertex_offset_sysval,
            .idvs_job = vs->info.vs.idvs ? draw->jobs.idvs.gpu : 0,
            .vertex_job = draw->jobs.vertex.gpu,
            .tiler_job = draw->jobs.tiler.gpu,
         };
         panlib_draw_indexed_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                                    indirect_barrier, args);
      } else if (draw->info.indirect.buffer_dev_addr != 0) {
         const struct panlib_draw_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .primitive_vertex_count =
               mesa_vertices_per_prim(draw->info.prim),
            .varying_bufs_descs = draw->varying_bufs,
            .varying_bufs_info = draw->indirect_info.varying_bufs,
            .attrib_bufs_descs = draw->vs.attribute_bufs,
            .attrib_bufs_infos = draw->indirect_info.attrib_bufs,
            .attrib_bufs_valid = attrib_bufs_valid,
            .attribs_valid = attribs_valid,
            .attribs_descs = draw->vs.attributes,
            .attribs_infos = draw->indirect_info.attribs,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .raw_vertex_offset_sysval = raw_vertex_offset_sysval,
            .idvs_job = vs->info.vs.idvs ? draw->jobs.idvs.gpu : 0,
            .vertex_job = draw->jobs.vertex.gpu,
            .tiler_job = draw->jobs.tiler.gpu,
         };
         panlib_draw_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                            indirect_barrier, args);
      } else {
         assert(false && "Invalid indirect draw");
      }

      /* Grab the index of the indirect helper job */
      uint32_t prev_job = batch->vtc_jc.job_index;

      if (vs->info.vs.idvs) {
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_INDEXED_VERTEX, false,
                        false, 0, prev_job, &draw->jobs.idvs, false);
      } else {
         unsigned vjob_id =
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_VERTEX, false, true, 0,
                           prev_job, &draw->jobs.vertex, false);

         if (draw->jobs.tiler.gpu != 0) {
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                           vjob_id, 0, &draw->jobs.tiler, false);
         }
      }
   }

   /*
    * We split every ~1024 indirect draw.
    * This is here for multiple reasons:
    * - The indirect varying buffer offset need to be reset at some point to
    * avoid going outside of bounds.
    * - It is possible to always end up with timeouts for batches with 4k draws
    * (see "dEQP-VK.api.command_buffers.many_indirect_draws_on_secondary") At
    * the same time, because of how TLS works on Mali, we should not split too
    * much as this will cause the TLS budget to go crazy.
    */
   if (batch->vtc_jc.job_index > (5 * 1024)) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
      cmdbuf->state.gfx.vs.indirect_varying_bufs_infos = 0;
   }

   clear_dirty_after_draw(cmdbuf);
   cmdbuf->state.gfx.vs.previous_draw_was_indirect = true;
}

static unsigned
padded_vertex_count(struct panvk_cmd_buffer *cmdbuf, uint32_t vertex_count,
                    uint32_t instance_count)
{
   if (instance_count == 1)
      return vertex_count;

   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   bool idvs = vs->info.vs.idvs;

   /* Index-Driven Vertex Shading requires different instances to
    * have different cache lines for position results. Each vertex
    * position is 16 bytes and the Mali cache line is 64 bytes, so
    * the instance count must be aligned to 4 vertices.
    */
   if (idvs)
      vertex_count = ALIGN_POT(vertex_count, 4);

   return pan_padded_vertex_count(vertex_count);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDraw)(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                        uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || vertexCount == 0)
      return;

   /* gl_BaseVertexARB is a signed integer, and it should expose the value of
    * firstVertex in a non-indexed draw. */
   assert(firstVertex < INT32_MAX);

   /* gl_BaseInstance is a signed integer, and it should expose the value of
    * firstInstnace. */
   assert(firstInstance < INT32_MAX);

   struct panvk_draw_data draw = {
      .info = {
         .vertex.base = firstVertex,
         .vertex.raw_offset = firstVertex,
         .vertex.count = vertexCount,
         .instance.base = firstInstance,
         .instance.count = instanceCount,
         .prim = panvk_get_client_prim(cmdbuf),
         .draw_id = cmdbuf->draw_id,
      },
      .vertex_range = vertexCount,
      .padded_vertex_count =
         padded_vertex_count(cmdbuf, vertexCount, instanceCount),
   };

   panvk_cmd_draw(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                               uint32_t indexCount, uint32_t instanceCount,
                               uint32_t firstIndex, int32_t vertexOffset,
                               uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || indexCount == 0)
      return;

   /* gl_BaseInstance is a signed integer, and it should expose the value of
    * firstInstnace. */
   assert(firstInstance < INT32_MAX);

   struct pan_ptr indirect_index_alloc = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct VkDrawIndexedIndirectCommand), 8);

   struct VkDrawIndexedIndirectCommand *indirect_index_alloc_ptr =
      indirect_index_alloc.cpu;

   *indirect_index_alloc_ptr = (struct VkDrawIndexedIndirectCommand){
      .indexCount = indexCount,
      .instanceCount = instanceCount,
      .firstIndex = firstIndex,
      .vertexOffset = vertexOffset,
      .firstInstance = firstInstance,
   };

   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(cmdbuf, 0),
         .indirect.buffer_dev_addr = indirect_index_alloc.gpu,
         .indirect.draw_count = 1,
         .indirect.stride = 0,
         .prim = panvk_get_client_prim(cmdbuf),
         .draw_id = cmdbuf->draw_id,
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirect)(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                                VkDeviceSize offset, uint32_t drawCount,
                                uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   if (drawCount == 0)
      return;

   /* We cannot support arbitrary draw count on JM */
   assert(drawCount == 1);

   struct panvk_draw_data draw = {
      .info = {
         .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
         .indirect.draw_count = drawCount,
         .indirect.stride = stride,
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexedIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer, VkDeviceSize offset,
                                       uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   /* Because we don't currently advertise nullDescriptor for JM, it is only
    * valid to draw with a null index buffer if the draw accesses 0 indices.
    * For direct draws, this is covered by checks on instancedCount and
    * indexCount. For indirect draws we need to add an additional check, under
    * the assumption that if the index buffer is null, the draw must be empty.
    */
   if (drawCount == 0 || cmdbuf->state.gfx.ib.size == 0)
      return;

   /* We cannot support arbitrary draw count on JM */
   assert(drawCount == 1);

   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(cmdbuf, 0),
         .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
         .indirect.draw_count = drawCount,
         .indirect.stride = stride,
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                  const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;
   bool resuming = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;

   /* When resuming from a suspended pass, the state should be unchanged. */
   if (resuming && cmdbuf->cur_batch) {
      state->render.flags = pRenderingInfo->flags;
   } else {
      /* If we're not resuming, cur_batch should be NULL.  However, this
       * currently isn't true because of how events are implemented.
       *
       * XXX: Rewrite events to not close and open batch and add an assert here.
       */
      if (cmdbuf->cur_batch)
         panvk_per_arch(cmd_close_batch)(cmdbuf);

      panvk_per_arch(cmd_init_render_state)(cmdbuf, pRenderingInfo);
      cmdbuf->state.gfx.render.fb.needs_load = !resuming;
   }

   if (!cmdbuf->cur_batch)
      panvk_per_arch(cmd_open_batch)(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndRendering)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (!(cmdbuf->state.gfx.render.flags & VK_RENDERING_SUSPENDING_BIT)) {
      const struct pan_fb_load *fb_load = &cmdbuf->state.gfx.render.fb.load;
      bool always_load = fb_load->z.always || fb_load->s.always;
      for (unsigned rt = 0; rt < PAN_MAX_RTS; rt++) {
         if (fb_load->rts[rt].always)
            always_load = true;
      }

      if (always_load)
         panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);

      cmdbuf->state.gfx.render.fb.needs_store = true;

      panvk_per_arch(cmd_close_batch)(cmdbuf);
      cmdbuf->cur_batch = NULL;
      panvk_per_arch(cmd_meta_resolve_attachments)(cmdbuf);
   }
}

#else /* PAN_ARCH >= 9 -- lihat catatan PATCH di awal file */

#include "pan_encoder.h" /* PATCH: aslinya cuma ke-include dalam blok <9 */

/* PATCH v9 -- BAGIAN 1: disalin verbatim dari csf/panvk_vX_cmd_draw.c
 * (v10+, production-tested). Dikonfirmasi 100% CPU-only, nol dependensi
 * cs_* (command-stream builder CSF-only) -- portable ke JM/v9 tanpa
 * modifikasi struktural. Dipanggil dari prepare_gfx_desc() (BAGIAN 1b, di
 * bawah), yang pada gilirannya dipanggil dari prepare_draw_v9() sebelum
 * job MALLOC_VERTEX di-encode -- lihat BAGIAN 3. */

static void
emit_vs_attrib(struct panvk_cmd_buffer *cmdbuf,
               uint32_t attrib_idx, uint32_t vb_desc_offset,
               struct mali_attribute_packed *desc)
{
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   const struct vk_vertex_attribute_state *attrib_info =
      &vi->attributes[attrib_idx];
   const struct vk_vertex_binding_state *buf_info =
      &vi->bindings[attrib_info->binding];
   const uint32_t stride = dyns->vi_binding_strides[attrib_info->binding];
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   enum pipe_format f = vk_format_to_pipe_format(attrib_info->format);
   unsigned buf_idx = vb_desc_offset + attrib_info->binding;

   pan_pack(desc, ATTRIBUTE, cfg) {
      cfg.offset = attrib_info->offset;

      if (per_instance)
         cfg.offset += cmdbuf->state.gfx.vi.base_instance * stride;

      cfg.format = GENX(pan_format_from_pipe_format)(f)->hw;
      cfg.table = 0;
      cfg.buffer_index = buf_idx;
      cfg.stride = stride;
      if (!per_instance) {
         /* Per-vertex */
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_VERTEX;
         cfg.offset_enable = true;
      } else if (buf_info->divisor == 1) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
      } else if (buf_info->divisor == 0) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D;
         /* HW doesn't support a zero divisor, but we can achieve the same by
          * not using a divisor and setting the stride to zero */
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
         cfg.stride = 0;
      } else if (util_is_power_of_two_or_zero(buf_info->divisor)) {
         /* Per-instance, POT divisor */
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
         cfg.divisor_r = __builtin_ctz(buf_info->divisor);
      } else {
         /* Per-instance, NPOT divisor */
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
         cfg.divisor_d = pan_compute_npot_divisor(
            buf_info->divisor, &cfg.divisor_r, &cfg.divisor_e);
      }
   }
}

/* An indirect draw only learns its firstInstance when the batch is submitted
 * (the indirect arguments are read back then). The descriptor offset of a
 * per-instance attribute contains firstInstance * stride, so remember where
 * those descriptors live: jm_apply_indirect_draw() adds the missing term.
 * The driver set is private to the draw (it is rebuilt for every draw), so
 * patching it can't affect other draws. */
static void
record_inst_attrib(const struct panvk_cmd_buffer *cmdbuf,
                   struct panvk_draw_data *draw, uint32_t attrib_idx,
                   struct mali_attribute_packed *desc)
{
   if (!draw || !draw->info.indirect.buffer)
      return;

   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   const struct vk_vertex_attribute_state *attrib = &vi->attributes[attrib_idx];

   if (vi->bindings[attrib->binding].input_rate !=
       VK_VERTEX_INPUT_RATE_INSTANCE)
      return;

   assert(draw->inst_attrib_count < ARRAY_SIZE(draw->inst_attribs));
   draw->inst_attribs[draw->inst_attrib_count++] =
      (struct panvk_jm_inst_attrib){
         .desc = desc,
         .stride = dyns->vi_binding_strides[attrib->binding],
         /* ATTRIBUTE.Offset is the 32-bit word 2 of the descriptor. */
         .base_offset = desc->opaque[2],
      };
}

static VkResult
prepare_vs_driver_set(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_shader *shader,
                      struct panvk_shader_desc_state *shader_desc_state,
                      uint32_t repeat_count, struct panvk_draw_data *draw)
{
   const struct panvk_shader_desc_info *vs_desc_info =
      &shader->desc_info;
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;

   uint32_t vb_count = 0;
   u_foreach_bit(i, vi->attributes_valid)
      vb_count = MAX2(vi->attributes[i].binding + 1, vb_count);

   uint32_t vb_offset = vs_desc_info->dyn_bufs.count + MAX_VS_ATTRIBS + 1;
   uint32_t desc_count = vb_offset + vb_count;

   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   struct pan_ptr driver_set = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, repeat_count * desc_count * PANVK_DESCRIPTOR_SIZE,
      PANVK_DESCRIPTOR_SIZE);
   struct panvk_opaque_desc *descs = driver_set.cpu;

   if (!driver_set.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   for (uint32_t r = 0; r < repeat_count; r++) {
      for (uint32_t i = 0; i < MAX_VS_ATTRIBS; i++) {
         if (vi->attributes_valid & BITFIELD_BIT(i)) {
            emit_vs_attrib(cmdbuf, i, vb_offset,
                           (struct mali_attribute_packed *)(&descs[i]));
            if (r == 0)
               record_inst_attrib(cmdbuf, draw, i,
                                  (struct mali_attribute_packed *)(&descs[i]));
         } else {
            /* Write a NullDescriptor and rely on OOB behavior */
            pan_cast_and_pack(&descs[i], NULL_DESCRIPTOR, cfg)
               ;
         }
      }

      /* Dummy sampler always comes right after the vertex attribs. */
      pan_cast_and_pack(&descs[MAX_VS_ATTRIBS], SAMPLER, cfg) {
         cfg.clamp_integer_array_indices = false;
      }

      panvk_per_arch(cmd_fill_dyn_bufs)(
         desc_state, vs_desc_info,
         (struct mali_buffer_packed *)(&descs[MAX_VS_ATTRIBS + 1]));

      for (uint32_t i = 0; i < vb_count; i++) {
         const struct panvk_attrib_buf *vb = &cmdbuf->state.gfx.vb.bufs[i];
         const bool nulldesc = (vb->address == 0 && vb->size == 0);

         if ((vi->bindings_valid & BITFIELD_BIT(i)) && !nulldesc) {
            pan_cast_and_pack(&descs[vb_offset + i], BUFFER, cfg) {
               cfg.address = vb->address;
               cfg.size = vb->size;
            }
         } else {
            /* Write a NullDescriptor and rely on OOB behavior */
            pan_cast_and_pack(&descs[vb_offset + i], NULL_DESCRIPTOR, cfg)
               ;
         }
      }

      descs += desc_count;
   }

   shader_desc_state->driver_set.dev_addr = driver_set.gpu;
   shader_desc_state->driver_set.size = desc_count * PANVK_DESCRIPTOR_SIZE;
   gfx_state_set_dirty(cmdbuf, DESC_STATE);
   return VK_SUCCESS;
}

/* PATCH v9 -- BAGIAN 1b: sisi fragment dari driver set, plus pengisi
 * res_table.
 *
 * prepare_vs_driver_set() di atas hanya mengisi driver_set.{dev_addr,size}.
 * Yang dibaca job adalah res_table (lihat cfg.resources /
 * cfg.shader.resources di BAGIAN 2), dan res_table HANYA diisi oleh
 * panvk_per_arch(cmd_prepare_shader_res_table)(). Tanpa pemanggil itu,
 * res_table tetap 0 dan GPU membaca resource table dari alamat nol.
 *
 * emit_varying_descs() dan prepare_fs_driver_set() disalin verbatim dari
 * csf/panvk_vX_cmd_draw.c (v10+), sama seperti BAGIAN 1. Keduanya CPU-only,
 * nol dependensi cs_*. Layout driver set fragment dipaksa oleh
 * panvk_vX_nir_lower_descriptors.c (create_copy_table(): untuk stage
 * fragment dummy_sampler_idx = num_varying_attr_descs, lalu
 * dyn_bufs_start = dummy_sampler_idx + 1), jadi urutan
 * varyings -> dummy sampler -> dynamic buffers bukan pilihan bebas. */

static void
emit_varying_descs(const struct panvk_cmd_buffer *cmdbuf,
                   struct mali_attribute_packed *descs)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));

   const struct pan_varying_layout *vs_layout = &vs->info.varyings.formats;
   const struct pan_varying_layout *fs_format = &fs->info.varyings.formats;
   pan_varying_layout_require_layout(vs_layout);
   pan_varying_layout_require_format(fs_format);

   for (uint32_t i = 0; i < fs_format->count; i++) {
      const struct pan_varying_slot *fs_slot =
         pan_varying_layout_slot_at(fs_format, i);

      /* Skip empty slots and special varyings. */
      if (!fs_slot || fs_slot->section != PAN_VARYING_SECTION_GENERIC)
         continue;

      unsigned offset = 0;
      enum pipe_format format = PIPE_FORMAT_NONE;

      const struct pan_varying_slot *vs_slot =
         pan_varying_layout_find_slot(vs_layout, fs_slot->location);
      if (vs_slot) {
         nir_alu_type base_type = nir_alu_type_get_base_type(fs_slot->alu_type);
         nir_alu_type bit_size = nir_alu_type_get_type_size(vs_slot->alu_type);

         offset = vs_slot->offset;
         format = pan_varying_format(base_type | bit_size, vs_slot->ncomps);
      }

      pan_pack(&descs[i], ATTRIBUTE, cfg) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_VERTEX_PACKET;
         cfg.offset_enable = false;
         cfg.format = GENX(pan_format_from_pipe_format)(format)->hw;
         cfg.table = 61;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_VERTEX;
         cfg.offset = 1024 + offset;
         /* v9 has no hardware-controlled varying buffer index (that is v12+),
          * so the buffer index stays 0 here. */
         cfg.buffer_index = 0;
         cfg.attribute_stride = vs_layout->generic_size_B;
         cfg.packet_stride = vs_layout->generic_size_B + 16;
      }
   }
}

static VkResult
prepare_fs_driver_set(struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_shader_desc_info *fs_desc_info =
      &cmdbuf->state.gfx.fs.shader->desc_info;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   /* If the shader is using LD_VAR_BUF[_IMM], we do not have to set up
    * Attribute Descriptors for varying loads. */
   const uint32_t desc_count = fs_desc_info->fs_varying_attr_desc_count +
                               fs_desc_info->dyn_bufs.count + 1;
   struct pan_ptr driver_set = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, desc_count * PANVK_DESCRIPTOR_SIZE, PANVK_DESCRIPTOR_SIZE);
   struct panvk_opaque_desc *descs = driver_set.cpu;

   if (desc_count && !driver_set.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (fs_desc_info->fs_varying_attr_desc_count > 0)
      emit_varying_descs(cmdbuf, (struct mali_attribute_packed *)(&descs[0]));

   /* Dummy sampler always comes right after the varyings. */
   const uint32_t sampler_idx = fs_desc_info->fs_varying_attr_desc_count;
   pan_cast_and_pack(&descs[sampler_idx], SAMPLER, cfg) {
      cfg.clamp_integer_array_indices = false;
   }

   panvk_per_arch(cmd_fill_dyn_bufs)(
      desc_state, fs_desc_info,
      (struct mali_buffer_packed *)(&descs[sampler_idx + 1]));

   fs_desc_state->driver_set.dev_addr = driver_set.gpu;
   fs_desc_state->driver_set.size = desc_count * PANVK_DESCRIPTOR_SIZE;
   gfx_state_set_dirty(cmdbuf, DESC_STATE);
   return VK_SUCCESS;
}

/*
 * Builds the driver set AND the resource table for both stages.
 *
 * repeat_count is 1 for the vertex stage: CSF keeps the base instance in a
 * command stream register and re-emits the descriptor when it changes, but JM
 * has no such register and cannot patch a job after it has been recorded, so
 * emit_vs_attrib() folds the base instance into the descriptor offset and the
 * driver set is rebuilt per draw instead of repeated.
 */
static VkResult
prepare_gfx_desc(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   const struct panvk_shader *vs = cmdbuf->state.gfx.vs.shader;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   struct panvk_shader_desc_state *vs_desc_state = &cmdbuf->state.gfx.vs.desc;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   VkResult result;

   result = prepare_vs_driver_set(cmdbuf, vs, vs_desc_state, 1, draw);
   if (result != VK_SUCCESS)
      return result;

   /* Must come after the driver set: this is what fills res_table[0]. */
   result = panvk_per_arch(cmd_prepare_shader_res_table)(
      cmdbuf, desc_state, &vs->desc_info, vs_desc_state, 1);
   if (result != VK_SUCCESS)
      return result;

   if (fs == NULL) {
      /* No fragment shader means no fragment resources to point at. Zero it
       * so a stale res_table from an earlier draw is not reused. */
      memset(fs_desc_state, 0, sizeof(*fs_desc_state));
      return VK_SUCCESS;
   }

   result = prepare_fs_driver_set(cmdbuf);
   if (result != VK_SUCCESS)
      return result;

   return panvk_per_arch(cmd_prepare_shader_res_table)(
      cmdbuf, desc_state, &cmdbuf->state.gfx.fs.shader->desc_info,
      fs_desc_state, 1);
}

/* PATCH v9 -- BAGIAN 2: isi state vertex (POSITION, Shader Environment) dan
 * fragment (DRAW, struct Draw pendek v9) untuk Malloc Vertex Job.
 * ADAPTASI dari panvk_emit_vertex_dcd/panvk_emit_tiler_dcd Bifrost --
 * nama field genxml v9 dari riset kita sendiri (compute + genxml grep).
 * Sudah compile dan dipanggil dari panvk_draw_prepare_malloc_vertex_job()
 * (BAGIAN 3, di bawah); field-field yang paling belum "battle-tested" --
 * flags_1.render_target_mask/sample_mask -- ditandai di tempatnya. */

static void
panvk_emit_vs_position_v9(struct panvk_cmd_buffer *cmdbuf,
                          const struct panvk_draw_data *draw,
                          struct mali_shader_environment_packed *position_section)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_desc_state *vs_desc_state =
      &cmdbuf->state.gfx.vs.desc;

   pan_pack(position_section, SHADER_ENVIRONMENT, cfg) {
      cfg.resources = vs_desc_state->res_table;
   /* PATCH v9: vs->spd itu alias union ke vs->spds.pos_points (field
    * pertama union), BUKAN alamat generic yang aman dipakai selalu.
    * Harus pilih variant SPD sesuai topology, sama seperti csf/ (baris
    * ~1958): titik pakai pos_points, selain itu (termasuk segitiga)
    * pakai pos_triangles. Sebelum patch ini, draw non-titik salah baca
    * SPD dari pos_points yang kemungkinan besar tidak pernah
    * dialokasikan -> silent wrong render, bukan crash. */
   cfg.shader = draw->info.prim == MESA_PRIM_POINTS
                   ? panvk_priv_mem_dev_addr(vs->spds.pos_points)
                   : panvk_priv_mem_dev_addr(vs->spds.pos_triangles);
      cfg.thread_storage = draw->tls;
      cfg.fau = cmdbuf->state.gfx.vs.push_uniforms;
      /* Valhall's shader environment carries the FAU entry count (64-bit
       * entries) next to the pointer: left at 0 the shader gets no fast
       * access uniforms at all (the job still reports DONE, the vertices
       * just all collapse to garbage and nothing is drawn). The count is
       * the compiler's fau.total_count, not a constant. */
      cfg.fau_count = vs->fau.total_count;
   }
}

static enum mali_draw_mode
translate_prim(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return MALI_DRAW_MODE_POINTS;
   case MESA_PRIM_LINES:
      return MALI_DRAW_MODE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return MALI_DRAW_MODE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return MALI_DRAW_MODE_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return MALI_DRAW_MODE_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return MALI_DRAW_MODE_TRIANGLE_FAN;
   case MESA_PRIM_LINES_ADJACENCY:
      return MALI_DRAW_MODE_LINES_ADJACENCY;
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_LINE_STRIP_ADJACENCY;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLES_ADJACENCY;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLE_STRIP_ADJACENCY;
   default:
      UNREACHABLE("Invalid primitive type");
   }
}

/* PATCH v9: duplikat standalone dari versi Bifrost (has_depth_att dkk,
 * jm/panvk_vX_cmd_draw.c baris ~104-180 di dalam blok #if PAN_ARCH<9).
 * Isinya murni logic VK-state, nol dependency hardware struct, aman
 * dipakai v9 apa adanya -- BUKAN ditulis ulang dari nol. */
static bool
has_depth_att_v9(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_DEPTH_BIT) != 0;
}

static bool
has_stencil_att_v9(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_STENCIL_BIT) != 0;
}

static bool
writes_depth_v9(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_depth_att_v9(cmdbuf) && ds->depth.test_enable &&
          ds->depth.write_enable && ds->depth.compare_op != VK_COMPARE_OP_NEVER;
}

static bool
writes_stencil_v9(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_stencil_att_v9(cmdbuf) && ds->stencil.test_enable &&
          ((ds->stencil.front.write_mask &&
            (ds->stencil.front.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.depth_fail != VK_STENCIL_OP_KEEP)) ||
           (ds->stencil.back.write_mask &&
            (ds->stencil.back.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.depth_fail != VK_STENCIL_OP_KEEP)));
}

/* True when neither the depth test nor the stencil test can reject a
 * fragment. Unlike the Bifrost helper this also looks at stencil-only
 * attachments. */
static bool
ds_test_always_passes_v9(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;
   const bool has_z = has_depth_att_v9(cmdbuf);
   const bool has_s = has_stencil_att_v9(cmdbuf);

   if (!has_z && !has_s)
      return true;

   if (has_z && ds->depth.test_enable &&
       ds->depth.compare_op != VK_COMPARE_OP_ALWAYS)
      return false;

   if (has_s && ds->stencil.test_enable &&
       (ds->stencil.front.op.compare != VK_COMPARE_OP_ALWAYS ||
        ds->stencil.back.op.compare != VK_COMPARE_OP_ALWAYS))
      return false;

   return true;
}

static inline enum mali_func
translate_compare_func_v9(VkCompareOp comp)
{
   return (enum mali_func)comp;
}

static enum mali_stencil_op
translate_stencil_op_v9(VkStencilOp in)
{
   switch (in) {
   case VK_STENCIL_OP_KEEP:
      return MALI_STENCIL_OP_KEEP;
   case VK_STENCIL_OP_ZERO:
      return MALI_STENCIL_OP_ZERO;
   case VK_STENCIL_OP_REPLACE:
      return MALI_STENCIL_OP_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_INCR_SAT;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_DECR_SAT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:
      return MALI_STENCIL_OP_INCR_WRAP;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:
      return MALI_STENCIL_OP_DECR_WRAP;
   case VK_STENCIL_OP_INVERT:
      return MALI_STENCIL_OP_INVERT;
   default:
      UNREACHABLE("Invalid stencil op");
   }
}

static VkResult
panvk_emit_fs_draw_v9(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_draw_data *draw,
                      struct mali_draw_packed *dcd)
{
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;
   enum mesa_prim reduced_prim = u_reduced_prim(draw->info.prim);
   const bool non_polygon = reduced_prim != MESA_PRIM_TRIANGLES;
   uint32_t bd_count = cmdbuf->state.gfx.render.fb.layout.rt_count;
   struct pan_ptr blend_ptr = {0};
   bool test_s = has_stencil_att_v9(cmdbuf) && ds->stencil.test_enable;
   bool test_z = has_depth_att_v9(cmdbuf) && ds->depth.test_enable;
   bool writes_z = writes_depth_v9(cmdbuf);
   bool writes_s = writes_stencil_v9(cmdbuf);

   /* get_fs() is NULL when the pipeline has no fragment shader (depth-only
    * passes) or when the fragment shader isn't needed for this draw. The
    * original code dereferenced it unconditionally here, which crashed every
    * depth/stencil-only draw (SIGSEGV on a NULL variant pointer). Same
    * convention as the CSF path: no fragment shader -> blend disabled, no
    * fragment shader environment. */
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));

   if (bd_count > 0) {
      blend_ptr = panvk_cmd_alloc_desc_array(cmdbuf, bd_count, BLEND);
      if (!blend_ptr.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      if (fs) {
         VkResult result =
            panvk_per_arch(blend_emit_descs)(cmdbuf, blend_ptr.cpu);
         if (result != VK_SUCCESS)
            return result;
      } else {
         struct mali_blend_packed *bds = blend_ptr.cpu;

         for (unsigned i = 0; i < bd_count; i++) {
            pan_pack(&bds[i], BLEND, cfg) {
               cfg.enable = false;
               cfg.internal.mode = MALI_BLEND_MODE_OFF;
            }
         }
      }
   }

   struct pan_ptr ds_ptr = panvk_cmd_alloc_desc(cmdbuf, DEPTH_STENCIL);
   if (!ds_ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   float minz, maxz;
   panvk_depth_range(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state.vp,
                     &minz, &maxz);

   /* PATCH v9 Draw.depth_stencil: mapping field 1:1 dari referensi
    * panvk_draw_prepare_fs_rsd() (Bifrost RENDERER_STATE). 3 field
    * (depth_cull_enable, depth_clamp_mode, depth_source) TIDAK ADA
    * padanan eksplisit di kode Bifrost yang jadi referensi -- dibiarkan
    * default genxml (true / [0,1] / Fixed function), BUKAN tebakan. */
   pan_cast_and_pack(ds_ptr.cpu, DEPTH_STENCIL, cfg) {
      cfg.stencil_test_enable = test_s;
      cfg.depth_write_enable = writes_z;
      cfg.depth_bias_enable = rs->depth_bias.enable;
      cfg.depth_function =
         test_z ? translate_compare_func_v9(ds->depth.compare_op)
                : MALI_FUNC_ALWAYS;

      cfg.depth_units = rs->depth_bias.constant_factor;
      cfg.depth_factor = rs->depth_bias.slope_factor;
      cfg.depth_bias_clamp = rs->depth_bias.clamp;

      cfg.front_write_mask = ds->stencil.front.write_mask;
      cfg.back_write_mask = ds->stencil.back.write_mask;
      cfg.front_value_mask = ds->stencil.front.compare_mask;
      cfg.back_value_mask = ds->stencil.back.compare_mask;
      cfg.front_reference_value = ds->stencil.front.reference;
      cfg.back_reference_value = ds->stencil.back.reference;

      if (test_s) {
         cfg.front_compare_function =
            translate_compare_func_v9(ds->stencil.front.op.compare);
         cfg.front_stencil_fail =
            translate_stencil_op_v9(ds->stencil.front.op.fail);
         cfg.front_depth_fail =
            translate_stencil_op_v9(ds->stencil.front.op.depth_fail);
         cfg.front_depth_pass =
            translate_stencil_op_v9(ds->stencil.front.op.pass);
         cfg.back_compare_function =
            translate_compare_func_v9(ds->stencil.back.op.compare);
         cfg.back_stencil_fail =
            translate_stencil_op_v9(ds->stencil.back.op.fail);
         cfg.back_depth_fail =
            translate_stencil_op_v9(ds->stencil.back.op.depth_fail);
         cfg.back_depth_pass =
            translate_stencil_op_v9(ds->stencil.back.op.pass);
      }
   }

   /* Per-draw pixel pipeline state. This mirrors the DCD flags the CSF path
    * (emit_dcd_flags) and the Bifrost RENDERER_STATE path above compute; only
    * fields that are known to exist in the v9 MALI_DRAW (they are used by
    * panvk_vX_cmd_frame_shaders.c, which is built for v9 too) are set. */
   const bool alpha_to_coverage = dyns->ms.alpha_to_coverage_enable;
   const uint8_t rt_mask = cmdbuf->state.gfx.render.bound_attachments &
                           MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;
   const bool oq = cmdbuf->state.gfx.occlusion_query.mode !=
                   MALI_OCCLUSION_MODE_DISABLED;
   uint8_t rt_written = 0;
   bool allow_fpk = true;
   bool allow_fpk_killed = true;
   bool eval_per_sample = false;
   enum mali_pixel_kill pixel_kill = MALI_PIXEL_KILL_FORCE_EARLY;
   enum mali_pixel_kill zs_update = MALI_PIXEL_KILL_FORCE_EARLY;

   bool msaa = dyns->ms.rasterization_samples > 1;
   if (reduced_prim == MESA_PRIM_LINES &&
       rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM) {
      /* Bresenham lines are rasterized at the pixel center, MSAA has to be
       * off for them (same rule as the other backends). */
      msaa = false;
   }

   if (fs) {
      const bool roa_color =
         dyns->rasterization_order_access & VK_IMAGE_ASPECT_COLOR_BIT;
      const bool roa_zs = dyns->rasterization_order_access &
                          (VK_IMAGE_ASPECT_DEPTH_BIT |
                           VK_IMAGE_ASPECT_STENCIL_BIT);

      rt_written = color_attachment_written_mask(fs, &dyns->cal);
      const uint8_t rt_read =
         color_attachment_read_mask(fs, &dyns->ial, rt_mask);

      enum pan_earlyzs_zs_tilebuf_read zs_read =
         (roa_zs || z_attachment_read(fs, &dyns->ial) ||
          s_attachment_read(fs, &dyns->ial))
            ? PAN_EARLYZS_ZS_TILEBUF_READ_NO_OPT
            : PAN_EARLYZS_ZS_TILEBUF_NOT_READ;

      allow_fpk = fs->info.fs.can_fpk && !(rt_mask & ~rt_written) &&
                  !(rt_read & rt_written) && !alpha_to_coverage &&
                  !cmdbuf->state.gfx.cb.info.any_dest_read && !roa_color;
      allow_fpk_killed = !fs->info.writes_global;

      const bool writes_zs = writes_z || writes_s;
      const bool zs_always_passes = ds_test_always_passes_v9(cmdbuf);
      struct pan_earlyzs_state earlyzs =
         pan_earlyzs_get(fs->fs.earlyzs_lut, writes_zs || oq,
                         alpha_to_coverage, zs_always_passes, zs_read);

      pixel_kill = (enum mali_pixel_kill)earlyzs.kill;
      zs_update = (enum mali_pixel_kill)earlyzs.update;

      /* Per-sample shading is required by the API, and also when a blend
       * shader is used with MSAA (handled by a single ST_TILE in the blend
       * shader with the current sample id). */
      eval_per_sample = (fs->info.fs.sample_shading ||
                         cmdbuf->state.gfx.cb.info.needs_shader) &&
                        dyns->ms.rasterization_samples > 1;
   }

   pan_pack(dcd, DRAW, cfg) {
      cfg.flags_0.front_face_ccw = rs->front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      cfg.flags_0.cull_front_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
      cfg.flags_0.cull_back_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_BACK_BIT) != 0;

      cfg.flags_0.allow_forward_pixel_to_kill = allow_fpk;
      cfg.flags_0.allow_forward_pixel_to_be_killed = allow_fpk_killed;
      cfg.flags_0.pixel_kill_operation = pixel_kill;
      cfg.flags_0.zs_update_operation = zs_update;
      cfg.flags_0.multisample_enable = msaa;
      cfg.flags_0.evaluate_per_sample = eval_per_sample;

      /* The occlusion *pointer* alone does nothing: without the mode every
       * occlusion query silently stays at zero. */
      cfg.flags_0.occlusion_query = cmdbuf->state.gfx.occlusion_query.mode;
      cfg.occlusion = cmdbuf->state.gfx.occlusion_query.ptr;

      cfg.flags_1.sample_mask = dyns->ms.sample_mask;
      cfg.flags_1.render_target_mask = rt_written;

      /* PATCH v9 Draw.vertex_array: genxml comment eksplisit bilang
       * Pointer/stride "Written by hardware in MallocVertexShader job
       * mode" -- CPU cuma perlu set packet=true, sisanya diisi hardware
       * otomatis. */
      cfg.vertex_array.packet = true;

      cfg.minimum_z = minz;
      cfg.maximum_z = maxz;

      cfg.depth_stencil = ds_ptr.gpu;

      cfg.blend_count = bd_count;
      cfg.blend = blend_ptr.gpu;

      if (fs) {
         cfg.shader.resources = fs_desc_state->res_table;
         cfg.shader.shader = panvk_priv_mem_dev_addr(fs->spd);
         cfg.shader.thread_storage = draw->tls;
         cfg.shader.fau = cmdbuf->state.gfx.fs.push_uniforms;
         /* See the comment in panvk_emit_vs_position_v9(). */
         cfg.shader.fau_count = fs->fau.total_count;
      }
   }

   return VK_SUCCESS;
}

/* PATCH v9 -- BAGIAN 3: job encoder + pemanggil.
 *
 * Menyambung BAGIAN 1/1b/2 ke MALLOC_VERTEX_JOB. Sebelum ini semua fungsi di
 * atas compile tapi nol pemanggil (dead code) dan CmdDraw* cuma stub kosong.
 *
 * v9 WAJIB pakai MALLOC_VERTEX_JOB, bukan COMPUTE_JOB+TILER_JOB (Bifrost) dan
 * bukan INDEXED_VERTEX_JOB. Dasarnya jm_launch_draw() di
 * src/gallium/drivers/panfrost/pan_jm.c:
 *
 *     #if PAN_ARCH == 9
 *        assert(idvs && "Memory allocated IDVS required on Valhall");
 *
 * yaitu satu-satunya jalur Valhall+JM yang ada in-tree. Layout section diambil
 * dari aggregate "Malloc Vertex Job" di genxml/v9.xml (size 384, 11 section).
 *
 * Yang BELUM ditangani di sini, sengaja, supaya unit ini tetap bisa
 * di-review/di-rollback sendiri:
 *  - indirect draw: lihat panvk_cmd_draw_indirect_v9();
 *  - multi-layer/multiview: hanya layer 0 yang di-encode;
 *  - transform feedback dan tessellation.
 */

/* Same mapping as panfrost_translate_index_size() in
 * src/gallium/drivers/panfrost/pan_cmdstream.h. Duplicated rather than
 * included because that header pulls in the whole Gallium driver context. */
static enum mali_index_type
translate_index_size(unsigned size)
{
   STATIC_ASSERT(MALI_INDEX_TYPE_NONE == 0);
   STATIC_ASSERT(MALI_INDEX_TYPE_UINT8 == 1);
   STATIC_ASSERT(MALI_INDEX_TYPE_UINT16 == 2);

   return (size == 4) ? MALI_INDEX_TYPE_UINT32 : size;
}

/* set_provoking_vertex_mode() lives in the PAN_ARCH < 9 block, so it is not
 * visible from here. Same logic, kept separate so the Bifrost copy stays
 * untouched. */
static void
set_provoking_vertex_mode_v9(struct panvk_cmd_buffer *cmdbuf,
                             enum u_tristate first_provoking_vertex)
{
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;

   if (first_provoking_vertex != U_TRISTATE_UNSET) {
      assert(state->render.first_provoking_vertex == U_TRISTATE_UNSET ||
             state->render.first_provoking_vertex == first_provoking_vertex);
      state->render.first_provoking_vertex = first_provoking_vertex;
   }

   /* Once the first FBDs/TDs are emitted we have to commit to a mode.
    * PROVOKING_VERTEX_MODE_FIRST is the Vulkan default, so it is right more
    * often. Same TODO as the Bifrost path: this deserves better handling. */
   if (state->render.first_provoking_vertex == U_TRISTATE_UNSET)
      state->render.first_provoking_vertex = U_TRISTATE_YES;
}

struct jm_prim_params {
   unsigned draw_mode;
   bool point_size_fp16;
   unsigned index_size;
   bool restart;
   bool secondary;
};

/* Packs the MALLOC_VERTEX_JOB PRIMITIVE section. Also used to re-pack it once
 * an indirect draw's arguments have been read back. */
static void
jm_pack_primitive(void *job_cpu, const struct jm_prim_params *p,
                  uint32_t index_count, int32_t base_vertex)
{
   pan_section_pack(job_cpu, MALLOC_VERTEX_JOB, PRIMITIVE, cfg) {
      cfg.draw_mode = p->draw_mode;
      cfg.index_count = index_count;
      cfg.base_vertex_offset = base_vertex;

      if (p->index_size)
         cfg.index_type = translate_index_size(p->index_size);

      if (p->point_size_fp16)
         cfg.point_size_array_format = MALI_POINT_SIZE_ARRAY_FORMAT_FP16;

      cfg.primitive_restart = p->restart;
      cfg.secondary_shader = p->secondary;
   }
}

static VkResult
panvk_draw_prepare_malloc_vertex_job(struct panvk_cmd_buffer *cmdbuf,
                                     struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct vk_input_assembly_state *ia =
      &cmdbuf->vk.dynamic_graphics_state.ia;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;
   enum mesa_prim reduced_prim = u_reduced_prim(draw->info.prim);

   /* The varying ("secondary") shader only feeds the fragment shader, so it is
    * pointless without one. Mirrors jm_emit_malloc_vertex_job(). */
   const bool secondary_shader =
      fs != NULL && panvk_priv_mem_check_alloc(vs->spds.var);

   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, MALLOC_VERTEX_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   util_dynarray_append(&batch->jobs, ptr.cpu);

   const struct jm_prim_params prim = {
      .draw_mode = translate_prim(draw->info.prim),
      .point_size_fp16 = vs->info.vs.writes_point_size &&
                         ia->primitive_topology ==
                            VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
      .index_size = draw->info.index.index_size,
      /* An indexed draw says whether its own indices restart (the expanded
       * line list of a wireframe draw never does). */
      .restart = draw->info.index.index_size
                    ? draw->info.index.restart_enable
                    : ia->primitive_restart_enable,
      .secondary = secondary_shader,
   };

   /* draw->info.vertex.base is vertexOffset for an indexed draw and
    * firstVertex otherwise. */
   jm_pack_primitive(ptr.cpu, &prim, draw->info.vertex.count,
                     draw->info.vertex.base);

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, INSTANCE_COUNT, cfg) {
      cfg.count = draw->info.instance.count;
   }

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, ALLOCATION, cfg) {
      if (secondary_shader) {
         unsigned sz = vs->info.varyings.formats.generic_size_B;
         cfg.vertex_packet_stride = sz + 16;
         cfg.vertex_attribute_stride = sz;
      } else {
         /* Hardware requirement for "no varyings" */
         cfg.vertex_packet_stride = 16;
         cfg.vertex_attribute_stride = 0;
      }
   }

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, TILER, cfg) {
      cfg.address = draw->tiler_ctx->valhall.desc;
   }

   /* The scissor is already folded into the viewport descriptor the Bifrost
    * path emits, but v9 carries it in the job itself. Reuse the same clamping
    * as panvk_emit_viewport() so both paths agree. */
   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, SCISSOR, cfg) {
      const struct vk_viewport_state *vp =
         &cmdbuf->vk.dynamic_graphics_state.vp;

      if (vp->scissor_count > 0) {
         const VkRect2D *s = &vp->scissors[0];
         uint32_t minx = s->offset.x;
         uint32_t miny = s->offset.y;
         uint32_t maxx = s->offset.x + s->extent.width;
         uint32_t maxy = s->offset.y + s->extent.height;

         /* Maximum is inclusive. */
         maxx = maxx > minx ? maxx - 1 : maxx;
         maxy = maxy > miny ? maxy - 1 : maxy;

         cfg.scissor_minimum_x = MIN2(minx, UINT16_MAX);
         cfg.scissor_minimum_y = MIN2(miny, UINT16_MAX);
         cfg.scissor_maximum_x = MIN2(maxx, UINT16_MAX);
         cfg.scissor_maximum_y = MIN2(maxy, UINT16_MAX);
      } else {
         cfg.scissor_maximum_x = MAX_FRAMEBUFFER_DIMENSION - 1;
         cfg.scissor_maximum_y = MAX_FRAMEBUFFER_DIMENSION - 1;
      }
   }

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, PRIMITIVE_SIZE, cfg) {
      if (vs->info.vs.writes_point_size &&
          ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST)
         cfg.size_array = draw->psiz;
      else if (reduced_prim == MESA_PRIM_LINES)
         cfg.fixed_sized = rs->line.width;
      else
         cfg.fixed_sized = 1.0f;
   }

   /* firstIndex: draw->info.index.buffer_dev_addr is the bound index buffer
    * address (including the vkCmdBindIndexBuffer offset); the first index to
    * read is `offset` indices further. This used to be ignored, so every
    * vkCmdDrawIndexed with firstIndex != 0 read the wrong indices. */
   uint64_t index_addr = draw->info.index.buffer_dev_addr;
   if (draw->info.index.index_size)
      index_addr +=
         (uint64_t)draw->info.index.offset * draw->info.index.index_size;

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, INDICES, cfg) {
      cfg.address = index_addr;
   }

   VkResult result = panvk_emit_fs_draw_v9(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, MALLOC_VERTEX_JOB, DRAW));
   if (result != VK_SUCCESS)
      return result;

   /* The hardware overwrites DRAW.vertex_array (pointer) and the vertex
    * strides while the job runs. If this command buffer is submitted again,
    * the stale pointer makes the job fault at once (DATA_INVALID_FAULT 0x58)
    * -- this is what killed vkmark, which records its command buffers once
    * and re-submits them every frame. Remember what the CPU wrote so the
    * queue can restore it before every re-submission. */
   {
      uint32_t *draw_words =
         (uint32_t *)pan_section_ptr(ptr.cpu, MALLOC_VERTEX_JOB, DRAW);
      struct panvk_jm_draw_fixup draw_fixup = {.words = &draw_words[2]};

      memcpy(draw_fixup.orig, &draw_words[2], sizeof(draw_fixup.orig));
      util_dynarray_append(&batch->draw_fixups, draw_fixup);
   }

   if (draw->info.indirect.buffer) {
      struct panvk_jm_indirect_fixup fixup = {
         .kind = draw->info.index.index_size ? PANVK_JM_INDIRECT_DRAW_INDEXED
                                             : PANVK_JM_INDIRECT_DRAW,
         .buffer = draw->info.indirect.buffer,
         .offset = draw->info.indirect.offset,
         .count_buffer = draw->info.indirect.count_buffer,
         .count_offset = draw->info.indirect.count_offset,
         .count_index = draw->info.indirect.count_index,
         .cond = panvk_per_arch(jm_cond_render_ref)(cmdbuf),
         .job = ptr.cpu,
         .draw = {
            .draw_mode = prim.draw_mode,
            .point_size_fp16 = prim.point_size_fp16,
            .index_size = prim.index_size,
            .primitive_restart = prim.restart,
            .secondary_shader = prim.secondary,
            .index_buffer_dev_addr = draw->info.index.buffer_dev_addr,
            /* Transform feedback / primitives generated queries count the
             * primitives of this draw once its arguments are known. */
            .query_mask = panvk_per_arch(jm_query_draw_mask)(cmdbuf),
            .query_prim = draw->query_info ? draw->query_info->prim
                                           : draw->info.prim,
            .index_buffer = cmdbuf->state.gfx.ib.buffer,
            .index_buffer_offset = cmdbuf->state.gfx.ib.offset,
         },
      };
      panvk_per_arch(jm_job_type_xor)(fixup.type_xor, MALI_JOB_TYPE_NULL,
                                      MALI_JOB_TYPE_MALLOC_VERTEX);

      fixup.draw.inst_attrib_count = draw->inst_attrib_count;
      memcpy(fixup.draw.inst_attribs, draw->inst_attribs,
             draw->inst_attrib_count * sizeof(draw->inst_attribs[0]));

      if (draw->vs_push_cpu) {
         uint8_t *fau_cpu = draw->vs_push_cpu;

         if (shader_uses_sysval(vs, graphics, vs.first_vertex))
            fixup.draw.first_vertex_sysval = (uint32_t *)(fau_cpu +
               shader_remapped_sysval_offset(
                  vs, sysval_offset(graphics, vs.first_vertex)));
         if (shader_uses_sysval(vs, graphics, vs.base_instance))
            fixup.draw.base_instance_sysval = (uint32_t *)(fau_cpu +
               shader_remapped_sysval_offset(
                  vs, sysval_offset(graphics, vs.base_instance)));
      }

      util_dynarray_append(&batch->indirect_fixups, fixup);
   }

   if (draw->poly_deferred) {
      /* The job is recorded as a real draw of the most indices the source can
       * expand to; the queue expands the indices and fixes the count (or
       * drops the job) when the batch is submitted. The predicate of
       * conditional rendering is part of the fixup, as for an indirect
       * draw. */
      struct panvk_jm_indirect_fixup fixup = {
         .kind = PANVK_JM_POLY_DRAW,
         .job = ptr.cpu,
         .enabled = true,
         .cond = panvk_per_arch(jm_cond_render_ref)(cmdbuf),
         .poly = draw->poly,
      };
      fixup.poly.draw_mode = prim.draw_mode;
      fixup.poly.secondary_shader = prim.secondary;
      fixup.poly.base_vertex = draw->info.vertex.base;
      panvk_per_arch(jm_job_type_xor)(fixup.type_xor, MALI_JOB_TYPE_NULL,
                                      MALI_JOB_TYPE_MALLOC_VERTEX);

      util_dynarray_append(&batch->indirect_fixups, fixup);
   }

   panvk_emit_vs_position_v9(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, MALLOC_VERTEX_JOB, POSITION));

   /* VARYING is left zeroed when there is no secondary shader. Gallium does
    * the same (`if (!secondary_shader) continue;`) and points the varying
    * environment at the same state as the position one otherwise. */
   if (secondary_shader) {
      pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, VARYING, cfg) {
         const struct panvk_shader_desc_state *vs_desc_state =
            &cmdbuf->state.gfx.vs.desc;

         cfg.resources = vs_desc_state->res_table;
         cfg.shader = panvk_priv_mem_dev_addr(vs->spds.var);
         cfg.thread_storage = draw->tls;
         cfg.fau = cmdbuf->state.gfx.vs.push_uniforms;
         /* Same shader (variant) as the position environment above. */
         cfg.fau_count = vs->fau.total_count;
      }
   }


   draw->jobs.idvs = ptr;
   return VK_SUCCESS;
}

/* Prepare one MALLOC_VERTEX job of a draw, rendering to `layer` (the view
 * index of a multiview draw, 0 otherwise). panvk_cmd_draw_v9() calls this once
 * per view; the job-index guard that may switch to a new batch lives there so
 * that all the views of a draw end up in the same batch. */
static VkResult
prepare_draw_v9(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw,
                uint32_t layer)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;
   VkResult result;

   draw->inst_attrib_count = 0;

   if (cmdbuf->state.gfx.vk_meta) {
      /* vk_meta doesn't care about the provoking vertex mode, we should use
       * the same mode that the application uses. */
      set_provoking_vertex_mode_v9(cmdbuf, U_TRISTATE_UNSET);
   } else {
      set_provoking_vertex_mode_v9(
         cmdbuf, u_tristate_make(rs->provoking_vertex ==
                                 VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT));
   }

   if (!rs->rasterizer_discard_enable) {
      uint32_t *nr_samples = &cmdbuf->state.gfx.render.fb.nr_samples;
      uint32_t rasterization_samples =
         cmdbuf->vk.dynamic_graphics_state.ms.rasterization_samples;

      if (!batch->fb.desc.gpu && !cmdbuf->state.gfx.render.bound_attachments) {
         assert(rasterization_samples > 0);
         *nr_samples = rasterization_samples;
      } else {
         assert(rasterization_samples == *nr_samples);
      }

      result = panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   panvk_per_arch(cmd_select_tile_size)(cmdbuf);

   result = panvk_per_arch(cmd_alloc_tls_desc)(cmdbuf, true);
   if (result != VK_SUCCESS)
      return result;

   draw->tls = batch->tls.gpu;
   draw->fb = batch->fb.desc.gpu;

   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   const struct panvk_shader_desc_info *fs_desc_info =
      fs ? &cmdbuf->state.gfx.fs.shader->desc_info : NULL;
   uint32_t used_set_mask =
      vs_desc_info->used_set_mask | (fs ? fs_desc_info->used_set_mask : 0);

   result = panvk_per_arch(cmd_prepare_push_descs)(
      cmdbuf, &cmdbuf->state.gfx.desc_state, used_set_mask);
   if (result != VK_SUCCESS)
      return result;

   /* Driver sets + resource tables for both stages. */
   result = prepare_gfx_desc(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   batch->tlsinfo.tls.size = MAX3(vs->info.tls_size, fs ? fs->info.tls_size : 0,
                                  batch->tlsinfo.tls.size);

   /* The fragment shader's BLEND instruction reads its blend descriptor from
    * the FAU (sysval fs.blend_descs[loc], 64-bit, shown as `u2` in the shader
    * disassembly), and the fixed-function blend path at the end of the shader
    * (BLEND ... .end, then BRANCHZI to u2.w1) depends on it. Those sysvals are
    * filled in by blend_emit_descs(), so it has to run *before* the sysvals and
    * the FS push uniforms are built -- the CSF path does this in
    * prepare_blend(). This path used to call it only later, while emitting the
    * DCD, so the FS FAU was captured with an all-zero blend descriptor: the
    * vertex job completed, but the fragment job never did (kbase reported
    * TERMINATED). The DCD emission calls blend_emit_descs() again into the
    * descriptor array it actually hands to the hardware; same inputs, same
    * result, so this pass only needs a scratch array. */
   if (fs && cmdbuf->state.gfx.fs.shader &&
       cmdbuf->state.gfx.render.fb.layout.rt_count > 0) {
      struct mali_blend_packed blend_scratch[MAX_RTS];

      memset(blend_scratch, 0, sizeof(blend_scratch));
      result = panvk_per_arch(blend_emit_descs)(cmdbuf, blend_scratch);
      if (result != VK_SUCCESS)
         return result;
   }

   panvk_per_arch(cmd_prepare_draw_sysvals)(cmdbuf, &draw->info, fs);

   struct pan_ptr vs_push_uniforms;
   result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(cmdbuf, vs,
                                                          &vs_push_uniforms, 1);
   if (result != VK_SUCCESS)
      return result;
   cmdbuf->state.gfx.vs.push_uniforms = vs_push_uniforms.gpu;
   draw->vs_push_cpu = vs_push_uniforms.cpu;

   if (fs) {
      struct pan_ptr fs_push_uniforms;
      result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
         cmdbuf, fs, &fs_push_uniforms, 1);
      if (result != VK_SUCCESS)
         return result;
      cmdbuf->state.gfx.fs.push_uniforms = fs_push_uniforms.gpu;
   }

   /* Each layer (view) has its own tiler context, the fragment job of that
    * layer (see cmd_close_batch()) consumes it. */
   result = panvk_per_arch(cmd_prepare_tiler_context)(cmdbuf, layer);
   if (result != VK_SUCCESS)
      return result;

   draw->tiler_ctx = &batch->tiler.ctx;

   return panvk_draw_prepare_malloc_vertex_job(cmdbuf, draw);
}

/* Finish a recorded indirect draw once the arguments have been read back from
 * the indirect buffer (see struct panvk_jm_indirect_fixup).
 *
 * VkDrawIndirectCommand        = {vertexCount, instanceCount, firstVertex,
 *                                 firstInstance}
 * VkDrawIndexedIndirectCommand = {indexCount, instanceCount, firstIndex,
 *                                 vertexOffset, firstInstance} */
bool
panvk_per_arch(jm_apply_indirect_draw)(struct panvk_jm_indirect_fixup *f,
                                       const uint32_t *args)
{
   const bool indexed = f->kind == PANVK_JM_INDIRECT_DRAW_INDEXED;
   assert(indexed || f->kind == PANVK_JM_INDIRECT_DRAW);

   const uint32_t count = args[0];
   const uint32_t instance_count = args[1];
   const int32_t base_vertex = (int32_t)(indexed ? args[3] : args[2]);
   const uint32_t first_instance = indexed ? args[4] : args[3];

   if (!count || !instance_count)
      return false;

   const struct jm_prim_params prim = {
      .draw_mode = f->draw.draw_mode,
      .point_size_fp16 = f->draw.point_size_fp16,
      .index_size = f->draw.index_size,
      .restart = f->draw.primitive_restart,
      .secondary = f->draw.secondary_shader,
   };

   jm_pack_primitive(f->job, &prim, count, base_vertex);

   pan_section_pack(f->job, MALLOC_VERTEX_JOB, INSTANCE_COUNT, cfg) {
      cfg.count = instance_count;
   }

   if (indexed) {
      pan_section_pack(f->job, MALLOC_VERTEX_JOB, INDICES, cfg) {
         cfg.address = f->draw.index_buffer_dev_addr +
                       (uint64_t)args[2] * f->draw.index_size;
      }
   }

   if (f->draw.first_vertex_sysval)
      *f->draw.first_vertex_sysval = (uint32_t)base_vertex;
   if (f->draw.base_instance_sysval)
      *f->draw.base_instance_sysval = first_instance;

   /* Per-instance attributes: fold firstInstance * stride into the descriptor
    * offset, like emit_vs_attrib() does for direct draws. Starting over from
    * the offset recorded at that time keeps this idempotent when the command
    * buffer is submitted again. ATTRIBUTE.Offset is a 32-bit integer in word
    * 2 of the descriptor, and the hardware adds it with wrapping arithmetic.
    */
   for (uint32_t i = 0; i < f->draw.inst_attrib_count; i++) {
      const struct panvk_jm_inst_attrib *a = &f->draw.inst_attribs[i];

      a->desc->opaque[2] = a->base_offset + first_instance * a->stride;
   }

   return true;
}

/* Finish a recorded wireframe draw (PANVK_JM_POLY_DRAW) once its indices have
 * been expanded: the job was recorded for the largest possible number of
 * indices, `index_count` is how many there really are. Everything else about
 * the job (the index buffer, the instances, the sysvals) was final when it was
 * recorded. */
bool
panvk_per_arch(jm_apply_poly_draw)(struct panvk_jm_indirect_fixup *f,
                                   uint32_t index_count)
{
   assert(f->kind == PANVK_JM_POLY_DRAW);

   if (!index_count)
      return false;

   const struct jm_prim_params prim = {
      .draw_mode = f->poly.draw_mode,
      .index_size = sizeof(uint32_t),
      .secondary = f->poly.secondary_shader,
   };

   jm_pack_primitive(f->job, &prim, index_count, f->poly.base_vertex);
   return true;
}

static void
v9_fx_unsupported(const char *what)
{
   static bool warned;

   if (warned)
      return;

   warned = true;
   mesa_logw("panvk: the stores and atomics of a vertex shader are not run "
             "for %s",
             what);
}

/* vertexPipelineStoresAndAtomics.
 *
 * A vertex shader that does stores or atomics has one more variant,
 * PANVK_VS_VARIANT_FX, and loses them in the variants the draw itself runs
 * (the reason is in panvk_vX_shader.c, above panvk_lower_vs_fx()). The FX
 * variant runs as a compute job in front of the draw, like the XFB variant,
 * with one thread for every vertex of the draw and every instance.
 *
 * An indexed draw has a thread for every entry of its index buffer, which
 * reads the index itself: a vertex that is not in the index buffer has no
 * thread, one that is in it twice has two (the number of invocations of a
 * vertex shader with side effects is up to the implementation), and the
 * restart index has none.
 *
 * It runs whatever the rasterizer discard state is, for every view of a
 * multiview draw, and conditional rendering turns it into a NULL job like it
 * does for the draw. Indirect draws don't run it: their counts are only known
 * when the batch is submitted. */
static VkResult
launch_fx_v9(struct panvk_cmd_buffer *cmdbuf,
             const struct panvk_draw_data *draw)
{
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;

   const struct panvk_shader_variant *fx =
      panvk_shader_fx_variant(gfx->vs.shader);

   if (!fx || !panvk_priv_mem_check_alloc(fx->code_mem) ||
       !panvk_priv_mem_check_alloc(fx->spds.pos_triangles))
      return VK_SUCCESS;

   if (draw->info.indirect.buffer) {
      v9_fx_unsupported("indirect draws");
      return VK_SUCCESS;
   }

   /* The draw as recorded: a wireframe draw is drawn with other indices, but
    * it is the vertices of the original that run the shader. */
   const struct panvk_draw_info *info =
      draw->query_info ? draw->query_info : &draw->info;

   const uint32_t index_size = info->index.index_size;

   if (index_size && info->index.buffer_dev_addr) {
      gfx->sysvals.fx.index_addr =
         info->index.buffer_dev_addr + (uint64_t)info->index.offset * index_size;
      gfx->sysvals.fx.index_shift = util_logbase2(index_size);
      gfx->sysvals.fx.restart_enable = info->index.restart_enable;
      gfx->sysvals.fx.restart_index =
         index_size == 4 ? UINT32_MAX : (1u << (index_size * 8)) - 1;
   } else {
      gfx->sysvals.fx.index_addr = 0;
      gfx->sysvals.fx.index_shift = 0;
      gfx->sysvals.fx.restart_enable = 0;
      gfx->sysvals.fx.restart_index = 0;
   }

   struct pan_ptr fx_push_uniforms;
   VkResult result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, fx, &fx_push_uniforms, 1);
   if (result != VK_SUCCESS)
      return result;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   batch->tlsinfo.tls.size = MAX2(batch->tlsinfo.tls.size, fx->info.tls_size);

   /* The resource table was built for the hardware variant of the same vertex
    * shader: all variants share the descriptor layout. The attributes are
    * fetched at the index the shader reads, plus the draw's vertex offset
    * (first vertex). */
   const struct pan_compute_dim dim = {
      .x = info->vertex.count,
      .y = info->instance.count,
      .z = 1,
   };
   void *job;
   result = panvk_per_arch(jm_emit_vertex_compute_job)(
      cmdbuf, panvk_priv_mem_dev_addr(fx->spds.pos_triangles), &dim,
      (uint32_t)info->vertex.base, gfx->vs.desc.res_table,
      fx_push_uniforms.gpu, fx->fau.total_count, draw->tls, &job);
   if (result != VK_SUCCESS)
      return result;

   panvk_per_arch(jm_cond_render_track_job)(cmdbuf, job, MALI_JOB_TYPE_COMPUTE);
   return VK_SUCCESS;
}

/* Transform feedback. The XFB variant of the vertex shader (see
 * PANVK_VS_VARIANT_XFB) writes the captured outputs to global memory instead of
 * the varying buffers. Like on CSF (csf/panvk_vX_cmd_draw.c) it runs as a
 * compute job in front of the draw, one thread per vertex and instance.
 *
 * The CSF command stream keeps the byte offsets in memory and bumps them after
 * every draw. A job chain can't do that, so the shader is pointed at a small
 * per-draw cell instead (xfb.offset_ptr) and the queue fills it in when the
 * batch is submitted, while it walks the XFB fixups in recording order (see
 * panvk_jm_resolve_xfb_draw()). Everything about the capture offsets is then
 * plain CPU arithmetic on draw sizes that are known at recording time.
 *
 * Same limits as the CSF path: indirect draws aren't captured, and indexed
 * draws capture their vertices in order instead of going through the index
 * buffer. */
static VkResult
launch_xfb_v9(struct panvk_cmd_buffer *cmdbuf,
              const struct panvk_draw_data *draw)
{
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;

   if (!gfx->xfb.enabled || draw->info.indirect.buffer)
      return VK_SUCCESS;

   const struct panvk_shader_variant *xfb =
      panvk_shader_xfb_variant(gfx->vs.shader);

   if (!xfb || !panvk_priv_mem_check_alloc(xfb->code_mem) ||
       !panvk_priv_mem_check_alloc(xfb->spds.pos_triangles))
      return VK_SUCCESS;

   /* How much each bound buffer grows by. The queue can only account for what
    * fits in 32 bits (that is also the largest capture buffer we advertise). */
   const uint64_t invocations =
      (uint64_t)draw->info.vertex.count * draw->info.instance.count;
   uint32_t bytes[PANVK_MAX_XFB_BUFFERS] = {0};

   for (uint32_t i = 0; i < PANVK_MAX_XFB_BUFFERS; i++) {
      const uint32_t stride = xfb->xfb_stride[i];

      if (!stride)
         continue;

      if (!gfx->xfb.buffers[i].address || invocations > UINT32_MAX / stride)
         return VK_SUCCESS;

      bytes[i] = invocations * stride;
   }

   struct pan_ptr cell = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, PANVK_MAX_XFB_BUFFERS * sizeof(uint32_t),
      sizeof(uint64_t));
   if (!cell.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   memset(cell.cpu, 0, PANVK_MAX_XFB_BUFFERS * sizeof(uint32_t));

   for (uint32_t i = 0; i < PANVK_MAX_XFB_BUFFERS; i++) {
      gfx->sysvals.xfb.base[i] = gfx->xfb.buffers[i].address;
      gfx->sysvals.xfb.offset_ptr[i] = cell.gpu + i * sizeof(uint32_t);
   }
   gfx->sysvals.xfb.num_vertices = draw->info.vertex.count;

   struct pan_ptr xfb_push_uniforms;
   VkResult result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, xfb, &xfb_push_uniforms, 1);
   if (result != VK_SUCCESS)
      return result;
   gfx->xfb.push_uniforms = xfb_push_uniforms.gpu;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   batch->tlsinfo.tls.size = MAX2(batch->tlsinfo.tls.size, xfb->info.tls_size);

   /* The resource table was built for the hardware variant of the same vertex
    * shader: both variants share the descriptor layout. */
   const struct pan_compute_dim dim = {
      .x = draw->info.vertex.count,
      .y = draw->info.instance.count,
      .z = 1,
   };
   void *job;
   result = panvk_per_arch(jm_emit_vertex_compute_job)(
      cmdbuf, panvk_priv_mem_dev_addr(xfb->spds.pos_triangles), &dim,
      (uint32_t)draw->info.vertex.base, gfx->vs.desc.res_table,
      xfb_push_uniforms.gpu, xfb->fau.total_count, draw->tls, &job);
   if (result != VK_SUCCESS)
      return result;

   struct panvk_jm_indirect_fixup fixup = {
      .kind = PANVK_JM_JOB_XFB,
      .job = job,
      .enabled = true,
      .cond = panvk_per_arch(jm_cond_render_ref)(cmdbuf),
      .xfb_draw = {.cell = cell.cpu},
   };
   for (uint32_t i = 0; i < PANVK_MAX_XFB_BUFFERS; i++) {
      fixup.xfb_draw.bytes[i] = bytes[i];
      fixup.xfb_draw.size[i] = gfx->xfb.buffers[i].size;
   }
   panvk_per_arch(jm_job_type_xor)(fixup.type_xor, MALI_JOB_TYPE_NULL,
                                   MALI_JOB_TYPE_COMPUTE);

   util_dynarray_append(&batch->indirect_fixups, fixup);
   return VK_SUCCESS;
}

/* variableMultisampleRate: a render pass without attachments takes the sample
 * count of its draws, and the draws of one pass may use different counts.
 * The FBD and the tiler context of a batch have a single sample count, so a
 * draw with another count closes the batch (its fragment job keeps the old
 * count) and the next batch is laid out with the new one. With attachments
 * the count is fixed by the attachments and nothing changes here.
 * Secondary command buffers are replayed into the primary on JM, so they are
 * covered as well. */
static void
v9_attachmentless_samples(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const uint32_t samples = MAX2(dyns->ms.rasterization_samples, 1);

   if (render->bound_attachments || dyns->rs.rasterizer_discard_enable ||
       samples == render->fb.nr_samples)
      return;

   if (cmdbuf->cur_batch && cmdbuf->cur_batch->fb.desc.gpu) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
   }

   render->fb.nr_samples = samples;

   /* cmd_select_tile_size() picks the tile size for the new count. */
   render->fb.layout.sample_count = 0;
}

static void
panvk_cmd_draw_v9(struct panvk_cmd_buffer *cmdbuf,
                  struct panvk_draw_data *draw)
{
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmdbuf->state.gfx.vs.shader);

   /* If there's no vertex shader, we can skip the draw. On v9 the vertex
    * program is an SPD, not an RSD. */
   /* PATCH v9: sepasang dengan fix di panvk_emit_vs_position_v9 --
    * cek alokasi harus ikut topology juga, bukan selalu pos_triangles,
    * kalau tidak draw titik (MESA_PRIM_POINTS) selalu di-skip diam-diam
    * walau shadernya valid (dialokasikan di slot pos_points, bukan
    * pos_triangles). */
   const bool pos_spd_alloc = draw->info.prim == MESA_PRIM_POINTS
                                 ? panvk_priv_mem_check_alloc(vs->spds.pos_points)
                                 : panvk_priv_mem_check_alloc(vs->spds.pos_triangles);
   if (!pos_spd_alloc)
      return;

   assert(cmdbuf->cur_batch);

   v9_attachmentless_samples(cmdbuf);

   /* Needs to be done before get_fs() is called because it depends on
    * fs.required being initialized. */
   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   /* Per-instance vertex attributes bake firstInstance * stride into their
    * descriptor offset (see emit_vs_attrib()). For an indirect draw,
    * firstInstance is not known when recording, so it is 0 here; the queue
    * adds firstInstance * stride to those descriptors once the arguments have
    * been read back (see record_inst_attrib() and jm_apply_indirect_draw()). */
   cmdbuf->state.gfx.vi.base_instance =
      draw->info.indirect.buffer ? 0 : (uint32_t)draw->info.instance.base;

   /* Job-index guard, same as the Bifrost path minus the copy-descriptor pilot
    * job. Done once per draw (and not per view) so that every view of a draw,
    * and its transform feedback job, land in the same batch: a draw needs up
    * to two jobs per view (the draw, and the stores and atomics of its vertex
    * shader) plus one for transform feedback. */
   {
      struct panvk_batch *cur = cmdbuf->cur_batch;

      if (cur->vtc_jc.job_index + 2 * cmdbuf->state.gfx.render.layer_count +
             2 >= UINT16_MAX) {
         panvk_per_arch(cmd_close_batch)(cmdbuf);
         panvk_per_arch(cmd_open_batch)(cmdbuf);
      }
   }

   /* Multiview is one draw per view, rendered to the layer with the view's
    * index, and the view index is passed to the shaders through the layer_id
    * sysval: the scheme the Bifrost backend uses. Without a view mask only
    * layer 0 is drawn (the Bifrost "filter by gl_Layer in the VS" lowering that
    * layered rendering needs doesn't exist for v9). */
   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
   const uint32_t pass_count = view_mask ? util_bitcount(view_mask) : 1;

   for (uint32_t pass = 0; pass < pass_count; pass++) {
      const uint32_t layer = view_mask ? u_bit_scan(&view_mask) : 0;

      draw->info.layer_id = layer;

      if (prepare_draw_v9(cmdbuf, draw, layer) != VK_SUCCESS)
         return;

      /* Read cmdbuf->cur_batch only after the draw has been prepared: the
       * job-index guard above can have switched to a new batch, and linking
       * the job into a stale, already-closed batch would silently drop it. */
      struct panvk_batch *batch = cmdbuf->cur_batch;

      /* The stores and atomics of the vertex shader run for every view (the
       * shader sees the view in gl_ViewIndex), in front of the draw. */
      if (launch_fx_v9(cmdbuf, draw) != VK_SUCCESS)
         return;

      /* The vertex shader outputs are captured once, whatever the number of
       * views. */
      if (pass == 0 && launch_xfb_v9(cmdbuf, draw) != VK_SUCCESS)
         return;

      /* An indirect draw is recorded as a NULL job: the queue reads the
       * arguments back and turns it into the real MALLOC_VERTEX job when the
       * batch is submitted. */
      pan_jc_add_job(&batch->vtc_jc,
                     draw->info.indirect.buffer ? MALI_JOB_TYPE_NULL
                                                : MALI_JOB_TYPE_MALLOC_VERTEX,
                     false, false, 0, 0, &draw->jobs.idvs, false);

      /* vkCmdDraw* is affected by conditional rendering. (An indirect draw
       * or a wireframe draw whose indices are expanded at submit time carries
       * the predicate in its own fixup.) */
      if (!draw->info.indirect.buffer && !draw->poly_deferred)
         panvk_per_arch(jm_cond_render_track_job)(
            cmdbuf, draw->jobs.idvs.cpu, MALI_JOB_TYPE_MALLOC_VERTEX);
   }

   /* The transform feedback / primitives generated queries that count this
    * draw. After the transform feedback job above: the queue has to know what
    * became of the capture. An indirect draw is counted through its own
    * fixup, once its arguments have been read. */
   if (!draw->info.indirect.buffer)
      panvk_per_arch(jm_query_track_draw)(
         cmdbuf, draw->query_info ? draw->query_info : &draw->info);

   clear_dirty_after_draw(cmdbuf);
}

/* fillModeNonSolid.
 *
 * The hardware has no polygon mode, so the triangles of a draw made with
 * VK_POLYGON_MODE_POINT or VK_POLYGON_MODE_LINE are drawn again as what the
 * mode makes of them:
 *
 *  - POINT: the same vertices, with the POINT_LIST topology. Nothing about the
 *    counts changes, so an indirect draw works as well.
 *  - LINE: the same vertices, with the LINE_LIST topology and an index buffer
 *    that holds the edges of the triangles (a-b, b-c, c-a for a list; every
 *    edge once for a strip or a fan). The edges of a non-indexed draw are
 *    known right now. The indices of an indexed draw may still be written by
 *    the GPU, so its edges are produced when the batch is submitted, like the
 *    arguments of an indirect draw (see PANVK_JM_POLY_DRAW).
 *
 * What is drawn filled instead (with a warning, once): LINE draws that are
 * indirect (their edge count isn't known when recording) and LINE draws while
 * transform feedback is active (the capture goes by the vertices of the draw
 * as recorded). Compared with the real thing the edges are line primitives:
 * face culling is not applied (the hardware only culls triangles), nor is
 * depth bias, and the provoking vertex of a flat varying and gl_PrimitiveID
 * follow the line rules.
 *
 * The queries (primitives generated, transform feedback) still count the
 * triangles of the draw as recorded: draw->query_info. */

static void
v9_fill_mode_unsupported(const char *what)
{
   static bool warned;

   if (warned)
      return;

   warned = true;
   mesa_logw("panvk: VK_POLYGON_MODE_LINE is not emulated for %s, such draws "
             "are drawn filled",
             what);
}

/* The topology is read from the dynamic graphics state all over the draw
 * code. Set it for the duration of a draw, and make sure the state that is
 * cached on it (the fragment shader state) is rebuilt for the next draw as
 * well. */
static void
v9_set_topology(struct panvk_cmd_buffer *cmdbuf, VkPrimitiveTopology topology)
{
   struct vk_dynamic_graphics_state *dyns = &cmdbuf->vk.dynamic_graphics_state;

   dyns->ia.primitive_topology = topology;
   BITSET_SET(dyns->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
}

static inline uint32_t
v9_poly_read_index(const void *src, uint32_t size, uint32_t i)
{
   const uint8_t *p = (const uint8_t *)src + (size_t)i * size;

   switch (size) {
   case 1:
      return *p;
   case 2: {
      uint16_t v;
      memcpy(&v, p, sizeof(v));
      return v;
   }
   default: {
      uint32_t v;
      memcpy(&v, p, sizeof(v));
      return v;
   }
   }
}

uint32_t
panvk_per_arch(jm_poly_expand_lines)(enum mesa_prim prim, const void *src,
                                     uint32_t src_size, uint32_t count,
                                     bool restart, uint32_t *dst)
{
   const uint32_t restart_index = src_size == 1   ? 0xffu
                                  : src_size == 2 ? 0xffffu
                                                  : 0xffffffffu;
   uint32_t *out = dst;

   /* The state of the primitive being assembled: how many of its vertices
    * have been seen, and the first two of a list triangle / the last two of a
    * strip / the hub and the last rim vertex of a fan. */
   uint32_t n = 0, v0 = 0, v1 = 0;

#define POLY_EDGE(a, b)                                                        \
   do {                                                                        \
      out[0] = (a);                                                            \
      out[1] = (b);                                                            \
      out += 2;                                                                \
   } while (0)

   for (uint32_t i = 0; i < count; i++) {
      const uint32_t v = src ? v9_poly_read_index(src, src_size, i) : i;

      if (restart && src && v == restart_index) {
         n = 0;
         continue;
      }

      if (n == 0) {
         v0 = v;
         n = 1;
         continue;
      }

      if (n == 1) {
         v1 = v;
         n = 2;
         continue;
      }

      switch (prim) {
      case MESA_PRIM_TRIANGLES:
         POLY_EDGE(v0, v1);
         POLY_EDGE(v1, v);
         POLY_EDGE(v, v0);
         n = 0;
         break;

      case MESA_PRIM_TRIANGLE_STRIP:
         /* The first triangle brings the edge of its first two vertices, each
          * one after it two new edges: to the previous vertex and to the one
          * before that. */
         if (n == 2)
            POLY_EDGE(v0, v1);
         POLY_EDGE(v1, v);
         POLY_EDGE(v0, v);
         v0 = v1;
         v1 = v;
         n = 3;
         break;

      case MESA_PRIM_TRIANGLE_FAN:
         /* Same, with the hub in place of the vertex before the previous. */
         if (n == 2)
            POLY_EDGE(v0, v1);
         POLY_EDGE(v1, v);
         POLY_EDGE(v0, v);
         v1 = v;
         n = 3;
         break;

      default:
         UNREACHABLE("not a triangle topology");
      }
   }

#undef POLY_EDGE

   return out - dst;
}

static void
panvk_cmd_draw_v9_fill_mode(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   struct vk_dynamic_graphics_state *dyns = &cmdbuf->vk.dynamic_graphics_state;
   const VkPolygonMode mode = dyns->rs.polygon_mode;

   /* Only triangles have a polygon mode, and the draws of the meta operations
    * are always filled. Without a rasterizer there is nothing to draw but the
    * transform feedback capture. */
   if ((mode != VK_POLYGON_MODE_LINE && mode != VK_POLYGON_MODE_POINT) ||
       gfx->vk_meta || dyns->rs.rasterizer_discard_enable ||
       u_reduced_prim(draw->info.prim) != MESA_PRIM_TRIANGLES) {
      panvk_cmd_draw_v9(cmdbuf, draw);
      return;
   }

   const VkPrimitiveTopology topology = dyns->ia.primitive_topology;
   const struct panvk_draw_info orig = draw->info;

   if (mode == VK_POLYGON_MODE_POINT) {
      draw->query_info = &orig;
      draw->info.prim = MESA_PRIM_POINTS;

      v9_set_topology(cmdbuf, VK_PRIMITIVE_TOPOLOGY_POINT_LIST);
      panvk_cmd_draw_v9(cmdbuf, draw);
      v9_set_topology(cmdbuf, topology);
      return;
   }

   /* VK_POLYGON_MODE_LINE */
   const bool indexed = orig.index.index_size != 0;

   if (draw->info.indirect.buffer) {
      v9_fill_mode_unsupported("indirect draws");
      panvk_cmd_draw_v9(cmdbuf, draw);
      return;
   }

   if (gfx->xfb.enabled) {
      v9_fill_mode_unsupported("draws that capture transform feedback");
      panvk_cmd_draw_v9(cmdbuf, draw);
      return;
   }

   /* Not even one triangle: nothing is drawn, nothing is counted. */
   const uint64_t capacity =
      panvk_jm_poly_line_capacity(orig.prim, orig.vertex.count);
   if (!capacity)
      return;

   if (capacity > PANVK_JM_POLY_MAX_INDICES || (indexed && !gfx->ib.buffer)) {
      v9_fill_mode_unsupported(indexed && !gfx->ib.buffer
                                  ? "draws without an index buffer"
                                  : "draws that large");
      panvk_cmd_draw_v9(cmdbuf, draw);
      return;
   }

   struct pan_ptr dst = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, capacity * sizeof(uint32_t), 64);
   if (!dst.gpu)
      return;

   draw->query_info = &orig;
   draw->info.prim = MESA_PRIM_LINES;
   draw->info.index.buffer_dev_addr = dst.gpu;
   draw->info.index.buffer_size = capacity * sizeof(uint32_t);
   draw->info.index.index_size = sizeof(uint32_t);
   draw->info.index.offset = 0;
   draw->info.index.restart_enable = false;

   if (indexed) {
      draw->info.vertex.count = capacity;

      draw->poly_deferred = true;
      draw->poly = (struct panvk_jm_poly_draw){
         .src_prim = orig.prim,
         .src_buffer = gfx->ib.buffer,
         .src_offset = gfx->ib.offset +
                       (uint64_t)orig.index.offset * orig.index.index_size,
         .src_index_size = orig.index.index_size,
         .src_count = orig.vertex.count,
         .restart = orig.index.restart_enable,
         .dst = dst.cpu,
         .dst_capacity = capacity,
      };
   } else {
      /* The vertices are numbered 0, 1, 2, ..., and the job adds the first
       * vertex (draw->info.vertex.base) to every index, as it did for the
       * non-indexed draw. */
      draw->info.vertex.count = panvk_per_arch(jm_poly_expand_lines)(
         orig.prim, NULL, 0, orig.vertex.count, false, dst.cpu);
   }

   v9_set_topology(cmdbuf, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
   panvk_cmd_draw_v9(cmdbuf, draw);
   v9_set_topology(cmdbuf, topology);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDraw)(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                        uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || vertexCount == 0)
      return;

   /* gl_BaseVertexARB is a signed integer, and it should expose the value of
    * firstVertex in a non-indexed draw. */
   assert(firstVertex < INT32_MAX);

   /* gl_BaseInstance is a signed integer, and it should expose the value of
    * firstInstance. */
   assert(firstInstance < INT32_MAX);

   struct panvk_draw_data draw = {
      .info = {
         .vertex.base = firstVertex,
         .vertex.count = vertexCount,
         .instance.base = firstInstance,
         .instance.count = instanceCount,
         .prim = panvk_get_client_prim(cmdbuf),
         .draw_id = cmdbuf->draw_id,
      },
      .vertex_range = vertexCount,
   };

   panvk_cmd_draw_v9_fill_mode(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                               uint32_t indexCount, uint32_t instanceCount,
                               uint32_t firstIndex, int32_t vertexOffset,
                               uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || indexCount == 0)
      return;

   assert(firstInstance < INT32_MAX);

   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(cmdbuf, firstIndex),
         .vertex.base = vertexOffset,
         .vertex.count = indexCount,
         .instance.base = firstInstance,
         .instance.count = instanceCount,
         .prim = panvk_get_client_prim(cmdbuf),
         .draw_id = cmdbuf->draw_id,
      },
      .vertex_range = indexCount,
   };

   panvk_cmd_draw_v9_fill_mode(cmdbuf, &draw);
}

static void
panvk_cmd_draw_indirect_v9(struct panvk_cmd_buffer *cmdbuf,
                           struct panvk_buffer *buffer, VkDeviceSize offset,
                           uint32_t drawCount, uint32_t stride, bool indexed,
                           struct panvk_buffer *count_buffer,
                           VkDeviceSize count_offset)
{
   if (drawCount == 0)
      return;

   /* Same contract as the Bifrost helpers: with an unset index buffer there
    * is nothing to read for an indexed draw. */
   if (indexed && !cmdbuf->state.gfx.ib.dev_addr)
      return;

   const uint32_t cmd_size = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                     : sizeof(VkDrawIndirectCommand);
   if (!stride)
      stride = cmd_size;

   for (uint32_t i = 0; i < drawCount; i++) {
      const VkDeviceSize cmd_offset = offset + (VkDeviceSize)i * stride;

      /* Counts are placeholders: they only have to be valid enough for the
       * descriptors to be built; the real values are patched in when the
       * batch is submitted. For the *IndirectCount variants, drawCount is
       * maxDrawCount and the placeholders past the real count are turned
       * into NULL jobs at that point. */
      struct panvk_draw_data draw = {
         .info = {
            .index = panvk_draw_info_index(cmdbuf, 0),
            .vertex.count = 3,
            .instance.count = 1,
            .prim = panvk_get_client_prim(cmdbuf),
            .draw_id = i,
            .indirect = {
               .buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, cmd_offset),
               .buffer = buffer,
               .offset = cmd_offset,
               .draw_count = 1,
               .stride = stride,
               .count_buffer = count_buffer,
               .count_offset = count_offset,
               .count_index = i,
            },
         },
         .vertex_range = 3,
      };

      if (!indexed) {
         draw.info.index.buffer_dev_addr = 0;
         draw.info.index.index_size = 0;
      }

      panvk_cmd_draw_v9_fill_mode(cmdbuf, &draw);
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirect)(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                                VkDeviceSize offset, uint32_t drawCount,
                                uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   panvk_cmd_draw_indirect_v9(cmdbuf, buffer, offset, drawCount, stride,
                              false, NULL, 0);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexedIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer, VkDeviceSize offset,
                                       uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   panvk_cmd_draw_indirect_v9(cmdbuf, buffer, offset, drawCount, stride, true,
                              NULL, 0);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirectCount)(VkCommandBuffer commandBuffer,
                                     VkBuffer _buffer, VkDeviceSize offset,
                                     VkBuffer countBuffer,
                                     VkDeviceSize countBufferOffset,
                                     uint32_t maxDrawCount, uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(panvk_buffer, count_buffer, countBuffer);

   panvk_cmd_draw_indirect_v9(cmdbuf, buffer, offset, maxDrawCount, stride,
                              false, count_buffer, countBufferOffset);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexedIndirectCount)(VkCommandBuffer commandBuffer,
                                            VkBuffer _buffer,
                                            VkDeviceSize offset,
                                            VkBuffer countBuffer,
                                            VkDeviceSize countBufferOffset,
                                            uint32_t maxDrawCount,
                                            uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(panvk_buffer, count_buffer, countBuffer);

   panvk_cmd_draw_indirect_v9(cmdbuf, buffer, offset, maxDrawCount, stride,
                              true, count_buffer, countBufferOffset);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                  const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;
   bool resuming = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;

   if (resuming && cmdbuf->cur_batch) {
      state->render.flags = pRenderingInfo->flags;
   } else {
      if (cmdbuf->cur_batch)
         panvk_per_arch(cmd_close_batch)(cmdbuf);

      panvk_per_arch(cmd_init_render_state)(cmdbuf, pRenderingInfo);
      cmdbuf->state.gfx.render.fb.needs_load = !resuming;
   }

   state->render.active = true;

   if (!cmdbuf->cur_batch)
      panvk_per_arch(cmd_open_batch)(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndRendering)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   cmdbuf->state.gfx.render.active = false;

   if (!(cmdbuf->state.gfx.render.flags & VK_RENDERING_SUSPENDING_BIT)) {
      const struct pan_fb_load *fb_load = &cmdbuf->state.gfx.render.fb.load;
      bool always_load = fb_load->z.always || fb_load->s.always;
      for (unsigned rt = 0; rt < PAN_MAX_RTS; rt++) {
         if (fb_load->rts[rt].always)
            always_load = true;
      }

      if (always_load)
         panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);

      cmdbuf->state.gfx.render.fb.needs_store = true;

      panvk_per_arch(cmd_close_batch)(cmdbuf);
      cmdbuf->cur_batch = NULL;
      panvk_per_arch(cmd_meta_resolve_attachments)(cmdbuf);
   }
}

#endif /* PAN_ARCH >= 9 */

/* VK_EXT_multi_draw. Every draw is its own job on the Job Manager anyway, so
 * the "batching" this extension allows boils down to looping over the regular
 * single-draw entrypoints (which are defined above for all JM archs). */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawMultiEXT)(VkCommandBuffer commandBuffer,
                                uint32_t drawCount,
                                const VkMultiDrawInfoEXT *pVertexInfo,
                                uint32_t instanceCount, uint32_t firstInstance,
                                uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (!drawCount || !pVertexInfo)
      return;

   if (!stride)
      stride = sizeof(VkMultiDrawInfoEXT);

   const uint8_t *cur = (const uint8_t *)pVertexInfo;
   for (uint32_t i = 0; i < drawCount; i++, cur += stride) {
      const VkMultiDrawInfoEXT *info = (const VkMultiDrawInfoEXT *)cur;

      /* gl_DrawID of the draw being recorded. */
      cmdbuf->draw_id = i;
      panvk_per_arch(CmdDraw)(commandBuffer, info->vertexCount, instanceCount,
                              info->firstVertex, firstInstance);
   }
   cmdbuf->draw_id = 0;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawMultiIndexedEXT)(VkCommandBuffer commandBuffer,
                                       uint32_t drawCount,
                                       const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                                       uint32_t instanceCount,
                                       uint32_t firstInstance, uint32_t stride,
                                       const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (!drawCount || !pIndexInfo)
      return;

   if (!stride)
      stride = sizeof(VkMultiDrawIndexedInfoEXT);

   const uint8_t *cur = (const uint8_t *)pIndexInfo;
   for (uint32_t i = 0; i < drawCount; i++, cur += stride) {
      const VkMultiDrawIndexedInfoEXT *info =
         (const VkMultiDrawIndexedInfoEXT *)cur;
      /* When pVertexOffset is provided it replaces every per-draw offset. */
      const int32_t vertex_offset =
         pVertexOffset ? *pVertexOffset : info->vertexOffset;

      /* gl_DrawID of the draw being recorded. */
      cmdbuf->draw_id = i;
      panvk_per_arch(CmdDrawIndexed)(commandBuffer, info->indexCount,
                                     instanceCount, info->firstIndex,
                                     vertex_offset, firstInstance);
   }
   cmdbuf->draw_id = 0;
}
