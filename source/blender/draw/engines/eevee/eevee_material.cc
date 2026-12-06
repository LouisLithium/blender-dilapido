/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "BLI_time.h"
#include "DNA_material_types.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "BKE_image.hh"
#include "BKE_lib_id.hh"
#include "BKE_material.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_scene.hh"

#include "NOD_shader.h"

#include "eevee_instance.hh"
#include "eevee_material.hh"

namespace blender::eevee {

/* -------------------------------------------------------------------- */
/** \name Material
 *
 * \{ */

MaterialModule::MaterialModule(Instance &inst) : inst_(inst)
{
  {
    diffuse_mat = BKE_id_new_nomain<blender::Material>("EEVEE default diffuse");
    bNodeTree *ntree = diffuse_mat->nodetree;
    diffuse_mat->surface_render_method = MA_SURFACE_METHOD_FORWARD;

    /* Use 0.18 as it is close to middle gray. Middle gray is typically defined as 18% reflectance
     * of visible light and commonly used for VFX balls. */
    bNode *bsdf = bke::node_add_static_node(nullptr, *ntree, SH_NODE_BSDF_DIFFUSE);
    bNodeSocket *base_color = bke::node_find_socket(*bsdf, SOCK_IN, "Color"_ustr);
    copy_v3_fl((static_cast<bNodeSocketValueRGBA *>(base_color->default_value))->value, 0.18f);

    bNode *output = bke::node_add_static_node(nullptr, *ntree, SH_NODE_OUTPUT_MATERIAL);

    bke::node_add_link(*ntree,
                       *bsdf,
                       *bke::node_find_socket(*bsdf, SOCK_OUT, "BSDF"_ustr),
                       *output,
                       *bke::node_find_socket(*output, SOCK_IN, "Surface"_ustr));

    bke::node_set_active(*ntree, *output);
  }
  {
    metallic_mat = BKE_id_new_nomain<blender::Material>("EEVEE default metal");
    bNodeTree *ntree = metallic_mat->nodetree;
    metallic_mat->surface_render_method = MA_SURFACE_METHOD_FORWARD;

    bNode *bsdf = bke::node_add_static_node(nullptr, *ntree, SH_NODE_BSDF_GLOSSY);
    bNodeSocket *base_color = bke::node_find_socket(*bsdf, SOCK_IN, "Color"_ustr);
    copy_v3_fl((static_cast<bNodeSocketValueRGBA *>(base_color->default_value))->value, 1.0f);
    bNodeSocket *roughness = bke::node_find_socket(*bsdf, SOCK_IN, "Roughness"_ustr);
    (static_cast<bNodeSocketValueFloat *>(roughness->default_value))->value = 0.0f;

    bNode *output = bke::node_add_static_node(nullptr, *ntree, SH_NODE_OUTPUT_MATERIAL);

    bke::node_add_link(*ntree,
                       *bsdf,
                       *bke::node_find_socket(*bsdf, SOCK_OUT, "BSDF"_ustr),
                       *output,
                       *bke::node_find_socket(*output, SOCK_IN, "Surface"_ustr));

    bke::node_set_active(*ntree, *output);
  }
  {
    default_surface = reinterpret_cast<blender::Material *>(BKE_id_copy_ex(
        nullptr, &BKE_material_default_surface()->id, nullptr, LIB_ID_COPY_LOCALIZE));
    default_volume = reinterpret_cast<blender::Material *>(BKE_id_copy_ex(
        nullptr, &BKE_material_default_volume()->id, nullptr, LIB_ID_COPY_LOCALIZE));
  }
  {
    error_mat_ = BKE_id_new_nomain<blender::Material>("EEVEE default error");
    bNodeTree *ntree = error_mat_->nodetree;

    /* Use emission and output material to be compatible with both World and Material. */
    bNode *bsdf = bke::node_add_static_node(nullptr, *ntree, SH_NODE_EMISSION);
    bNodeSocket *color = bke::node_find_socket(*bsdf, SOCK_IN, "Color"_ustr);
    copy_v3_fl3(
        (static_cast<bNodeSocketValueRGBA *>(color->default_value))->value, 1.0f, 0.0f, 1.0f);

    bNode *output = bke::node_add_static_node(nullptr, *ntree, SH_NODE_OUTPUT_MATERIAL);

    bke::node_add_link(*ntree,
                       *bsdf,
                       *bke::node_find_socket(*bsdf, SOCK_OUT, "Emission"_ustr),
                       *output,
                       *bke::node_find_socket(*output, SOCK_IN, "Surface"_ustr));

    bke::node_set_active(*ntree, *output);
  }

  for (auto &buf : texture_lod_bufs_) {
    buf = std::make_unique<TextureLodBuf>("TextureLod");
    buf->clear_to_zero();
  }
  texture_lod_feedback_.resize(texture_lod_bufs_[0]->size());
  texture_lod_feedback_.fill(0);
  texture_tile_buf_.clear_to_zero();
  texture_tile_feedback_.resize(texture_tile_buf_.size());
  texture_tile_feedback_.fill(0);
  texture_page_info_buf_.clear_to_zero();
}

MaterialModule::~MaterialModule()
{
  BKE_id_free(nullptr, metallic_mat);
  BKE_id_free(nullptr, diffuse_mat);
  BKE_id_free(nullptr, default_surface);
  BKE_id_free(nullptr, default_volume);
  BKE_id_free(nullptr, error_mat_);
}

void MaterialModule::begin_sync()
{
  float frame = BKE_scene_frame_get(inst_.scene);

  Scene *scene = inst_.scene;
  bool frame_change = assign_if_different(material_frame, frame);
  bool time_change = assign_if_different(material_time, float(FRA2TIME(frame)));

  material_time_changed = (time_change || frame_change);

  inst_.uniform_data.data.scene.time = material_time;
  inst_.uniform_data.data.scene.frame = material_frame;

  queued_shaders_count = 0;
  queued_textures_count = 0;
  queued_optimize_shaders_count = 0;

  material_override = DEG_get_evaluated(inst_.depsgraph, inst_.view_layer->mat_override);

  uint64_t next_update = GPU_pass_global_compilation_count();
  gpu_pass_last_update_ = gpu_pass_next_update_;
  gpu_pass_next_update_ = next_update;

  /* Drop least-recently-used streamed textures if the VRAM budget is exceeded. */
  // BKE_image_texture_streaming_evict();

  /* Read the feedback buffer written two frames ago. The delay gives the GPU
   * time to finish the previous draws without stalling the current frame. */
  const int read_index = (texture_lod_write_index_ + 2) % 3;
  TextureLodBuf &read_buf = *texture_lod_bufs_[read_index];
  read_buf.async_flush_to_host();
  read_buf.read();
  texture_lod_feedback_.resize(read_buf.size());
  for (int64_t i : IndexRange(read_buf.size())) {
    texture_lod_feedback_[i] = read_buf[i];
  }
  texture_lod_write_index_ = (texture_lod_write_index_ + 1) % 3;
  texture_lod_bufs_[texture_lod_write_index_]->clear_to_zero();

  texture_tile_buf_.async_flush_to_host();
  texture_tile_buf_.read();
  texture_tile_feedback_.resize(texture_tile_buf_.size());
  for (int64_t i : IndexRange(texture_tile_buf_.size())) {
    texture_tile_feedback_[i] = texture_tile_buf_[i];
  }
  texture_tile_buf_.clear_to_zero();

  texture_page_info_buf_.clear_to_zero();

  texture_loading_queue_.clear();
  feedback_images_.clear();
  material_map_.clear();
  shader_map_.clear();
}

uint32_t MaterialModule::texture_feedback_get(blender::Image &image)
{
  /* The final offline pass must not refine LODs while samples are running.
   * Use the density snapshot taken after the pre-pass. */
  if (BKE_image_texture_streaming_final_pass()) {
    const uint32_t density = image.runtime->gpu_stream_density_final;
    return (density == 0) ? uint32_t(-1) : density;
  }

  const uint32_t index = image.runtime->gpu_info_index;
  if (index == uint32_t(-1) || index >= uint64_t(texture_lod_feedback_.size())) {
    return uint32_t(-1);
  }
  feedback_images_.add_overwrite(index, &image);
  const int64_t tile_index = int64_t(index) * 32;
  if (tile_index + 31 < texture_tile_feedback_.size()) {
    for (int w = 0; w < 32; w++) {
      const uint32_t value = texture_tile_feedback_[tile_index + w];
      if (value != 0) {
        image.runtime->gpu_stream_tiles[w] = value;
      }
    }
  }

  const int64_t info_base = int64_t(index) * 4;
  if (info_base + 3 < texture_page_info_buf_.size() && image.runtime->gpu_vt_enabled != 0) {
    texture_page_info_buf_[info_base + 0] = image.runtime->gpu_vt_grid_x |
                                            (image.runtime->gpu_vt_grid_y << 16);
    texture_page_info_buf_[info_base + 1] = image.runtime->gpu_vt_mip;
    texture_page_info_buf_[info_base + 2] = image.runtime->gpu_vt_enabled;
    texture_page_info_buf_[info_base + 3] = 0;
  }
  const uint32_t feedback = texture_lod_feedback_[index];
  if (feedback == 0) {
    /* Not sampled this frame. In the viewport, a stale density (for example
     * from before the image left the view) must not keep requesting a coarser
     * mip; keep the resident texture until the image is sampled again. */
    if (inst_.is_viewport()) {
      return uint32_t(-1);
    }
    /* Offline: keep the last known density so repeated passes can keep the
     * refined texture. */
    return (image.runtime->gpu_stream_density == 0) ? uint32_t(-1) :
                                                      image.runtime->gpu_stream_density;
  }
  image.runtime->gpu_stream_density = feedback;
  return feedback;
}

void MaterialModule::store_feedback_to_images()
{
  TextureLodBuf &buf = *texture_lod_bufs_[texture_lod_write_index_];
  buf.async_flush_to_host();
  buf.read();
  texture_tile_buf_.async_flush_to_host();
  texture_tile_buf_.read();
  for (auto item : feedback_images_.items()) {
    const uint32_t feedback = buf[item.key];
    if (feedback > 0) {
      item.value->runtime->gpu_stream_density = feedback;
    }
    const int64_t tile_index = int64_t(item.key) * 32;
    if (tile_index + 31 < texture_tile_buf_.size()) {
      for (int w = 0; w < 32; w++) {
        item.value->runtime->gpu_stream_tiles[w] = texture_tile_buf_[tile_index + w];
      }
    }
  }
}

void MaterialModule::queue_texture_loading(GPUMaterial *material)
{
  ListBaseT<GPUMaterialTexture> textures = GPU_material_textures(material);
  for (GPUMaterialTexture *tex : ListBaseWrapper<GPUMaterialTexture>(textures)) {
    if (tex->ima) {
      const bool use_tile_mapping = tex->tiled_mapping_name[0];
      ImageUser *iuser = tex->iuser_available ? &tex->iuser : nullptr;
      const uint32_t density_q = texture_feedback_get(*tex->ima);
      ImageGPUTextures gputex = BKE_image_get_gpu_material_texture_try(
          tex->ima, iuser, use_tile_mapping, density_q);
      if (*gputex.texture == nullptr) {
        texture_loading_queue_.append(tex);
      }
    }
  }
  texture_page_info_buf_.push_update();
}

void MaterialModule::end_sync()
{
  if (texture_loading_queue_.is_empty()) {
    return;
  }

  /* Many materials reference the same image. The GPU texture is cached per
   * (image, target, eye), so processing the same image more than once only
   * repeats decode/upload lookups. Keep the last reference per key so the
   * loaded frame/view matches the last material that requested it. */
  struct QueueKey {
    const void *image;
    bool use_tile_mapping;
    int eye;
  };
  Vector<GPUMaterialTexture *> unique_queue;
  Vector<QueueKey> unique_keys;
  unique_queue.reserve(texture_loading_queue_.size());
  unique_keys.reserve(texture_loading_queue_.size());
  for (GPUMaterialTexture *tex : texture_loading_queue_) {
    const QueueKey key{static_cast<const void *>(tex->ima),
                       tex->tiled_mapping_name[0] != '\0',
                       tex->iuser_available ? tex->iuser.multiview_eye : 0};
    int existing = -1;
    for (int i = 0; i < unique_keys.size(); i++) {
      if (unique_keys[i].image == key.image &&
          unique_keys[i].use_tile_mapping == key.use_tile_mapping &&
          unique_keys[i].eye == key.eye)
      {
        existing = i;
        break;
      }
    }
    if (existing >= 0) {
      unique_queue[existing] = tex;
    }
    else {
      unique_keys.append(key);
      unique_queue.append(tex);
    }
  }

  if (std::getenv("BLENDER_EEVEE_TEX_NO_DEDUP")) {
    unique_queue = texture_loading_queue_;
  }

  if (std::getenv("BLENDER_EEVEE_TEX_STATS")) {
    printf("EEVEE_TEX_QUEUE entries=%zu unique=%zu\n",
           size_t(texture_loading_queue_.size()),
           size_t(unique_queue.size()));
    fflush(stdout);
  }

  if (inst_.is_viewport()) {
    /* Avoid ghosting of textures. */
    inst_.sampling.reset();
  }

  GPU_debug_group_begin("Texture Loading");

  BKE_image_texture_streaming_staging_begin_frame();

  /* The .tx path reads only the requested mip; preloading the full ImBuf would defeat the RAM
   * savings. For images that will be decoded from the source (LOD < 2 or no .tx cache), decode
   * in parallel here so the serial GPU upload below only has to create textures. */
  const bool streaming = BKE_image_texture_streaming_enabled();
  Vector<GPUMaterialTexture *> preload_queue;
  int tx_prefetch_count = 0;
  uint64_t lod_sum = 0;
  int lod_min = 99;
  int lod_max = -1;
  if ((!inst_.is_viewport() || !streaming) &&
      std::getenv("BLENDER_EEVEE_TEX_NO_PRELOAD") == nullptr)
  {
    preload_queue.reserve(unique_queue.size());
    for (GPUMaterialTexture *tex : unique_queue) {
      ImageUser *iuser = tex->iuser_available ? &tex->iuser : nullptr;
      BKE_image_get_tile(tex->ima, 0);
      const uint32_t density_q = texture_feedback_get(*tex->ima);
      const int lod = BKE_image_texture_streaming_material_lod(tex->ima, iuser, density_q);
      lod_sum += uint64_t(lod);
      lod_min = std::min(lod_min, lod);
      lod_max = std::max(lod_max, lod);
      if (BKE_image_texture_streaming_material_needs_full_preload(tex->ima, iuser, density_q)) {
        preload_queue.append(tex);
      }
      else if (BKE_image_texture_streaming_prefetch_material(tex->ima, iuser, density_q)) {
        tx_prefetch_count++;
      }
    }
  }

  if (std::getenv("BLENDER_EEVEE_TEX_STATS")) {
    printf("EEVEE_TEX_PRELOAD unique=%zu preload=%zu tx_prefetch=%d streaming=%d lod=%d..%d avg=%.1f\n",
           size_t(unique_queue.size()),
           size_t(preload_queue.size()),
           tx_prefetch_count,
           int(streaming),
           lod_min,
           lod_max,
           unique_queue.is_empty() ? 0.0 : double(lod_sum) / double(unique_queue.size()));
    fflush(stdout);
  }

  if (!preload_queue.is_empty()) {
    /* Load files from disk in a multithreaded manner. Allow better parallelism. */
    threading::parallel_for(preload_queue.index_range(), 1, [&](const IndexRange range) {
      for (auto i : range) {
        GPUMaterialTexture *tex = preload_queue[i];
        ImageUser *iuser = tex->iuser_available ? &tex->iuser : nullptr;
        BKE_image_get_tile(tex->ima, 0);
        threading::isolate_task([&]() {
          ImBuf *imbuf = BKE_image_acquire_ibuf(tex->ima, iuser, nullptr);
          BKE_image_release_ibuf(tex->ima, imbuf, nullptr);
        });
      }
    });
  }

  /* Tag time is not thread-safe. */
  for (GPUMaterialTexture *tex : unique_queue) {
    BKE_image_tag_time(tex->ima);
  }

  /* Avoid any leftover bind before BKE_image_get_gpu_material_texture which could cause assert
   * about missing specialization constants. */
  GPU_shader_unbind();

  /* Upload to the GPU (create gpu::Texture). This part still requires a valid GPU context and
   * is not easily parallelized. */
  const bool viewport_upload = inst_.is_viewport();
  if (viewport_upload && !unique_queue.is_empty()) {
    BKE_image_texture_streaming_viewport_mark_work();
  }
  for (GPUMaterialTexture *tex : unique_queue) {
    BLI_assert(tex->ima);
    GPU_debug_group_begin(tex->ima->id.name);

    const bool use_tile_mapping = tex->tiled_mapping_name[0];
    ImageUser *iuser = tex->iuser_available ? &tex->iuser : nullptr;
    const uint32_t density_q = texture_feedback_get(*tex->ima);
    if (viewport_upload && !BKE_image_texture_streaming_final_pass()) {
      const bool reserved = tex->ima->runtime->gpu_stream_upload_reserved != 0;
      /* Progressive viewport streaming: only a few texture uploads per frame.
       * Unprocessed images stay missing and are queued again next frame. */
      if (!reserved && !BKE_image_texture_streaming_viewport_take_upload_slot()) {
        BKE_image_texture_streaming_viewport_mark_work();
        GPU_debug_group_end();
        continue;
      }
      /* Interactive frames never stall on a decode that is still in flight. */
      if (!BKE_image_texture_streaming_mip_ready(tex->ima, iuser, density_q)) {
        BKE_image_texture_streaming_viewport_mark_work();
        GPU_debug_group_end();
        continue;
      }
      if (reserved) {
        tex->ima->runtime->gpu_stream_upload_reserved = 0;
      }
    }
    ImageGPUTextures gputex = BKE_image_get_gpu_material_texture(
        tex->ima, iuser, use_tile_mapping, density_q);

    /* Acquire the textures since they were not existing inside `PassBase::material_set()`. */
    inst_.manager->acquire_texture(*gputex.texture);
    if (gputex.tile_mapping) {
      inst_.manager->acquire_texture(*gputex.tile_mapping);
    }

    GPU_debug_group_end();
  }
  BKE_image_texture_streaming_staging_finish_uploads();
  GPU_debug_group_end();
  texture_loading_queue_.clear();
}

MaterialPass MaterialModule::material_pass_get(Object *ob,
                                               blender::Material *blender_mat,
                                               eMaterialPipeline pipeline_type,
                                               eMaterialGeometry geometry_type,
                                               eMaterialProbe probe_capture)
{
  bNodeTree *ntree = (blender_mat->nodetree != nullptr) ? blender_mat->nodetree :
                                                          default_surface->nodetree;

  /* We can't defer compilation in viewport image render, since we can't re-sync.(See #130235) */
  bool use_deferred_compilation = !inst_.is_viewport_image_render;

  const bool is_volume = ELEM(pipeline_type, MAT_PIPE_VOLUME_OCCUPANCY, MAT_PIPE_VOLUME_MATERIAL);
  blender::Material *default_mat = is_volume ? default_volume : default_surface;

  MaterialPass matpass = MaterialPass();
  matpass.gpumat = inst_.shaders.material_shader_get(
      blender_mat, ntree, pipeline_type, geometry_type, use_deferred_compilation, default_mat);

  queue_texture_loading(matpass.gpumat);

  const bool is_forward = ELEM(pipeline_type,
                               MAT_PIPE_FORWARD,
                               MAT_PIPE_PREPASS_FORWARD,
                               MAT_PIPE_PREPASS_FORWARD_VELOCITY,
                               MAT_PIPE_PREPASS_OVERLAP);

  switch (GPU_material_status(matpass.gpumat)) {
    case GPU_MAT_SUCCESS: {
      /* Determine optimization status for remaining compilations counter. */
      int optimization_status = GPU_material_optimization_status(matpass.gpumat);
      if (optimization_status == GPU_MAT_OPTIMIZATION_QUEUED) {
        queued_optimize_shaders_count++;
      }
      break;
    }
    case GPU_MAT_QUEUED:
      queued_shaders_count++;
      matpass.gpumat = inst_.shaders.material_shader_get(
          default_mat, default_mat->nodetree, pipeline_type, geometry_type, false, nullptr);
      break;
    case GPU_MAT_FAILED:
    default:
      matpass.gpumat = inst_.shaders.material_shader_get(
          error_mat_, error_mat_->nodetree, pipeline_type, geometry_type, false, nullptr);
      break;
  }
  /* Returned material should be ready to be drawn. */
  BLI_assert(GPU_material_status(matpass.gpumat) == GPU_MAT_SUCCESS);

  inst_.manager->register_layer_attributes(matpass.gpumat);

  const bool is_transparent = GPU_material_flag_get(matpass.gpumat, GPU_MATFLAG_TRANSPARENT);

  bool pass_updated = GPU_material_compilation_timestamp(matpass.gpumat) > gpu_pass_last_update_;

  if (inst_.is_viewport() && use_deferred_compilation && pass_updated) {
    inst_.sampling.reset();

    const bool has_displacement = GPU_material_has_displacement_output(matpass.gpumat) &&
                                  (blender_mat->displacement_method != MA_DISPLACEMENT_BUMP);
    const bool has_volume = GPU_material_has_volume_output(matpass.gpumat);

    if (((pipeline_type == MAT_PIPE_SHADOW) && (is_transparent || has_displacement)) || has_volume)
    {
      /* WORKAROUND: This is to avoid lingering shadows from default material.
       * Ideally, we should tag the caster object to update only the needed areas but that's a bit
       * more involved. */
      inst_.shadows.reset();
    }
  }

  if (is_volume || (is_forward && is_transparent)) {
    /* Sub pass is generated later. */
    matpass.sub_pass = nullptr;
  }
  else {
    const bool hide_from_raycast = ob->visibility_flag & OB_HIDE_RAYCAST;
    ShaderKey shader_key(matpass.gpumat, blender_mat, probe_capture, hide_from_raycast);

    PassMain::Sub *shader_sub = shader_map_.lookup_or_add_cb(shader_key, [&]() {
      /* First time encountering this shader. Create a sub that will contain materials using it. */
      return inst_.pipelines.material_add(
          ob, blender_mat, matpass.gpumat, pipeline_type, probe_capture);
    });

    if (shader_sub != nullptr) {
      /* Create a sub for this material as `shader_sub` is for sharing shader between materials. */
      matpass.sub_pass = &shader_sub->sub(GPU_material_get_name(matpass.gpumat));
      matpass.sub_pass->material_set(
          *inst_.manager, matpass.gpumat, true, inst_.anisotropic_filtering);
    }
    else {
      matpass.sub_pass = nullptr;
    }
  }

  return matpass;
}

Material &MaterialModule::material_sync(const ObjectHandle &ob_handle,
                                        blender::Material *blender_mat,
                                        eMaterialGeometry geometry_type,
                                        bool has_motion)
{
  Object *ob = ob_handle.object;
  bool hide_on_camera = ob->visibility_flag & OB_HIDE_CAMERA;

  if (geometry_type == MAT_GEOM_VOLUME) {
    MaterialKey material_key(
        blender_mat, geometry_type, MAT_PIPE_VOLUME_MATERIAL, ob->visibility_flag);
    Material &mat = material_map_.lookup_or_add_cb(material_key, [&]() {
      Material mat = {};
      mat.volume_occupancy = material_pass_get(
          ob, blender_mat, MAT_PIPE_VOLUME_OCCUPANCY, MAT_GEOM_VOLUME);
      mat.volume_material = material_pass_get(
          ob, blender_mat, MAT_PIPE_VOLUME_MATERIAL, MAT_GEOM_VOLUME);
      mat.has_volume = GPU_material_has_volume_output(mat.volume_material.gpumat);
      return mat;
    });
    return mat;
  }

  const bool use_forward_pipeline = (blender_mat->surface_render_method ==
                                     MA_SURFACE_METHOD_FORWARD);
  eMaterialPipeline surface_pipe, prepass_pipe;
  if (use_forward_pipeline) {
    surface_pipe = MAT_PIPE_FORWARD;
    prepass_pipe = has_motion ? MAT_PIPE_PREPASS_FORWARD_VELOCITY : MAT_PIPE_PREPASS_FORWARD;
  }
  else {
    surface_pipe = MAT_PIPE_DEFERRED;
    prepass_pipe = has_motion ? MAT_PIPE_PREPASS_DEFERRED_VELOCITY : MAT_PIPE_PREPASS_DEFERRED;
  }

  /**
   * NOTE: Use prepass_pipe instead of surface_pipe, since surface_pipe doesn't take velocity
   * variants into account, causing all users of the same material to use velocity or not based on
   * the first object that was synced.
   * Note that prepass already takes deferred vs forward into account.
   *
   * TODO: Find a cleaner solution.
   */
  MaterialKey material_key(blender_mat, geometry_type, prepass_pipe, ob->visibility_flag);

  Material &mat = material_map_.lookup_or_add_cb(material_key, [&]() {
    Material mat;
    if (inst_.is_baking()) {
      if (!(ob->visibility_flag & OB_HIDE_PROBE_VOLUME)) {
        mat.capture = material_pass_get(ob, blender_mat, MAT_PIPE_CAPTURE, geometry_type);
      }
      /* TODO(fclem): Still need the shading pass for correct attribute extraction. Would be better
       * to avoid this shader compilation in another context. */
      mat.shading = material_pass_get(ob, blender_mat, surface_pipe, geometry_type);
      mat.has_volume = false; /* TODO */
      mat.has_surface = GPU_material_has_surface_output(mat.shading.gpumat);
    }
    else {
      if (!hide_on_camera) {
        mat.prepass = material_pass_get(ob, blender_mat, prepass_pipe, geometry_type);
      }

      mat.shading = material_pass_get(ob, blender_mat, surface_pipe, geometry_type);
      if (hide_on_camera) {
        /* Only null the sub_pass.
         * `mat.shading.gpumat` is always needed for using the GPU_material API. */
        mat.shading.sub_pass = nullptr;
      }

      if (inst_.needs_lightprobe_sphere_passes() && !(ob->visibility_flag & OB_HIDE_PROBE_CUBEMAP))
      {
        mat.lightprobe_sphere_prepass = material_pass_get(
            ob, blender_mat, MAT_PIPE_PREPASS_DEFERRED, geometry_type, MAT_PROBE_REFLECTION);
        mat.lightprobe_sphere_shading = material_pass_get(
            ob, blender_mat, MAT_PIPE_DEFERRED, geometry_type, MAT_PROBE_REFLECTION);
      }

      if (inst_.needs_planar_probe_passes() && !(ob->visibility_flag & OB_HIDE_PROBE_PLANAR)) {
        mat.planar_probe_prepass = material_pass_get(
            ob, blender_mat, MAT_PIPE_PREPASS_PLANAR, geometry_type, MAT_PROBE_PLANAR);
        mat.planar_probe_shading = material_pass_get(
            ob, blender_mat, MAT_PIPE_DEFERRED, geometry_type, MAT_PROBE_PLANAR);
      }

      mat.has_surface = GPU_material_has_surface_output(mat.shading.gpumat);
      mat.has_volume = GPU_material_has_volume_output(mat.shading.gpumat);
      if (mat.has_volume && !hide_on_camera) {
        mat.volume_occupancy = material_pass_get(
            ob, blender_mat, MAT_PIPE_VOLUME_OCCUPANCY, geometry_type);
        mat.volume_material = material_pass_get(
            ob, blender_mat, MAT_PIPE_VOLUME_MATERIAL, geometry_type);
      }
    }

    if (!(ob->visibility_flag & OB_HIDE_SHADOW)) {
      mat.shadow = material_pass_get(ob, blender_mat, MAT_PIPE_SHADOW, geometry_type);
    }

    mat.is_alpha_blend_transparent = use_forward_pipeline &&
                                     GPU_material_flag_get(mat.shading.gpumat,
                                                           GPU_MATFLAG_TRANSPARENT);
    mat.has_transparent_shadows = blender_mat->blend_flag & MA_BL_TRANSPARENT_SHADOW &&
                                  GPU_material_flag_get(mat.shading.gpumat,
                                                        GPU_MATFLAG_TRANSPARENT);

    return mat;
  });

  return mat;
}

blender::Material *MaterialModule::material_from_slot(Object *ob, int slot)
{
  blender::Material *ma = BKE_object_material_get_eval(ob, slot + 1);
  if (ma == nullptr) {
    if (ob->type == OB_VOLUME) {
      return BKE_material_default_volume();
    }
    return BKE_material_default_surface();
  }
  return ma;
}

MaterialArray &MaterialModule::material_array_get(const ObjectHandle &ob_handle, bool has_motion)
{
  Object *ob = ob_handle.object;

  material_array_.materials.clear();
  material_array_.gpu_materials.clear();

  const int materials_len = BKE_object_material_used_with_fallback_eval(*ob);

  for (auto i : IndexRange(materials_len)) {
    blender::Material *blender_mat = (material_override) ? material_override :
                                                           material_from_slot(ob, i);
    Material &mat = material_sync(ob_handle, blender_mat, to_material_geometry(ob), has_motion);

    /* \note Perform a whole copy since next material_sync() can move the Material memory location
     * (i.e: because of its container growing) */
    material_array_.materials.append(mat);
    material_array_.gpu_materials.append(mat.shading.gpumat);
  }
  return material_array_;
}

Material MaterialModule::material_get(const ObjectHandle &ob_handle,
                                      bool has_motion,
                                      int mat_nr,
                                      eMaterialGeometry geometry_type)
{
  blender::Material *blender_mat = (material_override) ?
                                       material_override :
                                       material_from_slot(ob_handle.object, mat_nr);

  return material_sync(ob_handle, blender_mat, geometry_type, has_motion);
}

ShaderGroups MaterialModule::default_materials_load(bool block_until_ready)
{
  bool shaders_are_ready = true;
  auto request_shader =
      [&](blender::Material *mat, eMaterialPipeline pipeline, eMaterialGeometry geom) {
        GPUMaterial *gpu_mat = inst_.shaders.material_shader_get(
            mat, mat->nodetree, pipeline, geom, !block_until_ready, nullptr);
        shaders_are_ready = shaders_are_ready && GPU_material_status(gpu_mat) == GPU_MAT_SUCCESS;
      };

  request_shader(default_surface, MAT_PIPE_PREPASS_DEFERRED, MAT_GEOM_MESH);
  request_shader(default_surface, MAT_PIPE_PREPASS_DEFERRED_VELOCITY, MAT_GEOM_MESH);
  request_shader(default_surface, MAT_PIPE_DEFERRED, MAT_GEOM_MESH);
  request_shader(default_surface, MAT_PIPE_SHADOW, MAT_GEOM_MESH);

  return shaders_are_ready ? DEFAULT_MATERIALS : NONE;
}

/** \} */

}  // namespace blender::eevee
