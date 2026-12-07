/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_rect.h"

#include "GPU_framebuffer.hh"
#include "GPU_material.hh"
#include "GPU_pass.hh"
#include "GPU_state.hh"

#include "ED_screen.hh"
#include "ED_view3d.hh"

#include "DRW_render.hh"

#include "RE_pipeline.h"

#include "eevee_engine.h" /* Own include. */

#include "draw_view_data.hh"

#include "eevee_instance.hh"

#include "BKE_image.hh"

#include "DEG_depsgraph_query.hh"

#include <cstdlib>

namespace blender {

namespace eevee {

DrawEngine *Engine::create_instance()
{
  return new Instance();
}

void Engine::free_static()
{
  ShaderModule::module_free();
}

}  // namespace eevee

using namespace blender::eevee;

static void eevee_render(RenderEngine *engine, Depsgraph *depsgraph){
  Instance *instance = nullptr;

  Scene *scene = RE_GetScene(engine->re);
  SceneEEVEE *eevee = (scene != nullptr) ? &scene->eevee : nullptr;
  /* Offline renders must not reuse the viewport's or previous frame's density:
   * recompute it in the pre-pass, then snapshot it for the final pass. */
  BKE_image_texture_streaming_reset_density();

  auto eevee_render_to_image = [&](RenderEngine *engine, RenderLayer *layer, const rcti /*rect*/) {
    Render *render = engine->re;
    Object *camera_original_ob = RE_GetCamera(engine->re);
    const char *viewname = RE_GetActiveRenderView(engine->re);
    int size[2] = {engine->resolution_x, engine->resolution_y};

    /* Scene settings are authoritative and can change at runtime; environment
     * variables remain as an override for automated tests and experiments. */
    bool streaming_enabled = (eevee != nullptr) && eevee->use_texture_streaming;
    const char *env_dynamic = std::getenv("BLENDER_TEX_STREAM_DYNAMIC");
    if (env_dynamic != nullptr) {
      streaming_enabled = std::atoi(env_dynamic) != 0;
    }
    BKE_image_texture_streaming_set_enabled(streaming_enabled);
    if (eevee != nullptr) {
      BKE_image_texture_streaming_set_budget_mb(eevee->texture_streaming_budget_mb);
    }

    bool two_pass = streaming_enabled && (eevee != nullptr) &&
                    eevee->texture_streaming_prepass_lod > 0;
    if (std::getenv("BLENDER_TEX_STREAM_TWO_PASS") != nullptr) {
      two_pass = true;
    }
    const char *prepass_env = std::getenv("BLENDER_TEX_STREAM_PREPASS_LOD");
    int prepass_lod = (eevee != nullptr) ? eevee->texture_streaming_prepass_lod : 0;
    if (prepass_env != nullptr) {
      prepass_lod = std::atoi(prepass_env);
    }
    const int pass_count = two_pass ? 2 : 1;
    /* The instance renders the depsgraph evaluated scene, so the sample-count
     * override must be applied there. */
    Scene *eval_scene = DEG_get_evaluated_scene(depsgraph);
    SceneEEVEE *eval_eevee = (eval_scene != nullptr) ? &eval_scene->eevee : eevee;
    const int saved_render_samples = (eval_eevee != nullptr) ? eval_eevee->taa_render_samples : 0;
    if (std::getenv("BLENDER_TEX_STREAM_STATS") != nullptr) {
      printf("TEX_STREAM_RENDER scene=%s engine=%s res=%dx%d samples=%d prepass=%d "
             "budget=%d streaming=%d two_pass=%d\n",
             (scene != nullptr) ? scene->id.name + 2 : "(none)",
             (scene != nullptr) ? scene->r.engine : "(none)",
             engine->resolution_x,
             engine->resolution_y,
             saved_render_samples,
             prepass_lod,
             (eevee != nullptr) ? eevee->texture_streaming_budget_mb : 0,
             streaming_enabled ? 1 : 0,
             two_pass ? 1 : 0);
      fflush(stdout);
    }
    for (int pass = 0; pass < pass_count; pass++) {
      /* Only the last pass may block on texture decode; earlier feedback passes
       * stay non-blocking so viewport/pre-pass work is never stalled. */
      BKE_image_texture_streaming_set_final_pass(pass == (pass_count - 1));
      BKE_image_texture_streaming_reset_final_lod();
      if (pass == (pass_count - 1)) {
        BKE_image_texture_streaming_snapshot_density();
      }
      if (two_pass && prepass_lod > 0) {
        /* First pass renders with a coarse global LOD just to collect feedback.
         * The final pass then uses the per-image feedback. The pre-pass only
         * needs coverage, so keep it at one sample. */
        BKE_image_texture_streaming_set_forced_lod(pass == 0 ? prepass_lod : 0);
      }
      else {
        BKE_image_texture_streaming_set_forced_lod(-1);
      }

      /* Avoid leaking in the case of multiview. (see #145743) */
      delete instance;
      /* WORKAROUND: Fails if created in the parent scope. Must be because of lack of active
       * `DRWContext`. To be revisited. */
      instance = new Instance();

      rctf view_rect;
      rcti rect;
      RE_GetViewPlane(render, &view_rect, &rect);
      rcti visible_rect = rect;

      instance->init(size, &rect, &visible_rect, engine, depsgraph, camera_original_ob, layer);
      if (two_pass && prepass_lod > 0 && pass == 0) {
        /* Feedback-only pre-pass: no render result write, so it cannot blend
         * into the final image. */
        instance->render_feedback_only();
      }
      else {
        instance->render_frame(engine, layer, viewname);
      }
      if (two_pass) {
        /* Persist the requested texture densities so the second instance can
         * load smaller mip ranges. */
        instance->store_material_feedback();
      }
    }
    if (two_pass && prepass_lod > 0) {
      BKE_image_texture_streaming_set_forced_lod(-1);
    }
    BKE_image_texture_streaming_set_final_pass(false);
    if (eval_eevee != nullptr) {
      eval_eevee->taa_render_samples = saved_render_samples;
    }
  };

  auto eevee_store_metadata = [&](RenderResult *render_result) {
    instance->store_metadata(render_result);
  };

  DRW_render_to_image(engine, depsgraph, eevee_render_to_image, eevee_store_metadata);

  /* Leave a clean streaming state for the interactive viewport. The offline
   * pre-pass request densities and the experimental VT flags must not leak into
   * the viewport, otherwise it can sample the offline LODs/atlas after F12. */
  BKE_image_texture_streaming_reset_density();

  delete instance;

  /* Final renders synchronously release their GPU resources. Vulkan otherwise
   * keeps the render targets, shadow atlases and ray-tracing buffers in the
   * orphaned list until a later frame, which peaks VRAM when the viewport
   * immediately reallocates its own resources after F12. Background renders do
   * not share VRAM with a viewport and keep the asynchronous free path. */
  if (!G.background) {
    GPU_finish();
  }

  /* Enforce the residency budget only after the GPU has finished the frame and
   * no material still references the textures. This evicts least-recently-used
   * streaming mips without corrupting the frame that was just rendered. */
  const ImageTextureStreamingStats stream_stats = BKE_image_texture_streaming_stats();
  if (BKE_image_texture_streaming_enabled() && stream_stats.budget_bytes > 0 &&
      stream_stats.resident_bytes > stream_stats.budget_bytes)
  {
    if (G.background) {
      /* Background renders use the asynchronous free path above. */
      GPU_finish();
    }
    BKE_image_texture_streaming_trim_budget();
  }
  BKE_image_texture_streaming_clear_prefetch();

  if (std::getenv("BLENDER_TEX_STREAM_STATS") != nullptr) {
    const ImageTextureStreamingStats stats = BKE_image_texture_streaming_stats();
    printf("TEX_STREAM_STATS resident_mib=%.1f peak_mib=%.1f budget_mib=%.1f textures=%d "
           "evictions=%d prefetch_jobs=%d prefetch_ready=%d staged_uploads=%d "
           "udim_tx_tiles=%d udim_scaled_tiles=%d lod_bias=%d\n",
           double(stats.resident_bytes) / (1024.0 * 1024.0),
           double(stats.peak_bytes) / (1024.0 * 1024.0),
           double(stats.budget_bytes) / (1024.0 * 1024.0),
           stats.resident_textures,
           stats.evictions,
           stats.prefetch_jobs,
           stats.prefetch_ready,
           stats.staged_uploads,
           stats.udim_tx_tiles,
           stats.udim_scaled_tiles,
           stats.lod_bias);
    fflush(stdout);
  }
}

static void eevee_render_frame_finish(RenderEngine *engine)
{
  (void)engine;
}

static void eevee_render_update_passes(RenderEngine *engine, Scene *scene, ViewLayer *view_layer)
{
  Instance::update_passes(engine, scene, view_layer);
}

RenderEngineType DRW_engine_viewport_eevee_type = {
    /*next*/ nullptr,
    /*prev*/ nullptr,
    /*idname*/ "BLENDER_EEVEE",
    /*name*/ N_("EEVEE"),
    /*flag*/ RE_INTERNAL | RE_USE_PREVIEW | RE_USE_STEREO_VIEWPORT | RE_USE_GPU_CONTEXT,
    /*update*/ nullptr,
    /*render*/ &eevee_render,
    /*render_frame_finish*/ &eevee_render_frame_finish,
    /*draw*/ nullptr,
    /*bake*/ nullptr,
    /*view_update*/ nullptr,
    /*view_draw*/ nullptr,
    /*update_script_node*/ nullptr,
    /*update_render_passes*/ &eevee_render_update_passes,
    /*update_custom_camera*/ nullptr,
    /*draw_engine*/ nullptr,
    /*rna_ext*/
    {
        /*data*/ nullptr,
        /*srna*/ nullptr,
        /*call*/ nullptr,
    },
};

}  // namespace blender
