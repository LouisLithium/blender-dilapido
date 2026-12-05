/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_compat.hh"

/* Texture streaming feedback.
 *
 * The material shader only records the finest UV density it sampled for each
 * image. The CPU converts this to a mip level using the full image resolution.
 * `q = -log2(uv_per_pixel) * 256`, stored as a uint so atomicMax keeps the
 * highest requested resolution across all fragments. */

#ifdef USE_TEXTURE_STREAMING

vec4 texture_streaming_vt_sample(sampler2D ima,
                                 sampler2D atlas,
                                 usampler2D page_table,
                                 sampler2D tail_atlas,
                                 int image_index,
                                 float2 uv,
                                 float2 uv_dx,
                                 float2 uv_dy)
{
  if (image_index < 0 || image_index >= 256) {
    return textureGrad(ima, uv, uv_dx, uv_dy);
  }
  uint info0 = vt_image_infos[image_index * 4 + 0];
  uint enabled = vt_image_infos[image_index * 4 + 2];
  if (enabled == 0u) {
    return textureGrad(ima, uv, uv_dx, uv_dy);
  }
  ivec2 grid = ivec2(int(info0 & 0xFFFFu), int(info0 >> 16));
  float2 wrapped = fract(uv);
  ivec2 tile = clamp(ivec2(wrapped * vec2(grid)), ivec2(0), grid - 1);
  uint entry = texelFetch(page_table, ivec2(image_index, tile.y * grid.x + tile.x), 0).r;
  if (entry == 0xFFFFFFFFu) {
    if (vt_image_infos[image_index * 4 + 3] != 0u) {
      ivec2 tail_xy = ivec2(image_index % 16, image_index / 16);
      float2 tail_uv = (vec2(tail_xy * 256) + fract(uv) * 256.0f + 0.5f) / 4096.0f;
      return textureLod(tail_atlas, tail_uv, 0.0f);
    }
    return textureLod(ima, uv, 4.0f);
  }

  const uint page0 = entry & 0xFFFFu;
  const uint page1 = entry >> 16;
  float2 local = fract(wrapped * vec2(grid));
  float tex_size = float(max(grid.x, grid.y) * 64);
  float lod = log2(max(length(uv_dx) * tex_size, length(uv_dy) * tex_size));
  if (lod < 6.0f || page1 == 0xFFFFu) {
    ivec2 page_xy = ivec2(int(page0 % 32u), int(page0 / 32u));
    float2 atlas_px = vec2(page_xy * 68) + 2.0f + local * 64.0f + 0.5f;
    return textureLod(atlas, atlas_px / 2176.0f, 0.0f);
  }

  const int mip = clamp(int(floor(lod)), 1, 6);
  const int subsize = 32 >> (mip - 1);
  const int offset_y = 64 - 2 * subsize;
  ivec2 page_xy = ivec2(int(page1 % 32u), int(page1 / 32u));
  float2 atlas_px = vec2(page_xy * 68) + 2.0f + vec2(0.0f, float(offset_y)) +
                    local * float(subsize) + 0.5f;
  return textureLod(atlas, atlas_px / 2176.0f, 0.0f);
}

void texture_streaming_write_feedback(int image_index, float2 uv, float2 uv_dx, float2 uv_dy)
{
  if (image_index < 0) {
    return;
  }
  int tile_x = clamp(int(floor(uv.x * 32.0f)), 0, 31);
  int tile_y = clamp(int(floor(uv.y * 32.0f)), 0, 31);
  int bit = tile_y * 32 + tile_x;
  atomicOr(out_texture_tiles[image_index * 32 + (bit >> 5)], 1u << (bit & 31));

  float density = max(length(uv_dx), length(uv_dy));
  if (density <= 1e-12f) {
    atomicMax(out_texture_lod[image_index], 65535u);
    return;
  }
  float q = clamp(-log2(density) * 256.0f, 0.0f, 65535.0f);
  atomicMax(out_texture_lod[image_index], uint(q));
}

void texture_streaming_write_feedback_max(int image_index)
{
  if (image_index < 0) {
    return;
  }
  atomicMax(out_texture_lod[image_index], 65535u);
}

#else

void texture_streaming_write_feedback(int image_index, float2 uv, float2 uv_dx, float2 uv_dy)
{
  (void)image_index;
  (void)uv;
  (void)uv_dx;
  (void)uv_dy;
}

void texture_streaming_write_feedback_max(int image_index)
{
  (void)image_index;
}

#endif
