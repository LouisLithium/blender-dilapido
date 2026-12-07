/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include "MEM_guardedalloc.h"

#include "BLI_boxpack_2d.h"
#include "BLI_fileops.h"
#include "BLI_linklist.h"
#include "BLI_listbase.h"
#include "BLI_math_base.hh"
#include "BLI_mutex.hh"
#include "BLI_path_utils.hh"
#include "BLI_rect.h"
#include "BLI_string.h"
#include "BLI_threads.h"
#include "BLI_time.h"
#include "BLI_vector.hh"

#include "DNA_image_types.h"
#include "DNA_userdef_types.h"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "BKE_global.hh"
#include "BKE_image.hh"
#include "BKE_image_partial_update.hh"
#include "BKE_main.hh"

#include "GPU_capabilities.hh"
#include "GPU_init_exit.hh"
#include "GPU_material.hh"
#include "GPU_pass.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "CLG_log.h"

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace blender {

static CLG_LogRef LOG = {"gpu.texture"};

using namespace blender::bke::image::partial_update;

/* Prototypes. */
static void gpu_free_unused_buffers();
static void image_free_gpu(Image *ima, const bool immediate);
static void image_update_gputexture_ex(
    Image *ima, ImageTile *tile, ImBuf *ibuf, int x, int y, int w, int h);

bool BKE_image_has_gpu_texture_premultiplied_alpha(Image *image, ImBuf *ibuf)
{
  if (image) {
    /* Render result and compositor output are always premultiplied */
    if (ELEM(image->type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE)) {
      return true;
    }
    /* Generated images use pre multiplied float buffer, but straight alpha for byte buffers. */
    if (image->type == IMA_TYPE_UV_TEST && ibuf) {
      return ibuf->float_data() != nullptr;
    }
  }
  if (ibuf) {
    if (ibuf->float_data()) {
      return image ? (image->alpha_mode != IMA_ALPHA_STRAIGHT) : false;
    }

    return image ? (image->alpha_mode == IMA_ALPHA_PREMUL) : true;
  }
  return false;
}

/* -------------------------------------------------------------------- */
/** \name UDIM GPU Texture
 * \{ */

static bool is_over_resolution_limit(int w, int h)
{
  return (w > GPU_texture_size_with_limit(w) || h > GPU_texture_size_with_limit(h));
}

static int smaller_power_of_2_limit(int num)
{
  return power_of_2_min_i(GPU_texture_size_with_limit(num));
}

static std::string image_streaming_tx_path(const Image &image, const ImageUser *iuser);

/* UDIM per-tile streaming counters. */
static std::atomic<int> g_udim_tx_tiles{0};
static std::atomic<int> g_udim_scaled_tiles{0};

static gpu::Texture *gpu_texture_create_tile_mapping(Image *ima, const int multiview_eye)
{
  gpu::Texture *tilearray = ima->runtime->gputexture[TEXTARGET_2D_ARRAY][multiview_eye];

  if (tilearray == nullptr) {
    return nullptr;
  }

  float array_w = GPU_texture_width(tilearray);
  float array_h = GPU_texture_height(tilearray);

  /* Determine maximum tile number. */
  BKE_image_sort_tiles(ima);
  ImageTile *last_tile = static_cast<ImageTile *>(ima->tiles.last);
  int max_tile = last_tile->tile_number - 1001;

  /* create image */
  int width = max_tile + 1;
  float *data = MEM_new_array_zeroed<float>(size_t(width) * 8, __func__);
  for (int i = 0; i < width; i++) {
    data[4 * i] = -1.0f;
  }
  for (ImageTile &tile : ima->tiles) {
    int i = tile.tile_number - 1001;
    ImageTile_Runtime *tile_runtime = &tile.runtime;
    data[4 * i] = tile_runtime->tilearray_layer;

    float *tile_info = &data[4 * width + 4 * i];
    tile_info[0] = tile_runtime->tilearray_offset[0] / array_w;
    tile_info[1] = tile_runtime->tilearray_offset[1] / array_h;
    tile_info[2] = tile_runtime->tilearray_size[0] / array_w;
    tile_info[3] = tile_runtime->tilearray_size[1] / array_h;
  }

  gpu::Texture *tex = GPU_texture_create_1d_array(ima->id.name + 2,
                                                  width,
                                                  2,
                                                  1,
                                                  gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                  GPU_TEXTURE_USAGE_SHADER_READ,
                                                  data);
  GPU_texture_mipmap_mode(tex, false, false);

  MEM_delete(data);

  return tex;
}

struct PackTile {
  FixedSizeBoxPack boxpack;
  ImageTile *tile;
  float pack_score;
};

static int compare_packtile(const void *a, const void *b)
{
  const PackTile *tile_a = static_cast<const PackTile *>(a);
  const PackTile *tile_b = static_cast<const PackTile *>(b);

  return tile_a->pack_score < tile_b->pack_score;
}

/* Full compressed mip chain, independent of the requested viewport/final LOD.
 * Keeping the chain from mip 0 lets every LOD share one cache entry and one
 * worker job. */
struct CompressedMipChain {
  gpu::TextureFormat format = gpu::TextureFormat::Invalid;
  int width = 0;
  int height = 0;
  int mip_count = 0;
  std::vector<int64_t> mip_offsets;
  std::vector<uchar> data;
  std::string colorspace;
  uint64_t last_used = 0;
};

struct StreamingMipResult {
  ImBuf *image = nullptr;
  int image_lod = -1;
  std::string colorspace;
  std::shared_ptr<CompressedMipChain> compressed;
};

static size_t image_streaming_compressed_mip_bytes(gpu::TextureFormat format, int width, int height)
{
  const bool block8 = ELEM(format,
                           gpu::TextureFormat::SRGB_DXT1,
                           gpu::TextureFormat::SNORM_DXT1,
                           gpu::TextureFormat::UNORM_BC4);
  return size_t((width + 3) / 4) * size_t((height + 3) / 4) * (block8 ? 8 : 16);
}

static gpu::TextureFormat image_streaming_compression_format(const Image &image);
static bool image_streaming_imbuf_is_opaque(const ImBuf &ibuf);
static void image_streaming_trace(const char *tag,
                                  const Image &image,
                                  const gpu::Texture *texture,
                                  int lod,
                                  int requested_lod);
static bool image_streaming_prefetch(const std::string &tx_path,
                                     int lod,
                                     gpu::TextureFormat format);
static bool image_streaming_prefetch_ready(const std::string &tx_path,
                                           int lod,
                                           gpu::TextureFormat format);
static bool image_streaming_prefetch_tiles(Image *image,
                                           int lod,
                                           gpu::TextureFormat format);
static bool image_streaming_prefetch_take(const std::string &tx_path,
                                          int lod,
                                          gpu::TextureFormat format,
                                          StreamingMipResult &r_result);
static StreamingMipResult image_streaming_prefetch_wait(const std::string &tx_path,
                                                        int lod,
                                                        gpu::TextureFormat format);
static StreamingMipResult image_streaming_prefetch_job(const std::string &tx_path,
                                                       int lod,
                                                       gpu::TextureFormat format);

/* Per-tile source for UDIM streaming: prefer the tile's own `.tx` mip, then a
 * scaled tile ImBuf, then the full-resolution tile. */
struct TileStreamSource {
  ImBuf *ibuf = nullptr;
  ImBuf *acquired = nullptr;
  bool owned = false;
};

static TileStreamSource gpu_texture_tile_source(Image *ima, const ImageTile &tile, int lod)
{
  TileStreamSource src;
  ImageUser iuser;
  BKE_imageuser_default(&iuser);
  iuser.tile = tile.tile_number;

  if (lod > 0) {
    const std::string tx_path = image_streaming_tx_path(*ima, &iuser);
    if (!tx_path.empty()) {
      char colorspace_token[64];
      ImBuf *tx = IMB_load_tx_mip(tx_path.c_str(),
                                  lod,
                                  ImBufFlags::UninitializedPixels,
                                  colorspace_token,
                                  sizeof(colorspace_token));
      if (tx != nullptr) {
        const char *colorspace = ima->colorspace_settings.name;
        if (STREQ(colorspace_token, "scene_linear_srgb")) {
          colorspace = "sRGB";
        }
        else if (STREQ(colorspace_token, "scene_linear")) {
          colorspace = "Linear Rec.709";
        }
        else if (STREQ(colorspace_token, "data")) {
          colorspace = "Non-Color";
        }
        if (tx->float_data()) {
          IMB_colormanagement_assign_float_colorspace(tx, colorspace);
        }
        else {
          IMB_colormanagement_assign_byte_colorspace(tx, colorspace);
        }
        src.ibuf = tx;
        src.owned = true;
        g_udim_tx_tiles.fetch_add(1, std::memory_order_relaxed);
        return src;
      }
    }
  }

  src.acquired = BKE_image_acquire_ibuf(ima, &iuser, nullptr);
  src.ibuf = src.acquired;
  if (src.acquired != nullptr && lod > 0) {
    const int w = max_ii(1, src.acquired->x >> lod);
    const int h = max_ii(1, src.acquired->y >> lod);
    ImBuf *scaled = IMB_scale_into_new(
        src.acquired, unsigned(w), unsigned(h), IMBScaleFilter::Bilinear, true);
    if (scaled != nullptr) {
      src.ibuf = scaled;
      src.owned = true;
      g_udim_scaled_tiles.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return src;
}

static void gpu_texture_tile_source_free(Image *ima, TileStreamSource &src)
{
  if (src.acquired != nullptr) {
    BKE_image_release_ibuf(ima, src.acquired, nullptr);
  }
  if (src.owned && src.ibuf != nullptr) {
    IMB_freeImBuf(src.ibuf);
  }
  src = {};
}

static gpu::Texture *gpu_texture_create_tile_array(Image *ima,
                                                   ImBuf *main_ibuf,
                                                   int lod,
                                                   bool wait_for_tiles,
                                                   gpu::TextureFormat compression_format,
                                                   size_t *r_bytes_per_texel,
                                                   int64_t *r_texture_bytes)
{
  if (r_bytes_per_texel != nullptr) {
    *r_bytes_per_texel = 4;
  }
  if (r_texture_bytes != nullptr) {
    *r_texture_bytes = 0;
  }

  struct TileEntry {
    ImageTile *tile;
    std::string tx_path;
  };
  std::vector<TileEntry> entries;
  for (ImageTile &tile : ima->tiles) {
    TileEntry entry;
    entry.tile = &tile;
    if (lod > 0 || compression_format != gpu::TextureFormat::Invalid) {
      ImageUser iuser;
      BKE_imageuser_default(&iuser);
      iuser.tile = tile.tile_number;
      entry.tx_path = image_streaming_tx_path(*ima, &iuser);
    }
    entries.push_back(std::move(entry));
  }

  if (compression_format != gpu::TextureFormat::Invalid) {
    bool retry_later = false;
    gpu::Texture *texture = [&]() -> gpu::Texture * {
      image_streaming_prefetch_tiles(ima, lod, compression_format);
      std::vector<std::shared_ptr<CompressedMipChain>> chains(entries.size());
      int tile_w = -1;
      int tile_h = -1;
      int common_mips = INT_MAX;
      for (size_t i = 0; i < entries.size(); i++) {
        TileEntry &entry = entries[i];
        if (entry.tx_path.empty()) {
          /* No .tx cache for this tile: the uncompressed packer below can still
           * build the array from the source image. */
          return nullptr;
        }
        StreamingMipResult prefetched;
        bool have = image_streaming_prefetch_take(
            entry.tx_path, lod, compression_format, prefetched);
        if (!have) {
          image_streaming_prefetch(entry.tx_path, lod, compression_format);
          if (!wait_for_tiles) {
            retry_later = true;
            return nullptr;
          }
          prefetched = image_streaming_prefetch_wait(
              entry.tx_path, lod, compression_format);
        }
        if (prefetched.compressed == nullptr && wait_for_tiles) {
          /* More tiles than the prefetch pool can hold: build this chain on the
           * caller thread. Large UDIMs only pay this for the overflow tiles. */
          prefetched = image_streaming_prefetch_job(entry.tx_path, lod, compression_format);
        }
        if (prefetched.compressed == nullptr ||
            prefetched.compressed->format != compression_format ||
            prefetched.compressed->mip_count <= lod)
        {
          /* Compression is not possible for this tile (non-power-of-two source,
           * decode failure, ...). Fall back to the uncompressed packer. */
          return nullptr;
        }
        const auto &chain = prefetched.compressed;
        const int chain_w = max_ii(1, chain->width >> lod);
        const int chain_h = max_ii(1, chain->height >> lod);
        if ((tile_w >= 0 && (tile_w != chain_w || tile_h != chain_h))) {
          /* A compressed 2D array needs one common size for every layer. */
          return nullptr;
        }
        tile_w = chain_w;
        tile_h = chain_h;
        common_mips = min_ii(common_mips, chain->mip_count - lod);
        chains[i] = chain;
      }
      if (tile_w <= 0 || tile_h <= 0 || common_mips <= 0) {
        return nullptr;
      }

      std::vector<uchar> data;
      for (int mip = 0; mip < common_mips; mip++) {
        for (const auto &chain : chains) {
          const int chain_mip = lod + mip;
          const int64_t offset = chain->mip_offsets[chain_mip];
          const int64_t next = (chain_mip + 1 < chain->mip_count) ?
                                   chain->mip_offsets[chain_mip + 1] :
                                   int64_t(chain->data.size());
          data.insert(data.end(),
                      chain->data.begin() + offset,
                      chain->data.begin() + next);
        }
      }

      gpu::Texture *result = GPU_texture_create_compressed_2d_array(ima->id.name + 2,
                                                                    tile_w,
                                                                    tile_h,
                                                                    int(entries.size()),
                                                                    common_mips,
                                                                    compression_format,
                                                                    GPU_TEXTURE_USAGE_SHADER_READ,
                                                                    data.data());
      if (result == nullptr) {
        return nullptr;
      }
      if (compression_format == gpu::TextureFormat::UNORM_BC4) {
        GPU_texture_swizzle_set(result, "rrra");
      }
      for (size_t i = 0; i < entries.size(); i++) {
        ImageTile_Runtime *runtime = &entries[i].tile->runtime;
        runtime->tilearray_layer = int(i);
        runtime->tilearray_offset[0] = 0;
        runtime->tilearray_offset[1] = 0;
        runtime->tilearray_size[0] = tile_w;
        runtime->tilearray_size[1] = tile_h;
      }
      if (r_texture_bytes != nullptr) {
        *r_texture_bytes = int64_t(data.size());
      }
      image_streaming_trace("LOAD_BC_ARRAY", *ima, result, lod, lod);
      return result;
    }();

    if (texture != nullptr) {
      return texture;
    }
    if (retry_later) {
      return nullptr;
    }
    /* Fall through to the uncompressed tile packer. */
  }

  /* Kick off async .tx mip decodes for every tile. The worker threads decode in
   * the background; only the final pass (or the front viewport buffer) waits for
   * them. The back buffer skips this frame when decodes are still in flight.
   * Tiles that cannot be queued because the prefetch pool is full are decoded
   * synchronously below, which also avoids a deadlock when a UDIM image has more
   * tiles than the pool can hold. */
  bool all_ready = true;
  for (const TileEntry &entry : entries) {
    if (entry.tx_path.empty()) {
      continue;
    }
    if (!image_streaming_prefetch(entry.tx_path, lod, gpu::TextureFormat::Invalid)) {
      continue;
    }
    if (!image_streaming_prefetch_ready(entry.tx_path, lod, gpu::TextureFormat::Invalid)) {
      all_ready = false;
    }
  }
  if (!all_ready && !wait_for_tiles) {
    /* Decodes are still in flight. Leave the texture unloaded so the caller
     * retries on a later frame/pass instead of stalling the render thread. */
    return nullptr;
  }

  /* Collect one source per tile, reusing the async result. The old code decoded
   * every tile twice: once for packing and once for upload. */
  std::vector<TileStreamSource> sources(entries.size());
  for (size_t i = 0; i < entries.size(); i++) {
    TileEntry &entry = entries[i];
    TileStreamSource &src = sources[i];
    if (lod > 0 && !entry.tx_path.empty()) {
      StreamingMipResult prefetched;
      bool have = image_streaming_prefetch_take(
          entry.tx_path, lod, gpu::TextureFormat::Invalid, prefetched);
      if (!have) {
        /* We only reach this point when blocking is intended: the front buffer,
         * the final pass, or a full prefetch pool that needs draining. */
        prefetched = image_streaming_prefetch_wait(
            entry.tx_path, lod, gpu::TextureFormat::Invalid);
        have = prefetched.image != nullptr;
      }
      if (have && prefetched.image != nullptr) {
        ImBuf *tx = prefetched.image;
        const char *colorspace = ima->colorspace_settings.name;
        if (STREQ(prefetched.colorspace.c_str(), "scene_linear_srgb")) {
          colorspace = "sRGB";
        }
        else if (STREQ(prefetched.colorspace.c_str(), "scene_linear")) {
          colorspace = "Linear Rec.709";
        }
        else if (STREQ(prefetched.colorspace.c_str(), "data")) {
          colorspace = "Non-Color";
        }
        if (tx->float_data()) {
          IMB_colormanagement_assign_float_colorspace(tx, colorspace);
        }
        else {
          IMB_colormanagement_assign_byte_colorspace(tx, colorspace);
        }
        src.ibuf = tx;
        src.owned = true;
        g_udim_tx_tiles.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (src.ibuf == nullptr) {
      src = gpu_texture_tile_source(ima, *entry.tile, lod);
    }
  }

  int arraywidth = 0, arrayheight = 0;
  ListBaseT<FixedSizeBoxPack> boxes = {nullptr};
  bool all_grayscale = true;

  for (size_t i = 0; i < entries.size(); i++) {
    ImBuf *ibuf = sources[i].ibuf;
    if (ibuf == nullptr) {
      continue;
    }
    PackTile *packtile = MEM_new_zeroed<PackTile>(__func__);
    packtile->tile = entries[i].tile;
    packtile->boxpack.w = ibuf->x;
    packtile->boxpack.h = ibuf->y;

    if (is_over_resolution_limit(packtile->boxpack.w, packtile->boxpack.h)) {
      packtile->boxpack.w = smaller_power_of_2_limit(packtile->boxpack.w);
      packtile->boxpack.h = smaller_power_of_2_limit(packtile->boxpack.h);
    }
    arraywidth = max_ii(arraywidth, packtile->boxpack.w);
    arrayheight = max_ii(arrayheight, packtile->boxpack.h);

    /* We sort the tiles by decreasing size, with an additional penalty term
     * for high aspect ratios. This improves packing efficiency. */
    float w = packtile->boxpack.w, h = packtile->boxpack.h;
    packtile->pack_score = max_ff(w, h) / min_ff(w, h) * w * h;

    BLI_addtail(&boxes, packtile);
    if (ibuf->color_mode != ImColorMode::BW) {
      all_grayscale = false;
    }
  }

  if (arraywidth <= 0 || arrayheight <= 0) {
    for (TileStreamSource &src : sources) {
      gpu_texture_tile_source_free(ima, src);
    }
    return nullptr;
  }

  BLI_listbase_sort(&boxes, compare_packtile);
  int arraylayers = 0;
  /* Keep adding layers until all tiles are packed. */
  while (boxes.first != nullptr) {
    ListBaseT<FixedSizeBoxPack> packed = {nullptr};
    BLI_box_pack_2d_fixedarea(&boxes, arraywidth, arrayheight, &packed);
    BLI_assert(packed.first != nullptr);

    for (const FixedSizeBoxPack &fixedpack : packed) {
      const PackTile *packtile = reinterpret_cast<const PackTile *>(&fixedpack);
      ImageTile *tile = packtile->tile;
      ImageTile_Runtime *tile_runtime = &tile->runtime;
      int *tileoffset = tile_runtime->tilearray_offset;
      int *tilesize = tile_runtime->tilearray_size;

      tileoffset[0] = packtile->boxpack.x;
      tileoffset[1] = packtile->boxpack.y;
      tilesize[0] = packtile->boxpack.w;
      tilesize[1] = packtile->boxpack.h;
      tile_runtime->tilearray_layer = arraylayers;
    }

    packed.free_no_destruct();
    arraylayers++;
  }

  const bool use_high_bitdepth = (ima->flag & IMA_HIGH_BITDEPTH);
  const bool use_grayscale = all_grayscale;
  if (r_bytes_per_texel != nullptr && main_ibuf != nullptr) {
    /* Match the format used by IMB_touch_gpu_texture() for the array. */
    *r_bytes_per_texel = IMB_gpu_get_texture_format_size(
        main_ibuf, use_high_bitdepth, use_grayscale);
  }
  /* Create Texture without content. */
  gpu::Texture *tex = IMB_touch_gpu_texture(ima->id.name + 2,
                                            main_ibuf,
                                            arraywidth,
                                            arrayheight,
                                            arraylayers,
                                            use_high_bitdepth,
                                            use_grayscale);
  if (tex == nullptr) {
    for (TileStreamSource &src : sources) {
      gpu_texture_tile_source_free(ima, src);
    }
    return nullptr;
  }

  /* Upload each tile one by one. */
  for (size_t i = 0; i < entries.size(); i++) {
    ImageTile &tile = *entries[i].tile;
    const ImageTile_Runtime *tile_runtime = &tile.runtime;
    const int tilelayer = tile_runtime->tilearray_layer;
    const int *tileoffset = tile_runtime->tilearray_offset;
    const int *tilesize = tile_runtime->tilearray_size;

    if (tilesize[0] == 0 || tilesize[1] == 0) {
      continue;
    }

    ImBuf *ibuf = sources[i].ibuf;
    if (ibuf != nullptr) {
      const bool store_premultiplied = BKE_image_has_gpu_texture_premultiplied_alpha(ima, ibuf);
      IMB_update_gpu_texture_sub(tex,
                                 ibuf,
                                 UNPACK2(tileoffset),
                                 tilelayer,
                                 UNPACK2(tilesize),
                                 use_high_bitdepth,
                                 use_grayscale,
                                 store_premultiplied);
    }
  }

  for (TileStreamSource &src : sources) {
    gpu_texture_tile_source_free(ima, src);
  }

  if (ima && (ima->runtime->gpuflag & IMA_GPU_MIPMAP_UPDATE_DISABLED)) {
    ima->runtime->gpuflag &= ~IMA_GPU_MIPMAP_COMPLETE;
  }
  else {
    GPU_texture_update_mipmap_chain(tex);
    GPU_texture_mipmap_mode(tex, true, true);
    if (ima) {
      ima->runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
    }
  }

  return tex;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Regular gpu texture
 * \{ */

static gpu::Texture **get_image_gpu_texture_ptr(Image *ima,
                                                eGPUTextureTarget textarget,
                                                const int multiview_eye)
{
  const bool in_range = (int(textarget) >= 0) && (textarget < TEXTARGET_COUNT);
  BLI_assert(in_range);
  BLI_assert(ELEM(multiview_eye, 0, 1));

  if (in_range) {
    return &(ima->runtime->gputexture[textarget][multiview_eye]);
  }
  return nullptr;
}

static gpu::Texture *image_gpu_texture_error_create(eGPUTextureTarget textarget)
{
  CLOG_ERROR(&LOG, "Failed to create GPU texture from Blender image");
  switch (textarget) {
    case TEXTARGET_2D_ARRAY:
      return GPU_texture_create_error(2, true);
    case TEXTARGET_TILE_MAPPING:
      return GPU_texture_create_error(1, true);
    case TEXTARGET_2D:
    default:
      return GPU_texture_create_error(2, false);
  }
}

static void image_gpu_texture_partial_update_changes_available(
    Image *image, PartialUpdateChecker<ImageTileData>::CollectResult &changes)
{
  while (changes.get_next_change() == ePartialUpdateIterResult::ChangeAvailable) {
    /* Calculate the clipping region with the tile buffer.
     * TODO(jbakker): should become part of ImageTileData to deduplicate with image engine. */
    rcti buffer_rect;
    BLI_rcti_init(
        &buffer_rect, 0, changes.tile_data.tile_buffer->x, 0, changes.tile_data.tile_buffer->y);
    rcti clipped_update_region;
    const bool has_overlap = BLI_rcti_isect(
        &buffer_rect, &changes.changed_region.region, &clipped_update_region);
    if (!has_overlap) {
      continue;
    }

    image_update_gputexture_ex(image,
                               changes.tile_data.tile,
                               changes.tile_data.tile_buffer,
                               clipped_update_region.xmin,
                               clipped_update_region.ymin,
                               BLI_rcti_size_x(&clipped_update_region),
                               BLI_rcti_size_y(&clipped_update_region));
  }

  if ((image->runtime->gpuflag & IMA_GPU_MIPMAP_UPDATE_DISABLED)) {
    image->runtime->gpuflag &= ~IMA_GPU_MIPMAP_COMPLETE;
  }
  else {
    const int eye = 0;
    if (gpu::Texture *tex = image->runtime->gputexture[TEXTARGET_2D][eye]) {
      GPU_texture_update_mipmap_chain(tex);
    }
    if (gpu::Texture *tex = image->runtime->gputexture[TEXTARGET_2D_ARRAY][eye]) {
      GPU_texture_update_mipmap_chain(tex);
    }
    image->runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
  }
}

static void image_gpu_texture_try_partial_update(Image *image, ImageUser *iuser)
{
  PartialUpdateChecker<ImageTileData> checker(image, iuser, image->runtime->partial_update_user);
  PartialUpdateChecker<ImageTileData>::CollectResult changes = checker.collect_changes();
  switch (changes.get_result_code()) {
    case ePartialUpdateCollectResult::FullUpdateNeeded: {
      image_free_gpu(image, true);
      break;
    }

    case ePartialUpdateCollectResult::PartialChangesDetected: {
      image_gpu_texture_partial_update_changes_available(image, changes);
      break;
    }

    case ePartialUpdateCollectResult::NoChangesDetected: {
      /* GPUTextures are up to date. */
      break;
    }
  }
}

void BKE_image_ensure_gpu_texture(Image *image, ImageUser *iuser)
{
  if (!image || !iuser) {
    return;
  }

  /* Note that the image can cache both stereo views, so we only invalidate the cache if the view
   * index is more than 2. */
  if (!ELEM(image->runtime->gpu_pass, IMAGE_GPU_PASS_NONE, iuser->pass) ||
      !ELEM(image->runtime->gpu_layer, IMAGE_GPU_LAYER_NONE, iuser->layer) ||
      (!ELEM(image->runtime->gpu_view, IMAGE_GPU_VIEW_NONE, iuser->multi_index) &&
       iuser->multi_index >= 2))
  {
    BKE_image_partial_update_mark_full_update(image);
  }
}

/* Phase 1 benchmark helper: force a fixed mip level for streamable images.
 *
 * This is intentionally a runtime-only experiment. It measures the VRAM ceiling
 * of mip-level streaming before the feedback driven production implementation
 * lands. Set BLENDER_TEX_STREAM_LOD to 1..N to drop that many top mip levels.
 */
static bool image_supports_texture_streaming(const Image &image)
{
  if (image.type != IMA_TYPE_IMAGE) {
    return false;
  }
  /* Generated and movie images cannot use a tiled cache, but sequences, UDIM
   * tiles and packed files can still be scaled down for LOD streaming. */
  if (ELEM(image.source, IMA_SRC_GENERATED, IMA_SRC_MOVIE)) {
    return false;
  }
  /* Data textures (normal/roughness/metallic/ORM) benefit most from streaming
   * for memory use. They can be excluded for debugging with
   * BLENDER_TEX_STREAM_DATA=0. */
  const char *stream_data = std::getenv("BLENDER_TEX_STREAM_DATA");
  const bool exclude_data = (stream_data != nullptr) && (std::atoi(stream_data) == 0);
  if (exclude_data && IMB_colormanagement_space_name_is_data(image.colorspace_settings.name)) {
    return false;
  }
  return image.filepath[0] != '\0' || BKE_image_has_packedfile(&image);
}

static int g_texture_streaming_forced_lod = -1;
static std::atomic<int> g_texture_streaming_enabled{-1};
static std::atomic<int> g_texture_streaming_budget_mb{0};
/* Simplify > Texture Resolution. Stored as a mip level and a generation so
 * cached GPU textures can be recreated when the scale changes. */
static std::atomic<int> g_texture_resolution_lod{0};
static std::atomic<uint32_t> g_texture_resolution_gen{1};
/* Global budget pressure, expressed as extra mip levels. */
static std::atomic<int> g_stream_budget_bias{0};
/* The interactive viewport always uses full-resolution textures. Streaming and
 * texture resolution scaling are applied to final renders only: freeing and
 * re-uploading textures in the live viewport triggers VK_ERROR_DEVICE_LOST on
 * current Vulkan drivers. */
static std::atomic<bool> g_texture_streaming_viewport{false};
/* Interactive viewport streaming is progressive: a few uploads per frame, with
 * old textures retired for a few frames instead of being destroyed in use. */
/* Viewport textures are uploaded in one frame: deferring them across frames is
 * what triggers VK_ERROR_DEVICE_LOST. A single burst at half resolution is fast
 * enough (<~1 s on the benchmark) and stable. */
static constexpr int VIEWPORT_UPLOADS_PER_FRAME = 4096;
static std::atomic<int> g_viewport_upload_budget{VIEWPORT_UPLOADS_PER_FRAME};
static std::atomic<int> g_viewport_back_budget{1};
static std::atomic<int> g_viewport_backs_per_frame{1};
static std::atomic<int> g_viewport_start_lod{2};
static std::atomic<int> g_viewport_swap_count{0};
static std::atomic<int> g_viewport_progressive_frames{0};
static std::atomic<bool> g_viewport_progressive{false};
static std::atomic<bool> g_viewport_frame_work{false};
/* Prefer coarsening over refinement when both are queued. Pulling the camera
 * away should release VRAM before spending the frame's single back-buffer slot
 * on higher-resolution textures. */
static std::atomic<bool> g_viewport_coarsen_priority{false};
static std::atomic<bool> g_viewport_coarsen_requested{false};

/* Textures that were swapped out of the front slot. They must stay alive until
 * no in-flight frame references them; three frames later, at a frame boundary,
 * they are destroyed after a GPU finish. */
struct RetiredTexture {
  gpu::Texture *texture;
  int ttl;
};
static constexpr int RETIRED_TEXTURE_TTL_FRAMES = 3;
static std::vector<RetiredTexture> g_retired_textures;

void BKE_image_texture_streaming_set_resolution_scale(float scale)
{
  if (!(scale > 0.0f)) {
    scale = 1.0f;
  }
  scale = std::min(scale, 1.0f);
  int lod = 0;
  if (scale < 0.9999f) {
    /* Snap to power-of-two mip levels, matching Cycles' texture resolution. */
    lod = clamp_i(int(std::ceil(-std::log2(double(scale)))), 0, 16);
  }
  const int previous = g_texture_resolution_lod.exchange(lod, std::memory_order_relaxed);
  if (previous != lod) {
    g_texture_resolution_gen.fetch_add(1, std::memory_order_relaxed);
  }
}

static int image_streaming_resolution_lod()
{
  return g_texture_resolution_lod.load(std::memory_order_relaxed);
}

static uint32_t image_streaming_resolution_gen()
{
  return g_texture_resolution_gen.load(std::memory_order_relaxed);
}

static bool image_streaming_dynamic_enabled();
static int image_streaming_forced_lod();
static void image_streaming_enforce_budget(Image *current);

void BKE_image_texture_streaming_set_forced_lod(int lod)
{
  g_texture_streaming_forced_lod = lod;
}

void BKE_image_texture_streaming_set_enabled(bool enabled)
{
  const int value = enabled ? 1 : 0;
  const int previous = g_texture_streaming_enabled.exchange(value, std::memory_order_relaxed);
  if (previous == value) {
    return;
  }
  /* Runtime toggle: force image GPU textures to be re-uploaded at the
   * resolution appropriate for the new mode and drop transient LOD state.
   * The textures themselves are recreated lazily when next fetched. */
  g_texture_resolution_gen.fetch_add(1, std::memory_order_relaxed);
  g_stream_budget_bias.store(0, std::memory_order_relaxed);
  BKE_image_texture_streaming_clear_prefetch();
  BKE_image_texture_streaming_reset_density();
}

void BKE_image_texture_streaming_set_viewport(bool is_viewport)
{
  g_texture_streaming_viewport.store(is_viewport, std::memory_order_relaxed);
}

void BKE_image_texture_streaming_set_viewport_backs(int backs)
{
  g_viewport_backs_per_frame.store(clamp_i(backs, 1, 8), std::memory_order_relaxed);
}

void BKE_image_texture_streaming_set_viewport_start_lod(int lod)
{
  g_viewport_start_lod.store(clamp_i(lod, 1, 8), std::memory_order_relaxed);
}

void BKE_image_texture_streaming_begin_viewport_frame(bool interactive)
{
  int progressive_frames = g_viewport_progressive_frames.load(std::memory_order_relaxed);
  if (progressive_frames > 0) {
    progressive_frames--;
    g_viewport_progressive_frames.store(progressive_frames, std::memory_order_relaxed);
  }
  /* Continue working while the previous frame still had texture work or the
   * feedback buffers need a few frames to settle. Once the queue drains and the
   * user stops navigating, LOD updates stop and the viewport converges. */
  g_viewport_progressive.store(interactive || g_viewport_frame_work.exchange(false) ||
                                   progressive_frames > 0,
                               std::memory_order_relaxed);
  g_viewport_upload_budget.store(VIEWPORT_UPLOADS_PER_FRAME, std::memory_order_relaxed);
  g_viewport_back_budget.store(g_viewport_backs_per_frame.load(std::memory_order_relaxed),
                               std::memory_order_relaxed);

  /* Swap prepared back textures into the front slot before any material sync /
   * draw records bindings for this frame. The previous front is retired, never
   * destroyed in flight. */
  if (G.main == nullptr) {
    return;
  }
  for (Image &ima : G.main->images) {
    if (!ima.runtime->gpu_stream_swap_pending) {
      continue;
    }
    for (int target = 0; target < TEXTARGET_COUNT; target++) {
      for (int eye = 0; eye < 2; eye++) {
        gpu::Texture *back = ima.runtime->gputexture_back[target][eye];
        if (back == nullptr) {
          continue;
        }
        gpu::Texture *front = ima.runtime->gputexture[target][eye];
        if (front != nullptr) {
          g_retired_textures.push_back({front, RETIRED_TEXTURE_TTL_FRAMES});
        }
        ima.runtime->gputexture[target][eye] = back;
        ima.runtime->gputexture_back[target][eye] = nullptr;
      }
    }
    ima.runtime->gpu_stream_lod = ima.runtime->gpu_stream_back_lod;
    ima.runtime->gpu_stream_back_lod = -1;
    ima.runtime->gpu_stream_swap_pending = 0;
    ima.runtime->gpu_stream_lod_pending = -1;
    ima.runtime->gpu_stream_lod_pending_frames = 0;
    ima.runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
    const int pending = g_viewport_swap_count.load(std::memory_order_relaxed);
    if (pending > 0) {
      g_viewport_swap_count.store(pending - 1, std::memory_order_relaxed);
    }
  }

  /* Only images that were actually processed last frame can request priority.
   * Scanning pending flags would let an image that left the view (and is no
   * longer synced) block refinement indefinitely. */
  g_viewport_coarsen_priority.store(
      g_viewport_coarsen_requested.exchange(false, std::memory_order_relaxed),
      std::memory_order_relaxed);

  /* Destroy retired textures only after they have survived a few frames. At
   * this point the previous frames are submitted; a GPU finish makes the
   * destruction safe. */
  if (g_retired_textures.empty()) {
    return;
  }
  bool expired = false;
  for (RetiredTexture &retired : g_retired_textures) {
    if (retired.ttl > 0) {
      retired.ttl--;
    }
    if (retired.ttl <= 0) {
      expired = true;
    }
  }
  if (!expired) {
    return;
  }
  GPU_finish();
  size_t write = 0;
  for (const RetiredTexture &retired : g_retired_textures) {
    if (retired.ttl <= 0) {
      GPU_texture_free(retired.texture);
    }
    else {
      g_retired_textures[write++] = retired;
    }
  }
  g_retired_textures.resize(write);
}

bool BKE_image_texture_streaming_viewport_take_upload_slot()
{
  int budget = g_viewport_upload_budget.load(std::memory_order_relaxed);
  while (budget > 0 &&
         !g_viewport_upload_budget.compare_exchange_weak(
             budget, budget - 1, std::memory_order_relaxed))
  {
  }
  return budget > 0;
}

bool BKE_image_texture_streaming_viewport_take_back_slot()
{
  int budget = g_viewport_back_budget.load(std::memory_order_relaxed);
  while (budget > 0 && !g_viewport_back_budget.compare_exchange_weak(
                           budget, budget - 1, std::memory_order_relaxed))
  {
  }
  return budget > 0;
}

bool BKE_image_texture_streaming_viewport_swap_pending()
{
  return g_viewport_swap_count.load(std::memory_order_relaxed) > 0;
}

bool BKE_image_texture_streaming_viewport_progressive()
{
  return g_viewport_progressive.load(std::memory_order_relaxed);
}

void BKE_image_texture_streaming_viewport_mark_work()
{
  g_viewport_frame_work.store(true, std::memory_order_relaxed);
  /* Keep streaming active for a few frames so the delayed feedback buffers can
   * request the refined LOD. */
  g_viewport_progressive_frames.store(4, std::memory_order_relaxed);
}

void BKE_image_texture_streaming_retire_texture(gpu::Texture *texture)
{
  if (texture == nullptr) {
    return;
  }
  g_retired_textures.push_back({texture, RETIRED_TEXTURE_TTL_FRAMES});
}

void BKE_image_texture_streaming_set_budget_mb(int budget_mb)
{
  g_texture_streaming_budget_mb.store(max_ii(0, budget_mb), std::memory_order_relaxed);
}

bool BKE_image_texture_streaming_enabled()
{
  return image_streaming_dynamic_enabled() || image_streaming_forced_lod() > 0;
}

void BKE_image_texture_streaming_trim_budget()
{
  image_streaming_enforce_budget(nullptr);
}

static int image_streaming_forced_lod()
{
  if (g_texture_streaming_forced_lod >= 0) {
    return g_texture_streaming_forced_lod;
  }
  static int lod = -2;
  if (lod == -2) {
    const char *env = std::getenv("BLENDER_TEX_STREAM_LOD");
    lod = (env != nullptr) ? std::max(0, std::atoi(env)) : 0;
  }
  return lod;
}

static bool image_streaming_dynamic_enabled()
{
  const int explicit_setting = g_texture_streaming_enabled.load(std::memory_order_relaxed);
  if (explicit_setting >= 0) {
    return explicit_setting != 0;
  }
  static int enabled = -1;
  if (enabled == -1) {
    const char *env = std::getenv("BLENDER_TEX_STREAM_DYNAMIC");
    enabled = (env != nullptr && std::atoi(env) != 0) ? 1 : 0;
  }
  return enabled == 1;
}

/* Block compression is controlled by the scene settings. The environment
 * variables remain as development overrides. */
static std::atomic<bool> g_texture_compression_enabled{true};
static std::atomic<bool> g_texture_compression_normal_enabled{true};
static std::atomic<bool> g_texture_compression_data_enabled{true};

void BKE_image_texture_streaming_set_compression(bool color, bool normals, bool data)
{
  const bool color_changed = g_texture_compression_enabled.exchange(
                                 color, std::memory_order_relaxed) != color;
  const bool normal_changed = g_texture_compression_normal_enabled.exchange(
                                  normals, std::memory_order_relaxed) != normals;
  const bool data_changed = g_texture_compression_data_enabled.exchange(
                                data, std::memory_order_relaxed) != data;
  if (color_changed || normal_changed || data_changed) {
    /* Force final renders to recreate their image textures. Existing viewport
     * textures keep their current format until their next LOD reload. */
    g_texture_resolution_gen.fetch_add(1, std::memory_order_relaxed);
    BKE_image_texture_streaming_clear_prefetch();
  }
}

static bool image_streaming_bc_enabled()
{
  const char *env = std::getenv("BLENDER_TEX_STREAM_BC");
  if (env != nullptr) {
    return std::atoi(env) != 0;
  }
  return g_texture_compression_enabled.load(std::memory_order_relaxed);
}

static bool image_streaming_bc5_enabled()
{
  const char *env = std::getenv("BLENDER_TEX_STREAM_BC5");
  if (env != nullptr) {
    return std::atoi(env) != 0;
  }
  return g_texture_compression_normal_enabled.load(std::memory_order_relaxed);
}

static bool image_streaming_bc4_enabled()
{
  const char *env = std::getenv("BLENDER_TEX_STREAM_BC4");
  if (env != nullptr) {
    return std::atoi(env) != 0;
  }
  return g_texture_compression_data_enabled.load(std::memory_order_relaxed);
}

static bool image_streaming_name_is_normal(const Image &image)
{
  const std::string name = image.id.name + 2;
  return name.find("Normal") != std::string::npos ||
         name.find("normal") != std::string::npos;
}

/* Format requested for this image before the base mip is decoded. BC1 opacity
 * is validated by the worker; a non-opaque source falls back to uncompressed. */
static gpu::TextureFormat image_streaming_compression_format(const Image &image)
{
  if (!image_streaming_bc_enabled()) {
    return gpu::TextureFormat::Invalid;
  }
  if (image_streaming_name_is_normal(image)) {
    return (image_streaming_bc5_enabled() &&
            STREQ(image.colorspace_settings.name, "Non-Color")) ?
               gpu::TextureFormat::UNORM_BC5 :
               gpu::TextureFormat::Invalid;
  }
  if (STREQ(image.colorspace_settings.name, "Non-Color")) {
    /* Single-channel metal/roughness/mask data. The worker verifies that the
     * base mip is actually BW; 3-channel data stays uncompressed.
     *
     * BC4 is implemented but disabled for production: it can lose the Vulkan
     * device when the GUI viewport refines mip levels. Single-channel data uses
     * the R8 upload path instead. Set BLENDER_TEX_STREAM_BC4=1 explicitly to
     * test the BC4 path. */
    if (!image_streaming_bc4_enabled() ||
        std::getenv("BLENDER_TEX_STREAM_BC4") == nullptr)
    {
      return gpu::TextureFormat::Invalid;
    }
    return gpu::TextureFormat::UNORM_BC4;
  }
  if (STREQ(image.colorspace_settings.name, "sRGB")) {
    /* UDIM arrays share one format across layers, so use BC7 directly to keep
     * alpha. 2D textures start with the cheaper BC1 candidate and the worker
     * switches to BC7 only when the base mip has alpha. */
    if (image.source == IMA_SRC_TILED) {
      return gpu::TextureFormat::SRGB_BC7;
    }
    return gpu::TextureFormat::SRGB_DXT1;
  }
  return gpu::TextureFormat::Invalid;
}

/* `.tx` caches are used whenever streaming is enabled, unless explicitly
 * disabled with BLENDER_TEX_STREAM_TX=0. */
static bool image_streaming_tx_enabled()
{
  static int env_setting = -2;
  if (env_setting == -2) {
    const char *env = std::getenv("BLENDER_TEX_STREAM_TX");
    env_setting = (env != nullptr) ? (std::atoi(env) != 0 ? 1 : 0) : -1;
  }
  if (env_setting >= 0) {
    return env_setting != 0;
  }
  return image_streaming_dynamic_enabled() || image_streaming_forced_lod() > 0;
}

static int64_t image_streaming_budget_bytes()
{
  const int mb = g_texture_streaming_budget_mb.load(std::memory_order_relaxed);
  return int64_t(mb) * 1024 * 1024;
}

/* -------------------------------------------------------------------- */
/** \name Streaming cache statistics and residency budget
 * \{ */

struct TextureStreamingCounters {
  std::atomic<int64_t> resident_bytes{0};
  std::atomic<int64_t> peak_bytes{0};
  std::atomic<int> resident_textures{0};
  std::atomic<int> evictions{0};
  std::atomic<int> prefetch_jobs{0};
  std::atomic<int> prefetch_ready{0};
  std::atomic<int> staged_uploads{0};
};

static TextureStreamingCounters g_stream_counters;

static void image_streaming_account(Image &image, int64_t bytes, bool add)
{
  if (bytes <= 0) {
    return;
  }
  int64_t &accounted = image.runtime->gpu_stream_bytes;
  if (add) {
    accounted += bytes;
    g_stream_counters.resident_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_stream_counters.resident_textures.fetch_add(1, std::memory_order_relaxed);
    int64_t current = g_stream_counters.resident_bytes.load(std::memory_order_relaxed);
    int64_t peak = g_stream_counters.peak_bytes.load(std::memory_order_relaxed);
    while (current > peak &&
           !g_stream_counters.peak_bytes.compare_exchange_weak(
               peak, current, std::memory_order_relaxed))
    {
    }
  }
  else {
    const int64_t released = std::min(accounted, bytes);
    accounted -= released;
    g_stream_counters.resident_bytes.fetch_sub(released, std::memory_order_relaxed);
    g_stream_counters.resident_textures.fetch_sub(1, std::memory_order_relaxed);
  }
}

/* A small feedback controller adjusts the bias at frame boundaries so the
 * resident streaming set converges around the budget instead of growing
 * without bound. */
static int image_streaming_lod_bias()
{
  return g_stream_budget_bias.load(std::memory_order_relaxed);
}

/* Free least-recently-used streaming textures. Must only be called at a frame
 * boundary, when no draw pass is sampling them. `current` is never evicted. */
static void image_streaming_enforce_budget(Image *current)
{
  const int64_t budget = image_streaming_budget_bytes();
  if (budget <= 0) {
    g_stream_budget_bias.store(0, std::memory_order_relaxed);
    return;
  }

  const int64_t resident = g_stream_counters.resident_bytes.load(std::memory_order_relaxed);
  if (resident > budget + budget / 2) {
    g_stream_budget_bias.fetch_add(1, std::memory_order_relaxed);
  }
  else if (resident < budget / 2) {
    int bias = g_stream_budget_bias.load(std::memory_order_relaxed);
    if (bias > 0) {
      g_stream_budget_bias.store(bias - 1, std::memory_order_relaxed);
    }
  }

  if (resident <= budget) {
    return;
  }
  if (G.main == nullptr) {
    return;
  }

  while (g_stream_counters.resident_bytes.load(std::memory_order_relaxed) > budget) {
    Image *victim = nullptr;
    int64_t oldest = INT64_MAX;
    for (Image &ima : G.main->images) {
      if (&ima == current) {
        continue;
      }
      if (ima.runtime->gpu_stream_bytes <= 0) {
        continue;
      }
      if (ima.flag & IMA_NOCOLLECT) {
        continue;
      }
      if (ima.runtime->lastused < oldest) {
        oldest = ima.runtime->lastused;
        victim = &ima;
      }
    }
    if (victim == nullptr) {
      break;
    }
    const int64_t bytes = victim->runtime->gpu_stream_bytes;
    for (int eye = 0; eye < 2; eye++) {
      gpu::Texture *&tex = victim->runtime->gputexture[TEXTARGET_2D][eye];
      if (tex != nullptr) {
        GPU_TEXTURE_FREE_SAFE(tex);
        tex = nullptr;
      }
    }
    victim->runtime->gpu_stream_lod = -1;
    victim->runtime->gpuflag &= ~IMA_GPU_MIPMAP_COMPLETE;
    image_streaming_account(*victim, bytes, false);
    g_stream_counters.evictions.fetch_add(1, std::memory_order_relaxed);
  }
}

ImageTextureStreamingStats BKE_image_texture_streaming_stats()
{
  ImageTextureStreamingStats stats;
  stats.resident_bytes = g_stream_counters.resident_bytes.load();
  stats.peak_bytes = g_stream_counters.peak_bytes.load();
  stats.budget_bytes = image_streaming_budget_bytes();
  stats.resident_textures = g_stream_counters.resident_textures.load();
  stats.evictions = g_stream_counters.evictions.load();
  stats.prefetch_jobs = g_stream_counters.prefetch_jobs.load();
  stats.prefetch_ready = g_stream_counters.prefetch_ready.load();
  stats.staged_uploads = g_stream_counters.staged_uploads.load();
  stats.udim_tx_tiles = g_udim_tx_tiles.load();
  stats.udim_scaled_tiles = g_udim_scaled_tiles.load();
  stats.lod_bias = g_stream_budget_bias.load();
  return stats;
}

void BKE_image_texture_streaming_invalidate_all()
{
  if (G.main == nullptr) {
    return;
  }
  for (Image &ima : G.main->images) {
    const bool had_streaming = (ima.runtime->gpu_stream_bytes > 0) ||
                               (ima.runtime->gpu_stream_lod >= 0);
    if (!had_streaming) {
      continue;
    }
    /* Defer destruction: the frame in flight may still reference these. */
    image_free_gpu(&ima, false);
    ima.runtime->gpu_stream_lod = -1;
    ima.runtime->gpu_stream_lod_pending = -1;
    ima.runtime->gpu_stream_lod_pending_frames = 0;
  }
  g_stream_budget_bias.store(0, std::memory_order_relaxed);
}

void BKE_image_texture_streaming_reset_final_lod()
{
  if (G.main == nullptr) {
    return;
  }
  for (Image &ima : G.main->images) {
    ima.runtime->gpu_stream_lod_final = -1;
  }
}

void BKE_image_texture_streaming_snapshot_density()
{
  if (G.main == nullptr) {
    return;
  }
  for (Image &ima : G.main->images) {
    ima.runtime->gpu_stream_density_final = ima.runtime->gpu_stream_density;
  }
}

void BKE_image_texture_streaming_reset_density()
{
  if (G.main == nullptr) {
    return;
  }
  for (Image &ima : G.main->images) {
    ima.runtime->gpu_stream_density = 0;
    ima.runtime->gpu_stream_density_final = 0;
    ima.runtime->gpu_stream_lod_final = -1;
    ima.runtime->gpu_stream_lod_pending = -1;
    ima.runtime->gpu_stream_lod_pending_frames = 0;
    /* Never let an offline pass leave the experimental VT sampling enabled for
     * the interactive viewport. */
    ima.runtime->gpu_vt_enabled = 0;
  }
}

/* -------------------------------------------------------------------- */
/** \name Asynchronous .tx mip prefetch
 * \{ */

/* Decoding a single mip from the tiled cache is the expensive part of texture
 * streaming. It is done on worker threads and the resulting ImBuf is handed to
 * the GPU upload path on the render thread. */
struct StreamingPrefetch {
  std::future<StreamingMipResult> future;
};

static std::mutex g_prefetch_mutex;
static std::mutex g_prefetch_decode_mutex;
static std::map<std::string, std::shared_ptr<StreamingPrefetch>> g_prefetch;
static std::atomic<bool> g_stream_final_pass{false};
/* Bound the number of worker threads / decoded mips kept in flight. Additional
 * requests fall back to the deterministic synchronous path. */
static constexpr size_t MAX_PREFETCH_JOBS = 32;

/* Compressed mip chain cache. The chain always starts at mip 0 so all LODs
 * share one entry. The in-memory cache is bounded; the disk cache lives next
 * to the .tx cache and persists between sessions. */
static std::mutex g_bc_cache_mutex;
static std::map<std::string, std::shared_ptr<CompressedMipChain>> g_bc_cache;
static std::map<std::string, gpu::TextureFormat> g_bc_decisions;
static int64_t g_bc_cache_bytes = 0;
static constexpr int64_t BC_CACHE_MAX_BYTES = 512LL * 1024 * 1024;
static std::atomic<uint64_t> g_bc_cache_clock{1};

static std::string image_streaming_bc_decision_key(const std::string &tx_path,
                                                    gpu::TextureFormat candidate)
{
  return tx_path + "|" + std::to_string(int(candidate));
}

static std::optional<gpu::TextureFormat> image_streaming_bc_decision_get(
    const std::string &tx_path, gpu::TextureFormat candidate)
{
  const std::string key = image_streaming_bc_decision_key(tx_path, candidate);
  std::scoped_lock lock(g_bc_cache_mutex);
  auto iter = g_bc_decisions.find(key);
  if (iter == g_bc_decisions.end()) {
    return std::nullopt;
  }
  return iter->second;
}

static void image_streaming_bc_decision_set(const std::string &tx_path,
                                            gpu::TextureFormat candidate,
                                            gpu::TextureFormat format)
{
  const std::string key = image_streaming_bc_decision_key(tx_path, candidate);
  std::scoped_lock lock(g_bc_cache_mutex);
  g_bc_decisions[key] = format;
}

struct BcCacheHeader {
  char magic[4];
  uint32_t version;
  uint32_t format;
  int32_t width;
  int32_t height;
  int32_t mip_count;
  int32_t reserved;
  int64_t source_size;
  int64_t source_mtime;
  uint32_t colorspace_size;
  uint32_t reserved2;
};

static constexpr uint32_t BC_CACHE_VERSION = 2;

static std::string image_streaming_prefetch_key(const std::string &tx_path,
                                                int lod,
                                                gpu::TextureFormat format)
{
  if (format != gpu::TextureFormat::Invalid) {
    /* One full-chain job serves every requested LOD. */
    return tx_path + "|bc" + std::to_string(int(format));
  }
  return tx_path + "|" + std::to_string(lod);
}

static std::string image_streaming_bc_memory_key(const std::string &tx_path,
                                                 gpu::TextureFormat format)
{
  return tx_path + "|bc" + std::to_string(int(format));
}

static bool image_streaming_source_stamp(const std::string &tx_path,
                                         int64_t *r_size,
                                         int64_t *r_mtime)
{
  BLI_stat_t st;
  if (BLI_stat(tx_path.c_str(), &st) != 0) {
    return false;
  }
  *r_size = int64_t(st.st_size);
  *r_mtime = int64_t(st.st_mtime);
  return true;
}

static std::string image_streaming_bc_disk_path(const std::string &tx_path,
                                                gpu::TextureFormat format)
{
  char dir[FILE_MAX];
  char base[FILE_MAXFILE];
  BLI_path_split_dir_part(tx_path.c_str(), dir, sizeof(dir));
  BLI_path_split_file_part(tx_path.c_str(), base, sizeof(base));
  char cache_dir[FILE_MAX];
  BLI_path_join(cache_dir, sizeof(cache_dir), dir, "bc_cache");
  BLI_dir_create_recursive(cache_dir);
  const char *suffix = ".bc1.bc";
  if (format == gpu::TextureFormat::UNORM_BC5) {
    suffix = ".bc5.bc";
  }
  else if (format == gpu::TextureFormat::UNORM_BC4) {
    suffix = ".bc4.bc";
  }
  else if (ELEM(format, gpu::TextureFormat::UNORM_BC7, gpu::TextureFormat::SRGB_BC7)) {
    suffix = ".bc7.bc";
  }
  char cache_path[FILE_MAX];
  BLI_path_join(cache_path, sizeof(cache_path), cache_dir, (std::string(base) + suffix).c_str());
  return cache_path;
}

static ImBuf *image_streaming_load_tx_mip(const std::string &tx_path,
                                          int mip,
                                          std::string *r_colorspace)
{
  char colorspace[64];
  colorspace[0] = '\0';
  ImBuf *ibuf;
  {
    /* OIIO/ImBuf decoding is not re-entrant across threads for the same process
     * state. Serialize only the decode; compression runs outside the lock. */
    std::scoped_lock decode_lock(g_prefetch_decode_mutex);
    ibuf = IMB_load_tx_mip(
        tx_path.c_str(), mip, ImBufFlags::UninitializedPixels, colorspace, sizeof(colorspace));
  }
  if (r_colorspace != nullptr) {
    *r_colorspace = colorspace;
  }
  return ibuf;
}

static std::shared_ptr<CompressedMipChain> image_streaming_bc_cache_memory_get(
    const std::string &tx_path, gpu::TextureFormat format)
{
  const std::string key = image_streaming_bc_memory_key(tx_path, format);
  std::scoped_lock lock(g_bc_cache_mutex);
  auto iter = g_bc_cache.find(key);
  if (iter == g_bc_cache.end()) {
    return nullptr;
  }
  iter->second->last_used = g_bc_cache_clock.fetch_add(1, std::memory_order_relaxed);
  return iter->second;
}

static void image_streaming_bc_cache_memory_insert(const std::string &tx_path,
                                                   gpu::TextureFormat format,
                                                   std::shared_ptr<CompressedMipChain> chain)
{
  if (chain == nullptr || int64_t(chain->data.size()) > BC_CACHE_MAX_BYTES) {
    return;
  }
  const std::string key = image_streaming_bc_memory_key(tx_path, format);
  std::scoped_lock lock(g_bc_cache_mutex);
  if (g_bc_cache.find(key) != g_bc_cache.end()) {
    return;
  }
  chain->last_used = g_bc_cache_clock.fetch_add(1, std::memory_order_relaxed);
  g_bc_cache[key] = chain;
  g_bc_cache_bytes += int64_t(chain->data.size());

  while (g_bc_cache_bytes > BC_CACHE_MAX_BYTES) {
    auto oldest = g_bc_cache.end();
    for (auto iter = g_bc_cache.begin(); iter != g_bc_cache.end(); ++iter) {
      if (iter->first == key) {
        continue;
      }
      if (oldest == g_bc_cache.end() || iter->second->last_used < oldest->second->last_used) {
        oldest = iter;
      }
    }
    if (oldest == g_bc_cache.end()) {
      break;
    }
    g_bc_cache_bytes -= int64_t(oldest->second->data.size());
    g_bc_cache.erase(oldest);
  }
}

static std::shared_ptr<CompressedMipChain> image_streaming_bc_cache_disk_read(
    const std::string &tx_path, gpu::TextureFormat format)
{
  int64_t source_size;
  int64_t source_mtime;
  if (!image_streaming_source_stamp(tx_path, &source_size, &source_mtime)) {
    return nullptr;
  }
  const std::string path = image_streaming_bc_disk_path(tx_path, format);
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return nullptr;
  }
  BcCacheHeader header;
  in.read(reinterpret_cast<char *>(&header), sizeof(header));
  if (!in || std::memcmp(header.magic, "BCCH", 4) != 0 ||
      header.version != BC_CACHE_VERSION || header.format != uint32_t(format) ||
      header.source_size != source_size || header.source_mtime != source_mtime ||
      header.width <= 0 || header.height <= 0 || header.mip_count <= 0 ||
      header.mip_count > 32 || header.colorspace_size > 128)
  {
    return nullptr;
  }
  std::string colorspace(header.colorspace_size, '\0');
  if (!colorspace.empty() &&
      !in.read(colorspace.data(), std::streamsize(colorspace.size())))
  {
    return nullptr;
  }

  auto chain = std::make_shared<CompressedMipChain>();
  chain->format = format;
  chain->width = header.width;
  chain->height = header.height;
  chain->mip_count = header.mip_count;
  chain->colorspace = colorspace;
  const bool is_bc1 = ELEM(format, gpu::TextureFormat::SRGB_DXT1, gpu::TextureFormat::SNORM_DXT1);
  const bool is_bc4 = format == gpu::TextureFormat::UNORM_BC4;
  const size_t block_size = (is_bc1 || is_bc4) ? 8 : 16;
  chain->mip_offsets.reserve(header.mip_count);
  chain->data.reserve(size_t(header.mip_count) * 1024 * 1024);

  for (int mip = 0; mip < header.mip_count; mip++) {
    int32_t width;
    int32_t height;
    int64_t bytes;
    in.read(reinterpret_cast<char *>(&width), sizeof(width));
    in.read(reinterpret_cast<char *>(&height), sizeof(height));
    in.read(reinterpret_cast<char *>(&bytes), sizeof(bytes));
    if (!in || width <= 0 || height <= 0 || bytes <= 0) {
      return nullptr;
    }
    const int64_t expected = int64_t((width + 3) / 4) * int64_t((height + 3) / 4) *
                             int64_t(block_size);
    if (bytes != expected) {
      return nullptr;
    }
    const size_t offset = chain->data.size();
    chain->mip_offsets.push_back(int64_t(offset));
    chain->data.resize(offset + size_t(bytes));
    if (!in.read(reinterpret_cast<char *>(chain->data.data() + offset), std::streamsize(bytes))) {
      return nullptr;
    }
  }
  return chain;
}

static void image_streaming_bc_cache_disk_write(const std::string &tx_path,
                                                gpu::TextureFormat format,
                                                const CompressedMipChain &chain)
{
  int64_t source_size;
  int64_t source_mtime;
  if (!image_streaming_source_stamp(tx_path, &source_size, &source_mtime)) {
    return;
  }
  const std::string path = image_streaming_bc_disk_path(tx_path, format);
  const std::string tmp_path = path + ".tmp";
  std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return;
  }
  BcCacheHeader header = {};
  std::memcpy(header.magic, "BCCH", 4);
  header.version = BC_CACHE_VERSION;
  header.format = uint32_t(format);
  header.width = chain.width;
  header.height = chain.height;
  header.mip_count = chain.mip_count;
  header.source_size = source_size;
  header.source_mtime = source_mtime;
  header.colorspace_size = uint32_t(chain.colorspace.size());
  out.write(reinterpret_cast<const char *>(&header), sizeof(header));
  if (!chain.colorspace.empty()) {
    out.write(chain.colorspace.data(), std::streamsize(chain.colorspace.size()));
  }
  for (int mip = 0; mip < chain.mip_count; mip++) {
    const int32_t width = max_ii(1, chain.width >> mip);
    const int32_t height = max_ii(1, chain.height >> mip);
    const int64_t offset = chain.mip_offsets[mip];
    const int64_t next = (mip + 1 < chain.mip_count) ? chain.mip_offsets[mip + 1] :
                                                        int64_t(chain.data.size());
    const int64_t bytes = next - offset;
    out.write(reinterpret_cast<const char *>(&width), sizeof(width));
    out.write(reinterpret_cast<const char *>(&height), sizeof(height));
    out.write(reinterpret_cast<const char *>(&bytes), sizeof(bytes));
    out.write(reinterpret_cast<const char *>(chain.data.data() + offset), std::streamsize(bytes));
  }
  out.close();
  if (out) {
    BLI_rename_overwrite(tmp_path.c_str(), path.c_str());
  }
}

static std::shared_ptr<CompressedMipChain> image_streaming_bc_cache_get(
    const std::string &tx_path, gpu::TextureFormat format)
{
  auto chain = image_streaming_bc_cache_memory_get(tx_path, format);
  if (chain != nullptr) {
    return chain;
  }
  chain = image_streaming_bc_cache_disk_read(tx_path, format);
  if (chain != nullptr) {
    image_streaming_bc_cache_memory_insert(tx_path, format, chain);
  }
  return chain;
}

static std::shared_ptr<CompressedMipChain> image_streaming_build_compressed_chain(
    const std::string &tx_path,
    gpu::TextureFormat format,
    ImBuf *base,
    const std::string &colorspace)
{
  if (base == nullptr || base->byte_data() == nullptr) {
    return nullptr;
  }
  const auto is_pot = [](int value) { return value > 0 && (value & (value - 1)) == 0; };
  if (!is_pot(base->x) || !is_pot(base->y)) {
    return nullptr;
  }

  const bool is_bc1 = ELEM(format, gpu::TextureFormat::SRGB_DXT1, gpu::TextureFormat::SNORM_DXT1);
  const bool is_bc4 = format == gpu::TextureFormat::UNORM_BC4;
  const bool is_bc7 = ELEM(format, gpu::TextureFormat::UNORM_BC7, gpu::TextureFormat::SRGB_BC7);
  auto chain = std::make_shared<CompressedMipChain>();
  chain->format = format;
  chain->width = base->x;
  chain->height = base->y;
  chain->colorspace = colorspace;

  ImBuf *mip_ibuf = base;
  bool owned_mip = false;
  std::vector<uchar> premultiplied;
  for (int mip = 0;; mip++) {
    if (mip != 0) {
      mip_ibuf = image_streaming_load_tx_mip(tx_path, mip, nullptr);
      if (mip_ibuf == nullptr || mip_ibuf->byte_data() == nullptr) {
        break;
      }
      owned_mip = true;
    }
    const int width = mip_ibuf->x;
    const int height = mip_ibuf->y;
    const int expected_width = max_ii(1, chain->width >> mip);
    const int expected_height = max_ii(1, chain->height >> mip);
    if (width != expected_width || height != expected_height) {
      /* A non-standard .tx mip chain would make GPU_texture_create_compressed_2d
       * read past the chain while uploading. Fall back to the uncompressed
       * source instead. */
      if (std::getenv("BLENDER_TEX_STREAM_COMP_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "BCCHAIN_DIM_MISMATCH %s mip=%d got=%dx%d expected=%dx%d\n",
                     tx_path.c_str(),
                     mip,
                     width,
                     height,
                     expected_width,
                     expected_height);
      }
      if (owned_mip) {
        IMB_freeImBuf(mip_ibuf);
      }
      return nullptr;
    }
    const size_t block_bytes = image_streaming_compressed_mip_bytes(format, width, height);
    const size_t offset = chain->data.size();
    chain->mip_offsets.push_back(int64_t(offset));
    chain->data.resize(offset + block_bytes);
    size_t written;
    if (is_bc1) {
      written = IMB_compress_bc1(
          mip_ibuf->byte_data(), width, height, chain->data.data() + offset);
    }
    else if (is_bc4) {
      written = IMB_compress_bc4(
          mip_ibuf->byte_data(), width, height, chain->data.data() + offset);
    }
    else if (is_bc7) {
      const uchar *rgba = mip_ibuf->byte_data();
      /* The render path uploads .tx mips premultiplied (see
       * IMB_colormanagement_imbuf_to_byte_texture). BC7 stores the sampled
       * value directly, so premultiply here to keep the GPU result identical
       * to the uncompressed upload. */
      if (IMB_alpha_affects_rgb(mip_ibuf)) {
        const size_t texels = size_t(width) * size_t(height);
        premultiplied.resize(texels * 4);
        for (size_t i = 0; i < texels; i++) {
          const uchar a = rgba[i * 4 + 3];
          premultiplied[i * 4 + 0] = uchar((uint(rgba[i * 4 + 0]) * a) >> 8);
          premultiplied[i * 4 + 1] = uchar((uint(rgba[i * 4 + 1]) * a) >> 8);
          premultiplied[i * 4 + 2] = uchar((uint(rgba[i * 4 + 2]) * a) >> 8);
          premultiplied[i * 4 + 3] = a;
        }
        rgba = premultiplied.data();
      }
      written = IMB_compress_bc7(rgba, width, height, chain->data.data() + offset);
    }
    else {
      written = IMB_compress_bc5(
          mip_ibuf->byte_data(), width, height, chain->data.data() + offset);
    }
    if (written != block_bytes) {
      if (owned_mip) {
        IMB_freeImBuf(mip_ibuf);
      }
      return nullptr;
    }
    chain->mip_count++;
    if (owned_mip) {
      IMB_freeImBuf(mip_ibuf);
      owned_mip = false;
    }
    if (width <= 1 || height <= 1) {
      break;
    }
  }
  if (chain->mip_count == 0) {
    return nullptr;
  }
  return chain;
}

static StreamingMipResult image_streaming_prefetch_job(const std::string &tx_path,
                                                       int lod,
                                                       gpu::TextureFormat format)
{
  StreamingMipResult result;
  if (format == gpu::TextureFormat::Invalid) {
    result.image = image_streaming_load_tx_mip(tx_path, lod, &result.colorspace);
    result.image_lod = lod;
    return result;
  }

  /* BC1 and BC4 are candidates: the base mip decides whether alpha needs BC7
   * or whether a "data" image is really single-channel. */
  gpu::TextureFormat actual = format;
  bool needs_base_inspection = false;
  if (ELEM(format, gpu::TextureFormat::SRGB_DXT1, gpu::TextureFormat::UNORM_BC4)) {
    const std::optional<gpu::TextureFormat> decision = image_streaming_bc_decision_get(
        tx_path, format);
    if (decision.has_value()) {
      actual = *decision;
    }
    else {
      needs_base_inspection = true;
    }
  }

  if (actual != gpu::TextureFormat::Invalid) {
    auto chain = image_streaming_bc_cache_get(tx_path, actual);
    if (chain != nullptr) {
      result.compressed = chain;
      result.colorspace = chain->colorspace;
      return result;
    }
  }

  std::string colorspace;
  ImBuf *base = image_streaming_load_tx_mip(tx_path, 0, &colorspace);
  if (base == nullptr) {
    return result;
  }

  if (needs_base_inspection) {
    if (format == gpu::TextureFormat::SRGB_DXT1) {
      actual = image_streaming_imbuf_is_opaque(*base) ? gpu::TextureFormat::SRGB_DXT1 :
                                                        gpu::TextureFormat::SRGB_BC7;
    }
    else {
      actual = (base->color_mode == ImColorMode::BW && base->byte_data() != nullptr) ?
                   gpu::TextureFormat::UNORM_BC4 :
                   gpu::TextureFormat::Invalid;
    }
    image_streaming_bc_decision_set(tx_path, format, actual);
  }

  if (actual == gpu::TextureFormat::Invalid) {
    IMB_freeImBuf(base);
    result.image = image_streaming_load_tx_mip(tx_path, lod, &result.colorspace);
    result.image_lod = lod;
    return result;
  }

  auto chain = image_streaming_bc_cache_get(tx_path, actual);
  if (chain != nullptr) {
    IMB_freeImBuf(base);
    result.compressed = chain;
    result.colorspace = chain->colorspace;
    return result;
  }

  chain = image_streaming_build_compressed_chain(tx_path, actual, base, colorspace);
  IMB_freeImBuf(base);
  if (chain == nullptr) {
    result.image = image_streaming_load_tx_mip(tx_path, lod, &result.colorspace);
    result.image_lod = lod;
    return result;
  }
  image_streaming_bc_cache_memory_insert(tx_path, actual, chain);
  image_streaming_bc_cache_disk_write(tx_path, actual, *chain);
  result.compressed = chain;
  result.colorspace = chain->colorspace;
  return result;
}

/* Returns true when a decode job exists or was scheduled for this key. Returns
 * false when the prefetch queue is full or the chain is already in the memory
 * cache; callers consume the cache through take/wait. */
static bool image_streaming_prefetch(const std::string &tx_path,
                                     int lod,
                                     gpu::TextureFormat format)
{
  if (tx_path.empty()) {
    return false;
  }
  if (format != gpu::TextureFormat::Invalid &&
      image_streaming_bc_cache_memory_get(tx_path, format) != nullptr)
  {
    return false;
  }
  const std::string key = image_streaming_prefetch_key(tx_path, lod, format);
  std::scoped_lock lock(g_prefetch_mutex);
  if (g_prefetch.find(key) != g_prefetch.end()) {
    return true;
  }
  if (g_prefetch.size() >= MAX_PREFETCH_JOBS) {
    return false;
  }
  auto entry = std::make_shared<StreamingPrefetch>();
  entry->future = std::async(std::launch::async, [tx_path, lod, format]() -> StreamingMipResult {
    return image_streaming_prefetch_job(tx_path, lod, format);
  });
  g_prefetch[key] = entry;
  g_stream_counters.prefetch_jobs.fetch_add(1, std::memory_order_relaxed);
  return true;
}

static bool image_streaming_prefetch_ready(const std::string &tx_path,
                                           int lod,
                                           gpu::TextureFormat format)
{
  if (tx_path.empty()) {
    return false;
  }
  if (format != gpu::TextureFormat::Invalid &&
      image_streaming_bc_cache_memory_get(tx_path, format) != nullptr)
  {
    return true;
  }
  const std::string key = image_streaming_prefetch_key(tx_path, lod, format);
  std::scoped_lock lock(g_prefetch_mutex);
  auto iter = g_prefetch.find(key);
  return iter != g_prefetch.end() &&
         iter->second->future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

static bool image_streaming_prefetch_take(const std::string &tx_path,
                                          int lod,
                                          gpu::TextureFormat format,
                                          StreamingMipResult &r_result)
{
  if (tx_path.empty()) {
    return false;
  }
  const std::string key = image_streaming_prefetch_key(tx_path, lod, format);
  std::shared_ptr<StreamingPrefetch> entry;
  {
    std::scoped_lock lock(g_prefetch_mutex);
    auto iter = g_prefetch.find(key);
    if (iter != g_prefetch.end() &&
        iter->second->future.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
    {
      entry = iter->second;
      g_prefetch.erase(iter);
    }
  }
  if (entry != nullptr) {
    r_result = entry->future.get();
    g_stream_counters.prefetch_ready.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  if (format != gpu::TextureFormat::Invalid) {
    auto chain = image_streaming_bc_cache_memory_get(tx_path, format);
    if (chain != nullptr) {
      r_result.compressed = chain;
      r_result.colorspace = chain->colorspace;
      return true;
    }
  }
  return false;
}

/* Block until the prefetch is done (used by final renders for determinism). */
static StreamingMipResult image_streaming_prefetch_wait(const std::string &tx_path,
                                                        int lod,
                                                        gpu::TextureFormat format)
{
  StreamingMipResult result;
  if (tx_path.empty()) {
    return result;
  }
  const std::string key = image_streaming_prefetch_key(tx_path, lod, format);
  std::shared_ptr<StreamingPrefetch> entry;
  {
    std::scoped_lock lock(g_prefetch_mutex);
    auto iter = g_prefetch.find(key);
    if (iter != g_prefetch.end()) {
      entry = iter->second;
      g_prefetch.erase(iter);
    }
  }
  if (entry != nullptr) {
    result = entry->future.get();
    g_stream_counters.prefetch_ready.fetch_add(1, std::memory_order_relaxed);
    return result;
  }
  if (format != gpu::TextureFormat::Invalid) {
    auto chain = image_streaming_bc_cache_memory_get(tx_path, format);
    if (chain != nullptr) {
      result.compressed = chain;
      result.colorspace = chain->colorspace;
    }
  }
  return result;
}

/* Schedule asynchronous .tx mip decodes for every tile of a UDIM image.
 * Returns true when no queued tile is still decoding. Tiles that cannot be
 * queued because the prefetch pool is full are skipped here; the caller falls
 * back to a synchronous decode for those. */
static bool image_streaming_prefetch_tiles(Image *image,
                                           int lod,
                                           gpu::TextureFormat format)
{
  if (image == nullptr || image->source != IMA_SRC_TILED ||
      (lod <= 0 && format == gpu::TextureFormat::Invalid))
  {
    return true;
  }
  bool all_ready = true;
  for (ImageTile &tile : image->tiles) {
    ImageUser iuser;
    BKE_imageuser_default(&iuser);
    iuser.tile = tile.tile_number;
    const std::string tx_path = image_streaming_tx_path(*image, &iuser);
    if (tx_path.empty()) {
      continue;
    }
    if (!image_streaming_prefetch(tx_path, lod, format)) {
      continue;
    }
    if (!image_streaming_prefetch_ready(tx_path, lod, format)) {
      all_ready = false;
    }
  }
  return all_ready;
}

void BKE_image_texture_streaming_set_final_pass(bool final_pass)
{
  g_stream_final_pass.store(final_pass, std::memory_order_relaxed);
}

bool BKE_image_texture_streaming_final_pass()
{
  return g_stream_final_pass.load(std::memory_order_relaxed);
}

void BKE_image_texture_streaming_clear_compression_cache()
{
  std::scoped_lock lock(g_bc_cache_mutex);
  g_bc_cache.clear();
  g_bc_decisions.clear();
  g_bc_cache_bytes = 0;
}

void BKE_image_texture_streaming_clear_prefetch()
{
  std::map<std::string, std::shared_ptr<StreamingPrefetch>> pending;
  {
    std::scoped_lock lock(g_prefetch_mutex);
    pending.swap(g_prefetch);
  }
  for (auto &item : pending) {
    StreamingMipResult result = item.second->future.get();
    if (result.image != nullptr) {
      IMB_freeImBuf(result.image);
    }
  }
}

/* -------------------------------------------------------------------- */
/** \name Staging ring for asynchronous texture uploads
 *
 * Decoded mips are copied into mapped GPU pixel buffers and uploaded with a
 * GPU-side copy. Slots are not reused within a frame: the whole upload batch is
 * submitted once at the end of the sync, and the next frame waits for that
 * fence before recycling the buffers. This avoids flushing/renewing the render
 * graph for every texture.
 * \{ */

struct StreamStagingSlot {
  GPUPixelBuffer *buffer = nullptr;
  size_t capacity = 0;
  bool used_this_frame = false;
};

static std::vector<StreamStagingSlot> g_stream_staging_slots;
static GPUFence *g_stream_staging_fence = nullptr;
static bool g_stream_staging_hook_registered = false;
/* Bound per-frame staging memory. Larger batches fall back to the regular
 * upload path. */
static constexpr size_t STREAM_STAGING_MAX_BYTES = size_t(512) * 1024 * 1024;

static void image_streaming_staging_exit_hook(void * /*user_data*/)
{
  for (StreamStagingSlot &slot : g_stream_staging_slots) {
    if (slot.buffer != nullptr) {
      GPU_pixel_buffer_free(slot.buffer);
      slot.buffer = nullptr;
    }
    slot.capacity = 0;
    slot.used_this_frame = false;
  }
  g_stream_staging_slots.clear();
  if (g_stream_staging_fence != nullptr) {
    GPU_fence_free(g_stream_staging_fence);
    g_stream_staging_fence = nullptr;
  }
  g_stream_staging_hook_registered = false;
}

static void image_streaming_staging_register_hook()
{
  if (!g_stream_staging_hook_registered) {
    GPU_exit_hook_register(image_streaming_staging_exit_hook, nullptr);
    g_stream_staging_hook_registered = true;
  }
}

static size_t image_streaming_staging_total_bytes()
{
  size_t total = 0;
  for (const StreamStagingSlot &slot : g_stream_staging_slots) {
    total += slot.capacity;
  }
  return total;
}

void BKE_image_texture_streaming_staging_begin_frame()
{
  if (g_stream_staging_fence != nullptr) {
    GPU_fence_wait(g_stream_staging_fence);
  }
  for (StreamStagingSlot &slot : g_stream_staging_slots) {
    slot.used_this_frame = false;
  }
}

static StreamStagingSlot *image_streaming_staging_acquire(size_t bytes)
{
  image_streaming_staging_register_hook();

  for (StreamStagingSlot &slot : g_stream_staging_slots) {
    if (!slot.used_this_frame && slot.capacity >= bytes) {
      slot.used_this_frame = true;
      return &slot;
    }
  }

  /* Reuse an unused slot by resizing its buffer. */
  for (StreamStagingSlot &slot : g_stream_staging_slots) {
    if (!slot.used_this_frame) {
      if (slot.buffer != nullptr) {
        GPU_pixel_buffer_free(slot.buffer);
        slot.buffer = nullptr;
      }
      slot.capacity = 0;
      slot.buffer = GPU_pixel_buffer_create(bytes);
      if (slot.buffer != nullptr) {
        slot.capacity = bytes;
      }
      slot.used_this_frame = true;
      return (slot.buffer != nullptr) ? &slot : nullptr;
    }
  }

  if (image_streaming_staging_total_bytes() + bytes > STREAM_STAGING_MAX_BYTES) {
    return nullptr;
  }

  g_stream_staging_slots.emplace_back();
  StreamStagingSlot &slot = g_stream_staging_slots.back();
  slot.buffer = GPU_pixel_buffer_create(bytes);
  slot.capacity = (slot.buffer != nullptr) ? bytes : 0;
  slot.used_this_frame = true;
  return (slot.buffer != nullptr) ? &slot : nullptr;
}

void BKE_image_texture_streaming_staging_finish_uploads()
{
  bool any_used = false;
  for (const StreamStagingSlot &slot : g_stream_staging_slots) {
    if (slot.used_this_frame) {
      any_used = true;
      break;
    }
  }
  if (!any_used) {
    return;
  }
  if (g_stream_staging_fence == nullptr) {
    g_stream_staging_fence = GPU_fence_create();
  }
  if (g_stream_staging_fence != nullptr) {
    /* Submit the uploaded copies and wait once for the batch. The batch still
     * overlaps all texture copies; only the batch boundary synchronizes. */
    GPU_fence_signal(g_stream_staging_fence);
    GPU_fence_wait(g_stream_staging_fence);
  }
}

static gpu::Texture *image_streaming_create_texture(Image &image,
                                                    ImBuf *ibuf,
                                                    bool use_high_bitdepth,
                                                    bool store_premultiplied,
                                                    bool limit_size)
{
  StreamStagingSlot *slot = nullptr;
  GPUPixelBuffer *staging = nullptr;
  bool used_staging = false;
  const char *staging_env = std::getenv("BLENDER_TEX_STREAM_STAGING");
  const bool staging_enabled = (staging_env == nullptr) || (std::atoi(staging_env) != 0);
  if (staging_enabled && !g_texture_streaming_viewport.load(std::memory_order_relaxed) &&
      ibuf->float_data() == nullptr)
  {
    const size_t bytes = size_t(ibuf->x) * size_t(ibuf->y) * sizeof(uchar[4]);
    slot = image_streaming_staging_acquire(bytes);
    if (slot != nullptr) {
      staging = slot->buffer;
    }
  }
  gpu::Texture *texture = IMB_create_gpu_texture(image.id.name + 2,
                                                 ibuf,
                                                 use_high_bitdepth,
                                                 store_premultiplied,
                                                 limit_size,
                                                 staging,
                                                 &used_staging);
  if (used_staging) {
    g_stream_counters.staged_uploads.fetch_add(1, std::memory_order_relaxed);
  }
  return texture;
}

/* -------------------------------------------------------------------- */
/** \} */

static bool image_streaming_imbuf_is_opaque(const ImBuf &ibuf)
{
  const uchar *rgba = ibuf.byte_data();
  if (rgba == nullptr) {
    return false;
  }
  const size_t count = size_t(ibuf.x) * size_t(ibuf.y);
  for (size_t i = 0; i < count; i++) {
    if (rgba[i * 4 + 3] != 255) {
      return false;
    }
  }
  return true;
}

static constexpr uint32_t TEXTURE_STREAMING_MAX_IMAGES = 4096;
static std::atomic<uint32_t> g_texture_streaming_index{0};

/* Minimal page table/atlas scaffold. Tiles are 64x64, atlas is 32x32 pages
 * (2048x2048), page table is image_index x tile_index (256 x 4096, R32UI). */
static constexpr int VT_PAGE_SIZE = 64;
static constexpr int VT_PAGE_BORDER = 2;
static constexpr int VT_PAGE_STRIDE = VT_PAGE_SIZE + VT_PAGE_BORDER * 2;
static constexpr int VT_ATLAS_PAGES_AXIS = 32;
static constexpr int VT_ATLAS_SIZE = VT_ATLAS_PAGES_AXIS * VT_PAGE_STRIDE;
static constexpr int VT_MAX_IMAGES = 256;
static constexpr int VT_MAX_TILES = 4096;
static gpu::Texture *g_vt_atlas = nullptr;static gpu::Texture *g_vt_page_table = nullptr;
static gpu::Texture *g_vt_tail_atlas = nullptr;
static gpu::Texture *g_vt_dummy_atlas = nullptr;
static gpu::Texture *g_vt_dummy_page_table = nullptr;
static gpu::Texture *g_vt_dummy_tail_atlas = nullptr;
static uint32_t *g_vt_page_table_data = nullptr;
static int g_vt_next_page = 0;

static constexpr int VT_TAIL_SIZE = 256;
static constexpr int VT_TAIL_GRID = 16;
static constexpr int VT_TAIL_ATLAS_SIZE = VT_TAIL_GRID * VT_TAIL_SIZE;

static constexpr int VT_MAX_PAGES = VT_ATLAS_PAGES_AXIS * VT_ATLAS_PAGES_AXIS;
/* Tail pages are currently disabled: a 64x64 whole-image tail was too blurry
 * compared with the source mip-4 fallback. Kept as a future 128/256 px tail
 * atlas, which needs its own texture budget. */
static constexpr int VT_TAIL_PAGE_COUNT = 0;
static constexpr int VT_TILE_PAGE_COUNT = VT_MAX_PAGES - VT_TAIL_PAGE_COUNT;
static int g_vt_free_pages[VT_TILE_PAGE_COUNT];
static int g_vt_free_page_count = 0;
static int g_vt_page_limit = VT_TILE_PAGE_COUNT;
static int g_vt_next_tail_page = 0;
static int64_t g_vt_page_last_used[VT_MAX_PAGES] = {};
static int64_t g_vt_tick = 0;

static int vt_alloc_page()
{
  if (g_vt_free_page_count > 0) {
    return g_vt_free_pages[--g_vt_free_page_count];
  }

  /* Reuse the least recently used page. Clear every page-table entry that
   * points at the victim before returning it. */
  int victim = 0;
  for (int i = 1; i < VT_TILE_PAGE_COUNT; i++) {
    if (g_vt_page_last_used[i] < g_vt_page_last_used[victim]) {
      victim = i;
    }
  }
  for (int i = 0; i < VT_MAX_IMAGES * VT_MAX_TILES; i++) {
    const uint32_t entry = g_vt_page_table_data[i];
    if (entry != uint32_t(-1) &&
        ((entry & 0xFFFFu) == uint32_t(victim) || (entry >> 16) == uint32_t(victim)))
    {
      g_vt_page_table_data[i] = uint32_t(-1);
    }
  }
  g_vt_page_last_used[victim] = ++g_vt_tick;
  return victim;
}

static int vt_alloc_tail_page()
{
  if (g_vt_next_tail_page >= VT_TAIL_PAGE_COUNT) {
    return -1;
  }
  return VT_TILE_PAGE_COUNT + g_vt_next_tail_page++;
}

static void vt_exit_hook(void * /*user_data*/)
{
  if (g_vt_atlas != nullptr) {
    GPU_texture_free(g_vt_atlas);
    g_vt_atlas = nullptr;
  }
  if (g_vt_page_table != nullptr) {
    GPU_texture_free(g_vt_page_table);
    g_vt_page_table = nullptr;
  }
  if (g_vt_tail_atlas != nullptr) {
    GPU_texture_free(g_vt_tail_atlas);
    g_vt_tail_atlas = nullptr;
  }
  if (g_vt_dummy_atlas != nullptr) {
    GPU_texture_free(g_vt_dummy_atlas);
    g_vt_dummy_atlas = nullptr;
  }
  if (g_vt_dummy_tail_atlas != nullptr) {
    GPU_texture_free(g_vt_dummy_tail_atlas);
    g_vt_dummy_tail_atlas = nullptr;
  }
  if (g_vt_dummy_page_table != nullptr) {
    GPU_texture_free(g_vt_dummy_page_table);
    g_vt_dummy_page_table = nullptr;
  }
  if (g_vt_page_table_data != nullptr) {
    MEM_delete(g_vt_page_table_data);
    g_vt_page_table_data = nullptr;
  }
}

static void vt_register_exit_hook()
{
  static bool registered = false;
  if (!registered) {
    GPU_exit_hook_register(vt_exit_hook, nullptr);
    registered = true;
  }
}

static void vt_ensure_dummy_resources()
{
  if (g_vt_dummy_atlas != nullptr) {
    return;
  }
  vt_register_exit_hook();
  const uint8_t zero_byte[4] = {0, 0, 0, 0};
  const uint32_t zero_uint = 0;
  UNUSED_VARS(zero_byte, zero_uint);
  g_vt_dummy_atlas = GPU_texture_create_2d("VT Dummy Atlas",
                                           1,
                                           1,
                                           1,
                                           gpu::TextureFormat::UNORM_8_8_8_8,
                                           GPU_TEXTURE_USAGE_GENERAL,
                                           nullptr);
  g_vt_dummy_page_table = GPU_texture_create_2d("VT Dummy PageTable",
                                                1,
                                                1,
                                                1,
                                                gpu::TextureFormat::UINT_32,
                                                GPU_TEXTURE_USAGE_GENERAL,
                                                nullptr);
  g_vt_dummy_tail_atlas = GPU_texture_create_2d("VT Dummy Tail Atlas",
                                                1,
                                                1,
                                                1,
                                                gpu::TextureFormat::UNORM_8_8_8_8,
                                                GPU_TEXTURE_USAGE_GENERAL,
                                                nullptr);
}

static bool vt_enabled()
{
  const char *env = std::getenv("BLENDER_TEX_STREAM_PAGE_TABLE");
  return env != nullptr && std::atoi(env) != 0;
}

static void vt_ensure_resources()
{
  if (g_vt_atlas != nullptr) {
    return;
  }
  vt_register_exit_hook();
  g_vt_atlas = GPU_texture_create_2d("VT Atlas",
                                     VT_ATLAS_SIZE,
                                     VT_ATLAS_SIZE,
                                     1,
                                     gpu::TextureFormat::UNORM_8_8_8_8,
                                     GPU_TEXTURE_USAGE_GENERAL,
                                     nullptr);
  g_vt_page_table = GPU_texture_create_2d("VT PageTable",
                                          VT_MAX_IMAGES,
                                          VT_MAX_TILES,
                                          1,
                                          gpu::TextureFormat::UINT_32,
                                          GPU_TEXTURE_USAGE_GENERAL,
                                          nullptr);
  /* Tail atlas disabled: a whole-image tail is too blurry for missing tiles.
   * Kept for a future per-page mip implementation. */
  g_vt_page_table_data = MEM_new_array_uninitialized<uint32_t>(
      VT_MAX_IMAGES * VT_MAX_TILES, __func__);
  memset(g_vt_page_table_data, 0xFF, sizeof(uint32_t) * VT_MAX_IMAGES * VT_MAX_TILES);
  GPU_texture_update(g_vt_page_table, GPU_DATA_UINT, g_vt_page_table_data);
  g_vt_next_page = 0;
  g_vt_page_limit = VT_TILE_PAGE_COUNT;
  if (const char *env = std::getenv("BLENDER_TEX_STREAM_PAGE_BUDGET")) {
    g_vt_page_limit = clamp_i(std::atoi(env), 1, VT_TILE_PAGE_COUNT);
  }
  g_vt_free_page_count = g_vt_page_limit;
  for (int i = 0; i < VT_TILE_PAGE_COUNT; i++) {
    g_vt_free_pages[i] = i;
    g_vt_page_last_used[i] = 0;
  }
  g_vt_next_tail_page = 0;
  g_vt_tick = 0;
}

static void vt_upload_page(const uint8_t *src, int src_w, int src_h, int page)
{
  const int page_x = (page % VT_ATLAS_PAGES_AXIS) * VT_PAGE_STRIDE;
  const int page_y = (page / VT_ATLAS_PAGES_AXIS) * VT_PAGE_STRIDE;
  uint8_t *padded = MEM_new_array_uninitialized<uint8_t>(
      VT_PAGE_STRIDE * VT_PAGE_STRIDE * 4, __func__);
  for (int y = 0; y < VT_PAGE_STRIDE; y++) {
    const int sy = clamp_i((y - VT_PAGE_BORDER) * src_h / VT_PAGE_SIZE, 0, src_h - 1);
    for (int x = 0; x < VT_PAGE_STRIDE; x++) {
      const int sx = clamp_i((x - VT_PAGE_BORDER) * src_w / VT_PAGE_SIZE, 0, src_w - 1);
      memcpy(padded + (y * VT_PAGE_STRIDE + x) * 4,
             src + (sy * src_w + sx) * 4,
             4);
    }
  }
  GPU_texture_update_sub(g_vt_atlas,
                         GPU_DATA_UBYTE,
                         padded,
                         page_x,
                         page_y,
                         0,
                         VT_PAGE_STRIDE,
                         VT_PAGE_STRIDE,
                         1);
  MEM_delete(padded);
}

/* Pack the 32,16,8,4,2,1 mips of a 64x64 tile into one 64x64 tail page.
 * Layout: 32x32 at y=0, 16x16 at y=32, 8x8 at y=48, 4x4 at y=56,
 * 2x2 at y=60, 1x1 at y=62. */
static void vt_upload_tail_page(const uint8_t *tile_pixels, int page)
{
  const int page_x = (page % VT_ATLAS_PAGES_AXIS) * VT_PAGE_STRIDE;
  const int page_y = (page / VT_ATLAS_PAGES_AXIS) * VT_PAGE_STRIDE;
  uint8_t *padded = MEM_new_array_uninitialized<uint8_t>(
      VT_PAGE_STRIDE * VT_PAGE_STRIDE * 4, __func__);
  memset(padded, 0, VT_PAGE_STRIDE * VT_PAGE_STRIDE * 4);

  const uint8_t *prev = tile_pixels;
  int prev_size = VT_PAGE_SIZE;
  for (int mip = 1; mip <= 6; mip++) {
    const int size = 32 >> (mip - 1);
    uint8_t *cur = MEM_new_array_uninitialized<uint8_t>(size * size * 4, __func__);
    for (int y = 0; y < size; y++) {
      for (int x = 0; x < size; x++) {
        for (int c = 0; c < 4; c++) {
          int sum = 0;
          for (int dy = 0; dy < 2; dy++) {
            for (int dx = 0; dx < 2; dx++) {
              sum += prev[((y * 2 + dy) * prev_size + (x * 2 + dx)) * 4 + c];
            }
          }
          cur[(y * size + x) * 4 + c] = uint8_t(sum / 4);
        }
      }
    }
    const int offset_y = VT_PAGE_SIZE - 2 * size;
    for (int y = 0; y < size; y++) {
      memcpy(padded + ((VT_PAGE_BORDER + y + offset_y) * VT_PAGE_STRIDE +
                       VT_PAGE_BORDER) *
                          4,
             cur + y * size * 4,
             size_t(size) * 4);
    }
    if (prev != tile_pixels) {
      MEM_delete(prev);
    }
    prev = cur;
    prev_size = size;
  }
  MEM_delete(prev);

  GPU_texture_update_sub(g_vt_atlas,
                         GPU_DATA_UBYTE,
                         padded,
                         page_x,
                         page_y,
                         0,
                         VT_PAGE_STRIDE,
                         VT_PAGE_STRIDE,
                         1);
  MEM_delete(padded);
}

static uint8_t *vt_load_tile_128(const std::string &tx_path, int mip, int tile_x, int tile_y)
{
  uint8_t *pixels = MEM_new_array_uninitialized<uint8_t>(
      VT_PAGE_SIZE * VT_PAGE_SIZE * 4, __func__);
  ImBuf *sub = IMB_load_tx_tile(
      tx_path.c_str(), mip, tile_x, tile_y, ImBufFlags::UninitializedPixels);
  if (sub != nullptr && sub->byte_buffer.data != nullptr) {
    for (int y = 0; y < VT_PAGE_SIZE; y++) {
      memcpy(pixels + y * VT_PAGE_SIZE * 4,
             sub->byte_buffer.data + y * VT_PAGE_SIZE * 4,
             VT_PAGE_SIZE * 4);
    }
  }
  else {
    memset(pixels, 0, VT_PAGE_SIZE * VT_PAGE_SIZE * 4);
  }
  if (sub != nullptr) {
    IMB_freeImBuf(sub);
  }

  static bool dumped = false;
  if (!dumped) {
    if (const char *path = std::getenv("BLENDER_TEX_STREAM_DUMP_TILE")) {
      if (FILE *file = std::fopen(path, "wb")) {
        std::fwrite(pixels, 1, size_t(VT_PAGE_SIZE) * VT_PAGE_SIZE * 4, file);
        std::fclose(file);
        std::string meta_path = std::string(path) + ".txt";
        if (FILE *meta = std::fopen(meta_path.c_str(), "w")) {
          std::fprintf(meta, "%s\n%d %d %d\n", tx_path.c_str(), mip, tile_x, tile_y);
          std::fclose(meta);
        }
        std::fprintf(stderr,
                     "VT_DUMP %s mip=%d tile=%d,%d size=%d\n",
                     tx_path.c_str(),
                     mip,
                     tile_x,
                     tile_y,
                     VT_PAGE_SIZE);
        dumped = true;
      }
    }
  }
  return pixels;
}

static void vt_upload_visible_tiles(Image &image,
                                    const std::string &tx_path,
                                    int mip,
                                    int full_width,
                                    int full_height)
{
  if (!vt_enabled() || tx_path.empty() || full_width <= 0 || full_height <= 0) {
    return;
  }
  if (image.runtime->gpu_info_index >= VT_MAX_IMAGES) {
    return;
  }

  int min_density = 1024;
  if (const char *env = std::getenv("BLENDER_TEX_STREAM_VT_MIN_DENSITY")) {
    min_density = std::atoi(env);
  }
  if (image.runtime->gpu_stream_density > 0 &&
      int(image.runtime->gpu_stream_density) < min_density)
  {
    /* Close-up/hero textures are better served by the direct sampler. */
    return;
  }

  int max_tiles = 256;
  if (const char *env = std::getenv("BLENDER_TEX_STREAM_TILES_PER_IMAGE")) {
    max_tiles = max_ii(1, std::atoi(env));
  }

  uint32_t tile_mask[32];
  bool has_mask = false;
  for (int i = 0; i < 32; i++) {
    tile_mask[i] = image.runtime->gpu_stream_tiles[i];
    has_mask |= (tile_mask[i] != 0);
  }
  if (!has_mask) {
    /* First frame has no feedback yet. Seed the page table with all tiles so
     * the next pass can already sample through it. */
    for (int i = 0; i < 32; i++) {
      tile_mask[i] = 0xFFFFFFFFu;
    }
  }

  vt_ensure_resources();

  const int mip_width = max_ii(1, full_width >> mip);
  const int mip_height = max_ii(1, full_height >> mip);
  const int grid_x = (mip_width + VT_PAGE_SIZE - 1) / VT_PAGE_SIZE;
  const int grid_y = (mip_height + VT_PAGE_SIZE - 1) / VT_PAGE_SIZE;
  if (grid_x <= 0 || grid_y <= 0 || grid_x > 64 || grid_y > 64) {
    return;
  }
  image.runtime->gpu_vt_grid_x = uint32_t(grid_x);
  image.runtime->gpu_vt_grid_y = uint32_t(grid_y);
  image.runtime->gpu_vt_mip = uint32_t(mip);

  if (false && image.runtime->gpu_vt_tail_ready == 0 && image.runtime->gpu_info_index < 256) {
    int tail_mip = 0;
    const int max_dim = max_ii(full_width, full_height);
    while ((max_dim >> (tail_mip + 1)) >= VT_TAIL_SIZE) {
      tail_mip++;
    }
    ImBuf *tail = IMB_load_tx_mip(
        tx_path.c_str(), tail_mip, ImBufFlags::UninitializedPixels);
    ImBuf *scaled = nullptr;
    if (tail != nullptr && tail->byte_buffer.data != nullptr &&
        (tail->x != VT_TAIL_SIZE || tail->y != VT_TAIL_SIZE))
    {
      scaled = IMB_scale_into_new(
          tail, unsigned(VT_TAIL_SIZE), unsigned(VT_TAIL_SIZE), IMBScaleFilter::Bilinear, true);
    }
    ImBuf *src = (scaled != nullptr) ? scaled : tail;
    if (src != nullptr && src->byte_buffer.data != nullptr) {
      const int tail_x = int(image.runtime->gpu_info_index % VT_TAIL_GRID) * VT_TAIL_SIZE;
      const int tail_y = int(image.runtime->gpu_info_index / VT_TAIL_GRID) * VT_TAIL_SIZE;
      GPU_texture_update_sub(g_vt_tail_atlas,
                             GPU_DATA_UBYTE,
                             src->byte_buffer.data,
                             tail_x,
                             tail_y,
                             0,
                             VT_TAIL_SIZE,
                             VT_TAIL_SIZE,
                             1);
      image.runtime->gpu_vt_tail_ready = 1;
    }
    if (scaled != nullptr) {
      IMB_freeImBuf(scaled);
    }
    if (tail != nullptr) {
      IMB_freeImBuf(tail);
    }
  }

  /* The feedback mask is an 8x8 grid over the image. Expand it to 64x64 tiles. */
  const int cells_x = 32;
  const int cells_y = 32;
  const uint32_t image_index = image.runtime->gpu_info_index;
  uint32_t *table = g_vt_page_table_data + int64_t(image_index) * VT_MAX_TILES;

  int uploaded = 0;
  for (int cy = 0; cy < cells_y; cy++) {
    for (int cx = 0; cx < cells_x; cx++) {
      const int bit = cy * cells_x + cx;
      if ((tile_mask[bit >> 5] & (1u << (bit & 31))) == 0) {
        continue;
      }
      const int tx0 = (cx * grid_x) / cells_x;
      const int ty0 = (cy * grid_y) / cells_y;
      const int tx1 = min_ii(grid_x, max_ii(tx0 + 1, ((cx + 1) * grid_x) / cells_x));
      const int ty1 = min_ii(grid_y, max_ii(ty0 + 1, ((cy + 1) * grid_y) / cells_y));
      for (int ty = ty0; ty < ty1; ty++) {
        for (int tx = tx0; tx < tx1; tx++) {
          const int tile_index = ty * grid_x + tx;
          if (tile_index >= VT_MAX_TILES || table[tile_index] != uint32_t(-1)) {
            continue;
          }
          uint8_t *tile_pixels = vt_load_tile_128(tx_path, mip, tx, ty);
          const int page0 = vt_alloc_page();
          g_vt_page_last_used[page0] = ++g_vt_tick;
          const bool page_mip_enabled =
              std::getenv("BLENDER_TEX_STREAM_PAGE_MIP") != nullptr;
          const bool want_tail = page_mip_enabled && image.runtime->gpu_stream_lod >= 3;
          const int page1 = want_tail ? vt_alloc_page() : -1;
          if (page1 >= 0) {
            g_vt_page_last_used[page1] = ++g_vt_tick;
          }
          g_vt_next_page += want_tail ? 2 : 1;
          vt_upload_page(tile_pixels, VT_PAGE_SIZE, VT_PAGE_SIZE, page0);
          if (page1 >= 0) {
            vt_upload_tail_page(tile_pixels, page1);
          }
          table[tile_index] = uint32_t(page0) |
                              (uint32_t(page1 >= 0 ? page1 : 0xFFFF) << 16);
          uploaded++;
          MEM_delete(tile_pixels);
          if (uploaded >= max_tiles) {
            break;
          }
        }
        if (uploaded >= max_tiles) {
          break;
        }
      }
      if (uploaded >= max_tiles) {
        break;
      }
    }
    if (uploaded >= max_tiles) {
      break;
    }
  }

  if (uploaded > 0) {
    image.runtime->gpu_vt_enabled = 1;
    GPU_texture_update(g_vt_page_table, GPU_DATA_UINT, g_vt_page_table_data);
    if (std::getenv("BLENDER_TEX_STREAM_PAGE_TABLE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "VT page_table image=%s mip=%d tiles=%d next_page=%d\n",
                   image.id.name + 2,
                   mip,
                   uploaded,
                   g_vt_next_page);
    }
  }
}

bool BKE_image_texture_streaming_page_table_enabled()
{
  return g_vt_atlas != nullptr && g_vt_page_table != nullptr;
}

gpu::Texture *BKE_image_texture_streaming_atlas_texture()
{
  if (g_vt_atlas != nullptr) {
    return g_vt_atlas;
  }
  vt_ensure_dummy_resources();
  return g_vt_dummy_atlas;
}

gpu::Texture *BKE_image_texture_streaming_page_table_texture()
{
  if (g_vt_page_table != nullptr) {
    return g_vt_page_table;
  }
  vt_ensure_dummy_resources();
  return g_vt_dummy_page_table;
}

gpu::Texture *BKE_image_texture_streaming_tail_atlas_texture()
{
  if (g_vt_tail_atlas != nullptr) {
    return g_vt_tail_atlas;
  }
  vt_ensure_dummy_resources();
  return g_vt_dummy_tail_atlas;
}

static void image_streaming_index_ensure(Image &image)
{
  if (image.runtime->gpu_info_index != uint32_t(-1)) {
    return;
  }
  const uint32_t index = g_texture_streaming_index.fetch_add(1, std::memory_order_relaxed);
  if (index < TEXTURE_STREAMING_MAX_IMAGES) {
    image.runtime->gpu_info_index = index;
  }
}

/* The shader writes `-log2(uv_density) * 256` as a uint. Convert it back to a mip
 * level using the full image resolution. `density` is UV units per screen pixel. */
static int image_streaming_lod_from_density(uint32_t density_q, int width, int height)
{
  if (density_q == 0 || width <= 0 || height <= 0) {
    return 0;
  }
  const float density = std::exp2(-float(density_q) / 256.0f);
  const float texels = density * float(max_ii(width, height));
  if (texels <= 1.0f) {
    return 0;
  }
  return clamp_i(int(std::ceil(std::log2(texels))), 0, 16);
}

/* Resolve the concrete file path for the current frame/tile, then look for a
 * matching Cycles-style `.tx` cache. Supported source types: stills, UDIM tiles,
 * image sequences, packed files and compressed formats (OIIO decodes the cache). */
static std::string image_streaming_source_path(const Image &image, const ImageUser *iuser)
{
  char filepath[FILE_MAX];
  STRNCPY(filepath, image.filepath);
  /* Images linked from another .blend have paths relative to the library file, not the main
   * file. Resolving them against the main file produces a non-existent path, which makes the
   * texture streaming cache miss and forces a full source decode. */
  const char *base_path = (image.id.lib != nullptr) ? image.id.lib->filepath :
                                                      BKE_main_blendfile_path_from_global();
  /* Library paths are usually stored relative to the main file too. Make the
   * base absolute first, otherwise BLI_path_abs leaves the image path relative
   * and the .tx lookup always misses for linked images. */
  char base_path_abs[FILE_MAX];
  STRNCPY(base_path_abs, base_path);
  BLI_path_abs(base_path_abs, BKE_main_blendfile_path_from_global());
  BLI_path_abs(filepath, base_path_abs);

  if (image.source == IMA_SRC_TILED) {
    int tile_number = 1001;
    if (iuser != nullptr) {
      ImageTile *tile = BKE_image_get_tile_from_iuser(const_cast<Image *>(&image), iuser);
      if (tile != nullptr) {
        tile_number = tile->tile_number;
      }
    }
    eUDIM_TILE_FORMAT tile_format;
    char *pattern = BKE_image_get_tile_strformat(filepath, &tile_format);
    if (pattern != nullptr) {
      BKE_image_set_filepath_from_tile_number(filepath, pattern, tile_format, tile_number);
      MEM_SAFE_DELETE(pattern);
    }
  }
  else if (iuser != nullptr && BLI_path_frame_check_chars(filepath)) {
    BLI_path_frame(filepath, FILE_MAX, iuser->framenr, 0);
  }
  return std::string(filepath);
}

static std::string image_streaming_tx_path(const Image &image, const ImageUser *iuser)
{
  if (!image_streaming_tx_enabled()) {
    return {};
  }
  /* Packed images may not match an on-disk cache generated from earlier
   * unpacked sources. Use the LOD-scaling fallback instead. */
  if (BKE_image_has_packedfile(&image)) {
    return {};
  }

  const std::string filepath = image_streaming_source_path(image, iuser);
  if (filepath.empty()) {
    return {};
  }
  const std::string cache_key = filepath;
  static std::map<std::string, std::string> cache;
  auto cached = cache.find(cache_key);
  if (cached != cache.end()) {
    return cached->second;
  }

  /* Resolve both the default `<source dir>/blender_tx` and the user-configured
   * texture cache directory, validating the Cycles cache filename pattern. */
  std::string result;
  BKE_image_texture_cache_filepaths_foreach(
      filepath.c_str(), U.texture_cachedir, [&](blender::StringRef cache_filepath) {
        if (result.empty()) {
          result = cache_filepath;
        }
      });

  cache[cache_key] = result;
  return result;
}

bool BKE_image_texture_streaming_has_tx_cache(Image *image, ImageUser *iuser)
{
  if (image == nullptr) {
    return false;
  }
  const std::string tx_path = image_streaming_tx_path(*image, iuser);
  return !tx_path.empty() && BLI_exists(tx_path.c_str());
}

int BKE_image_texture_streaming_material_lod(Image *image,
                                            ImageUser *iuser,
                                            uint32_t density_q)
{
  if (image == nullptr) {
    return 0;
  }
  const bool use_streaming = BKE_image_texture_streaming_enabled();
  const int res_lod = image_streaming_resolution_lod();
  int requested_lod = image_streaming_forced_lod();
  if (use_streaming) {
    image_streaming_index_ensure(*image);
    if (density_q > 0 && image->runtime->gpu_stream_width > 0 &&
        image->runtime->gpu_stream_height > 0)
    {
      requested_lod = max_ii(requested_lod,
                             image_streaming_lod_from_density(density_q,
                                                              image->runtime->gpu_stream_width,
                                                              image->runtime->gpu_stream_height));
    }
    requested_lod = min_ii(16, requested_lod + image_streaming_lod_bias());
  }
  requested_lod = max_ii(0, requested_lod);
  if (use_streaming && BKE_image_texture_streaming_final_pass() &&
      image->runtime->gpu_stream_lod_final >= 0)
  {
    requested_lod = image->runtime->gpu_stream_lod_final;
  }
  return min_ii(16, max_ii(requested_lod, res_lod));
}

bool BKE_image_texture_streaming_material_needs_full_preload(Image *image,
                                                             ImageUser *iuser,
                                                             uint32_t density_q)
{
  if (image == nullptr) {
    return false;
  }
  if (BKE_image_texture_streaming_material_lod(image, iuser, density_q) < 2) {
    return true;
  }
  return !BKE_image_texture_streaming_has_tx_cache(image, iuser);
}

bool BKE_image_texture_streaming_prefetch_material(Image *image,
                                                   ImageUser *iuser,
                                                   uint32_t density_q)
{
  if (image == nullptr || !BKE_image_texture_streaming_enabled()) {
    return false;
  }
  const int lod = BKE_image_texture_streaming_material_lod(image, iuser, density_q);
  const gpu::TextureFormat format = image_streaming_compression_format(*image);
  if (lod < 2 && format == gpu::TextureFormat::Invalid) {
    return false;
  }
  const std::string tx_path = image_streaming_tx_path(*image, iuser);
  if (tx_path.empty() || !BLI_exists(tx_path.c_str())) {
    return false;
  }
  return image_streaming_prefetch(tx_path, lod, format);
}

bool BKE_image_texture_streaming_mip_ready(Image *image,
                                           ImageUser *iuser,
                                           uint32_t density_q)
{
  if (image == nullptr || density_q == uint32_t(-1) || density_q == 0 ||
      image->runtime->gpu_stream_width <= 0 || image->runtime->gpu_stream_height <= 0)
  {
    return true;
  }
  if (!image_streaming_dynamic_enabled() && image_streaming_forced_lod() == 0) {
    return true;
  }
  int lod = max_ii(image_streaming_forced_lod(),
                   image_streaming_lod_from_density(
                       density_q, image->runtime->gpu_stream_width, image->runtime->gpu_stream_height));
  lod = min_ii(16, lod + image_streaming_lod_bias());
  const gpu::TextureFormat format = image_streaming_compression_format(*image);
  if (lod < 2 && format == gpu::TextureFormat::Invalid) {
    return true;
  }
  const std::string tx_path = image_streaming_tx_path(*image, iuser);
  if (tx_path.empty()) {
    return true;
  }
  return image_streaming_prefetch_ready(tx_path, lod, format);
}

static bool image_streaming_trace_enabled(const Image &image)
{
  if (std::getenv("BLENDER_TEX_STREAM_TRACE") == nullptr) {
    return false;
  }
  const char *filter = std::getenv("BLENDER_TEX_STREAM_TRACE_NAME");
  return (filter == nullptr) || STREQ(image.id.name + 2, filter);
}

static void image_streaming_trace(const char *tag,
                                  const Image &image,
                                  const gpu::Texture *texture,
                                  int lod,
                                  int requested_lod)
{
  if (!image_streaming_trace_enabled(image)) {
    return;
  }
  std::fprintf(stderr,
               "TSTRACE %s name=%s tex=%p lod=%d req=%d bytes=%lld final=%d\n",
               tag,
               image.id.name + 2,
               static_cast<const void *>(texture),
               lod,
               requested_lod,
               static_cast<long long>(image.runtime->gpu_stream_bytes),
               BKE_image_texture_streaming_final_pass() ? 1 : 0);
}

/* Returns the GPU textures representing the given image with the given image user. The image
 * texture cache is checked first and if cached texture exist, they will be returned. If try_only
 * is true, nullptr textures will be returned if no cached textures exists, otherwise, the textures
 * will be generated and added to the cached.
 *
 * The textures are generated from the given image buffer which is assumed to be acquired from the
 * image with the image user, but if nullptr is provided, the image buffer will be acquired
 * internally. If use_viewers is true, the image buffer will be acquired with locking to allow
 * retrieval of images of type viewer. If use_tile_mapping is true and the image is a tiled images,
 * the returned texture will be a 2D texture array with a mapping texture to sampling the image at
 * arbitrary tiles, otherwise, only the tile in the image user will be retrieved. */
static ImageGPUTextures image_get_gpu_texture(
    Image *ima,
    ImageUser *iuser,
    ImBuf *image_buffer,
    const bool use_viewers,
    const bool use_tile_mapping,
    const uint32_t density_q,
    bool try_only,
    /* Double-buffered viewport: create into this slot instead of the front. */
    gpu::Texture **forced_texture = nullptr,
    gpu::Texture **forced_tile_mapping = nullptr)
{
  ImageGPUTextures result = {};

  if (ima == nullptr) {
    return result;
  }

  /* Free any unused GPU textures, since we know we are in a thread with OpenGL
   * context and might as well ensure we have as much space free as possible. */
  gpu_free_unused_buffers();

  /* Free GPU textures when requesting a different render pass/layer.
   * When `iuser` isn't set (texture painting single image mode) we assume that
   * the current `pass` and `layer` should be 0. */
  short requested_pass = iuser ? iuser->pass : 0;
  short requested_layer = iuser ? iuser->layer : 0;
  short requested_view = iuser ? iuser->multi_index : 0;
  /* There is room for 2 multiview textures. When a higher number is requested we should always
   * target the first view slot. This is fine as multi view images aren't used together. */
  if (requested_view < 2) {
    requested_view = 0;
  }
  if (ima->runtime->gpu_pass != requested_pass || ima->runtime->gpu_layer != requested_layer ||
      ima->runtime->gpu_view != requested_view)
  {
    ima->runtime->gpu_pass = requested_pass;
    ima->runtime->gpu_layer = requested_layer;
    ima->runtime->gpu_view = requested_view;
    /* The cache should be invalidated here, but it is intentionally isn't due to possible
     * performance implications, see the BKE_image_ensure_gpu_texture function for more
     * information. */
  }
#undef GPU_FLAGS_TO_CHECK

  if (ima->runtime->partial_update_user == nullptr) {
    ima->runtime->partial_update_user = BKE_image_partial_update_create(ima);
  }

  image_gpu_texture_try_partial_update(ima, iuser);

  /* Tag as in active use for garbage collector. */
  BKE_image_tag_time(ima);

  /* Test if we need to get a tiled array texture. */
  eGPUTextureTarget textarget = (use_tile_mapping && ima->source == IMA_SRC_TILED) ?
                                    TEXTARGET_2D_ARRAY :
                                    TEXTARGET_2D;

  /* Phase 1 dynamic mip streaming. The density is written by the EEVEE material
   * shader feedback and converted to a mip level using the image resolution. */
  const bool supports_streaming = image_supports_texture_streaming(*ima);
  if (supports_streaming && std::getenv("BLENDER_TEX_STREAM_DEBUG_PATHS") != nullptr) {
    static std::mutex print_mutex;
    static std::set<std::string> printed;
    std::scoped_lock print_lock(print_mutex);
    const std::string name = ima->id.name + 2;
    if (printed.insert(name).second) {
      const char *source = "UNKNOWN";
      switch (ima->source) {
        case IMA_SRC_FILE:
          source = "FILE";
          break;
        case IMA_SRC_SEQUENCE:
          source = "SEQUENCE";
          break;
        case IMA_SRC_TILED:
          source = "TILED";
          break;
        case IMA_SRC_MOVIE:
          source = "MOVIE";
          break;
        case IMA_SRC_GENERATED:
          source = "GENERATED";
          break;
        default:
          break;
      }
      const std::string tx_path = image_streaming_tx_path(*ima, iuser);
      const std::string resolved = image_streaming_source_path(*ima, iuser);
      std::fprintf(stderr,
                   "TEX_STREAM_IMAGE name=%s source=%s packed=%d path=%s resolved=%s tx=%s\n",
                   name.c_str(),
                   source,
                   BKE_image_has_packedfile(ima) ? 1 : 0,
                   ima->filepath,
                   resolved.empty() ? "(none)" : resolved.c_str(),
                   tx_path.empty() ? "(none)" : tx_path.c_str());
    }
  }
  const int forced_lod = image_streaming_forced_lod();
  const bool no_request = density_q == uint32_t(-1);
  const bool is_viewport = g_texture_streaming_viewport.load(std::memory_order_relaxed);
  const bool use_streaming = supports_streaming &&
                             (is_viewport || image_streaming_dynamic_enabled() ||
                              forced_lod > 0);
  const int res_lod = (!use_viewers) ? image_streaming_resolution_lod() : 0;
  const uint32_t res_gen = image_streaming_resolution_gen();
  int requested_lod = forced_lod;
  if (use_streaming) {
    image_streaming_index_ensure(*ima);
    if (!no_request && density_q > 0 && ima->runtime->gpu_stream_width > 0 &&
        ima->runtime->gpu_stream_height > 0)
    {
      requested_lod = max_ii(requested_lod,
                             image_streaming_lod_from_density(density_q,
                                                              ima->runtime->gpu_stream_width,
                                                              ima->runtime->gpu_stream_height));
    }
    requested_lod = min_ii(16, requested_lod + image_streaming_lod_bias());
  }
  requested_lod = max_ii(0, requested_lod);
  if (is_viewport) {
    /* First viewport load starts at half resolution. After that, the density
     * feedback drives the LOD; changes are prepared in the back buffer and
     * swapped in at a frame boundary. */
    if (no_request) {
      requested_lod = max_ii(requested_lod,
                             g_viewport_start_lod.load(std::memory_order_relaxed));
    }
    /* Simplify > Viewport Texture Resolution is a floor on the viewport mip
     * level. Changes are applied through the double-buffered back slot. */
    requested_lod = max_ii(requested_lod, res_lod);
  }
  else {
    if (use_streaming && BKE_image_texture_streaming_final_pass()) {
      if (ima->runtime->gpu_stream_lod_final >= 0) {
        requested_lod = ima->runtime->gpu_stream_lod_final;
      }
      else {
        ima->runtime->gpu_stream_lod_final = requested_lod;
      }
    }
    /* Simplify > Texture Resolution is a floor on the mip level: it must also
     * apply to the locked offline final pass. */
    requested_lod = min_ii(16, max_ii(requested_lod, res_lod));
  }

  /* Test if we already have a texture. */
  int current_view = iuser ? iuser->multi_index : 0;
  if (current_view >= 2) {
    current_view = 0;
  }

  if (forced_texture != nullptr) {
    result.texture = forced_texture;
    result.tile_mapping = forced_tile_mapping;
  }
  else {
    result.texture = get_image_gpu_texture_ptr(ima, textarget, current_view);
    if (textarget == TEXTARGET_2D_ARRAY) {
      result.tile_mapping = get_image_gpu_texture_ptr(ima, TEXTARGET_TILE_MAPPING, current_view);
    }
  }

  if (forced_texture == nullptr && !g_texture_streaming_viewport.load() && !use_viewers &&
      *result.texture && ima->runtime->gpu_res_gen != res_gen)
  {
    /* Simplify > Texture Resolution or streaming mode changed. Wait for the
     * GPU once per generation before destroying textures, otherwise Vulkan can
     * lose the device when a texture is still referenced by the last frame. */
    static std::atomic<uint32_t> last_res_free_gen{0};
    if (last_res_free_gen.exchange(res_gen, std::memory_order_relaxed) != res_gen) {
      GPU_finish();
    }
    image_free_gpu(ima, true);
    ima->runtime->gpu_stream_lod = -1;
    ima->runtime->gpu_stream_lod_final = -1;
    ima->runtime->gpu_stream_lod_pending = -1;
    ima->runtime->gpu_stream_lod_pending_frames = 0;
  }

  if (is_viewport && forced_texture == nullptr) {
    /* Double-buffered viewport LOD update: prepare the new texture in the back
     * slot for the next frame. This frame keeps using the front, so a material
     * never observes a missing or replaced-in-flight texture. */
    if (!no_request && *result.texture && use_streaming &&
        !ima->runtime->gpu_stream_swap_pending)
    {
      const int current_lod = ima->runtime->gpu_stream_lod < 0 ? 0 : ima->runtime->gpu_stream_lod;
      const int desired_lod = requested_lod;
      bool allow_change = false;
      if (desired_lod > current_lod) {
        /* Coarsening can oscillate with camera motion; require two frames. */
        if (ima->runtime->gpu_stream_lod_pending == desired_lod) {
          ima->runtime->gpu_stream_lod_pending_frames++;
        }
        else {
          ima->runtime->gpu_stream_lod_pending = desired_lod;
          ima->runtime->gpu_stream_lod_pending_frames = 0;
        }
        allow_change = ima->runtime->gpu_stream_lod_pending_frames >= 2;
      }
      else if (desired_lod < current_lod) {
        ima->runtime->gpu_stream_lod_pending = -1;
        ima->runtime->gpu_stream_lod_pending_frames = 0;
        allow_change = true;
      }
      else {
        ima->runtime->gpu_stream_lod_pending = -1;
        ima->runtime->gpu_stream_lod_pending_frames = 0;
      }

      const bool wants_coarsen = desired_lod > current_lod;
      if (wants_coarsen) {
        g_viewport_coarsen_requested.store(true, std::memory_order_relaxed);
      }
      if (desired_lod != current_lod) {
        /* Density feedback is delayed by a frame or two. Keep streaming alive
         * after navigation stops so the last requested LOD is not dropped just
         * before the two-frame coarsening hysteresis completes. */
        BKE_image_texture_streaming_viewport_mark_work();
      }

      /* While any image wants a coarser mip, spend the frame's back slot on
       * coarsening. This makes pulling the camera away release VRAM promptly
       * instead of queueing behind many refinement requests. */
      const bool coarsen_priority = g_viewport_coarsen_priority.load(std::memory_order_relaxed);
      if (allow_change && (!coarsen_priority || wants_coarsen) &&
          BKE_image_texture_streaming_viewport_progressive() &&
          BKE_image_texture_streaming_viewport_take_back_slot())
      {
        gpu::Texture **back_tex = &ima->runtime->gputexture_back[textarget][current_view];
        gpu::Texture **back_map =
            (textarget == TEXTARGET_2D_ARRAY) ?
                &ima->runtime->gputexture_back[TEXTARGET_TILE_MAPPING][current_view] :
                nullptr;
        image_get_gpu_texture(
            ima, iuser, nullptr, false, use_tile_mapping, density_q, false, back_tex, back_map);
        if (*back_tex != nullptr) {
          ima->runtime->gpu_stream_back_lod = desired_lod;
          ima->runtime->gpu_stream_swap_pending = 1;
          const int pending = g_viewport_swap_count.load(std::memory_order_relaxed);
          g_viewport_swap_count.store(pending + 1, std::memory_order_relaxed);
          BKE_image_texture_streaming_viewport_mark_work();
          if (wants_coarsen) {
            /* One coarsening upload per frame is enough; re-evaluated at the
             * next frame boundary. */
            g_viewport_coarsen_priority.store(false, std::memory_order_relaxed);
          }
        }
        else {
          /* A failed decode must not consume the frame's only back slot. */
          g_viewport_back_budget.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  }
  else if (forced_texture == nullptr && !is_viewport && !no_request && *result.texture &&
           use_streaming)
  {
    const int desired_lod = requested_lod;
    const int current_lod = ima->runtime->gpu_stream_lod < 0 ? 0 : ima->runtime->gpu_stream_lod;
    if (is_viewport && !BKE_image_texture_streaming_viewport_progressive()) {
      /* Static viewport and the texture queue has drained: freeze the LODs so
       * sampling can finish and the viewport stops redrawing. */
      ima->runtime->gpu_stream_lod_pending = -1;
      ima->runtime->gpu_stream_lod_pending_frames = 0;
    }
    else if (is_viewport && desired_lod >= current_lod) {
      /* Viewport streaming only refines. Coarsening would require destroying a
       * texture the draw manager may still reference, which is what makes the
       * Vulkan device hang. Keeping the finer texture is safe and costs only a
       * bounded amount of VRAM per image. */
      ima->runtime->gpu_stream_lod_pending = -1;
      ima->runtime->gpu_stream_lod_pending_frames = 0;
    }
    else if (current_lod != desired_lod) {
      bool allow_change = true;
      if (!BKE_image_texture_streaming_final_pass() && current_lod >= 0 &&
          desired_lod > current_lod)
      {
        /* Coarsening can oscillate with camera motion; require two frames. */
        if (ima->runtime->gpu_stream_lod_pending == desired_lod) {
          ima->runtime->gpu_stream_lod_pending_frames++;
        }
        else {
          ima->runtime->gpu_stream_lod_pending = desired_lod;
          ima->runtime->gpu_stream_lod_pending_frames = 0;
        }
        allow_change = ima->runtime->gpu_stream_lod_pending_frames >= 2;
      }
      else {
        ima->runtime->gpu_stream_lod_pending = -1;
        ima->runtime->gpu_stream_lod_pending_frames = 0;
      }

      if (allow_change) {
        /* In interactive frames, do not stall on a mip that is still decoding.
         * Keep sampling the current resident texture and swap atomically once
         * the worker finishes. Offline final renders set final_pass and wait
         * for determinism. */
        const gpu::TextureFormat compression_format = image_streaming_compression_format(*ima);
        if (textarget == TEXTARGET_2D && !BKE_image_texture_streaming_final_pass() &&
            (desired_lod >= 2 || compression_format != gpu::TextureFormat::Invalid)) {
          const std::string tx_path = image_streaming_tx_path(*ima, iuser);
          if (!tx_path.empty() &&
              !image_streaming_prefetch_ready(tx_path, desired_lod, compression_format)) {
            image_streaming_prefetch(tx_path, desired_lod, compression_format);
            ima->runtime->gpu_stream_lod_pending = desired_lod;
            ima->runtime->gpu_stream_lod_pending_frames = 0;
            image_streaming_trace("KEEP", *ima, *result.texture, ima->runtime->gpu_stream_lod, desired_lod);
            return result;
          }
        }
        image_streaming_trace("FREE", *ima, *result.texture, ima->runtime->gpu_stream_lod, desired_lod);
        if (is_viewport) {
          /* Progressive viewport streaming: only a few swaps per frame, and the
           * old texture is retired for a few frames instead of destroyed while
           * the GPU may still be using it. */
          if (!BKE_image_texture_streaming_viewport_take_upload_slot()) {
            ima->runtime->gpu_stream_lod_pending = desired_lod;
            ima->runtime->gpu_stream_lod_pending_frames = 0;
            BKE_image_texture_streaming_viewport_mark_work();
            return result;
          }
          if (ima->runtime->gpu_stream_bytes > 0) {
            image_streaming_account(*ima, ima->runtime->gpu_stream_bytes, false);
          }
          ima->runtime->gpu_stream_upload_reserved = 1;
          BKE_image_texture_streaming_retire_texture(*result.texture);
          *result.texture = nullptr;
          if (result.tile_mapping != nullptr && *result.tile_mapping != nullptr) {
            BKE_image_texture_streaming_retire_texture(*result.tile_mapping);
            *result.tile_mapping = nullptr;
          }
          BKE_image_texture_streaming_viewport_mark_work();
        }
        else {
          /* The feedback requested a different mip range. Drop the cached texture
           * and let the loading queue recreate it. Destruction is deferred so the
           * texture cannot be freed while an in-flight frame still samples it. */
          image_free_gpu(ima, false);
        }
        ima->runtime->gpuflag &= ~IMA_GPU_MIPMAP_COMPLETE;
        ima->runtime->gpu_stream_lod = -1;
        ima->runtime->gpu_stream_lod_pending = -1;
        ima->runtime->gpu_stream_lod_pending_frames = 0;
      }
    }
    else {
      ima->runtime->gpu_stream_lod_pending = -1;
      ima->runtime->gpu_stream_lod_pending_frames = 0;
    }
  }

  if (*result.texture) {
    image_streaming_trace("REUSE", *ima, *result.texture, ima->runtime->gpu_stream_lod, requested_lod);
    return result;
  }

  /* Kick off the background mip decode as early as possible. In the try-only
   * pass the render thread must not block, so the result is consumed on the
   * next upload pass. */
  const gpu::TextureFormat compression_format = image_streaming_compression_format(*ima);
  if (try_only && use_streaming && !use_viewers &&
      (requested_lod >= 2 || compression_format != gpu::TextureFormat::Invalid))
  {
    if (textarget == TEXTARGET_2D) {
      const std::string tx_path = image_streaming_tx_path(*ima, iuser);
      if (!tx_path.empty()) {
        image_streaming_prefetch(tx_path, requested_lod, compression_format);
      }
    }
    else if (textarget == TEXTARGET_2D_ARRAY && ima->source == IMA_SRC_TILED) {
      /* Start decoding every UDIM tile while the caller is only probing for a
       * cached texture. The next upload pass can then take the finished mips. */
      image_streaming_prefetch_tiles(ima, requested_lod, compression_format);
    }
  }

  if (try_only) {
    /* If we got this far, it means the texture is not loaded. */
    return result;
  }

  const bool wants_compressed = compression_format != gpu::TextureFormat::Invalid;

  /* Phase 2 test path: read only the requested mip from a tiled .tx file. This
   * avoids decoding the full source image. Compressed chains are built by the
   * prefetch worker and cached in memory/disk. */
  if (use_streaming && textarget == TEXTARGET_2D && !use_viewers &&
      (requested_lod >= 2 || wants_compressed))
  {
    const std::string tx_path = image_streaming_tx_path(*ima, iuser);
    if (!tx_path.empty()) {
      StreamingMipResult prefetched;
      bool have_result = image_streaming_prefetch_take(
          tx_path, requested_lod, compression_format, prefetched);
      if (!have_result) {
        image_streaming_prefetch(tx_path, requested_lod, compression_format);
        if (forced_texture != nullptr) {
          /* Back double buffer: never stall the viewport on a chain that is
           * still being decoded/compressed. Retry on the next frame. */
          return result;
        }
        prefetched = image_streaming_prefetch_wait(
            tx_path, requested_lod, compression_format);
      }

      if (prefetched.compressed != nullptr) {
        const CompressedMipChain &chain = *prefetched.compressed;
        bool chain_valid = requested_lod >= 0 && requested_lod < chain.mip_count;
        int64_t chain_available = 0;
        int64_t chain_required = 0;
        if (chain_valid) {
          const int64_t offset = chain.mip_offsets[requested_lod];
          chain_available = int64_t(chain.data.size()) - offset;
          for (int mip = requested_lod; mip < chain.mip_count; mip++) {
            const int mip_w = max_ii(1, chain.width >> mip);
            const int mip_h = max_ii(1, chain.height >> mip);
            chain_required += int64_t(
                image_streaming_compressed_mip_bytes(chain.format, mip_w, mip_h));
          }
          if (chain_available < chain_required) {
            /* Never hand a truncated chain to the GPU upload path: it would read
             * past the cached data. Fall back to the uncompressed texture. */
            if (std::getenv("BLENDER_TEX_STREAM_COMP_DEBUG") != nullptr) {
              std::fprintf(stderr,
                           "BCCHAIN_SHORT %s lod=%d available=%lld required=%lld\n",
                           tx_path.c_str(),
                           requested_lod,
                           static_cast<long long>(chain_available),
                           static_cast<long long>(chain_required));
            }
            chain_valid = false;
          }
        }
        if (chain_valid) {
          const int base_w = max_ii(1, chain.width >> requested_lod);
          const int base_h = max_ii(1, chain.height >> requested_lod);
          const int mip_len = chain.mip_count - requested_lod;
          const int64_t offset = chain.mip_offsets[requested_lod];
          gpu::Texture *compressed = GPU_texture_create_compressed_2d(ima->id.name + 2,
                                                                      base_w,
                                                                      base_h,
                                                                      mip_len,
                                                                      chain.format,
                                                                      GPU_TEXTURE_USAGE_SHADER_READ,
                                                                      chain.data.data() + offset);
          if (compressed != nullptr) {
            *result.texture = compressed;
            if (chain.format == gpu::TextureFormat::UNORM_BC4) {
              GPU_texture_swizzle_set(compressed, "rrra");
            }
            GPU_texture_extend_mode(compressed, GPU_SAMPLER_EXTEND_MODE_REPEAT);
            GPU_texture_anisotropic_filter(compressed, true);
            ima->runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
            GPU_texture_mipmap_mode(compressed, true, true);
            GPU_texture_original_size_set(compressed, chain.width, chain.height);
            ima->runtime->gpu_stream_lod = requested_lod;
            ima->runtime->gpu_stream_width = chain.width;
            ima->runtime->gpu_stream_height = chain.height;
            ima->runtime->gpu_stream_bc5 = chain.format == gpu::TextureFormat::UNORM_BC5;
            ima->runtime->gpu_res_gen = res_gen;
            image_streaming_account(*ima, int64_t(chain.data.size()) - offset, true);
            const char *tag = "LOAD_BC1";
            if (chain.format == gpu::TextureFormat::UNORM_BC5) {
              tag = "LOAD_BC5";
            }
            else if (chain.format == gpu::TextureFormat::UNORM_BC4) {
              tag = "LOAD_BC4";
            }
            else if (ELEM(chain.format,
                          gpu::TextureFormat::UNORM_BC7,
                          gpu::TextureFormat::SRGB_BC7))
            {
              tag = "LOAD_BC7";
            }
            image_streaming_trace(tag, *ima, compressed, requested_lod, requested_lod);
            return result;
          }
        }
      }

      ImBuf *tx_ibuf = prefetched.image;
      if (tx_ibuf != nullptr &&
          (requested_lod < 2 || prefetched.image_lod != requested_lod))
      {
        /* LOD 0/1 keeps the source-scaling path and a mismatched fallback mip
         * must be decoded for this LOD. */
        IMB_freeImBuf(tx_ibuf);
        tx_ibuf = nullptr;
      }
      if (tx_ibuf == nullptr && requested_lod >= 2) {
        std::string colorspace;
        tx_ibuf = image_streaming_load_tx_mip(tx_path, requested_lod, &colorspace);
        prefetched.colorspace = colorspace;
      }

      if (tx_ibuf != nullptr) {
        const char *tx_colorspace = ima->colorspace_settings.name;
        /* The source colorspace token is parsed from the maketx DocumentName
         * attribute by IMB_load_tx_mip and is authoritative when present. */
        const char *source_colorspace = prefetched.colorspace.c_str();
        if (STREQ(source_colorspace, "scene_linear_srgb")) {
          tx_colorspace = "sRGB";
        }
        else if (STREQ(source_colorspace, "scene_linear")) {
          tx_colorspace = "Linear Rec.709";
        }
        else if (STREQ(source_colorspace, "data")) {
          tx_colorspace = "Non-Color";
        }
        if (tx_ibuf->float_data()) {
          IMB_colormanagement_assign_float_colorspace(tx_ibuf, tx_colorspace);
        }
        else {
          IMB_colormanagement_assign_byte_colorspace(tx_ibuf, tx_colorspace);
        }

        const bool use_high_bitdepth = (ima->flag & IMA_HIGH_BITDEPTH);
        /* .tx files store associated alpha. */
        const bool store_premultiplied = true;
        *result.texture = image_streaming_create_texture(
            *ima, tx_ibuf, use_high_bitdepth, store_premultiplied, false);
        if (*result.texture != nullptr) {
          GPU_texture_extend_mode(*result.texture, GPU_SAMPLER_EXTEND_MODE_REPEAT);
          GPU_texture_update_mipmap_chain(*result.texture);
          ima->runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
          GPU_texture_mipmap_mode(*result.texture, true, true);

          const int full_w = tx_ibuf->x << requested_lod;
          const int full_h = tx_ibuf->y << requested_lod;
          GPU_texture_original_size_set(*result.texture, full_w, full_h);
          ima->runtime->gpu_stream_lod = requested_lod;
          ima->runtime->gpu_stream_width = full_w;
          ima->runtime->gpu_stream_height = full_h;
          ima->runtime->gpu_stream_bc5 = false;
          ima->runtime->gpu_res_gen = res_gen;
          const int64_t texel_bytes = int64_t(
              IMB_gpu_get_texture_format_size(tx_ibuf, use_high_bitdepth, true));
          image_streaming_account(*ima, int64_t(tx_ibuf->x) * tx_ibuf->y * texel_bytes, true);
          image_streaming_trace("LOAD_TX", *ima, *result.texture, requested_lod, requested_lod);
          vt_upload_visible_tiles(*ima, tx_path, requested_lod, full_w, full_h);
        }
        IMB_freeImBuf(tx_ibuf);
        if (*result.texture != nullptr) {
          return result;
        }
      }
    }
  }

  /* Check if we have a valid image. If not, we return a dummy
   * texture with zero bind-code so we don't keep trying. */
  ImageTile *tile = BKE_image_get_tile(ima, 0);
  if (tile == nullptr) {
    *result.texture = image_gpu_texture_error_create(textarget);
    if (textarget == TEXTARGET_2D_ARRAY) {
      *result.tile_mapping = image_gpu_texture_error_create(TEXTARGET_TILE_MAPPING);
    }
    return result;
  }

  /* Acquire the image buffer if not provided. */
  void *lock;
  ImBuf *ibuf = image_buffer;
  if (!image_buffer) {
    ibuf = BKE_image_acquire_ibuf(ima, iuser, (use_viewers) ? &lock : nullptr);
  }
  BLI_SCOPED_DEFER([&]() {
    if (!image_buffer) {
      BKE_image_release_ibuf(ima, ibuf, (use_viewers) ? lock : nullptr);
    }
  });

  /* check if we have a valid image buffer */
  if (ibuf == nullptr) {
    *result.texture = image_gpu_texture_error_create(textarget);
    if (textarget == TEXTARGET_2D_ARRAY) {
      *result.tile_mapping = image_gpu_texture_error_create(TEXTARGET_TILE_MAPPING);
    }
    return result;
  }

  /* Texture resolution scaling is independent of streaming so Simplify works
   * for the viewport too, where dynamic streaming may be disabled. */
  if ((use_streaming || res_lod > 0) && textarget == TEXTARGET_2D && !use_viewers) {
    int lod = requested_lod;
    if (use_streaming && !no_request && density_q > 0) {
      lod = max_ii(forced_lod, image_streaming_lod_from_density(density_q, ibuf->x, ibuf->y));
      lod = min_ii(16, lod + image_streaming_lod_bias());
      lod = max_ii(lod, res_lod);
    }
    int max_lod = 0;
    while ((ibuf->x >> (max_lod + 1)) >= 1 && (ibuf->y >> (max_lod + 1)) >= 1) {
      max_lod++;
    }
    lod = min_ii(lod, max_lod);

    if (lod > 0) {
      const int streamed_w = max_ii(1, ibuf->x >> lod);
      const int streamed_h = max_ii(1, ibuf->y >> lod);
      ImBuf *streamed_ibuf = IMB_scale_into_new(
          ibuf, unsigned(streamed_w), unsigned(streamed_h), IMBScaleFilter::Bilinear, true);
      if (streamed_ibuf != nullptr) {
        const bool use_high_bitdepth = (ima->flag & IMA_HIGH_BITDEPTH);
        const bool store_premultiplied = BKE_image_has_gpu_texture_premultiplied_alpha(ima, ibuf);
        const int64_t texel_bytes = int64_t(
            IMB_gpu_get_texture_format_size(streamed_ibuf, use_high_bitdepth, true));
        *result.texture = image_streaming_create_texture(
            *ima, streamed_ibuf, use_high_bitdepth, store_premultiplied, true);
        IMB_freeImBuf(streamed_ibuf);

        if (*result.texture != nullptr) {
          GPU_texture_extend_mode(*result.texture, GPU_SAMPLER_EXTEND_MODE_REPEAT);
          GPU_texture_update_mipmap_chain(*result.texture);
          ima->runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
          GPU_texture_mipmap_mode(*result.texture, true, true);
          GPU_texture_original_size_set(*result.texture, ibuf->x, ibuf->y);
          ima->runtime->gpu_stream_lod = lod;
          ima->runtime->gpu_stream_width = ibuf->x;
          ima->runtime->gpu_stream_height = ibuf->y;
          ima->runtime->gpu_stream_bc5 = false;
          ima->runtime->gpu_res_gen = res_gen;
          image_streaming_account(
              *ima, int64_t(streamed_w) * streamed_h * texel_bytes, true);
          image_streaming_trace("LOAD_SCALED", *ima, *result.texture, lod, lod);
          return result;
        }
      }
    }
    /* Fall through to the full-resolution path if scaling failed or LOD is 0. */
    ima->runtime->gpu_stream_lod = 0;
    ima->runtime->gpu_stream_width = ibuf->x;
    ima->runtime->gpu_stream_height = ibuf->y;
  }

  if (textarget == TEXTARGET_2D_ARRAY) {
    /* For materials, array and tile mapping in case there are UDIM tiles.
     * UDIM tiles are streamed by loading each tile's `.tx` mip (or a scaled
     * tile) and packing the reduced tiles into the array. */
    int array_lod = 0;
    if ((use_streaming || res_lod > 0) && ima->source == IMA_SRC_TILED && !use_viewers &&
        requested_lod > 0)
    {
      array_lod = requested_lod;
    }
    /* The front buffer and final renders must never observe a missing texture,
     * so they wait for the in-flight tile decodes. The back double buffer is
     * speculative: skip this frame and retry once the tiles are ready. */
    const bool wait_for_tiles = (forced_texture == nullptr);
    size_t tile_bytes_per_texel = 4;
    int64_t tile_texture_bytes = 0;
    *result.texture = gpu_texture_create_tile_array(ima,
                                                    ibuf,
                                                    array_lod,
                                                    wait_for_tiles,
                                                    compression_format,
                                                    &tile_bytes_per_texel,
                                                    &tile_texture_bytes);
    if (*result.texture == nullptr) {
      /* The back buffer skips a frame while tiles decode. Do not build or
       * replace the tile mapping in that case, otherwise every retry leaks the
       * previous back mapping texture. */
      return result;
    }
    *result.tile_mapping = gpu_texture_create_tile_mapping(ima, iuser ? iuser->multiview_eye : 0);
    if (*result.texture != nullptr && (array_lod > 0 || tile_texture_bytes > 0)) {
      ima->runtime->gpu_stream_lod = array_lod;
      ima->runtime->gpu_stream_width = ibuf->x;
      ima->runtime->gpu_stream_height = ibuf->y;
      ima->runtime->gpu_stream_bc5 = compression_format == gpu::TextureFormat::UNORM_BC5;
      const int64_t tiles_bytes = (tile_texture_bytes > 0) ?
                                      tile_texture_bytes :
                                      int64_t(GPU_texture_width(*result.texture)) *
                                          GPU_texture_height(*result.texture) *
                                          GPU_texture_depth(*result.texture) *
                                          int64_t(tile_bytes_per_texel);
      image_streaming_account(*ima, tiles_bytes, true);
    }
    else if (*result.texture != nullptr) {
      /* Full-resolution uncompressed array fallback. */
      const int64_t tiles_bytes = int64_t(GPU_texture_width(*result.texture)) *
                                  GPU_texture_height(*result.texture) *
                                  GPU_texture_depth(*result.texture) *
                                  int64_t(tile_bytes_per_texel);
      image_streaming_account(*ima, tiles_bytes, true);
    }
  }
  else {
    /* Single image texture. */
    const bool use_high_bitdepth = (ima->flag & IMA_HIGH_BITDEPTH);
    const bool store_premultiplied = BKE_image_has_gpu_texture_premultiplied_alpha(ima, ibuf);

    *result.texture = IMB_create_gpu_texture(
        ima->id.name + 2, ibuf, use_high_bitdepth, store_premultiplied, true);

    if (*result.texture) {
      GPU_texture_extend_mode(*result.texture, GPU_SAMPLER_EXTEND_MODE_REPEAT);

      if (ima->runtime->gpuflag & IMA_GPU_MIPMAP_UPDATE_DISABLED) {
        ima->runtime->gpuflag &= ~IMA_GPU_MIPMAP_COMPLETE;
      }
      else {
        GPU_texture_update_mipmap_chain(*result.texture);
        ima->runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
        GPU_texture_mipmap_mode(*result.texture, true, true);
      }

      /* Account the full-resolution fallback too, otherwise the residency
       * report and the eviction budget miss textures that bypassed the
       * streaming paths (lod 0 or unsupported formats). */
      const int64_t texel_bytes = int64_t(
          IMB_gpu_get_texture_format_size(ibuf, use_high_bitdepth, true));
      image_streaming_account(*ima,
                              int64_t(GPU_texture_width(*result.texture)) *
                                  GPU_texture_height(*result.texture) * texel_bytes,
                              true);
    }
  }

  if (*result.texture) {
    GPU_texture_original_size_set(*result.texture, ibuf->x, ibuf->y);
    ima->runtime->gpu_stream_bc5 = false;
    ima->runtime->gpu_res_gen = res_gen;
  }

  return result;
}

gpu::Texture *BKE_image_get_gpu_texture(Image *image, ImageUser *iuser)
{
  return *image_get_gpu_texture(image, iuser, nullptr, false, false, 0, false).texture;
}

gpu::Texture *BKE_image_get_gpu_viewer_texture(Image *image, ImageUser *iuser)
{
  return *image_get_gpu_texture(image, iuser, nullptr, true, false, 0, false).texture;
}

gpu::Texture *BKE_image_get_gpu_viewer_texture(Image *image, ImageUser *iuser, ImBuf *image_buffer)
{
  return *image_get_gpu_texture(image, iuser, image_buffer, true, false, 0, false).texture;
}

ImageGPUTextures BKE_image_get_gpu_material_texture(Image *image,
                                                    ImageUser *iuser,
                                                    const bool use_tile_mapping,
                                                    const uint32_t density_q)
{
  return image_get_gpu_texture(image, iuser, nullptr, false, use_tile_mapping, density_q, false);
}

ImageGPUTextures BKE_image_get_gpu_material_texture_try(Image *image,
                                                        ImageUser *iuser,
                                                        const bool use_tile_mapping,
                                                        const uint32_t density_q)
{
  return image_get_gpu_texture(image, iuser, nullptr, false, use_tile_mapping, density_q, true);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Delayed GPU texture free
 *
 * Image datablocks can be deleted by any thread, but there may not be any active OpenGL context.
 * In that case we push them into a queue and free the buffers later.
 * \{ */

static LinkNode *gpu_texture_free_queue = nullptr;
static Mutex gpu_texture_queue_mutex;

static void gpu_free_unused_buffers()
{
  if (gpu_texture_free_queue == nullptr) {
    return;
  }

  std::scoped_lock lock(gpu_texture_queue_mutex);

  while (gpu_texture_free_queue != nullptr) {
    gpu::Texture *tex = static_cast<gpu::Texture *>(BLI_linklist_pop(&gpu_texture_free_queue));
    GPU_texture_free(tex);
  }
}

void BKE_image_free_unused_gpu_textures()
{
  if (BLI_thread_is_main()) {
    gpu_free_unused_buffers();
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Deletion
 * \{ */

static void image_free_gpu(Image *ima, const bool immediate)
{
  if (ima->runtime->gpu_stream_bytes > 0) {
    const int64_t bytes = ima->runtime->gpu_stream_bytes;
    image_streaming_account(*ima, bytes, false);
    ima->runtime->gpu_stream_bytes = 0;
  }
  for (int eye = 0; eye < 2; eye++) {
    for (int i = 0; i < TEXTARGET_COUNT; i++) {
      if (ima->runtime->gputexture[i][eye] != nullptr) {
        if (immediate) {
          GPU_texture_free(ima->runtime->gputexture[i][eye]);
        }
        else {
          std::scoped_lock lock(gpu_texture_queue_mutex);
          BLI_linklist_prepend(&gpu_texture_free_queue, ima->runtime->gputexture[i][eye]);
        }

        ima->runtime->gputexture[i][eye] = nullptr;
      }
    }
  }

  ima->runtime->gpuflag &= ~IMA_GPU_MIPMAP_COMPLETE;
  ima->runtime->gpu_stream_bc5 = false;
}

void BKE_image_free_gputextures(Image *ima)
{
  image_free_gpu(ima, BLI_thread_is_main());
}

void BKE_image_free_all_gputextures(Main *bmain)
{
  if (bmain) {
    for (Image &ima : bmain->images) {
      BKE_image_free_gputextures(&ima);
    }
  }
}

void BKE_image_free_anim_gputextures(Main *bmain)
{
  if (bmain) {
    for (Image &ima : bmain->images) {
      if (BKE_image_is_animated(&ima)) {
        BKE_image_free_gputextures(&ima);
      }
    }
  }
}

void BKE_image_free_old_gputextures(Main *bmain)
{
  static int64_t lasttime = 0;
  int64_t ctime = BLI_time_now_seconds_i();

  /*
   * Run garbage collector once for every collecting period of time
   * if textimeout is 0, that's the option to NOT run the collector
   */
  if (U.textimeout == 0 || ctime % U.texcollectrate || ctime == lasttime) {
    return;
  }

  /* of course not! */
  if (G.is_rendering) {
    return;
  }

  lasttime = ctime;

  for (Image &ima : bmain->images) {
    if ((ima.flag & IMA_NOCOLLECT) == 0 && ctime - ima.runtime->lastused > U.textimeout) {
      /* If it's in GL memory, deallocate and set time tag to current time
       * This gives textures a "second chance" to be used before dying. */
      if (BKE_image_has_gpu_texture(&ima)) {
        BKE_image_free_gputextures(&ima);
        ima.runtime->lastused = ctime;
      }
      /* Otherwise, just kill the buffers, unless they have unsaved changes. */
      else if (!BKE_image_is_dirty(&ima)) {
        BKE_image_free_buffers(&ima);
      }
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Paint Update
 * \{ */

static ImBuf *update_do_scale(const uchar *rect,
                              const float *rect_float,
                              int *x,
                              int *y,
                              int *w,
                              int *h,
                              int limit_w,
                              int limit_h,
                              int full_w,
                              int full_h)
{
  /* Partial update with scaling. */
  float xratio = limit_w / float(full_w);
  float yratio = limit_h / float(full_h);

  int part_w = *w, part_h = *h;

  /* Find sub coordinates in scaled image. Take ceiling because we will be
   * losing 1 pixel due to rounding errors in x,y. */
  *x *= xratio;
  *y *= yratio;
  *w = int(ceil(xratio * (*w)));
  *h = int(ceil(yratio * (*h)));

  /* ...but take back if we are over the limit! */
  if (*x + *w > limit_w) {
    (*w)--;
  }
  if (*y + *h > limit_h) {
    (*h)--;
  }

  /* Scale pixels. */
  ImBuf *ibuf = IMB_allocFromBuffer(rect, rect_float, part_w, part_h, 4);
  IMB_scale(ibuf, *w, *h, IMBScaleFilter::Box, false);

  return ibuf;
}

static void gpu_texture_update_scaled(gpu::Texture *tex,
                                      const uchar *rect,
                                      const float *rect_float,
                                      int full_w,
                                      int full_h,
                                      int x,
                                      int y,
                                      int layer,
                                      const int *tile_offset,
                                      const int *tile_size,
                                      int w,
                                      int h)
{
  ImBuf *ibuf;
  if (layer > -1) {
    ibuf = update_do_scale(
        rect, rect_float, &x, &y, &w, &h, tile_size[0], tile_size[1], full_w, full_h);

    /* Shift to account for tile packing. */
    x += tile_offset[0];
    y += tile_offset[1];
  }
  else {
    /* Partial update with scaling. */
    int limit_w = GPU_texture_width(tex);
    int limit_h = GPU_texture_height(tex);

    ibuf = update_do_scale(rect, rect_float, &x, &y, &w, &h, limit_w, limit_h, full_w, full_h);
  }

  const void *data = ibuf->float_data() ? static_cast<const void *>(ibuf->float_data()) :
                                          static_cast<const void *>(ibuf->byte_data());
  eGPUDataFormat data_format = ibuf->float_data() ? GPU_DATA_FLOAT : GPU_DATA_UBYTE;

  GPU_texture_update_sub(tex, data_format, data, x, y, math::max(layer, 0), w, h, 1);

  IMB_freeImBuf(ibuf);
}

static void gpu_texture_update_unscaled(gpu::Texture *tex,
                                        uchar *rect,
                                        float *rect_float,
                                        int x,
                                        int y,
                                        int layer,
                                        const int tile_offset[2],
                                        int w,
                                        int h,
                                        int tex_stride,
                                        int tex_offset)
{
  if (layer > -1) {
    /* Shift to account for tile packing. */
    x += tile_offset[0];
    y += tile_offset[1];
  }

  void *data = (rect_float) ? static_cast<void *>(rect_float + tex_offset) :
                              static_cast<void *>(rect + tex_offset);
  eGPUDataFormat data_format = (rect_float) ? GPU_DATA_FLOAT : GPU_DATA_UBYTE;

  /* Partial update without scaling. Stride and offset are used to copy only a
   * subset of a possible larger buffer than what we are updating. */

  GPU_texture_update_sub(tex, data_format, data, x, y, math::max(layer, 0), w, h, 1, tex_stride);
}

static void gpu_texture_update_from_ibuf(
    gpu::Texture *tex, Image *ima, ImBuf *ibuf, ImageTile *tile, int x, int y, int w, int h)
{
  bool scaled;
  if (tile != nullptr) {
    ImageTile_Runtime *tile_runtime = &tile->runtime;
    int *tilesize = tile_runtime->tilearray_size;
    scaled = (ibuf->x != tilesize[0]) || (ibuf->y != tilesize[1]);
  }
  else {
    scaled = (GPU_texture_width(tex) != ibuf->x) || (GPU_texture_height(tex) != ibuf->y);
  }

  if (scaled) {
    /* Extra padding to account for bleed from neighboring pixels. */
    const int padding = 4;
    const int xmax = min_ii(x + w + padding, ibuf->x);
    const int ymax = min_ii(y + h + padding, ibuf->y);
    x = max_ii(x - padding, 0);
    y = max_ii(y - padding, 0);
    w = xmax - x;
    h = ymax - y;
  }

  /* Get texture data pointers. */
  float *rect_float = ibuf->float_data_for_write();
  uchar *rect = ibuf->byte_data_for_write();
  int tex_stride = ibuf->x;
  int tex_offset = ibuf->channels * (y * ibuf->x + x);

  const bool store_premultiplied = BKE_image_has_gpu_texture_premultiplied_alpha(ima, ibuf);
  if (rect_float) {
    /* Float image is already in scene linear colorspace or non-color data by
     * convention, no colorspace conversion needed. But we do require 4 channels
     * currently. */
    if (ibuf->channels != 4 || scaled || !store_premultiplied) {
      rect_float = MEM_new_array_uninitialized<float>(4 * size_t(w) * size_t(h), __func__);
      if (rect_float == nullptr) {
        return;
      }

      tex_stride = w;
      tex_offset = 0;

      IMB_colormanagement_imbuf_to_float_texture(
          rect_float, x, y, w, h, ibuf, store_premultiplied);
    }
  }
  else {
    /* Byte image is in original colorspace from the file, and may need conversion. */
    if (IMB_colormanagement_space_is_data(ibuf->byte_buffer.colorspace) && !scaled) {
      /* Not scaled Non-color data, just store buffer as is. */
    }
    else if (IMB_colormanagement_space_is_scene_linear_srgb(ibuf->byte_buffer.colorspace) ||
             IMB_colormanagement_space_is_scene_linear(ibuf->byte_buffer.colorspace) ||
             IMB_colormanagement_space_is_data(ibuf->byte_buffer.colorspace))
    {
      /* scene linear + sRGB transfer function or scene linear or scaled down non-color data,
       * store as byte texture that the GPU can decode directly. */
      rect = MEM_new_array_uninitialized<uchar>(4 * size_t(w) * size_t(h), __func__);
      if (rect == nullptr) {
        return;
      }

      tex_stride = w;
      tex_offset = 0;

      /* Convert to scene linear with sRGB compression, and premultiplied for
       * correct texture interpolation. */
      IMB_colormanagement_imbuf_to_byte_texture(rect, x, y, w, h, ibuf, store_premultiplied);
    }
    else {
      /* Other colorspace, store as float texture to avoid precision loss. */
      rect_float = MEM_new_array_uninitialized<float>(4 * size_t(w) * size_t(h), __func__);
      if (rect_float == nullptr) {
        return;
      }

      tex_stride = w;
      tex_offset = 0;

      IMB_colormanagement_imbuf_to_float_texture(
          rect_float, x, y, w, h, ibuf, store_premultiplied);
    }
  }

  if (scaled) {
    /* Slower update where we first have to scale the input pixels. */
    if (tile != nullptr) {
      ImageTile_Runtime *tile_runtime = &tile->runtime;
      int *tileoffset = tile_runtime->tilearray_offset;
      int *tilesize = tile_runtime->tilearray_size;
      int tilelayer = tile_runtime->tilearray_layer;
      gpu_texture_update_scaled(
          tex, rect, rect_float, ibuf->x, ibuf->y, x, y, tilelayer, tileoffset, tilesize, w, h);
    }
    else {
      gpu_texture_update_scaled(
          tex, rect, rect_float, ibuf->x, ibuf->y, x, y, -1, nullptr, nullptr, w, h);
    }
  }
  else {
    /* Fast update at same resolution. */
    if (tile != nullptr) {
      ImageTile_Runtime *tile_runtime = &tile->runtime;
      int *tileoffset = tile_runtime->tilearray_offset;
      int tilelayer = tile_runtime->tilearray_layer;
      gpu_texture_update_unscaled(
          tex, rect, rect_float, x, y, tilelayer, tileoffset, w, h, tex_stride, tex_offset);
    }
    else {
      gpu_texture_update_unscaled(
          tex, rect, rect_float, x, y, -1, nullptr, w, h, tex_stride, tex_offset);
    }
  }

  /* Free buffers if needed. */
  if (rect && rect != ibuf->byte_data()) {
    MEM_delete(rect);
  }
  if (rect_float && rect_float != ibuf->float_data()) {
    MEM_delete(rect_float);
  }

  GPU_texture_unbind(tex);
}

static void image_update_gputexture_ex(
    Image *ima, ImageTile *tile, ImBuf *ibuf, int x, int y, int w, int h)
{
  const int eye = 0;
  gpu::Texture *tex = ima->runtime->gputexture[TEXTARGET_2D][eye];
  /* Check if we need to update the main gputexture. */
  if (tex != nullptr && tile == ima->tiles.first) {
    gpu_texture_update_from_ibuf(tex, ima, ibuf, nullptr, x, y, w, h);
  }

  /* Check if we need to update the array gputexture. */
  tex = ima->runtime->gputexture[TEXTARGET_2D_ARRAY][eye];
  if (tex != nullptr) {
    gpu_texture_update_from_ibuf(tex, ima, ibuf, tile, x, y, w, h);
  }
}

void BKE_image_update_gputexture(Image *ima, ImageUser *iuser, int x, int y, int w, int h)
{
  ImageTile *image_tile = BKE_image_get_tile_from_iuser(ima, iuser);
  ImBuf *ibuf = BKE_image_acquire_ibuf(ima, iuser, nullptr);
  BKE_image_update_gputexture_delayed(ima, image_tile, ibuf, x, y, w, h);
  BKE_image_release_ibuf(ima, ibuf, nullptr);
}

void BKE_image_update_gputexture_delayed(
    Image *ima, ImageTile *image_tile, ImBuf *ibuf, int x, int y, int w, int h)
{
  /* Check for full refresh. */
  if (ibuf != nullptr && ima->source != IMA_SRC_TILED && x == 0 && y == 0 && w == ibuf->x &&
      h == ibuf->y)
  {
    BKE_image_partial_update_mark_full_update(ima);
  }
  else {
    rcti dirty_region;
    BLI_rcti_init(&dirty_region, x, x + w, y, y + h);
    BKE_image_partial_update_mark_region(ima, image_tile, ibuf, &dirty_region);
  }
}

void BKE_image_paint_set_mipmap(Main *bmain, bool mipmap)
{
  for (Image &ima : bmain->images) {
    if (mipmap) {
      if (BKE_image_has_gpu_texture(&ima) &&
          (ima.runtime->gpuflag & IMA_GPU_MIPMAP_UPDATE_DISABLED) &&
          (ima.runtime->gpuflag & IMA_GPU_MIPMAP_COMPLETE) == 0)
      {
        for (int a = 0; a < TEXTARGET_COUNT; a++) {
          if (ELEM(a, TEXTARGET_2D, TEXTARGET_2D_ARRAY)) {
            for (int eye = 0; eye < 2; eye++) {
              gpu::Texture *tex = ima.runtime->gputexture[a][eye];
              if (tex != nullptr) {
                GPU_texture_update_mipmap_chain(tex);
              }
            }
          }
        }
        ima.runtime->gpuflag |= IMA_GPU_MIPMAP_COMPLETE;
      }
      ima.runtime->gpuflag &= ~IMA_GPU_MIPMAP_UPDATE_DISABLED;
    }
    else {
      ima.runtime->gpuflag |= IMA_GPU_MIPMAP_UPDATE_DISABLED;
    }
    if (BKE_image_has_gpu_texture(&ima)) {
      if (ima.runtime->gpuflag & IMA_GPU_MIPMAP_COMPLETE) {
        for (int a = 0; a < TEXTARGET_COUNT; a++) {
          if (ELEM(a, TEXTARGET_2D, TEXTARGET_2D_ARRAY)) {
            for (int eye = 0; eye < 2; eye++) {
              gpu::Texture *tex = ima.runtime->gputexture[a][eye];
              if (tex != nullptr) {
                GPU_texture_mipmap_mode(tex, mipmap, true);
              }
            }
          }
        }
      }
      else {
        BKE_image_free_gputextures(&ima);
      }
    }
    else {
      ima.runtime->gpuflag &= ~IMA_GPU_MIPMAP_COMPLETE;
    }
  }
}

/** \} */

}  // namespace blender
