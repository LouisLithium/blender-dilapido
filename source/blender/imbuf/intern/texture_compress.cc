/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup imbuf
 *
 * Block-compression helpers used by texture streaming. The BC1/BC5 encoders
 * are provided by the public-domain stb_dxt single-header library.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "IMB_imbuf.hh"

#include "bc7enc.h"

#define STB_DXT_IMPLEMENTATION
#include "stb_dxt.h"

namespace blender {

static void bc1_gather_block(const uint8_t *rgba,
                             int width,
                             int height,
                             int x0,
                             int y0,
                             uint8_t r_block[64])
{
  for (int y = 0; y < 4; y++) {
    const int py = std::min(y0 + y, height - 1);
    for (int x = 0; x < 4; x++) {
      const int px = std::min(x0 + x, width - 1);
      const uint8_t *src = rgba + (size_t(py) * size_t(width) + size_t(px)) * 4;
      uint8_t *dst = r_block + (y * 4 + x) * 4;
      dst[0] = src[0];
      dst[1] = src[1];
      dst[2] = src[2];
      dst[3] = 255;
    }
  }
}

static void bc5_gather_block(const uint8_t *rgba,
                             int width,
                             int height,
                             int x0,
                             int y0,
                             uint8_t r_block[32])
{
  for (int y = 0; y < 4; y++) {
    const int py = std::min(y0 + y, height - 1);
    for (int x = 0; x < 4; x++) {
      const int px = std::min(x0 + x, width - 1);
      const uint8_t *src = rgba + (size_t(py) * size_t(width) + size_t(px)) * 4;
      uint8_t *dst = r_block + (y * 4 + x) * 2;
      dst[0] = src[0];
      dst[1] = src[1];
    }
  }
}

size_t IMB_compress_bc1(const uint8_t *rgba, int width, int height, uint8_t *out)
{
  const int blocks_x = std::max(1, (width + 3) / 4);
  const int blocks_y = std::max(1, (height + 3) / 4);
  uint8_t block[64];
  uint8_t *dst = out;
  for (int by = 0; by < blocks_y; by++) {
    for (int bx = 0; bx < blocks_x; bx++) {
      bc1_gather_block(rgba, width, height, bx * 4, by * 4, block);
      stb_compress_dxt_block(dst, block, 0, STB_DXT_HIGHQUAL);
      dst += 8;
    }
  }
  return size_t(blocks_x) * size_t(blocks_y) * 8;
}

size_t IMB_compress_bc5(const uint8_t *rgba, int width, int height, uint8_t *out)
{
  const int blocks_x = std::max(1, (width + 3) / 4);
  const int blocks_y = std::max(1, (height + 3) / 4);
  uint8_t block[32];
  uint8_t *dst = out;
  for (int by = 0; by < blocks_y; by++) {
    for (int bx = 0; bx < blocks_x; bx++) {
      bc5_gather_block(rgba, width, height, bx * 4, by * 4, block);
      stb_compress_bc5_block(dst, block);
      dst += 16;
    }
  }
  return size_t(blocks_x) * size_t(blocks_y) * 16;
}

static void bc4_gather_block(const uint8_t *rgba,
                             int width,
                             int height,
                             int x0,
                             int y0,
                             uint8_t r_block[16])
{
  for (int y = 0; y < 4; y++) {
    const int py = std::min(y0 + y, height - 1);
    for (int x = 0; x < 4; x++) {
      const int px = std::min(x0 + x, width - 1);
      r_block[y * 4 + x] = rgba[(size_t(py) * size_t(width) + size_t(px)) * 4];
    }
  }
}

size_t IMB_compress_bc4(const uint8_t *rgba, int width, int height, uint8_t *out)
{
  const int blocks_x = std::max(1, (width + 3) / 4);
  const int blocks_y = std::max(1, (height + 3) / 4);
  uint8_t block[16];
  uint8_t *dst = out;
  for (int by = 0; by < blocks_y; by++) {
    for (int bx = 0; bx < blocks_x; bx++) {
      bc4_gather_block(rgba, width, height, bx * 4, by * 4, block);
      stb_compress_bc4_block(dst, block);
      dst += 8;
    }
  }
  return size_t(blocks_x) * size_t(blocks_y) * 8;
}

static void bc7_gather_block(const uint8_t *rgba,
                             int width,
                             int height,
                             int x0,
                             int y0,
                             uint8_t r_block[64])
{
  for (int y = 0; y < 4; y++) {
    const int py = std::min(y0 + y, height - 1);
    for (int x = 0; x < 4; x++) {
      const int px = std::min(x0 + x, width - 1);
      std::memcpy(r_block + (y * 4 + x) * 4,
                  rgba + (size_t(py) * size_t(width) + size_t(px)) * 4,
                  4);
    }
  }
}

size_t IMB_compress_bc7(const uint8_t *rgba, int width, int height, uint8_t *out)
{
  static std::once_flag init_once;
  static bc7enc_compress_block_params params;
  std::call_once(init_once, []() {
    bc7enc_compress_block_init();
    bc7enc_compress_block_params_init(&params);
    params.m_uber_level = 0;
  });

  const int blocks_x = std::max(1, (width + 3) / 4);
  const int blocks_y = std::max(1, (height + 3) / 4);
  uint8_t block[64];
  uint8_t *dst = out;
  for (int by = 0; by < blocks_y; by++) {
    for (int bx = 0; bx < blocks_x; bx++) {
      bc7_gather_block(rgba, width, height, bx * 4, by * 4, block);
      bc7enc_compress_block(dst, block, &params);
      dst += 16;
    }
  }
  return size_t(blocks_x) * size_t(blocks_y) * 16;
}

}  // namespace blender
