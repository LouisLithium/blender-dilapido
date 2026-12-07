/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#pragma once

#include "vk_node_info.hh"

namespace blender::gpu::render_graph {

/**
 * Information stored inside the render graph node. See `VKRenderGraphNode`.
 */
struct VKWriteTimestampData {
  VkQueryPool vk_query_pool;
  uint32_t query_index;
  VkPipelineStageFlagBits vk_pipeline_stage;
};

/**
 * Write a timestamp query.
 *
 * Used by the `--profile-gpu` debug option to measure the GPU time spent inside
 * `GPU_debug_group_begin`/`GPU_debug_group_end` scopes.
 */
class VKWriteTimestampNode : public VKNodeInfo<VKNodeType::WRITE_TIMESTAMP,
                                               VKWriteTimestampData,
                                               VKWriteTimestampData,
                                               VK_PIPELINE_STAGE_NONE,
                                               VKResourceType::NONE> {
 public:
  /**
   * Update the node data with the data inside create_info.
   */
  template<typename Node, typename Storage>
  void set_node_data(Node &node, Storage & /* storage */, const CreateInfo &create_info)
  {
    node.write_timestamp = create_info;
  }

  /**
   * Extract read/write resource dependencies from `create_info` and add them to `node_links`.
   */
  void build_links(VKResourceStateTracker & /* resources */,
                   VKRenderGraphLinks & /* links */,
                   const CreateInfo & /* create_info */) override
  {
  }

  /**
   * Build the commands and add them to the command_buffer.
   */
  void build_commands(VKCommandBufferInterface &command_buffer,
                      Data &data,
                      Span<uint8_t> /* storage_push_constants */,
                      VKBoundPipelines & /* r_bound_pipelines */) override
  {
    command_buffer.write_timestamp(
        data.vk_query_pool, data.query_index, data.vk_pipeline_stage);
  }
};
}  // namespace blender::gpu::render_graph
