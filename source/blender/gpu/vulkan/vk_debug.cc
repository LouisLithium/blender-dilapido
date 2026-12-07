/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include <sstream>

#include "BKE_global.hh"
#include "BLI_utildefines.h"
#include "CLG_log.h"

#include "vk_backend.hh"
#include "vk_context.hh"
#include "vk_debug.hh"
#include "vk_to_string.hh"

#include "gpu_profile_report.hh"

namespace blender {

static CLG_LogRef LOG = {"gpu.vulkan"};

namespace gpu {
void VKContext::debug_group_begin(const char *name, int index)
{
  UNUSED_VARS(index);
  render_graph().debug_group_begin(name, debug::get_debug_group_color(name));

  if (!G.profile_gpu) {
    return;
  }

  ScopeTimings timings = {};
  timings.name = name;
  timings.finished = false;
  timings.cpu_start = ScopeTimings::Clock::now();

  scope_timings.append(timings);
  gpu_timer_begin(scope_timings.last());
}

void VKContext::debug_group_end()
{
  render_graph().debug_group_end();

  if (!G.profile_gpu) {
    return;
  }

  for (int i = scope_timings.size() - 1; i >= 0; i--) {
    ScopeTimings &query = scope_timings[i];
    if (!query.finished) {
      query.finished = true;
      query.cpu_end = ScopeTimings::Clock::now();
      gpu_timer_end(query);
      break;
    }
    if (i == 0) {
      CLOG_ERROR(&LOG, "Profile GPU error: Extra GPU_debug_group_end() call.");
    }
  }
}

bool VKContext::gpu_timer_begin(ScopeTimings &scope)
{
  if (gpu_timer_disabled_) {
    return false;
  }

  if (!gpu_timer_supported_) {
    const VkPhysicalDeviceProperties &properties =
        VKBackend::get().device.physical_device_properties_get();
    if (properties.limits.timestampPeriod <= 0.0f ||
        properties.limits.timestampComputeAndGraphics == VK_FALSE) {
      gpu_timer_disabled_ = true;
      CLOG_WARN(&LOG, "Profile GPU: device does not support timestamps, falling back to CPU.");
      return false;
    }
    gpu_timer_period_ = properties.limits.timestampPeriod;
    gpu_timer_supported_ = true;
  }

  auto alloc_query = [&](uint32_t &r_pool_index, uint32_t &r_query_index) -> bool {
    if (gpu_timer_pools_.is_empty() ||
        gpu_timer_pools_.last().query_count + 1 > GPU_TIMER_QUERY_POOL_LEN)
    {
      if (gpu_timer_pools_.size() >= GPU_TIMER_QUERY_POOL_MAX) {
        gpu_timer_disabled_ = true;
        CLOG_WARN(&LOG,
                  "Profile GPU: timestamp query budget exhausted, disabling GPU timings.");
        return false;
      }

      VkQueryPoolCreateInfo create_info = {};
      create_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      create_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
      create_info.queryCount = GPU_TIMER_QUERY_POOL_LEN;

      VkQueryPool vk_query_pool = VK_NULL_HANDLE;
      VkResult result = vkCreateQueryPool(
          VKBackend::get().device.vk_handle(), &create_info, nullptr, &vk_query_pool);
      if (result != VK_SUCCESS) {
        gpu_timer_disabled_ = true;
        CLOG_WARN(&LOG, "Profile GPU: could not create timestamp query pool.");
        return false;
      }

      GPUTimerQueryPool pool = {};
      pool.vk_query_pool = vk_query_pool;
      gpu_timer_pools_.append(pool);

      /* Newly created query pools need to be reset before the first timestamp is written. */
      render_graph::VKResetQueryPoolNode::Data reset_query_pool = {};
      reset_query_pool.vk_query_pool = vk_query_pool;
      reset_query_pool.first_query = 0;
      reset_query_pool.query_count = GPU_TIMER_QUERY_POOL_LEN;
      render_graph().add_node(reset_query_pool);
    }

    r_pool_index = uint32_t(gpu_timer_pools_.size() - 1);
    GPUTimerQueryPool &pool = gpu_timer_pools_.last();
    r_query_index = pool.query_count++;
    return true;
  };

  if (!alloc_query(scope.gpu_start_pool, scope.gpu_start_index)) {
    return false;
  }
  if (!alloc_query(scope.gpu_end_pool, scope.gpu_end_index)) {
    return false;
  }

  scope.has_gpu_timing = true;

  render_graph::VKWriteTimestampNode::Data write_timestamp = {};
  write_timestamp.vk_query_pool = gpu_timer_pools_[scope.gpu_start_pool].vk_query_pool;
  write_timestamp.query_index = scope.gpu_start_index;
  write_timestamp.vk_pipeline_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  render_graph().add_node(write_timestamp);
  return true;
}

void VKContext::gpu_timer_end(ScopeTimings &scope)
{
  if (!scope.has_gpu_timing) {
    return;
  }

  render_graph::VKWriteTimestampNode::Data write_timestamp = {};
  write_timestamp.vk_query_pool = gpu_timer_pools_[scope.gpu_end_pool].vk_query_pool;
  write_timestamp.query_index = scope.gpu_end_index;
  write_timestamp.vk_pipeline_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  render_graph().add_node(write_timestamp);
}

/**
 * Read all timestamps from a query pool.
 *
 * When `wait` is false the availability bit is used so that no GPU stall is introduced. Only
 * complete pools are returned.
 */
static bool gpu_timer_read_pool(VKDevice &device,
                                VkQueryPool vk_query_pool,
                                uint32_t query_count,
                                bool wait,
                                Vector<uint64_t> &r_values)
{
  r_values.clear();
  r_values.resize(query_count);

  if (wait) {
    VkResult result = vkGetQueryPoolResults(device.vk_handle(),
                                            vk_query_pool,
                                            0,
                                            query_count,
                                            query_count * sizeof(uint64_t),
                                            r_values.data(),
                                            sizeof(uint64_t),
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    return result == VK_SUCCESS;
  }

  /* With availability enabled each query writes its 64-bit result followed by a 32-bit
   * availability flag. The data is tightly packed, hence the 12 bytes stride. */
  Vector<uint32_t> raw(query_count * 3);
  VkResult result = vkGetQueryPoolResults(device.vk_handle(),
                                          vk_query_pool,
                                          0,
                                          query_count,
                                          raw.size() * sizeof(uint32_t),
                                          raw.data(),
                                          3 * sizeof(uint32_t),
                                          VK_QUERY_RESULT_64_BIT |
                                              VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
  if (result != VK_SUCCESS) {
    return false;
  }

  for (uint32_t i = 0; i < query_count; i++) {
    if (raw[i * 3 + 2] == 0) {
      return false;
    }
    r_values[i] = uint64_t(raw[i * 3]) | (uint64_t(raw[i * 3 + 1]) << 32);
  }
  return true;
}

bool VKContext::gpu_timer_resolve(bool wait)
{
  if (scope_timings.is_empty() || gpu_timer_pools_.is_empty()) {
    return false;
  }

  VKDevice &device = VKBackend::get().device;
  const int pool_len = gpu_timer_pools_.size();
  Vector<bool> pool_ready(pool_len, false);
  Vector<Vector<uint64_t>> pool_values(pool_len);

  for (int i = 0; i < pool_len; i++) {
    const GPUTimerQueryPool &pool = gpu_timer_pools_[i];
    if (pool.query_count == 0) {
      pool_ready[i] = true;
      continue;
    }
    pool_ready[i] = gpu_timer_read_pool(
        device, pool.vk_query_pool, pool.query_count, wait, pool_values[i]);
  }

  Vector<ScopeTimings> remaining;
  remaining.reserve(scope_timings.size());
  bool emitted = false;

  for (const ScopeTimings &scope : scope_timings) {
    if (!scope.finished) {
      remaining.append(scope);
      continue;
    }

    const uint64_t cpu_start = scope.cpu_start.time_since_epoch().count();
    const uint64_t cpu_end = scope.cpu_end.time_since_epoch().count();

    if (!scope.has_gpu_timing) {
      ProfileReport::get().add_group_cpu(scope.name, cpu_start, cpu_end);
      emitted = true;
      continue;
    }

    if (!pool_ready[scope.gpu_start_pool] || !pool_ready[scope.gpu_end_pool]) {
      remaining.append(scope);
      continue;
    }

    const uint64_t gpu_start_ticks = pool_values[scope.gpu_start_pool][scope.gpu_start_index];
    const uint64_t gpu_end_ticks = pool_values[scope.gpu_end_pool][scope.gpu_end_index];
    const uint64_t gpu_start = uint64_t(double(gpu_start_ticks) * double(gpu_timer_period_));
    const uint64_t gpu_end = uint64_t(double(gpu_end_ticks) * double(gpu_timer_period_));

    ProfileReport::get().add_group(scope.name, gpu_start, gpu_end, cpu_start, cpu_end);
    emitted = true;
  }

  scope_timings.clear();
  for (const ScopeTimings &scope : remaining) {
    scope_timings.append(scope);
  }
  return emitted;
}

void VKContext::process_cpu_timings()
{
  for (const ScopeTimings &query : scope_timings) {
    if (!query.finished) {
      continue;
    }
    ProfileReport::get().add_group_cpu(query.name,
                                       query.cpu_start.time_since_epoch().count(),
                                       query.cpu_end.time_since_epoch().count());
  }
  scope_timings.clear();
}

void VKContext::process_frame_timings(bool wait)
{
  if (!G.profile_gpu) {
    return;
  }
  if (scope_timings.is_empty()) {
    return;
  }

  if (gpu_timer_pools_.is_empty()) {
    /* GPU timestamps are unsupported. Keep the previous CPU-only behavior. */
    process_cpu_timings();
    return;
  }

  gpu_timer_resolve(wait);
}

bool VKContext::debug_capture_begin(const char *title)
{
  return VKBackend::get().debug_capture_begin(title);
}

bool VKBackend::debug_capture_begin(const char *title)
{
#ifdef WITH_RENDERDOC
  bool result = renderdoc_api_.start_frame_capture(device.instance_get(), nullptr);
  if (result && title) {
    renderdoc_api_.set_frame_capture_title(title);
  }
  return result;
#else
  UNUSED_VARS(title);
  return false;
#endif
}

void VKContext::debug_capture_end()
{
  VKBackend::get().debug_capture_end();
}

void VKBackend::debug_capture_end()
{
#ifdef WITH_RENDERDOC
  renderdoc_api_.end_frame_capture(device.instance_get(), nullptr);
#endif
}

void *VKContext::debug_capture_scope_create(const char *name)
{
  return (void *)name;
}

bool VKContext::debug_capture_scope_begin(void *scope)
{
#ifdef WITH_RENDERDOC
  const char *title = (const char *)scope;
  if (StringRefNull(title) != StringRefNull(G.gpu_debug_scope_name)) {
    return false;
  }
  VKBackend::get().debug_capture_begin(title);
#else
  UNUSED_VARS(scope);
#endif
  return false;
}

void VKContext::debug_capture_scope_end(void *scope)
{
#ifdef WITH_RENDERDOC
  const char *title = (const char *)scope;
  if (StringRefNull(title) == StringRefNull(G.gpu_debug_scope_name)) {
    VKBackend::get().debug_capture_end();
  }
#else
  UNUSED_VARS(scope);
#endif
}

}  // namespace gpu

namespace gpu::debug {

void VKDebuggingTools::init(VkInstance vk_instance)
{
  CLG_logref_init(&LOG);
  init_messenger(vk_instance);
}

void VKDebuggingTools::deinit(VkInstance vk_instance)
{
  destroy_messenger(vk_instance);
}

void object_label(VkObjectType vk_object_type, uint64_t object_handle, const char *name)
{
  const VKDevice &device = VKBackend::get().device;
  if (G.debug & G_DEBUG_GPU && device.functions.vkSetDebugUtilsObjectName && object_handle != 0) {
    VkDebugUtilsObjectNameInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = vk_object_type;
    info.objectHandle = object_handle;
    info.pObjectName = name;
    device.functions.vkSetDebugUtilsObjectName(device.vk_handle(), &info);
  }
}

}  // namespace gpu::debug

namespace gpu::debug {

void VKDebuggingTools::print_labels(const VkDebugUtilsMessengerCallbackDataEXT *callback_data)
{
  std::stringstream ss;
  for (uint32_t object = 0; object < callback_data->objectCount; ++object) {
    ss << " - ObjectType[" << to_string(callback_data->pObjects[object].objectType) << "],";
    ss << "Handle[0x" << std::hex << uintptr_t(callback_data->pObjects[object].objectHandle)
       << "]";
    if (callback_data->pObjects[object].pObjectName) {
      ss << ",Name[" << callback_data->pObjects[object].pObjectName << "]";
    }
    ss << std::endl;
  }
  for (uint32_t label = 0; label < callback_data->cmdBufLabelCount; ++label) {
    if (callback_data->pCmdBufLabels[label].pLabelName) {
      ss << " - CommandBuffer : " << callback_data->pCmdBufLabels[label].pLabelName << std::endl;
    }
  }
  for (uint32_t label = 0; label < callback_data->queueLabelCount; ++label) {
    if (callback_data->pQueueLabels[label].pLabelName) {
      ss << " - Queue : " << callback_data->pQueueLabels[label].pLabelName << std::endl;
    }
  }
  ss << std::endl;
  printf("%s", ss.str().c_str());
}

static VKAPI_ATTR VkBool32 VKAPI_CALL
messenger_callback(VkDebugUtilsMessageSeverityFlagBitsEXT message_severity,
                   VkDebugUtilsMessageTypeFlagsEXT message_type,
                   const VkDebugUtilsMessengerCallbackDataEXT *callback_data,
                   void *user_data)
{
  CLG_Level level = CLG_LEVEL_INFO;
  if (message_severity & (VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT))
  {
    level = CLG_LEVEL_INFO;
  }
  if (message_severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
    level = CLG_LEVEL_WARN;
  }
  if (message_severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
    level = CLG_LEVEL_ERROR;
  }

  if (bool(message_type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT)) {
    const char *format = "{0x%x}%s\n %s";
    CLOG_AT_LEVEL(&LOG,
                  level,
                  format,
                  callback_data->messageIdNumber,
                  callback_data->pMessageIdName,
                  callback_data->pMessage);
    const bool do_labels = (callback_data->objectCount + callback_data->cmdBufLabelCount +
                            callback_data->queueLabelCount) > 0;
    const bool log_active = CLOG_CHECK(&LOG, level);
    if (do_labels && log_active) {
      VKDebuggingTools &debugging_tools = *reinterpret_cast<VKDebuggingTools *>(user_data);
      debugging_tools.print_labels(callback_data);
    }
  }
  else {
    const char *format = "%s: %s";
    CLOG_AT_LEVEL(&LOG, level, format, callback_data->pMessageIdName, callback_data->pMessage);
  }

  return VK_FALSE;
};

void VKDebuggingTools::init_messenger(VkInstance vk_instance)
{
  if (vk_debug_utils_messenger != VK_NULL_HANDLE) {
    return;
  }

  VKDevice &device = VKBackend::get().device;
  if (!device.functions.vkCreateDebugUtilsMessenger) {
    return;
  }

  VkDebugUtilsMessengerCreateInfoEXT create_info;
  create_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
  create_info.pNext = nullptr;
  create_info.flags = 0;
  create_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  create_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  create_info.pfnUserCallback = messenger_callback;
  create_info.pUserData = this;
  device.functions.vkCreateDebugUtilsMessenger(
      vk_instance, &create_info, nullptr, &vk_debug_utils_messenger);
}

void VKDebuggingTools::destroy_messenger(VkInstance vk_instance)
{
  if (vk_debug_utils_messenger == VK_NULL_HANDLE) {
    return;
  }

  VKDevice &device = VKBackend::get().device;
  device.functions.vkDestroyDebugUtilsMessenger(vk_instance, vk_debug_utils_messenger, nullptr);
  vk_debug_utils_messenger = VK_NULL_HANDLE;
}

};  // namespace gpu::debug

}  // namespace blender
