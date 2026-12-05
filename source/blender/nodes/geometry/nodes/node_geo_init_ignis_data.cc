/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * `Init Ignis Data`: turns an emitter (mesh, point cloud) into the grids the smoke solver eats, i.e.
 * the "pyro source" and the "rasterize volume" of a Houdini style Pyro setup in one node.
 *
 * The rasterization happens at the resolution of *this* node, not of the solver, so a dense emitter
 * does not force a dense simulation and a coarse one cannot blur the solver. The result is a
 * `Volume` geometry, which the solver samples at its own voxel centers.
 */

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "BLI_math_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"
#include "BKE_scene.hh"

#include "DEG_depsgraph_query.hh"

#include "NOD_geometry_nodes_bundle.hh"

#include "node_geometry_util.hh"

#include "GEO_ignis_source.hh"

namespace blender::nodes::node_geo_init_ignis_data_cc {

using geometry::ignis::SourceMode;
using geometry::ignis::SourceReport;
using geometry::ignis::SourceSample;
using geometry::ignis::SourceSettings;
using geometry::ignis::SourceValues;

namespace {

static const EnumPropertyItem source_mode_items[] = {
    {int(SourceMode::Points),
     "POINTS",
     0,
     N_("Points"),
     N_("Every point emits inside the radius. Use `Distribute Points in Volume` upstream to fill a "
        "volume with emitters")},
    {int(SourceMode::Surface),
     "SURFACE",
     0,
     N_("Surface"),
     N_("The triangles emit along their whole surface, which is what a burning object looks like: "
        "the skin burns, not the vertices")},
    {int(SourceMode::Solid),
     "SOLID",
     0,
     N_("Solid"),
     N_("The whole inside of a closed mesh emits, so a box becomes a block of smoke")},
    {0, nullptr, 0, nullptr, nullptr},
};

/** Evaluates a field for every point of a component into `r_values`. */
void gather_component(GeometrySet &geometry,
                      const FunctionRef<void(GeometryComponent &)> &fn)
{
  for (const GeometryComponent::Type type : {GeometryComponent::Type::Mesh,
                                             GeometryComponent::Type::PointCloud,
                                             GeometryComponent::Type::Curve})
  {
    if (!geometry.has(type)) {
      continue;
    }
    GeometryComponent &component = geometry.get_component_for_write(type);
    if (component.attribute_domain_size(AttrDomain::Point) == 0) {
      continue;
    }
    fn(component);
  }
}

/**
 * Previous positions of one emitter, used to turn the motion of the geometry itself into a
 * velocity when the `Velocity` field is zero. Keyed by the owning object, the root node tree and the
 * node, because one tree can be used by several objects at the same time.
 */
struct MotionHistory {
  std::vector<float3> positions;
  std::vector<float3> velocities;
  /** Scene time in frames, including the subframe, that the stored state belongs to. */
  double time = 0.0;
  uint64_t last_used = 0;
};

std::mutex g_motion_history_mutex;
std::map<std::string, MotionHistory> g_motion_history;
uint64_t g_motion_history_clock = 0;
/** Bounds of the cache: a source with a million points is 24 MB per entry. */
constexpr size_t MOTION_HISTORY_MAX_ENTRIES = 32;
constexpr size_t MOTION_HISTORY_MAX_BYTES = size_t(256) << 20;
/** A jump of more frames than this is treated as "no history" (scrubbing, baking, first frame). */
constexpr double MOTION_HISTORY_MAX_FRAME_STEP = 4.0;

bool vector_is_finite(const float3 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

std::string motion_history_key(GeoNodeExecParams &params)
{
  const GeoNodesUserData *user_data = params.user_data();
  const Object *object = user_data && user_data->call_data ? user_data->call_data->self_object() :
                                                            nullptr;
  const bNodeTree *tree = user_data && user_data->call_data ? user_data->call_data->root_ntree :
                                                             nullptr;
  std::string key = std::to_string(object != nullptr ? uint64_t(object->id.session_uid) : 0ull);
  key += '|';
  key += tree != nullptr ? std::string(tree->id.name) : std::string();
  key += '|';
  key += std::to_string(params.node().identifier);
  return key;
}

size_t motion_history_bytes()
{
  size_t bytes = 0;
  for (const auto &item : g_motion_history) {
    bytes += item.second.positions.size() * sizeof(float3) +
             item.second.velocities.size() * sizeof(float3);
  }
  return bytes;
}

void motion_history_trim()
{
  while (g_motion_history.size() > MOTION_HISTORY_MAX_ENTRIES ||
         motion_history_bytes() > MOTION_HISTORY_MAX_BYTES)
  {
    auto oldest = g_motion_history.begin();
    for (auto it = g_motion_history.begin(); it != g_motion_history.end(); ++it) {
      if (it->second.last_used < oldest->second.last_used) {
        oldest = it;
      }
    }
    if (oldest == g_motion_history.end()) {
      break;
    }
    g_motion_history.erase(oldest);
  }
}

/**
 * Gives every sample a velocity, from the `Velocity` field when it has one and otherwise from the
 * motion of the geometry since the previous evaluation (`(p - p_previous) / dt`).
 *
 * The second path is what makes motion blur work for an emitter animated by its geometry (deform,
 * armature, `Transform Geometry` driven by `Scene Time`) without a velocity field. It needs the
 * previous positions, so it cannot do anything on the first evaluated frame or right after a jump
 * in time; that frame simply is not blurred.
 */
void resolve_sample_velocities(GeoNodeExecParams &params,
                               MutableSpan<SourceSample> samples,
                               const int fps)
{
  bool needs_history = false;
  for (const SourceSample &sample : samples) {
    if (math::length_squared(sample.velocity) == 0.0f) {
      needs_history = true;
      break;
    }
  }

  const std::string key = motion_history_key(params);
  std::lock_guard<std::mutex> lock(g_motion_history_mutex);
  if (!needs_history) {
    /* Nothing to infer, so the stored positions are dead weight. */
    g_motion_history.erase(key);
    return;
  }

  double time = 0.0;
  if (const Scene *scene = DEG_get_input_scene(params.depsgraph())) {
    time = double(scene->r.cfra) + double(scene->r.subframe);
  }

  auto found = g_motion_history.find(key);
  if (found == g_motion_history.end()) {
    found = g_motion_history.emplace(key, MotionHistory()).first;
  }
  MotionHistory &entry = found->second;
  entry.last_used = ++g_motion_history_clock;

  const bool same_size = entry.positions.size() == samples.size();
  const double frame_step = time - entry.time;
  if (same_size && !entry.positions.empty()) {
    if (entry.time == time) {
      /* The node can be evaluated more than once per frame (e.g. a seed and a live evaluation), so
       * the velocities of this frame are reused instead of measuring a zero displacement. */
      for (const int i : samples.index_range()) {
        if (math::length_squared(samples[i].velocity) == 0.0f) {
          samples[i].velocity = entry.velocities[i];
        }
      }
    }
    else if (std::fabs(frame_step) > 1e-9 &&
             std::fabs(frame_step) <= MOTION_HISTORY_MAX_FRAME_STEP)
    {
      const float inverse_dt = float(double(fps) / frame_step);
      for (const int i : samples.index_range()) {
        const float3 moved = samples[i].position - entry.positions[i];
        const float3 velocity = moved * inverse_dt;
        if (math::length_squared(samples[i].velocity) == 0.0f && vector_is_finite(velocity)) {
          samples[i].velocity = velocity;
        }
      }
    }
  }

  entry.positions.resize(samples.size());
  entry.velocities.resize(samples.size());
  for (const int i : samples.index_range()) {
    entry.positions[i] = samples[i].position;
    entry.velocities[i] = samples[i].velocity;
  }
  entry.time = time;

  motion_history_trim();
}

}  // namespace

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .is_default_link_socket()
      .description("The emitter: a mesh, a point cloud or a curve");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(source_mode_items)
      .default_value(MenuValue(int(SourceMode::Points)))
      .description("How the geometry becomes a field");
  b.add_input<decl::Float>("Voxel Size"_ustr)
      .default_value(0.05f)
      .min(1e-4f)
      .subtype(PROP_DISTANCE)
      .description(
          "Resolution of the rasterized source. Independent of the solver: the solver samples the "
          "result at its own voxel centers");
  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(0.05f)
      .min(1e-5f)
      .subtype(PROP_DISTANCE)
      .description("Radius of the emission kernel around a point, and the thickness of a surface");
  b.add_input<decl::Float>("Band Width"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .usage_by_menu("Mode"_ustr, int(SourceMode::Solid))
      .description("How far the solid fill reaches outwards from the surface");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Multiplier for all fields, i.e. how strong the emitter is");

  b.add_input<decl::Bool>("Motion Blur"_ustr)
      .default_value(false)
      .description(
          "Stretch the rasterized grids along the velocity field, so a fast emitter covers the "
          "distance it travelled during the shutter instead of showing up as separate puffs. This "
          "is not a render effect: the solver receives one longer source. Off keeps the output "
          "unchanged");
  b.add_input<decl::Int>("FPS"_ustr)
      .default_value(24)
      .min(1)
      .max(240)
      .usage_by_bool("Motion Blur"_ustr, true)
      .description(
          "Frame rate that turns `Scale` into a shutter time (1/FPS). Only used by the motion "
          "blur; the scene frame rate is not read");
  b.add_input<decl::Int>("Samples"_ustr)
      .default_value(4)
      .min(1)
      .max(64)
      .usage_by_bool("Motion Blur"_ustr, true)
      .description(
          "How many copies of a voxel are written along the streak. Faster emitters need more; "
          "the node warns when the copies end up further apart than one voxel");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(8.0f)
      .usage_by_bool("Motion Blur"_ustr, true)
      .description(
          "Multiplier on the streak length. 1.0 covers the movement of one full frame (1/FPS), "
          "0.5 looks like a 180 degree shutter, 0 disables the blur");

  {
    auto &panel = b.add_panel("Fields"_ustr).default_closed(false);
    panel.add_input<decl::Float>("Density"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .structure_type(StructureType::Field)
        .description("Density the emitter holds its region at");
    panel.add_input<decl::Float>("Temperature"_ustr)
        .default_value(1.0f)
        .structure_type(StructureType::Field)
        .description(
            "Temperature of the emitted smoke, measured against the ambient temperature of the "
            "solver: positive rises, negative sinks, 0 is neutral");
    panel.add_input<decl::Float>("Fuel"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .structure_type(StructureType::Field)
        .description("Fuel the emitter injects; burning it needs `Burn Rate` on the solver");
    panel.add_input<decl::Vector>("Velocity"_ustr)
        .default_value(float3(0.0f))
        .subtype(PROP_VELOCITY)
        .structure_type(StructureType::Field)
        .description("Velocity of the emitted smoke, for a jet or a muzzle flash");
  }

  b.add_output<decl::Geometry>("Volume"_ustr)
      .supported_type(GeometryComponent::Type::Volume)
      .description(
          "The rasterized emitter: one volume with the density, temperature, fuel and velocity "
          "grids. Connect it to the `Sources` input of `Ignis Solver`");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Geometry"_ustr);
  const int mode = params.extract_input<int>("Mode"_ustr);
  const float voxel_size = std::max(1e-4f, params.extract_input<float>("Voxel Size"_ustr));
  const float radius = std::max(1e-5f, params.extract_input<float>("Radius"_ustr));
  const float band_width = std::max(0.0f, params.extract_input<float>("Band Width"_ustr));
  const float strength = std::max(0.0f, params.extract_input<float>("Strength"_ustr));
  const bool motion_blur = params.extract_input<bool>("Motion Blur"_ustr);
  const int motion_fps = std::max(1, params.extract_input<int>("FPS"_ustr));
  const int motion_samples = std::clamp(params.extract_input<int>("Samples"_ustr), 1, 64);
  const float motion_scale = std::max(0.0f, params.extract_input<float>("Scale"_ustr));
  const bool blur_active = motion_blur && motion_scale > 0.0f && motion_samples > 1;
  const fn::Field<float> density_field = params.extract_input<fn::Field<float>>("Density"_ustr);
  const fn::Field<float> temperature_field =
      params.extract_input<fn::Field<float>>("Temperature"_ustr);
  const fn::Field<float> fuel_field = params.extract_input<fn::Field<float>>("Fuel"_ustr);
  const fn::Field<float3> velocity_field = params.extract_input<fn::Field<float3>>("Velocity"_ustr);

  Vector<SourceSample> samples;
  Vector<int3> corner_tris;
  Vector<int> corner_verts;

  gather_component(geometry, [&](GeometryComponent &component) {
    const int points_num = component.attribute_domain_size(AttrDomain::Point);
    const bke::GeometryFieldContext context(component, AttrDomain::Point);
    fn::FieldEvaluator evaluator(context, points_num);
    evaluator.add(density_field);
    evaluator.add(temperature_field);
    evaluator.add(fuel_field);
    evaluator.add(velocity_field);
    evaluator.evaluate();
    const VArray<float3> positions = *component.attributes()->lookup<float3>("position",
                                                                             AttrDomain::Point);
    const VArray<float> densities = evaluator.get_evaluated<float>(0);
    const VArray<float> temperatures = evaluator.get_evaluated<float>(1);
    const VArray<float> fuels = evaluator.get_evaluated<float>(2);
    const VArray<float3> velocities = evaluator.get_evaluated<float3>(3);

    /* The triangle indices have to be offset by the samples of the previous components. */
    const int offset = samples.size();
    samples.resize(offset + points_num);
    for (const int i : IndexRange(points_num)) {
      SourceSample &sample = samples[offset + i];
      sample.position = positions[i];
      sample.density = densities[i];
      sample.temperature = temperatures[i];
      sample.fuel = fuels[i];
      sample.velocity = velocities[i];
    }

    if (component.type() == GeometryComponent::Type::Mesh) {
      const Mesh &mesh = *static_cast<const MeshComponent &>(component).get();
      const Span<int3> tris = mesh.corner_tris();
      if (!tris.is_empty()) {
        const int tri_offset = corner_tris.size();
        corner_tris.resize(tri_offset + int(tris.size()));
        corner_verts.resize(corner_verts.size() + mesh.corner_verts().size());
        for (const int i : tris.index_range()) {
          corner_tris[tri_offset + i] = tris[i] + int3(offset);
        }
        MutableSpan<int> verts = corner_verts.as_mutable_span().take_back(
            mesh.corner_verts().size());
        verts.copy_from(mesh.corner_verts());
      }
    }
  });

  /* Motion blur needs a velocity per sample. The field is authoritative; where it is zero the
   * motion of the geometry itself is measured, so a deformed emitter blurs too. */
  if (blur_active) {
    resolve_sample_velocities(params, samples.as_mutable_span(), motion_fps);
  }

  /* The inside of a solid source is filled with the average of its surface. */
  SourceValues mean_values;
  if (!samples.is_empty()) {
    float3 velocity_sum(0.0f);
    for (const SourceSample &sample : samples) {
      mean_values.density += sample.density;
      mean_values.temperature += sample.temperature;
      mean_values.fuel += sample.fuel;
      velocity_sum += sample.velocity;
    }
    const float inverse = 1.0f / float(samples.size());
    mean_values.density *= inverse;
    mean_values.temperature *= inverse;
    mean_values.fuel *= inverse;
    mean_values.velocity = velocity_sum * inverse;
  }

  SourceSettings settings;
  settings.voxel_size = voxel_size;
  settings.radius = radius;
  settings.mode = SourceMode(mode);
  settings.band_width = band_width;
  settings.scale = strength;
  settings.motion_blur.enabled = blur_active;
  settings.motion_blur.samples = motion_samples;
  settings.motion_blur.shutter_time = motion_scale / float(motion_fps);

  SourceReport report;
  Volume *volume = geometry::ignis::rasterize_source(
      Span<const SourceSample>(samples.data(), samples.size()),
      Span<const int3>(corner_tris.data(), corner_tris.size()),
      Span<const int>(corner_verts.data(), corner_verts.size()),
      mean_values,
      settings,
      &report);
  if (volume == nullptr) {
    params.set_default_remaining_outputs();
    return;
  }

  if (report.motion_blur_clamped) {
    params.error_message_add(
        NodeWarningType::Warning,
        fmt::format("Init Ignis Data: the source is dense enough that {} motion blur samples "
                    "would need too many voxel writes; the sample count was reduced to {}. Use a "
                    "coarser Voxel Size or fewer Samples",
                    motion_samples,
                    report.motion_blur_samples));
  }
  if (report.motion_blur_streak > 0.0f && report.motion_blur_samples > 0) {
    const int recommended = int(std::ceil(report.motion_blur_streak / voxel_size)) + 1;
    if (recommended > report.motion_blur_samples) {
      params.error_message_add(
          NodeWarningType::Info,
          fmt::format("Init Ignis Data: the motion blur streak is {:.3g} m long, which needs {} "
                      "samples at a Voxel Size of {:.3g} m to stay continuous (using {}), otherwise "
                      "the streak is dashed",
                      report.motion_blur_streak,
                      recommended,
                      voxel_size,
                      report.motion_blur_samples));
    }
  }

  GeometrySet volume_geometry;
  volume_geometry.replace_volume(volume);
  params.set_output("Volume"_ustr, std::move(volume_geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeInitIgnisData"_ustr);
  ntype.ui_name = "Init Ignis Data";
  ntype.ui_description =
      "Rasterize a mesh or point cloud into the density, temperature, fuel and velocity grids that "
      "`Ignis Solver` simulates";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  ntype.default_width = bke::NodeWidth::_200;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_init_ignis_data_cc
