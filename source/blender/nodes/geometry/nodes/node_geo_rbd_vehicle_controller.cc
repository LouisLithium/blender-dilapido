/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * `RBD Vehicle Controller`: turn a vehicle rig into a driving controller.
 *
 * The node is deliberately stateless: every frame it reads the current chassis pose/velocity from
 * the `Pieces` geometry, optionally follows a polyline `Path`, and writes one point per driven or
 * steering joint into a `Joint Controls` geometry. That geometry is what
 * `Rigid Body Dynamics > Joint Controls` expects, so the solver applies the new throttle/steering
 * targets to the existing Jolt constraints without rebuilding the world.
 *
 * Conventions match `rbd_vehicle_smoke.py`: the vehicle forward direction is the body's local +X,
 * wheels spin around local Y and steering rotates around local Z. `Target Speed` is a linear
 * speed (m/s) converted to a wheel angular speed with `Wheel Radius`. A positive steering angle
 * turns towards +Y (left).
 *
 * The node has to run *inside* a simulation zone if the pieces come from the same zone's state,
 * otherwise it lags one frame. The `RBD Vehicle` asset ships with the controller already wired
 * inside its zone; using the raw `Rigid Body Dynamics` asset means the controller needs its own
 * zone or an explicit one-frame delay.
 */

#include <algorithm>
#include <cmath>
#include <optional>

#include "BLI_array.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"
#include "BLI_span.hh"

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_rbd_vehicle_controller_cc {

enum class JointRole : int {
  None = 0,
  Drive = 1,
  Steer = 2,
  Suspension = 3,
};

static const EnumPropertyItem joint_role_items[] = {
    {int(JointRole::None), "NONE", 0, N_("None"), N_("No role")},
    {int(JointRole::Drive), "DRIVE", 0, N_("Drive"), N_("A driven wheel")},
    {int(JointRole::Steer), "STEER", 0, N_("Steer"), N_("A steering joint")},
    {int(JointRole::Suspension), "SUSPENSION", 0, N_("Suspension"), N_("A suspension slider")},
    {0, nullptr, 0, nullptr, nullptr},
};

enum class MotorState : int {
  Off = 0,
  Velocity = 1,
  Position = 2,
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Pieces"_ustr)
      .description(
          "The simulated rigid bodies (instances or a point cloud with `piece_id`). Only the "
          "chassis pose and velocity are read");
  b.add_input<decl::Geometry>("Joints"_ustr)
      .description(
          "The constraint cloud built by `RBD Joint` (point cloud with `joint_id` and "
          "`joint_role`). Every driven and steering joint becomes one control point");
  b.add_input<decl::Geometry>("Path"_ustr)
      .description(
          "Optional polyline to follow: point cloud, mesh vertices or curve control points, in "
          "order (or sorted by a `path_index` integer attribute). Ignored when `Path Follow` is "
          "off or the path has fewer than two points");
  b.add_output<decl::Geometry>("Joint Controls"_ustr);

  {
    auto &panel = b.add_panel("Vehicle"_ustr);
    panel.add_input<decl::Int>("Chassis Piece ID"_ustr)
        .default_value(0)
        .description("`piece_id` of the body used as the vehicle (position, rotation, velocity)");
    panel.add_input<decl::Float>("Wheel Radius"_ustr)
        .default_value(0.3f)
        .min(1.0e-4f)
        .subtype(PROP_DISTANCE)
        .description("Converts the target linear speed into a wheel angular speed (rad/s)");
    panel.add_input<decl::Vector>("Forward Axis"_ustr)
        .default_value(float3(1.0f, 0.0f, 0.0f))
        .description("Forward direction in the chassis local space (the vehicle faces +X)");
  }

  {
    auto &panel = b.add_panel("Control"_ustr);
    panel.add_input<decl::Float>("Target Speed"_ustr)
        .default_value(5.0f)
        .subtype(PROP_VELOCITY)
        .description(
            "Desired forward speed in m/s. Negative reverses. The drive motor target is this "
            "speed divided by `Wheel Radius` (with `Throttle` and `Brake` applied)");
    panel.add_input<decl::Float>("Throttle"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .description("Scales `Target Speed`; 0 releases the throttle");
    panel.add_input<decl::Float>("Brake"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .description("Scales the drive target down to 0 (the drive motor then resists rotation)");
    panel.add_input<decl::Float>("Steer"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description("Manual steering angle, used when `Path Follow` is off or the path is empty");
  }

  {
    auto &panel = b.add_panel("Path"_ustr);
    panel.add_input<decl::Bool>("Path Follow"_ustr)
        .default_value(true)
        .description(
            "Steer towards a look-ahead point on `Path` and stop when the end of the path is "
            "within `Arrive Radius`");
    panel.add_input<decl::Float>("Lookahead"_ustr)
        .default_value(3.0f)
        .min(0.1f)
        .subtype(PROP_DISTANCE)
        .description("Distance ahead along the path used as the steering target");
    panel.add_input<decl::Float>("Steer Gain"_ustr)
        .default_value(1.5f)
        .min(0.0f)
        .description("Steering angle per radian of heading error");
    panel.add_input<decl::Float>("Max Steer"_ustr)
        .default_value(30.0f)
        .min(0.0f)
        .subtype(PROP_ANGLE)
        .description("Absolute steering angle limit in degrees");
    panel.add_input<decl::Float>("Steer Smoothing"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .description(
            "Blend towards the new steering angle every frame (1 = instant). The previous value is "
            "read from the steering joint's `motor_target`, so the node stays stateless");
    panel.add_input<decl::Float>("Arrive Radius"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Stop (target speed 0) when the path end is closer than this");
  }

  {
    auto &panel = b.add_panel("Joints"_ustr);
    panel.add_input<decl::Menu>("Drive Role"_ustr)
        .static_items(joint_role_items)
        .default_value(MenuValue(int(JointRole::Drive)))
        .description("Joints with this `joint_role` receive the throttle");
    panel.add_input<decl::Menu>("Steer Role"_ustr)
        .static_items(joint_role_items)
        .default_value(MenuValue(int(JointRole::Steer)))
        .description("Joints with this `joint_role` receive the steering angle");
  }
}

/** Chassis state read from the `Pieces` geometry. */
struct ChassisState {
  bool found = false;
  float3 position = float3(0.0f);
  math::Quaternion rotation = math::Quaternion::identity();
  float3 velocity = float3(0.0f);
};

static std::optional<ChassisState> read_chassis(const GeometrySet &geometry, const int piece_id)
{
  if (const bke::Instances *instances = geometry.get_instances()) {
    const bke::AttributeAccessor attributes = instances->attributes();
    const VArray<int> piece_ids =
        attributes.lookup_or_default<int>("piece_id", AttrDomain::Instance, -1).varray;
    const VArray<float3> velocities =
        attributes.lookup_or_default<float3>("velocity", AttrDomain::Instance, float3(0.0f))
            .varray;
    const Span<float4x4> transforms = instances->transforms();
    for (const int i : IndexRange(instances->instances_num())) {
      if (piece_ids[i] != piece_id) {
        continue;
      }
      ChassisState state;
      state.found = true;
      state.position = transforms[i].location();
      state.rotation = math::to_quaternion(transforms[i]);
      state.velocity = velocities[i];
      return state;
    }
    return std::nullopt;
  }

  if (const PointCloud *pointcloud = geometry.get_pointcloud()) {
    const bke::AttributeAccessor attributes = pointcloud->attributes();
    const VArray<int> piece_ids =
        attributes.lookup_or_default<int>("piece_id", AttrDomain::Point, -1).varray;
    const Span<float3> positions = pointcloud->positions();
    const VArray<math::Quaternion> rotations = attributes
                                                   .lookup_or_default<math::Quaternion>(
                                                       "rotation",
                                                       AttrDomain::Point,
                                                       math::Quaternion::identity())
                                                   .varray;
    const VArray<float3> velocities =
        attributes.lookup_or_default<float3>("velocity", AttrDomain::Point, float3(0.0f)).varray;
    for (const int i : IndexRange(pointcloud->totpoint)) {
      if (piece_ids[i] != piece_id) {
        continue;
      }
      ChassisState state;
      state.found = true;
      state.position = positions[i];
      state.rotation = rotations[i];
      state.velocity = velocities[i];
      return state;
    }
    return std::nullopt;
  }

  return std::nullopt;
}

/** Collect the path control points, sorted by `path_index` when that attribute exists. */
static Array<float3> read_path_points(const GeometrySet &geometry)
{
  Span<float3> positions;
  std::optional<bke::AttributeAccessor> attributes_holder;

  if (const PointCloud *pointcloud = geometry.get_pointcloud()) {
    attributes_holder.emplace(pointcloud->attributes());
    positions = pointcloud->positions();
  }
  else if (const Mesh *mesh = geometry.get_mesh()) {
    attributes_holder.emplace(mesh->attributes());
    positions = mesh->vert_positions();
  }
  else if (const Curves *curves_id = geometry.get_curves()) {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    attributes_holder.emplace(curves.attributes());
    positions = curves.positions();
  }

  if (positions.is_empty()) {
    return {};
  }

  Array<float3> points(positions.size());
  for (const int i : points.index_range()) {
    points[i] = positions[i];
  }

  if (attributes_holder.has_value()) {
    const bke::AttributeAccessor &attributes = *attributes_holder;
    const VArray<int> path_indices = attributes.lookup<int>("path_index", AttrDomain::Point).varray;
    if (!path_indices.is_empty()) {
      /* Stable order by the integer attribute, so authoring a path is just a matter of storing
       * `path_index` on the points. */
      Array<int> order(points.size());
      for (const int i : order.index_range()) {
        order[i] = i;
      }
      std::stable_sort(order.begin(), order.end(), [&](const int a, const int b) {
        return path_indices[a] < path_indices[b];
      });
      Array<float3> sorted(points.size());
      for (const int i : sorted.index_range()) {
        sorted[i] = points[order[i]];
      }
      return sorted;
    }
  }
  return points;
}

/** Result of the polyline query. */
struct PathQuery {
  float distance_along_path = 0.0f; /* arc length of the closest projection */
  float total_length = 0.0f;
  float3 lookahead_point = float3(0.0f);
  bool valid = false;
};

static PathQuery query_path(const Span<float3> points,
                            const float3 position,
                            const float lookahead)
{
  PathQuery query;
  if (points.size() < 2) {
    return query;
  }
  const int segment_count = int(points.size()) - 1;
  Array<float> lengths(segment_count);
  float total = 0.0f;
  for (const int i : IndexRange(segment_count)) {
    lengths[i] = math::length(float2(points[i + 1].xy() - points[i].xy()));
    total += lengths[i];
  }
  if (total <= 1e-6f) {
    return query;
  }

  float best_distance = FLT_MAX;
  float best_arc = 0.0f;
  float prefix = 0.0f;
  for (const int i : IndexRange(segment_count)) {
    const float2 a = points[i].xy();
    const float2 b = points[i + 1].xy();
    const float2 ab = b - a;
    const float length_sq = math::dot(ab, ab);
    float t = 0.0f;
    if (length_sq > 1e-12f) {
      t = math::clamp(math::dot(position.xy() - a, ab) / length_sq, 0.0f, 1.0f);
    }
    const float2 projected = a + ab * t;
    const float distance = math::length_squared(position.xy() - projected);
    if (distance < best_distance) {
      best_distance = distance;
      best_arc = prefix + lengths[i] * t;
    }
    prefix += lengths[i];
  }

  const float target_arc = std::min(best_arc + std::max(lookahead, 0.0f), total);
  float walked = 0.0f;
  float3 target = points.last();
  for (const int i : IndexRange(segment_count)) {
    if (walked + lengths[i] >= target_arc || i == segment_count - 1) {
      const float segment_t = lengths[i] > 1e-6f ?
                                  math::clamp((target_arc - walked) / lengths[i], 0.0f, 1.0f) :
                                  0.0f;
      target = math::interpolate(points[i], points[i + 1], segment_t);
      break;
    }
    walked += lengths[i];
  }

  query.distance_along_path = best_arc;
  query.total_length = total;
  query.lookahead_point = target;
  query.valid = true;
  return query;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet pieces = params.extract_input<GeometrySet>("Pieces"_ustr);
  const GeometrySet joints = params.extract_input<GeometrySet>("Joints"_ustr);
  const GeometrySet path_geometry = params.extract_input<GeometrySet>("Path"_ustr);

  const int chassis_piece_id = params.get_input<int>("Chassis Piece ID"_ustr);
  const float wheel_radius = std::max(params.get_input<float>("Wheel Radius"_ustr), 1.0e-4f);
  const float3 forward_axis = params.get_input<float3>("Forward Axis"_ustr);

  const float target_speed = params.get_input<float>("Target Speed"_ustr);
  const float throttle = math::clamp(params.get_input<float>("Throttle"_ustr), 0.0f, 1.0f);
  const float brake = math::clamp(params.get_input<float>("Brake"_ustr), 0.0f, 1.0f);
  const float manual_steer = params.get_input<float>("Steer"_ustr);

  const bool path_follow = params.get_input<bool>("Path Follow"_ustr);
  const float lookahead = params.get_input<float>("Lookahead"_ustr);
  const float steer_gain = std::max(params.get_input<float>("Steer Gain"_ustr), 0.0f);
  const float max_steer = std::max(params.get_input<float>("Max Steer"_ustr), 0.0f) *
                          (float(M_PI) / 180.0f);
  const float steer_smoothing = math::clamp(params.get_input<float>("Steer Smoothing"_ustr),
                                            0.0f,
                                            1.0f);
  const float arrive_radius = std::max(params.get_input<float>("Arrive Radius"_ustr), 0.0f);

  const int drive_role = params.extract_input<MenuValue>("Drive Role"_ustr).value;
  const int steer_role = params.extract_input<MenuValue>("Steer Role"_ustr).value;

  std::optional<bke::AttributeAccessor> attributes_holder;
  int joint_count = 0;
  if (const PointCloud *pointcloud = joints.get_pointcloud()) {
    attributes_holder.emplace(pointcloud->attributes());
    joint_count = pointcloud->totpoint;
  }
  else if (const Mesh *mesh = joints.get_mesh()) {
    attributes_holder.emplace(mesh->attributes());
    joint_count = mesh->verts_num;
  }
  if (!attributes_holder.has_value() || joint_count == 0) {
    params.set_output("Joint Controls"_ustr, GeometrySet());
    return;
  }
  const bke::AttributeAccessor &joint_attributes = *attributes_holder;
  const VArray<int> joint_ids =
      joint_attributes.lookup_or_default<int>("joint_id", AttrDomain::Point, -1).varray;
  const VArray<int> joint_roles =
      joint_attributes.lookup_or_default<int>("joint_role", AttrDomain::Point, 0).varray;
  const VArray<float> motor_targets =
      joint_attributes.lookup_or_default<float>("motor_target", AttrDomain::Point, 0.0f).varray;
  const VArray<float> joint_positions =
      joint_attributes.lookup_or_default<float>("joint_position", AttrDomain::Point, 0.0f).varray;
  const bool debug_controller = getenv("BLENDER_RBD_CONTROLLER_DEBUG") != nullptr;

  /* Steering target: follow the path when possible, otherwise use the manual angle. */
  float steer_target = manual_steer;
  float speed_scale = 1.0f;
  const std::optional<ChassisState> chassis = read_chassis(pieces, chassis_piece_id);
  if (!chassis.has_value()) {
    params.error_message_add(
        NodeWarningType::Warning,
        "The chassis body was not found in the `Pieces` input (check `Chassis Piece ID` against "
        "the instance `piece_id`s, and keep the asset's `Realize Instance` off)");
  }
  if (path_follow && chassis.has_value()) {
    const Array<float3> path_points = read_path_points(path_geometry);
    if (path_points.size() >= 2) {
      const PathQuery query = query_path(path_points, chassis->position, lookahead);
      if (query.valid) {
        const float3 forward = math::normalize(
            math::transform_point(chassis->rotation, forward_axis));
        const float3 direction = query.lookahead_point - chassis->position;
        const float2 direction_xy = direction.xy();
        if (math::length_squared(direction_xy) > 1e-8f) {
          const float desired_yaw = std::atan2(direction_xy.y, direction_xy.x);
          const float current_yaw = std::atan2(forward.y, forward.x);
          const float error = float(std::remainder(desired_yaw - current_yaw, 2.0 * M_PI));
          steer_target = math::clamp(steer_gain * error, -max_steer, max_steer);
        }
        if (query.total_length - query.distance_along_path <= arrive_radius) {
          speed_scale = 0.0f;
        }
      }
    }
  }
  else if (!path_follow) {
    steer_target = manual_steer;
  }

  /* Smooth steering against the value the steering joints had last frame. The controller is
   * stateless, so the previous frame's `motor_target` is the only history available. */
  if (steer_smoothing < 1.0f) {
    for (const int i : IndexRange(joint_count)) {
      if (joint_roles[i] == steer_role) {
        steer_target = motor_targets[i] + (steer_target - motor_targets[i]) *
                                              math::clamp(steer_smoothing, 0.0f, 1.0f);
        break;
      }
    }
  }

  const float speed_target = target_speed * throttle * (1.0f - brake) * speed_scale;
  const float drive_target = speed_target / wheel_radius;

  if (debug_controller) {
    float actual_steer = 0.0f;
    for (const int i : IndexRange(joint_count)) {
      if (joint_roles[i] == steer_role) {
        actual_steer = joint_positions[i];
        break;
      }
    }
    printf("RBD_CONTROLLER pos=(%.3f %.3f) steer=%.4f actual=%.4f drive=%.3f scale=%.2f "
           "bodies=%d\n",
           chassis.has_value() ? chassis->position.x : 0.0f,
           chassis.has_value() ? chassis->position.y : 0.0f,
           steer_target,
           actual_steer,
           drive_target,
           speed_scale,
           chassis.has_value() ? 1 : 0);
    fflush(stdout);
  }

  /* Only emit points for the joints this controller actually drives. Everything else keeps the
   * values authored on the constraint cloud. */
  int output_count = 0;
  for (const int i : IndexRange(joint_count)) {
    if (joint_roles[i] == drive_role || joint_roles[i] == steer_role) {
      output_count++;
    }
  }

  PointCloud *pointcloud = BKE_pointcloud_new_nomain(output_count);
  bke::MutableAttributeAccessor attributes = pointcloud->attributes_for_write();
  bke::SpanAttributeWriter<float3> positions =
      attributes.lookup_or_add_for_write_span<float3>("position", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_joint_ids =
      attributes.lookup_or_add_for_write_span<int>("joint_id", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_joint_roles =
      attributes.lookup_or_add_for_write_span<int>("joint_role", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_motor_states =
      attributes.lookup_or_add_for_write_span<int>("motor_state", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_motor_targets =
      attributes.lookup_or_add_for_write_span<float>("motor_target", AttrDomain::Point);

  int output_index = 0;
  for (const int i : IndexRange(joint_count)) {
    const bool is_drive = joint_roles[i] == drive_role;
    const bool is_steer = joint_roles[i] == steer_role;
    if (!is_drive && !is_steer) {
      continue;
    }
    if (chassis.has_value()) {
      positions.span[output_index] = chassis->position;
    }
    out_joint_ids.span[output_index] = joint_ids[i];
    out_joint_roles.span[output_index] = joint_roles[i];
    out_motor_states.span[output_index] = is_drive ? int(MotorState::Velocity) :
                                                    int(MotorState::Position);
    out_motor_targets.span[output_index] = is_drive ? drive_target : steer_target;
    output_index++;
  }

  positions.finish();
  out_joint_ids.finish();
  out_joint_roles.finish();
  out_motor_states.finish();
  out_motor_targets.finish();

  if (output_count == 0) {
    params.error_message_add(
        NodeWarningType::Info,
        "No joint in the `Joints` input has the configured drive or steer role, so no control "
        "points were generated");
  }

  GeometrySet result;
  result.replace_pointcloud(pointcloud);
  params.set_output("Joint Controls"_ustr, std::move(result));
}

static void node_register()
{
  static blender::bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeRBDVehicleController"_ustr);
  ntype.ui_name = "RBD Vehicle Controller";
  ntype.ui_description =
      "Drive a vehicle rig: throttle, brake, steering and optional path following";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  ntype.default_width = bke::NodeWidth::_240;
  blender::bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rbd_vehicle_controller_cc
