/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * `RBD Joint`: author a constraint between two rigid bodies from a point cloud of joint pivots.
 *
 * The solver stores constraints as a point cloud with `body_a` / `body_b` (piece ids), anchors in
 * the two bodies' local space and a joint frame. This node does the world space -> body local
 * conversion once, on the bind pose, so the constraints stay structural: animating the pieces or
 * the joint points afterwards does not move the anchors (which would rebuild the whole physics
 * world every frame).
 *
 * The joint points may carry per-point overrides (`type`, `axis`, `normal`, limits, motor
 * settings, break thresholds, ...). The node socket values are used for the points that do not
 * have them, so a single node can build many joints, or the user can `Store Named Attribute` on
 * the point cloud to override individual joints.
 *
 * The motor attributes written here are only the *initial* values. The live `Joint Controls`
 * geometry of the solver asset can override them every frame without rebuilding the world.
 */

#include <cmath>
#include <optional>
#include <string>

#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_rbd_joint_cc {

enum class JointType : int {
  Fixed = 0,
  Soft = 1,
  Hinge = 3,
  Slider = 6,
};

static const EnumPropertyItem joint_type_items[] = {
    {int(JointType::Fixed), "FIXED", 0, N_("Fixed"), N_("Weld the two bodies")},
    {int(JointType::Soft),
     "SOFT",
     0,
     N_("Soft"),
     N_("Keep the bodies together with a spring on all three translation axes, rotation is "
        "rigid")},
    {int(JointType::Hinge),
     "HINGE",
     0,
     N_("Hinge"),
     N_("One rotation axis with optional angular limits and a motor (wheels, steering, doors)")},
    {int(JointType::Slider),
     "SLIDER",
     0,
     N_("Slider"),
     N_("One translation axis (prismatic) with optional end stops and a spring motor "
        "(suspension, linear actuators)")},
    {0, nullptr, 0, nullptr, nullptr},
};

enum class MotorState : int {
  Off = 0,
  Velocity = 1,
  Position = 2,
};

static const EnumPropertyItem motor_state_items[] = {
    {int(MotorState::Off),
     "OFF",
     0,
     N_("Off"),
     N_("No motor, only the friction torque/force acts")},
    {int(MotorState::Velocity),
     "VELOCITY",
     0,
     N_("Velocity"),
     N_("Drive to a target speed: rad/s for a hinge, m/s for a slider")},
    {int(MotorState::Position),
     "POSITION",
     0,
     N_("Position"),
     N_("Drive to a target angle/position with a spring: rad for a hinge, m for a slider")},
    {0, nullptr, 0, nullptr, nullptr},
};

enum class JointRole : int {
  None = 0,
  Drive = 1,
  Steer = 2,
  Suspension = 3,
};

static const EnumPropertyItem joint_role_items[] = {
    {int(JointRole::None), "NONE", 0, N_("None"), N_("No role")},
    {int(JointRole::Drive), "DRIVE", 0, N_("Drive"), N_("A driven wheel or linear motor")},
    {int(JointRole::Steer), "STEER", 0, N_("Steer"), N_("A steering joint")},
    {int(JointRole::Suspension), "SUSPENSION", 0, N_("Suspension"), N_("A suspension slider")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Pieces"_ustr)
      .description(
          "The rigid bodies (instances or a point cloud with `piece_id`). Only used to read the "
          "body origin and rotation of the bind pose: the joint anchors are stored in body local "
          "space, so this node has to be evaluated on the rest pose, outside the simulation zone");
  b.add_input<decl::Geometry>("Joints"_ustr)
      .description(
          "One point per joint. The point position is the world space pivot; optional attributes: "
          "`body_a`, `body_b` (or the point's `piece_id` as body B), `axis`, `normal`, `type`, "
          "limits, motor and break settings. The node socket values are the defaults for points "
          "without those attributes");
  b.add_output<decl::Geometry>("Constraints"_ustr);

  {
    auto &panel = b.add_panel("Joint"_ustr);
    panel.add_input<decl::Menu>("Joint Type"_ustr)
        .static_items(joint_type_items)
        .default_value(MenuValue(int(JointType::Hinge)))
        .description("Constraint type built for the joint points");
    panel.add_input<decl::Float>("Hinge Min"_ustr)
        .default_value(-180.0f)
        .subtype(PROP_ANGLE)
        .description("Lower hinge angle limit in degrees (the bind pose is 0)");
    panel.add_input<decl::Float>("Hinge Max"_ustr)
        .default_value(180.0f)
        .subtype(PROP_ANGLE)
        .description("Upper hinge angle limit in degrees (the bind pose is 0)");
    panel.add_input<decl::Float>("Slider Min"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Slider travel towards negative X in metres (suspension compression). 0/0 means no "
            "end stops");
    panel.add_input<decl::Float>("Slider Max"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Slider travel towards positive X in metres");
    panel.add_input<decl::Float>("Soft Frequency"_ustr)
        .default_value(5.0f)
        .min(0.0f)
        .description("Spring frequency of a Soft joint in Hz");
    panel.add_input<decl::Float>("Soft Damping"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .description("Damping ratio of a Soft joint (0 = undamped, 1 = critically damped)");
  }

  {
    auto &panel = b.add_panel("Motor"_ustr);
    panel.add_input<decl::Menu>("Motor State"_ustr)
        .static_items(motor_state_items)
        .default_value(MenuValue(int(MotorState::Off)))
        .description("How the hinge/slider is driven");
    panel.add_input<decl::Float>("Motor Target"_ustr)
        .default_value(0.0f)
        .description("Velocity target (rad/s or m/s) or position target (rad or m)");
    panel.add_input<decl::Float>("Motor Max Force"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Motor torque/force limit in N m / N. 0 = no limit");
    panel.add_input<decl::Float>("Motor Frequency"_ustr)
        .default_value(2.0f)
        .min(0.0f)
        .description("Spring frequency of a Position motor in Hz");
    panel.add_input<decl::Float>("Motor Damping"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("Damping ratio of a Position motor");
    panel.add_input<decl::Float>("Motor Friction"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description(
            "Maximum friction torque/force while no motor is driving: brakes, a handbrake or a "
            "sticky hinge");
  }

  {
    auto &panel = b.add_panel("Bodies"_ustr).default_closed(true);
    panel.add_input<decl::Int>("Body A"_ustr)
        .default_value(-1)
        .description(
            "piece_id of the first body. -1 uses the point's `body_a` attribute; this is the body "
            "that owns the joint frame, so the slider axis and hinge axis point out of it");
    panel.add_input<decl::Int>("Body B"_ustr)
        .default_value(-1)
        .description(
            "piece_id of the second body. -1 uses the point's `body_b` attribute, or the point's "
            "`piece_id` when that is missing (useful with `Instances to Points`)");
    panel.add_input<decl::Vector>("Axis"_ustr)
        .default_value(float3(0.0f, 0.0f, 1.0f))
        .description(
            "World space primary axis: the hinge rotation axis / slider travel axis. For a wheel "
            "the hinge axis is the axle; for a suspension it is the travel direction");
    panel.add_input<decl::Vector>("Normal"_ustr)
        .default_value(float3(1.0f, 0.0f, 0.0f))
        .description(
            "World space reference direction that defines the zero angle / slider frame. It is "
            "made orthogonal to Axis");
  }

  {
    auto &panel = b.add_panel("Break"_ustr).default_closed(true);
    panel.add_input<decl::Float>("Break Impulse"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Break the joint when the impulse of one frame exceeds this value (N s)");
    panel.add_input<decl::Float>("Break Distance"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Break the joint when the anchors separate more than this (m)");
    panel.add_input<decl::Float>("Break Angle"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_ANGLE)
        .description("Break the joint when the relative rotation exceeds this angle");
  }

  {
    auto &panel = b.add_panel("Options"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Disable Collision"_ustr)
        .default_value(true)
        .description(
            "Do not collide the two bodies with each other. Keep this on for connected parts of "
            "a vehicle so the joint does not fight the contact solver");
    panel.add_input<decl::Menu>("Joint Role"_ustr)
        .static_items(joint_role_items)
        .default_value(MenuValue(int(JointRole::None)))
        .description("Optional role written to `joint_role` for a controller or HUD");
    panel.add_input<decl::Int>("Joint ID Offset"_ustr)
        .default_value(0)
        .description(
            "Added to the point index when a point has no `joint_id` attribute. Use different "
            "offsets for several RBD Joint nodes so their ids stay unique");
  }
}

struct BodyPose {
  float3 origin = float3(0.0f);
  math::Quaternion rotation = math::Quaternion::identity();
};

static Map<int, BodyPose> read_body_poses(const GeometrySet &pieces)
{
  Map<int, BodyPose> poses;
  if (const bke::Instances *instances = pieces.get_instances()) {
    const VArray<int> piece_ids = instances->attributes()
                                      .lookup_or_default<int>("piece_id", AttrDomain::Instance, -1)
                                      .varray;
    const Span<float4x4> transforms = instances->transforms();
    for (const int i : transforms.index_range()) {
      BodyPose pose;
      pose.origin = transforms[i].location();
      pose.rotation = math::normalize(math::to_quaternion(transforms[i]));
      poses.add(piece_ids[i] < 0 ? i : piece_ids[i], pose);
    }
    return poses;
  }
  if (const PointCloud *pointcloud = pieces.get_pointcloud()) {
    const bke::AttributeAccessor attributes = pointcloud->attributes();
    const VArray<int> piece_ids =
        attributes.lookup_or_default<int>("piece_id", AttrDomain::Point, -1).varray;
    const VArray<float3> positions =
        attributes.lookup_or_default<float3>("position", AttrDomain::Point, float3(0.0f)).varray;
    const VArray<math::Quaternion> rotations = attributes
                                                   .lookup_or_default<math::Quaternion>(
                                                       "rotation",
                                                       AttrDomain::Point,
                                                       math::Quaternion::identity())
                                                   .varray;
    for (const int i : IndexRange(pointcloud->totpoint)) {
      BodyPose pose;
      pose.origin = positions[i];
      pose.rotation = math::normalize(rotations[i]);
      poses.add(piece_ids[i] < 0 ? i : piece_ids[i], pose);
    }
  }
  return poses;
}

/**
 * Orthonormal joint frame from a primary axis and a reference direction. The columns are
 * (axis, normal, axis x normal), matching the solver's canonical joint axes: X is the hinge/slider
 * axis and Y is the zero angle / slider reference.
 */
static math::Quaternion joint_orientation(const float3 &axis_in, const float3 &normal_in)
{
  float3 axis = axis_in;
  if (math::length_squared(axis) < 1.0e-12f) {
    axis = float3(0.0f, 0.0f, 1.0f);
  }
  axis = math::normalize(axis);
  float3 normal = normal_in - axis * math::dot(normal_in, axis);
  if (math::length_squared(normal) < 1.0e-12f) {
    const float3 helper = std::abs(axis.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) :
                                                    float3(1.0f, 0.0f, 0.0f);
    normal = math::cross(axis, helper);
  }
  normal = math::normalize(normal);
  const float3 binormal = math::cross(axis, normal);
  const float3x3 frame(axis, normal, binormal);
  return math::normalize(math::to_quaternion(frame));
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet pieces = params.extract_input<GeometrySet>("Pieces"_ustr);
  const GeometrySet joints = params.extract_input<GeometrySet>("Joints"_ustr);

  const Map<int, BodyPose> poses = read_body_poses(pieces);
  if (poses.is_empty()) {
    params.error_message_add(NodeWarningType::Warning,
                             "RBD Joint: the Pieces input has no instances or point bodies, so "
                             "there are no body poses to build the joints from");
    params.set_output("Constraints"_ustr, GeometrySet());
    return;
  }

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
    params.set_output("Constraints"_ustr, GeometrySet());
    return;
  }
  const bke::AttributeAccessor &attributes = *attributes_holder;

  const int default_type = params.extract_input<MenuValue>("Joint Type"_ustr).value;
  const float hinge_min = params.get_input<float>("Hinge Min"_ustr) * (float(M_PI) / 180.0f);
  const float hinge_max = params.get_input<float>("Hinge Max"_ustr) * (float(M_PI) / 180.0f);
  const float slider_min = params.get_input<float>("Slider Min"_ustr);
  const float slider_max = params.get_input<float>("Slider Max"_ustr);
  const float soft_frequency = std::max(params.get_input<float>("Soft Frequency"_ustr), 0.0f);
  const float soft_damping = std::max(params.get_input<float>("Soft Damping"_ustr), 0.0f);
  const int motor_state = params.extract_input<MenuValue>("Motor State"_ustr).value;
  const float motor_target = params.get_input<float>("Motor Target"_ustr);
  const float motor_max_force = std::max(params.get_input<float>("Motor Max Force"_ustr), 0.0f);
  const float motor_frequency = std::max(params.get_input<float>("Motor Frequency"_ustr), 0.0f);
  const float motor_damping = std::max(params.get_input<float>("Motor Damping"_ustr), 0.0f);
  const float motor_friction = std::max(params.get_input<float>("Motor Friction"_ustr), 0.0f);
  const int default_body_a = params.get_input<int>("Body A"_ustr);
  const int default_body_b = params.get_input<int>("Body B"_ustr);
  const float3 default_axis = params.get_input<float3>("Axis"_ustr);
  const float3 default_normal = params.get_input<float3>("Normal"_ustr);
  const float break_impulse = std::max(params.get_input<float>("Break Impulse"_ustr), 0.0f);
  const float break_distance = std::max(params.get_input<float>("Break Distance"_ustr), 0.0f);
  const float break_angle = std::max(params.get_input<float>("Break Angle"_ustr), 0.0f);
  const bool disable_collision = params.get_input<bool>("Disable Collision"_ustr);
  const int joint_role = params.extract_input<MenuValue>("Joint Role"_ustr).value;
  const int joint_id_offset = params.get_input<int>("Joint ID Offset"_ustr);

  const bool has_body_a = attributes.contains("body_a");
  const bool has_body_b = attributes.contains("body_b");
  const bool has_piece_id = attributes.contains("piece_id");
  const bool has_axis = attributes.contains("axis");
  const bool has_normal = attributes.contains("normal");
  const bool has_type = attributes.contains("type");
  const bool has_hinge_min = attributes.contains("hinge_min");
  const bool has_hinge_max = attributes.contains("hinge_max");
  const bool has_slider_min = attributes.contains("slider_min");
  const bool has_slider_max = attributes.contains("slider_max");
  const bool has_frequency = attributes.contains("frequency");
  const bool has_damping = attributes.contains("damping");
  const bool has_motor_state = attributes.contains("motor_state");
  const bool has_motor_target = attributes.contains("motor_target");
  const bool has_motor_max_force = attributes.contains("motor_max_force");
  const bool has_motor_frequency = attributes.contains("motor_frequency");
  const bool has_motor_damping = attributes.contains("motor_damping");
  const bool has_motor_friction = attributes.contains("motor_friction");
  const bool has_joint_id = attributes.contains("joint_id");
  const bool has_joint_role = attributes.contains("joint_role");
  const bool has_break_impulse = attributes.contains("break_impulse");
  const bool has_break_distance = attributes.contains("break_distance");
  const bool has_break_angle = attributes.contains("break_angle");
  const bool has_disable_collision = attributes.contains("disable_collision");

  const VArray<float3> positions =
      attributes.lookup_or_default<float3>("position", AttrDomain::Point, float3(0.0f)).varray;
  const VArray<int> body_a_values =
      has_body_a ? attributes.lookup_or_default<int>("body_a", AttrDomain::Point, -1).varray :
                   VArray<int>();
  const VArray<int> body_b_values =
      has_body_b ? attributes.lookup_or_default<int>("body_b", AttrDomain::Point, -1).varray :
                   VArray<int>();
  const VArray<int> piece_id_values =
      has_piece_id ? attributes.lookup_or_default<int>("piece_id", AttrDomain::Point, -1).varray :
                     VArray<int>();
  const VArray<float3> axis_values =
      attributes.lookup_or_default<float3>("axis", AttrDomain::Point, default_axis).varray;
  const VArray<float3> normal_values =
      attributes.lookup_or_default<float3>("normal", AttrDomain::Point, default_normal).varray;
  const VArray<int> type_values =
      attributes.lookup_or_default<int>("type", AttrDomain::Point, default_type).varray;
  const VArray<float> hinge_min_values =
      attributes.lookup_or_default<float>("hinge_min", AttrDomain::Point, hinge_min).varray;
  const VArray<float> hinge_max_values =
      attributes.lookup_or_default<float>("hinge_max", AttrDomain::Point, hinge_max).varray;
  const VArray<float> slider_min_values =
      attributes.lookup_or_default<float>("slider_min", AttrDomain::Point, slider_min).varray;
  const VArray<float> slider_max_values =
      attributes.lookup_or_default<float>("slider_max", AttrDomain::Point, slider_max).varray;
  const VArray<float> frequency_values =
      attributes.lookup_or_default<float>("frequency", AttrDomain::Point, soft_frequency).varray;
  const VArray<float> damping_values =
      attributes.lookup_or_default<float>("damping", AttrDomain::Point, soft_damping).varray;
  const VArray<int> motor_state_values =
      attributes.lookup_or_default<int>("motor_state", AttrDomain::Point, motor_state).varray;
  const VArray<float> motor_target_values =
      attributes.lookup_or_default<float>("motor_target", AttrDomain::Point, motor_target).varray;
  const VArray<float> motor_max_force_values =
      attributes.lookup_or_default<float>("motor_max_force", AttrDomain::Point, motor_max_force)
          .varray;
  const VArray<float> motor_frequency_values =
      attributes.lookup_or_default<float>("motor_frequency", AttrDomain::Point, motor_frequency)
          .varray;
  const VArray<float> motor_damping_values =
      attributes.lookup_or_default<float>("motor_damping", AttrDomain::Point, motor_damping)
          .varray;
  const VArray<float> motor_friction_values =
      attributes.lookup_or_default<float>("motor_friction", AttrDomain::Point, motor_friction)
          .varray;
  const VArray<int> joint_id_values =
      attributes.lookup_or_default<int>("joint_id", AttrDomain::Point, -1).varray;
  const VArray<int> joint_role_values =
      attributes.lookup_or_default<int>("joint_role", AttrDomain::Point, joint_role).varray;
  const VArray<float> break_impulse_values =
      attributes.lookup_or_default<float>("break_impulse", AttrDomain::Point, break_impulse)
          .varray;
  const VArray<float> break_distance_values =
      attributes.lookup_or_default<float>("break_distance", AttrDomain::Point, break_distance)
          .varray;
  const VArray<float> break_angle_values =
      attributes.lookup_or_default<float>("break_angle", AttrDomain::Point, break_angle).varray;
  const VArray<bool> disable_collision_values =
      attributes.lookup_or_default<bool>("disable_collision", AttrDomain::Point, disable_collision)
          .varray;

  PointCloud *pointcloud = bke::pointcloud_new_no_attributes(joint_count);
  bke::MutableAttributeAccessor out_attributes = pointcloud->attributes_for_write();
  bke::SpanAttributeWriter<float3> out_positions =
      out_attributes.lookup_or_add_for_write_span<float3>("position", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_body_a = out_attributes.lookup_or_add_for_write_span<int>(
      "body_a", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_body_b = out_attributes.lookup_or_add_for_write_span<int>(
      "body_b", AttrDomain::Point);
  bke::SpanAttributeWriter<bool> out_enabled = out_attributes.lookup_or_add_for_write_span<bool>(
      "enabled", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_type = out_attributes.lookup_or_add_for_write_span<int>(
      "type", AttrDomain::Point);
  bke::SpanAttributeWriter<float3> out_anchor_a =
      out_attributes.lookup_or_add_for_write_span<float3>("anchor_a", AttrDomain::Point);
  bke::SpanAttributeWriter<float3> out_anchor_b =
      out_attributes.lookup_or_add_for_write_span<float3>("anchor_b", AttrDomain::Point);
  bke::SpanAttributeWriter<math::Quaternion> out_frame_a =
      out_attributes.lookup_or_add_for_write_span<math::Quaternion>("frame_a", AttrDomain::Point);
  bke::SpanAttributeWriter<math::Quaternion> out_frame_b =
      out_attributes.lookup_or_add_for_write_span<math::Quaternion>("frame_b", AttrDomain::Point);
  bke::SpanAttributeWriter<float3> out_hinge_axis =
      out_attributes.lookup_or_add_for_write_span<float3>("hinge_axis", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_hinge_min =
      out_attributes.lookup_or_add_for_write_span<float>("hinge_min", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_hinge_max =
      out_attributes.lookup_or_add_for_write_span<float>("hinge_max", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_slider_min =
      out_attributes.lookup_or_add_for_write_span<float>("slider_min", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_slider_max =
      out_attributes.lookup_or_add_for_write_span<float>("slider_max", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_frequency =
      out_attributes.lookup_or_add_for_write_span<float>("frequency", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_damping = out_attributes.lookup_or_add_for_write_span<float>(
      "damping", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_motor_state = out_attributes.lookup_or_add_for_write_span<int>(
      "motor_state", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_motor_target =
      out_attributes.lookup_or_add_for_write_span<float>("motor_target", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_motor_max_force =
      out_attributes.lookup_or_add_for_write_span<float>("motor_max_force", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_motor_frequency =
      out_attributes.lookup_or_add_for_write_span<float>("motor_frequency", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_motor_damping =
      out_attributes.lookup_or_add_for_write_span<float>("motor_damping", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_motor_friction =
      out_attributes.lookup_or_add_for_write_span<float>("motor_friction", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_joint_id = out_attributes.lookup_or_add_for_write_span<int>(
      "joint_id", AttrDomain::Point);
  bke::SpanAttributeWriter<int> out_joint_role = out_attributes.lookup_or_add_for_write_span<int>(
      "joint_role", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_break_impulse =
      out_attributes.lookup_or_add_for_write_span<float>("break_impulse", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_break_distance =
      out_attributes.lookup_or_add_for_write_span<float>("break_distance", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_break_angle =
      out_attributes.lookup_or_add_for_write_span<float>("break_angle", AttrDomain::Point);
  bke::SpanAttributeWriter<bool> out_disable_collision =
      out_attributes.lookup_or_add_for_write_span<bool>("disable_collision", AttrDomain::Point);

  int skipped = 0;
  for (const int i : IndexRange(joint_count)) {
    int body_a_id = default_body_a;
    if (has_body_a) {
      body_a_id = body_a_values[i];
    }
    int body_b_id = default_body_b;
    if (has_body_b) {
      body_b_id = body_b_values[i];
    }
    else if (body_b_id < 0 && has_piece_id) {
      /* Convenience for `Instances to Points`: the point carries the second body. An explicit
       * `Body B` socket value always wins over this fallback. */
      body_b_id = piece_id_values[i];
    }
    const BodyPose *pose_a = poses.lookup_ptr(body_a_id);
    const BodyPose *pose_b = poses.lookup_ptr(body_b_id);
    if (pose_a == nullptr || pose_b == nullptr || body_a_id == body_b_id) {
      skipped++;
      continue;
    }
    const float3 pivot = positions[i];
    const float3 axis = has_axis ? axis_values[i] : default_axis;
    const float3 normal = has_normal ? normal_values[i] : default_normal;
    const math::Quaternion joint_rotation = joint_orientation(axis, normal);

    const math::Quaternion rotation_a = math::normalize(pose_a->rotation);
    const math::Quaternion rotation_b = math::normalize(pose_b->rotation);
    const float3 anchor_a = math::transform_point(math::conjugate(rotation_a),
                                                  pivot - pose_a->origin);
    const float3 anchor_b = math::transform_point(math::conjugate(rotation_b),
                                                  pivot - pose_b->origin);
    const math::Quaternion frame_a = math::normalize(math::conjugate(rotation_a) * joint_rotation);
    const math::Quaternion frame_b = math::normalize(math::conjugate(rotation_b) * joint_rotation);

    out_positions.span[i] = pivot;
    out_body_a.span[i] = body_a_id;
    out_body_b.span[i] = body_b_id;
    out_enabled.span[i] = true;
    out_type.span[i] = has_type ? type_values[i] : default_type;
    out_anchor_a.span[i] = anchor_a;
    out_anchor_b.span[i] = anchor_b;
    out_frame_a.span[i] = frame_a;
    out_frame_b.span[i] = frame_b;
    /* Canonical axes in the joint frame: X = hinge/slider axis, Y = reference. The frames above
     * orient that joint frame in each body. */
    out_hinge_axis.span[i] = float3(1.0f, 0.0f, 0.0f);
    out_hinge_min.span[i] = std::min(has_hinge_min ? hinge_min_values[i] : hinge_min, 0.0f);
    out_hinge_max.span[i] = std::max(has_hinge_max ? hinge_max_values[i] : hinge_max, 0.0f);
    out_slider_min.span[i] = std::min(has_slider_min ? slider_min_values[i] : slider_min, 0.0f);
    out_slider_max.span[i] = std::max(has_slider_max ? slider_max_values[i] : slider_max, 0.0f);
    out_frequency.span[i] = has_frequency ? frequency_values[i] : soft_frequency;
    out_damping.span[i] = has_damping ? damping_values[i] : soft_damping;
    out_motor_state.span[i] = has_motor_state ? motor_state_values[i] : motor_state;
    out_motor_target.span[i] = has_motor_target ? motor_target_values[i] : motor_target;
    out_motor_max_force.span[i] = has_motor_max_force ? motor_max_force_values[i] :
                                                        motor_max_force;
    out_motor_frequency.span[i] = has_motor_frequency ? motor_frequency_values[i] :
                                                        motor_frequency;
    out_motor_damping.span[i] = has_motor_damping ? motor_damping_values[i] : motor_damping;
    out_motor_friction.span[i] = has_motor_friction ? motor_friction_values[i] : motor_friction;
    out_joint_id.span[i] = has_joint_id ? joint_id_values[i] : (joint_id_offset + i);
    out_joint_role.span[i] = has_joint_role ? joint_role_values[i] : joint_role;
    out_break_impulse.span[i] = has_break_impulse ? break_impulse_values[i] : break_impulse;
    out_break_distance.span[i] = has_break_distance ? break_distance_values[i] : break_distance;
    out_break_angle.span[i] = has_break_angle ? break_angle_values[i] : break_angle;
    out_disable_collision.span[i] = has_disable_collision ? disable_collision_values[i] :
                                                            disable_collision;
  }

  out_positions.finish();
  out_body_a.finish();
  out_body_b.finish();
  out_enabled.finish();
  out_type.finish();
  out_anchor_a.finish();
  out_anchor_b.finish();
  out_frame_a.finish();
  out_frame_b.finish();
  out_hinge_axis.finish();
  out_hinge_min.finish();
  out_hinge_max.finish();
  out_slider_min.finish();
  out_slider_max.finish();
  out_frequency.finish();
  out_damping.finish();
  out_motor_state.finish();
  out_motor_target.finish();
  out_motor_max_force.finish();
  out_motor_frequency.finish();
  out_motor_damping.finish();
  out_motor_friction.finish();
  out_joint_id.finish();
  out_joint_role.finish();
  out_break_impulse.finish();
  out_break_distance.finish();
  out_break_angle.finish();
  out_disable_collision.finish();

  if (skipped > 0) {
    params.error_message_add(
        NodeWarningType::Warning,
        std::to_string(skipped) +
            " joint point(s) were skipped because one of their bodies was not found in the Pieces "
            "input (check `body_a` / `body_b` against the `piece_id`s)");
  }

  GeometrySet result;
  result.replace_pointcloud(pointcloud);
  params.set_output("Constraints"_ustr, std::move(result));
}

static void node_register()
{
  static blender::bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeRBDJoint"_ustr);
  ntype.ui_name = "RBD Joint";
  ntype.ui_description = "Build a constraint between two rigid bodies from joint pivot points";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  ntype.default_width = bke::NodeWidth::_240;
  blender::bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rbd_joint_cc
