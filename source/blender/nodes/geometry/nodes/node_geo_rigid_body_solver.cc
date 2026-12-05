/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * Rigid body solver node, based on Jolt Physics.
 *
 * The node follows the declarative system design used by the XPBD solver: the whole
 * simulation state is carried by a single `World` bundle. Geometry sets with their tags,
 * constraint definitions and effector bundles (e.g. `Blender.Force` produced by the official
 * *Custom Force* asset) all live in that bundle, so effectors can be shared between the
 * cloth/hair and the rigid body systems.
 *
 * Two kinds of geometry sets are understood:
 *
 * - **Bodies from instances**: every instance is one rigid body. Its transform provides the
 *   body position and rotation, and the instanced geometry is used as convex hull collision
 *   shape. This is the form the *Voronoi Fracture* node produces.
 * - **Bodies from points**: every point of a point cloud is a sphere body, with the attributes
 *   `position`, `rotation`, `velocity`, `angular_velocity`, `mass` and `radius`.
 *
 * Bodies are identified by their `piece_id` attribute (falling back to the element index), which
 * is what constraints reference:
 *
 * - **Constraints from points**: a point cloud with the integer attributes `body_a` and `body_b`
 *   (piece ids) and an optional `enabled` boolean. Every point is one fixed (weld) constraint.
 */

#include <algorithm>
#include <optional>

#include "BKE_attribute.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_object.hh"
#include "BKE_pointcloud.hh"

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_quaternion_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_set.hh"
#include "BLI_string_utf8.h"

#include "GEO_rigid_body_solver.hh"

#include "NOD_bundle_type.hh"
#include "NOD_geo_tag_filter.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_list.hh"
#include "NOD_geometry_nodes_physics_bundles.hh"

#include "node_geometry_util.hh"

/* Temporary tracing for crash hunting; enabled with BLENDER_RBD_DEBUG=1. */
#include <cstdio>
#include <cstdlib>
static bool rbd_trace_enabled()
{
  static const bool enabled = std::getenv("BLENDER_RBD_DEBUG") != nullptr;
  return enabled;
}
#define RBD_TRACE(...) \
  do { \
    if (rbd_trace_enabled()) { \
      printf(__VA_ARGS__); \
      fflush(stdout); \
    } \
  } while (0)

namespace blender::nodes::node_geo_rigid_body_solver_cc {

using namespace blender::nodes::physics_bundles;
using namespace blender::geometry::rigid_body;

/**
 * Data reported back by the solver, stored in the world bundle at the "Solver Path".
 */
class RigidBodySolverDataBundle {
 public:
  static constexpr StringRefNull name = "Blender.RigidBodySolverData";
  static const FlatBundleTypePtr &get_bundle_type();
};

const FlatBundleTypePtr &RigidBodySolverDataBundle::get_bundle_type()
{
  static const FlatBundleTypePtr bundle_type = []() {
    FlatBundleTypeBuilder b(RigidBodySolverDataBundle::name);
    b.add<decl::Float>("residual_error"_ustr)
        .min(0.0f)
        .description("Average remaining relative error of the last solver step");
    b.add<decl::Int>("active_bodies"_ustr)
        .min(0)
        .description("Number of rigid bodies that were not sleeping in the last step");
    const FlatBundleTypePtr bundle_type = b.build();
    BundleTypeRegistry::register_type(bundle_type);
    return bundle_type;
  }();
  return bundle_type;
}

/**
 * The bundle type carried by the `World` socket. It collects everything the solver can
 * consume: the solver output data plus the bundles that are shared with the official
 * physics system (colliders, damping and force effectors).
 */
static NestedBundleTypePtr make_world_type()
{
  Vector<std::shared_ptr<const FlatBundleType>> types;
  types.append(RigidBodySolverDataBundle::get_bundle_type());
  types.append(MeshColliderBundle::get_bundle_type());
  types.append(BoxColliderBundle::get_bundle_type());
  types.append(DampingBundle::get_bundle_type());
  types.append(ForceBundle::get_bundle_type());

  /* Registered here so that assets can create them in the same node tree. */
  CustomGeometryEffector::get_bundle_type();
  CustomWorldEffector::get_bundle_type();

  NestedBundleTypePtr world_type = std::make_shared<const NestedBundleType>(
      "Blender.RigidBodySolverWorld", std::move(types));
  BundleTypeRegistry::register_type(world_type);
  return world_type;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  static NestedBundleTypePtr world_type = make_world_type();
  b.add_input<decl::Geometry>("Upstream"_ustr)
      .description(
          "Optional: the pieces *before* the simulation zone. The bodies that are marked as "
          "animated in Init Rigid Body take their pose from here, and the `active` flag is read "
          "from "
          "here as well: the zone state only reads its inputs on the first frame, so changes to "
          "those flags would otherwise never reach the solver. This input has to come from inside "
          "the simulation zone");
  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(world_type)
      .evaluated_geometry_field()
      .structure_type(StructureType::Single)
      .description("Rigid body world state that is updated by the solver");
  b.add_output<decl::Bundle>("World"_ustr).pass_through_input_index(0).align_with_previous();
  b.add_input<decl::Float>("Delta Time"_ustr)
      .min(0)
      .default_value(1 / 60.0f)
      .subtype(PROP_TIME_ABSOLUTE);

  b.add_input<decl::String>("Filter"_ustr)
      .optional_label()
      .description("Filters the geometry sets to process based on their tags");

  b.add_input<decl::Matrix>("Simulation to World"_ustr);

  {
    auto &solver_panel = b.add_panel("Solver"_ustr).default_closed(true);
    solver_panel.add_input<decl::Int>("Substeps"_ustr).default_value(1).min(1);
    solver_panel.add_input<decl::Int>("Constraint Iterations"_ustr).default_value(10).min(1);

    solver_panel.add_input<decl::Bool>("Speed Limit"_ustr)
        .default_value(false)
        .description(
            "Clamp how fast a body may move. Off: no limit, so a fast projectile keeps its speed "
            "(Jolt's internal 500 m/s safety ceiling stays). On: bodies are clamped to Max Speed, "
            "which keeps the penetration recovery of a dense pile from launching small fragments");
    solver_panel.add_input<decl::Float>("Max Speed"_ustr)
        .default_value(50.0f)
        .min(0.0f)
        .subtype(PROP_VELOCITY)
        .description(
            "Speed ceiling in m/s, used when Speed Limit is on (the angular speed is "
            "limited to 0.6 times this)");
    solver_panel.add_input<decl::Float>("Velocity Transfer"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .description(
            "How much of the animation velocity a body keeps when it is switched from animated "
            "(kinematic) to simulated. 0 starts the ragdoll at rest, 1 keeps the full motion");
    solver_panel.add_input<decl::Float>("Max Transfer Speed"_ustr)
        .default_value(50.0f)
        .min(0.0f)
        .subtype(PROP_VELOCITY)
        .description("Upper bound for the animation-derived linear velocity (m/s); 0 disables it");
    solver_panel.add_input<decl::Float>("Max Transfer Angular"_ustr)
        .default_value(30.0f)
        .min(0.0f)
        .subtype(PROP_VELOCITY)
        .description(
            "Upper bound for the animation-derived angular velocity (rad/s); 0 disables it");
    solver_panel.add_input<decl::Int>("Threads"_ustr)
        .default_value(1)
        .description(
            "Threads the solver may use (0 = all available cores). The contact graph is solved in "
            "parallel, which is the largest speedup for big piles (about 2x on 8 cores), but the "
            "result then depends on the thread scheduling and a marginal pile can behave "
            "differently, so 1 thread (fully reproducible) is the default");
    solver_panel.add_input<decl::Bool>("Allow Sleeping"_ustr)
        .default_value(true)
        .description(
            "Let resting bodies go to sleep. A sleeping pile costs almost nothing, which matters "
            "a "
            "lot for thousands of fragments; the bodies wake up when something touches them");
    solver_panel.add_input<decl::Bool>("Wake All"_ustr)
        .default_value(false)
        .description("Keep every body awake, e.g. while placing the scene");
    solver_panel.add_input<decl::Float>("Sleep Threshold"_ustr)
        .default_value(0.03f)
        .min(0.0f)
        .subtype(PROP_VELOCITY)
        .description(
            "Point velocity below which a body may fall asleep, in m/s. Raise it to let a slowly "
            "creeping pile settle (and cost nothing), lower it when a nearly stopped pile still "
            "has "
            "to keep sliding");
    solver_panel.add_input<decl::Float>("Time Before Sleep"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .subtype(PROP_TIME)
        .description(
            "How long a body has to stay below the sleep threshold before it sleeps, in seconds");
    solver_panel.add_input<decl::Bool>("Ignore Initial Overlap"_ustr)
        .default_value(true)
        .description(
            "Take body pairs that already interpenetrate when the world is built out of "
            "collision. "
            "Without this the contact solver pushes them apart with a huge impulse on the first "
            "frame, which looks like the pile exploding on its own");
    solver_panel.add_input<decl::Bool>("Sweep Colliders"_ustr)
        .default_value(true)
        .description(
            "Sweep a collider that moved between frames through the substeps. The collider "
            "geometry "
            "is sampled once per frame, so without this a fast moving collider jumps past the "
            "bodies and never collides with them");
    solver_panel.add_input<decl::Bool>("Wake On Break"_ustr)
        .default_value(true)
        .description(
            "Wake both bodies when a constraint breaks. Off means a sleeping body stays asleep "
            "even "
            "when its glue lets go, which is only useful for debugging");
    solver_panel.add_input<decl::Bool>("Warm Start"_ustr)
        .default_value(true)
        .description(
            "Keep the physics world alive between frames so Jolt can reuse contacts and "
            "constraint "
            "impulses. The world is rebuilt whenever the structure or the incoming state changes");
    solver_panel.add_input<decl::Bool>("Glued Pieces Collide"_ustr)
        .default_value(false)
        .description(
            "Let glued pieces collide with each other. Off by default: the cut faces of two glued "
            "fragments touch, so the contact solver would push them apart while the glue pulls "
            "them back");
    solver_panel.add_input<decl::Bool>("Rebase Joints"_ustr)
        .default_value(true)
        .description(
            "When a body switches from animated to simulated, re-express its angular joints in "
            "the "
            "pose it has at the switch (instead of the pose the joints were authored in), so a "
            "ragdoll captured mid-animation does not snap back when the animation is turned off");
    solver_panel.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .description("Gravity used for this solver step");
    solver_panel.add_input<decl::String>("Solver Path"_ustr)
        .default_value("")
        .description("Optional output path in the world bundle for solver data");
  }
}

/** Collect the tags attached to a geometry set through its geometry bundle. */
static Set<std::string> get_geometry_tags(const GeometrySet &geometry)
{
  Set<std::string> tags;
  if (!geometry.has_bundle()) {
    return tags;
  }
  const Bundle &bundle = *geometry.bundle();
  const std::optional<GListPtr> tags_list_ptr = bundle.lookup_path<GListPtr>("tags");
  if (!tags_list_ptr || !*tags_list_ptr) {
    return tags;
  }
  const GList &tags_list = **tags_list_ptr;
  if (!tags_list.cpp_type().is<std::string>()) {
    return tags;
  }
  tags_list.typed<std::string>().foreach([&](const std::string &tag) { tags.add(tag); });
  return tags;
}

/* -------------------------------------------------------------------- */
/** \name Bodies from point clouds
 * \{ */

static Array<BodyState> read_point_body_states(const PointCloud &pointcloud)
{
  const bke::AttributeAccessor attributes = pointcloud.attributes();
  const VArray<float3> positions =
      attributes.lookup_or_default<float3>("position", AttrDomain::Point, float3(0.0f)).varray;
  const VArray<math::Quaternion> rotations = attributes
                                                 .lookup_or_default<math::Quaternion>(
                                                     "rotation",
                                                     AttrDomain::Point,
                                                     math::Quaternion::identity())
                                                 .varray;
  const VArray<float3> linear_velocities =
      attributes.lookup_or_default<float3>("velocity", AttrDomain::Point, float3(0.0f)).varray;
  const VArray<float3> angular_velocities =
      attributes.lookup_or_default<float3>("angular_velocity", AttrDomain::Point, float3(0.0f))
          .varray;
  const VArray<float3> external_forces = attributes
                                             .lookup_or_default<float3>(
                                                 "external_force", AttrDomain::Point, float3(0.0f))
                                             .varray;
  const VArray<float3> external_torques =
      attributes.lookup_or_default<float3>("external_torque", AttrDomain::Point, float3(0.0f))
          .varray;
  const VArray<float> radii =
      attributes.lookup_or_default<float>("radius", AttrDomain::Point, 0.1f).varray;
  const VArray<float> masses =
      attributes.lookup_or_default<float>("mass", AttrDomain::Point, 1.0f).varray;
  const VArray<float> linear_dampings =
      attributes.lookup_or_default<float>("linear_damping", AttrDomain::Point, 0.05f).varray;
  const VArray<float> angular_dampings =
      attributes.lookup_or_default<float>("angular_damping", AttrDomain::Point, 0.05f).varray;
  const VArray<float> frictions =
      attributes.lookup_or_default<float>("friction", AttrDomain::Point, 0.6f).varray;
  const VArray<float> restitutions =
      attributes.lookup_or_default<float>("restitution", AttrDomain::Point, 0.0f).varray;

  Array<BodyState> states(pointcloud.totpoint);
  for (const int i : states.index_range()) {
    BodyState &state = states[i];
    state.position = positions[i];
    state.rotation = rotations[i];
    state.linear_velocity = linear_velocities[i];
    state.angular_velocity = angular_velocities[i];
    state.external_force = external_forces[i];
    state.external_torque = external_torques[i];
    state.radius = radii[i];
    state.mass = masses[i];
    state.linear_damping = linear_dampings[i];
    state.angular_damping = angular_dampings[i];
    state.friction = frictions[i];
    state.restitution = restitutions[i];
  }
  return states;
}

static void write_point_body_states(PointCloud &pointcloud, Span<BodyState> states)
{
  bke::MutableAttributeAccessor attributes = pointcloud.attributes_for_write();
  bke::SpanAttributeWriter<float3> positions = attributes.lookup_or_add_for_write_span<float3>(
      "position", AttrDomain::Point);
  bke::SpanAttributeWriter<math::Quaternion> rotations =
      attributes.lookup_or_add_for_write_span<math::Quaternion>("rotation", AttrDomain::Point);
  bke::SpanAttributeWriter<float3> linear_velocities =
      attributes.lookup_or_add_for_write_span<float3>("velocity", AttrDomain::Point);
  bke::SpanAttributeWriter<float3> angular_velocities =
      attributes.lookup_or_add_for_write_span<float3>("angular_velocity", AttrDomain::Point);
  /* The flag is written back too: next frame it is the *previous* state of the body, which is how
   * the solver tells "this body was animated last frame" from "it has always been simulated". */
  bke::SpanAttributeWriter<bool> animated = attributes.lookup_or_add_for_write_span<bool>(
      "animated", AttrDomain::Point);

  for (const int i : states.index_range()) {
    const BodyState &state = states[i];
    positions.span[i] = state.position;
    rotations.span[i] = state.rotation;
    linear_velocities.span[i] = state.linear_velocity;
    angular_velocities.span[i] = state.angular_velocity;
    animated.span[i] = state.animated;
  }

  positions.finish();
  rotations.finish();
  linear_velocities.finish();
  angular_velocities.finish();
  animated.finish();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Bodies from instances
 * \{ */

static Array<BodyState> read_instance_body_states(const bke::Instances &instances)
{
  const int count = instances.instances_num();
  const bke::AttributeAccessor attributes = instances.attributes();
  const VArray<float3> linear_velocities =
      attributes.lookup_or_default<float3>("velocity", AttrDomain::Instance, float3(0.0f)).varray;
  const VArray<float3> angular_velocities =
      attributes.lookup_or_default<float3>("angular_velocity", AttrDomain::Instance, float3(0.0f))
          .varray;
  const VArray<float3> external_forces =
      attributes.lookup_or_default<float3>("external_force", AttrDomain::Instance, float3(0.0f))
          .varray;
  const VArray<float3> external_torques =
      attributes.lookup_or_default<float3>("external_torque", AttrDomain::Instance, float3(0.0f))
          .varray;
  const VArray<float> radii =
      attributes.lookup_or_default<float>("radius", AttrDomain::Instance, 0.1f).varray;
  const VArray<float> masses =
      attributes.lookup_or_default<float>("mass", AttrDomain::Instance, 1.0f).varray;
  const VArray<float> linear_dampings =
      attributes.lookup_or_default<float>("linear_damping", AttrDomain::Instance, 0.05f).varray;
  const VArray<float> angular_dampings =
      attributes.lookup_or_default<float>("angular_damping", AttrDomain::Instance, 0.05f).varray;
  const VArray<float> frictions =
      attributes.lookup_or_default<float>("friction", AttrDomain::Instance, 0.6f).varray;
  const VArray<float> restitutions =
      attributes.lookup_or_default<float>("restitution", AttrDomain::Instance, 0.0f).varray;
  const VArray<bool> animateds =
      attributes.lookup_or_default<bool>("animated", AttrDomain::Instance, false).varray;
  const VArray<bool> actives =
      attributes.lookup_or_default<bool>("active", AttrDomain::Instance, true).varray;

  Array<BodyState> states(count);
  const Span<float4x4> transforms = instances.transforms();
  for (const int i : states.index_range()) {
    BodyState &state = states[i];
    state.position = transforms[i].location();
    state.animated = animateds[i];
    state.rotation = math::to_quaternion(transforms[i]);
    state.linear_velocity = linear_velocities[i];
    state.angular_velocity = angular_velocities[i];
    state.external_force = external_forces[i];
    state.external_torque = external_torques[i];
    state.radius = radii[i];
    state.mass = masses[i];
    state.linear_damping = linear_dampings[i];
    state.angular_damping = angular_dampings[i];
    state.friction = frictions[i];
    state.restitution = restitutions[i];
    state.animated = animateds[i];
    state.active = actives[i];
  }
  return states;
}

static void write_instance_body_states(bke::Instances &instances, Span<BodyState> states)
{
  MutableSpan<float4x4> transforms = instances.transforms_for_write();
  for (const int i : states.index_range()) {
    transforms[i] = math::from_loc_rot_scale<float4x4>(
        states[i].position, states[i].rotation, float3(1.0f));
  }

  bke::MutableAttributeAccessor attributes = instances.attributes_for_write();
  bke::SpanAttributeWriter<float3> linear_velocities =
      attributes.lookup_or_add_for_write_span<float3>("velocity", AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> angular_velocities =
      attributes.lookup_or_add_for_write_span<float3>("angular_velocity", AttrDomain::Instance);
  bke::SpanAttributeWriter<bool> sleeping = attributes.lookup_or_add_for_write_span<bool>(
      "sleeping", AttrDomain::Instance);
  /* Keep the animated flag in the state: it is compared with the live flag next frame to detect
   * the switch from animation to simulation (and only then re-base the joints and copy the switch
   * pose). */
  bke::SpanAttributeWriter<bool> animated = attributes.lookup_or_add_for_write_span<bool>(
      "animated", AttrDomain::Instance);
  for (const int i : states.index_range()) {
    linear_velocities.span[i] = states[i].linear_velocity;
    angular_velocities.span[i] = states[i].angular_velocity;
    sleeping.span[i] = states[i].sleeping;
    animated.span[i] = states[i].animated;
  }
  linear_velocities.finish();
  angular_velocities.finish();
  sleeping.finish();
  animated.finish();
}

/**
 * Derive collision shapes from instances: one instance per body, the instance geometry is used
 * as convex hull (in instance local space, which matches the body transform space).
 */
static void collect_body_shapes(const GeometrySet &geometry,
                                const int body_num,
                                Vector<BodyShape> &r_shapes,
                                Vector<float3> &r_points)
{
  r_shapes.resize(body_num);
  if (!geometry.has_instances()) {
    return;
  }
  const bke::Instances *instances = geometry.get_instances();
  if (!instances || instances->instances_num() != body_num) {
    return;
  }
  const Span<int> reference_handles = instances->reference_handles();
  if (reference_handles.size() != body_num) {
    return;
  }
  const bke::AttributeAccessor attributes = instances->attributes();
  const VArray<int> shape_types =
      attributes.lookup_or_default<int>("shape", AttrDomain::Instance, 0).varray;
  const VArray<float> capsule_half_heights =
      attributes.lookup_or_default<float>("shape_half_height", AttrDomain::Instance, 0.0f).varray;
  const VArray<float> capsule_radii =
      attributes.lookup_or_default<float>("shape_radius", AttrDomain::Instance, 0.05f).varray;
  const VArray<float3> capsule_offsets =
      attributes.lookup_or_default<float3>("shape_offset", AttrDomain::Instance, float3(0.0f))
          .varray;
  const VArray<float3> box_half_extents =
      attributes.lookup_or_default<float3>("shape_half_extents",
                                           AttrDomain::Instance,
                                           float3(0.1f))
          .varray;
  /* Written by `Voronoi Fracture` in shell mode: the pieces are open surfaces, so the collision
   * shape gets this thickness (0 = not a shell piece). */
  const VArray<float> shell_thicknesses =
      attributes.lookup_or_default<float>("shell_thickness", AttrDomain::Instance, 0.0f).varray;
  for (const int i : IndexRange(body_num)) {
    if (shape_types[i] == 1) {
      /* Capsule (ragdoll bones). The instance geometry is only for display, the collision shape
       * comes from these attributes, so no mesh is needed here. */
      BodyShape &shape = r_shapes[i];
      shape.type = ShapeType::Capsule;
      shape.capsule_half_height = std::max(capsule_half_heights[i], 0.0f);
      shape.capsule_radius = std::max(capsule_radii[i], 1.0e-3f);
      shape.local_offset = capsule_offsets[i];
      continue;
    }
    if (shape_types[i] == 2) {
      /* Cylinder (wheels). The local Y axis is the axle, matching the instance display mesh. */
      BodyShape &shape = r_shapes[i];
      shape.type = ShapeType::Cylinder;
      shape.cylinder_half_height = std::max(capsule_half_heights[i], 0.0f);
      shape.cylinder_radius = std::max(capsule_radii[i], 1.0e-3f);
      shape.local_offset = capsule_offsets[i];
      continue;
    }
    if (shape_types[i] == 3) {
      /* Explicit box. The display mesh can be a simple cube for every body; the collision shape
       * comes from `shape_half_extents` (chassis, carriers, small mechanism parts). */
      BodyShape &shape = r_shapes[i];
      shape.type = ShapeType::Box;
      shape.half_extents = math::max(box_half_extents[i], float3(1.0e-3f));
      shape.local_offset = capsule_offsets[i];
      continue;
    }
    const int reference_i = reference_handles[i];
    const Span<bke::InstanceReference> references = instances->references();
    if (reference_i < 0 || reference_i >= references.size()) {
      continue;
    }
    const bke::InstanceReference &reference = references[reference_i];
    if (reference.type() != bke::InstanceReference::Type::GeometrySet) {
      continue;
    }
    const Mesh *mesh = reference.geometry_set().get_mesh();
    if (!mesh) {
      continue;
    }
    const Span<float3> verts = mesh->vert_positions();
    if (verts.size() < 4) {
      continue;
    }
    /* Only the vertices that a face actually uses. A mesh can carry loose vertices (a fracture used
     * to leave them behind, and imported meshes often do), and they would blow up the collision hull
     * far beyond the piece. */
    const Span<int> corner_verts = mesh->corner_verts();
    Array<bool> vert_used(verts.size(), false);
    for (const int corner_vert : corner_verts) {
      vert_used[corner_vert] = true;
    }
    Vector<int> used_verts;
    for (const int v : verts.index_range()) {
      if (vert_used[v]) {
        used_verts.append(v);
      }
    }
    if (used_verts.size() < 4) {
      continue;
    }
    BodyShape &shape = r_shapes[i];
    shape.type = ShapeType::ConvexHull;
    shape.points_start = int(r_points.size());

    /* Average surface normal, how far the piece bends away from it and how well the face normals
     * agree (the length of the area weighted normal divided by the total triangle area). A single
     * sided patch scores 1, two opposite sheets (the top and the bottom of a thin wall falling into
     * the same cell) cancel out to ~0. */
    float3 normal_accum(0.0f);
    float area_accum = 0.0f;
    for (const int3 &tri : mesh->corner_tris()) {
      const float3 &a = verts[corner_verts[tri.x]];
      const float3 &b = verts[corner_verts[tri.y]];
      const float3 &c = verts[corner_verts[tri.z]];
      const float3 cross = math::cross(b - a, c - a);
      normal_accum += cross;
      area_accum += math::length(cross);
    }
    float deviation = 0.0f;
    float strength = 0.0f;
    float3 normal(0.0f);
    if (area_accum > 0.0f && math::length_squared(normal_accum) > 0.0f) {
      normal = math::normalize(normal_accum);
      float3 center(0.0f);
      for (const int v : used_verts) {
        center += verts[v];
      }
      center /= float(used_verts.size());
      for (const int v : used_verts) {
        deviation = std::max(deviation, std::abs(math::dot(verts[v] - center, normal)));
      }
      strength = math::length(normal_accum) / area_accum;
    }

    /* A sheet (a single quad, a wall without thickness, a piece of a `Voronoi Fracture` in *shell
     * mode*) has no collision thickness of its own: its hull is a surface, which is far too thin to
     * be hit reliably (and a sheet whose normal is not axis aligned even used to fall back to a
     * zero thickness hull that tunnels through everything). Give it `Shell Thickness` by extruding
     * the piece along its own surface normal: the hull of the two point sets is a prism with the
     * piece's outline as cross section. Neighbouring coplanar pieces have disjoint outlines, so
     * their prisms only touch along the shared edge.
     * The extrusion is symmetric (half the thickness on each side of the sheet), because the winding
     * of an open piece is not dependable: `Voronoi Fracture` recalculates the face normals per piece,
     * and a one sided prism then ends up on the wrong side for some pieces (measured: an
     * axis aligned shell dropped through the floor instead of landing).
     * A piece that already has thickness of its own (a solid cell, the top *and* the bottom sheet of
     * a thin wall falling into the same cell, a strongly curved patch) keeps the plain hull:
     * extruding it would inflate it into its neighbours. */
    const float thickness = std::max(shell_thicknesses[i], 0.005f);
    const bool is_sheet = strength >= 0.98f && deviation <= 0.25f * thickness;
    if (is_sheet) {
      /* Both sides: the prism is centred on the visual sheet. */
      const float3 offset = normal * (0.5f * thickness);
      for (const int v : used_verts) {
        r_points.append(verts[v] - offset);
        r_points.append(verts[v] + offset);
      }
      if (std::getenv("BLENDER_RBD_DEBUG") != nullptr) {
        printf("RBD_DEBUG sheet body (%d points, deviation %.4f m), extruded to %.3f m\n",
               int(used_verts.size()),
               double(deviation),
               double(thickness));
      }
    }
    else {
      for (const int v : used_verts) {
        r_points.append(verts[v]);
      }
    }
    shape.points_count = int(r_points.size()) - shape.points_start;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Constraints
 * \{ */

/** A constraint as stored in the attributes, referencing bodies by `piece_id`. */
struct RawConstraint {
  int body_a = -1;
  int body_b = -1;
  bool enabled = true;
  bool has_anchors = false;
  float3 anchor_a = float3(0.0f);
  float3 anchor_b = float3(0.0f);
  float break_impulse = 0.0f;
  float break_distance = 0.0f;
  float break_angle = 0.0f;
  /** 0 = fixed (weld), 1 = soft, 2 = swing-twist, 3 = hinge, 4 = cone, 5 = distance. */
  int type = 0;
  float frequency = 5.0f;
  float damping = 0.5f;
  /** Angular joint frames (body local) and limits; only used by type >= 2. */
  bool has_frames = false;
  math::Quaternion frame_a = math::Quaternion::identity();
  math::Quaternion frame_b = math::Quaternion::identity();
  float swing_limit = 0.0f;
  float twist_limit = 0.0f;
  float hinge_min = -float(M_PI);
  float hinge_max = float(M_PI);
  float3 hinge_axis = float3(1.0f, 0.0f, 0.0f);
  float distance_min = 0.0f;
  float distance_max = 0.0f;
  /** Slider (type 6) travel, 0/0 = no end stops. */
  float slider_min = 0.0f;
  float slider_max = 0.0f;
  /** Runtime motor settings (applied to the live constraint, not part of the world signature). */
  int motor_state = 0;
  float motor_target = 0.0f;
  float motor_max_force = 0.0f;
  float motor_frequency = 2.0f;
  float motor_damping = 1.0f;
  float motor_friction = 0.0f;
  /** Stable id of the joint point, for matching live `Joint Controls`. */
  int joint_id = -1;
  bool disable_collision = true;
  /** 0 = disable on break, 1 = replace with a soft constraint. */
  int fallback = 0;
  /** Seconds of stable deformation before the rest pose is re-baselined (0 = off). */
  float harden_time = 0.0f;
  /** Time the constraint has already been deformed, persisted across world rebuilds. */
  float harden_accum = 0.0f;
  /** Where the constraint comes from, so a broken state can be written back to it. */
  std::string source_path;
  int source_point = -1;
};

/** Returns true if the point cloud describes constraints rather than bodies. */
static bool is_constraint_cloud(const PointCloud &pointcloud)
{
  const bke::AttributeAccessor attributes = pointcloud.attributes();
  return attributes.contains("body_a") && attributes.contains("body_b");
}

/**
 * A force on one body, read from a point cloud that has one point per body and references the body
 * with `piece_id`. This is what the official force assets (`Blender.Force` bundles evaluated by
 * `Evaluate Forces`) fill in: they store into the point domain, so the rigid bodies get their
 * forces through a point cloud instead of through the instance domain.
 */
struct RawBodyForce {
  int piece_id = -1;
  float3 force = float3(0.0f);
  float3 torque = float3(0.0f);
  std::string source_path;
  int source_point = -1;
};

/** Returns true if the point cloud carries per-body forces (as opposed to being a body set). */
static bool is_body_force_cloud(const PointCloud &pointcloud)
{
  const bke::AttributeAccessor attributes = pointcloud.attributes();
  if (!attributes.contains("piece_id")) {
    return false;
  }
  return attributes.contains("external_force") || attributes.contains("external_torque");
}

static void read_body_forces(const PointCloud &pointcloud,
                             const StringRef path,
                             Vector<RawBodyForce> &r_forces)
{
  const bke::AttributeAccessor attributes = pointcloud.attributes();
  const bool has_force = attributes.contains("external_force");
  const bool has_torque = attributes.contains("external_torque");
  if (!has_force && !has_torque) {
    return;
  }
  const VArray<int> piece_ids =
      attributes.lookup_or_default<int>("piece_id", AttrDomain::Point, -1).varray;
  const VArray<float3> forces = attributes
                                    .lookup_or_default<float3>(
                                        "external_force", AttrDomain::Point, float3(0.0f))
                                    .varray;
  const VArray<float3> torques = attributes
                                     .lookup_or_default<float3>(
                                         "external_torque", AttrDomain::Point, float3(0.0f))
                                     .varray;

  for (const int i : IndexRange(pointcloud.totpoint)) {
    if (piece_ids[i] < 0) {
      continue;
    }
    RawBodyForce body_force;
    body_force.piece_id = piece_ids[i];
    body_force.force = has_force ? forces[i] : float3(0.0f);
    body_force.torque = has_torque ? torques[i] : float3(0.0f);
    body_force.source_path = path;
    body_force.source_point = i;
    r_forces.append(body_force);
  }
}

static Vector<RawConstraint> read_constraints(const PointCloud &pointcloud, const StringRef path)
{
  Vector<RawConstraint> constraints;
  const bke::AttributeAccessor attributes = pointcloud.attributes();
  const VArray<int> body_a =
      attributes.lookup_or_default<int>("body_a", AttrDomain::Point, -1).varray;
  const VArray<int> body_b =
      attributes.lookup_or_default<int>("body_b", AttrDomain::Point, -1).varray;
  const VArray<bool> enabled =
      attributes.lookup_or_default<bool>("enabled", AttrDomain::Point, true).varray;
  const bool has_anchors = attributes.contains("anchor_a") && attributes.contains("anchor_b");
  const VArray<float3> anchor_a =
      attributes.lookup_or_default<float3>("anchor_a", AttrDomain::Point, float3(0.0f)).varray;
  const VArray<float3> anchor_b =
      attributes.lookup_or_default<float3>("anchor_b", AttrDomain::Point, float3(0.0f)).varray;
  const VArray<float> break_impulse =
      attributes.lookup_or_default<float>("break_impulse", AttrDomain::Point, 0.0f).varray;
  const VArray<float> break_distance =
      attributes.lookup_or_default<float>("break_distance", AttrDomain::Point, 0.0f).varray;
  const VArray<float> break_angle =
      attributes.lookup_or_default<float>("break_angle", AttrDomain::Point, 0.0f).varray;
  const VArray<int> types = attributes.lookup_or_default<int>("type", AttrDomain::Point, 0).varray;
  const VArray<float> frequencies =
      attributes.lookup_or_default<float>("frequency", AttrDomain::Point, 5.0f).varray;
  const VArray<float> dampings =
      attributes.lookup_or_default<float>("damping", AttrDomain::Point, 0.5f).varray;
  const VArray<int> fallbacks =
      attributes.lookup_or_default<int>("fallback", AttrDomain::Point, 0).varray;
  const VArray<float> harden_times =
      attributes.lookup_or_default<float>("harden_time", AttrDomain::Point, 0.0f).varray;
  const VArray<float> harden_accums =
      attributes.lookup_or_default<float>("harden_accum", AttrDomain::Point, 0.0f).varray;
  const bool has_frames = attributes.contains("frame_a") && attributes.contains("frame_b");
  const VArray<math::Quaternion> frame_a = attributes
                                               .lookup_or_default<math::Quaternion>(
                                                   "frame_a",
                                                   AttrDomain::Point,
                                                   math::Quaternion::identity())
                                               .varray;
  const VArray<math::Quaternion> frame_b = attributes
                                               .lookup_or_default<math::Quaternion>(
                                                   "frame_b",
                                                   AttrDomain::Point,
                                                   math::Quaternion::identity())
                                               .varray;
  const VArray<float> swing_limits =
      attributes.lookup_or_default<float>("swing_limit", AttrDomain::Point, 0.0f).varray;
  const VArray<float> twist_limits =
      attributes.lookup_or_default<float>("twist_limit", AttrDomain::Point, 0.0f).varray;
  const VArray<float> hinge_mins =
      attributes.lookup_or_default<float>("hinge_min", AttrDomain::Point, -float(M_PI)).varray;
  const VArray<float> hinge_maxs =
      attributes.lookup_or_default<float>("hinge_max", AttrDomain::Point, float(M_PI)).varray;
  const VArray<float3> hinge_axes = attributes
                                        .lookup_or_default<float3>("hinge_axis",
                                                                   AttrDomain::Point,
                                                                   float3(1.0f, 0.0f, 0.0f))
                                        .varray;
  const VArray<float> distance_mins =
      attributes.lookup_or_default<float>("distance_min", AttrDomain::Point, 0.0f).varray;
  const VArray<float> distance_maxs =
      attributes.lookup_or_default<float>("distance_max", AttrDomain::Point, 0.0f).varray;
  const VArray<float> slider_mins =
      attributes.lookup_or_default<float>("slider_min", AttrDomain::Point, 0.0f).varray;
  const VArray<float> slider_maxs =
      attributes.lookup_or_default<float>("slider_max", AttrDomain::Point, 0.0f).varray;
  const VArray<int> motor_states =
      attributes.lookup_or_default<int>("motor_state", AttrDomain::Point, 0).varray;
  const VArray<float> motor_targets =
      attributes.lookup_or_default<float>("motor_target", AttrDomain::Point, 0.0f).varray;
  const VArray<float> motor_max_forces =
      attributes.lookup_or_default<float>("motor_max_force", AttrDomain::Point, 0.0f).varray;
  const VArray<float> motor_frequencies =
      attributes.lookup_or_default<float>("motor_frequency", AttrDomain::Point, 2.0f).varray;
  const VArray<float> motor_dampings =
      attributes.lookup_or_default<float>("motor_damping", AttrDomain::Point, 1.0f).varray;
  const VArray<float> motor_frictions =
      attributes.lookup_or_default<float>("motor_friction", AttrDomain::Point, 0.0f).varray;
  const VArray<int> joint_ids =
      attributes.lookup_or_default<int>("joint_id", AttrDomain::Point, -1).varray;
  const VArray<bool> disable_collisions =
      attributes.lookup_or_default<bool>("disable_collision", AttrDomain::Point, true).varray;

  for (const int i : IndexRange(pointcloud.totpoint)) {
    if (body_a[i] < 0 || body_b[i] < 0) {
      continue;
    }
    RawConstraint constraint;
    constraint.body_a = body_a[i];
    constraint.body_b = body_b[i];
    constraint.enabled = enabled[i];
    constraint.has_anchors = has_anchors;
    constraint.anchor_a = anchor_a[i];
    constraint.anchor_b = anchor_b[i];
    constraint.break_impulse = break_impulse[i];
    constraint.break_distance = break_distance[i];
    constraint.break_angle = break_angle[i];
    constraint.type = types[i];
    constraint.frequency = frequencies[i];
    constraint.damping = dampings[i];
    constraint.fallback = fallbacks[i];
    constraint.harden_time = harden_times[i];
    constraint.harden_accum = harden_accums[i];
    constraint.has_frames = has_frames;
    constraint.frame_a = frame_a[i];
    constraint.frame_b = frame_b[i];
    constraint.swing_limit = swing_limits[i];
    constraint.twist_limit = twist_limits[i];
    constraint.hinge_min = hinge_mins[i];
    constraint.hinge_max = hinge_maxs[i];
    constraint.hinge_axis = hinge_axes[i];
    constraint.distance_min = distance_mins[i];
    constraint.distance_max = distance_maxs[i];
    constraint.slider_min = slider_mins[i];
    constraint.slider_max = slider_maxs[i];
    constraint.motor_state = motor_states[i];
    constraint.motor_target = motor_targets[i];
    constraint.motor_max_force = motor_max_forces[i];
    constraint.motor_frequency = motor_frequencies[i];
    constraint.motor_damping = motor_dampings[i];
    constraint.motor_friction = motor_frictions[i];
    constraint.joint_id = joint_ids[i];
    constraint.disable_collision = disable_collisions[i];
    constraint.source_path = path;
    constraint.source_point = i;
    constraints.append(constraint);
  }
  return constraints;
}

/**
 * One entry of the live `Joint Controls` geometry. Only the fields that exist in that geometry
 * override the values authored on the constraint cloud, so a controller can, for example, only
 * write `motor_target` and leave the motor mode and force limits to the joint node.
 */
struct RawJointControl {
  int joint_id = -1;
  int piece_id = -1;
  bool has_motor_state = false;
  int motor_state = 0;
  bool has_motor_target = false;
  float motor_target = 0.0f;
  bool has_motor_max_force = false;
  float motor_max_force = 0.0f;
  bool has_motor_frequency = false;
  float motor_frequency = 2.0f;
  bool has_motor_damping = false;
  float motor_damping = 1.0f;
  bool has_motor_friction = false;
  float motor_friction = 0.0f;
};

/** Read the live `Joint Controls` geometry (point cloud or mesh vertices). */
static void read_joint_controls(const GeometrySet &geometry, Vector<RawJointControl> &r_controls)
{
  std::optional<bke::AttributeAccessor> attributes_holder;
  int count = 0;
  if (const PointCloud *pointcloud = geometry.get_pointcloud()) {
    attributes_holder.emplace(pointcloud->attributes());
    count = pointcloud->totpoint;
  }
  else if (const Mesh *mesh = geometry.get_mesh()) {
    attributes_holder.emplace(mesh->attributes());
    count = mesh->verts_num;
  }
  if (!attributes_holder.has_value() || count == 0) {
    return;
  }
  const bke::AttributeAccessor &attributes = *attributes_holder;
  const bool has_state = attributes.contains("motor_state");
  const bool has_target = attributes.contains("motor_target");
  const bool has_max_force = attributes.contains("motor_max_force");
  const bool has_frequency = attributes.contains("motor_frequency");
  const bool has_damping = attributes.contains("motor_damping");
  const bool has_friction = attributes.contains("motor_friction");
  const VArray<int> joint_ids =
      attributes.lookup_or_default<int>("joint_id", AttrDomain::Point, -1).varray;
  const VArray<int> piece_ids =
      attributes.lookup_or_default<int>("piece_id", AttrDomain::Point, -1).varray;
  const VArray<int> states = attributes.lookup_or_default<int>("motor_state", AttrDomain::Point, 0)
                                 .varray;
  const VArray<float> targets =
      attributes.lookup_or_default<float>("motor_target", AttrDomain::Point, 0.0f).varray;
  const VArray<float> max_forces =
      attributes.lookup_or_default<float>("motor_max_force", AttrDomain::Point, 0.0f).varray;
  const VArray<float> frequencies =
      attributes.lookup_or_default<float>("motor_frequency", AttrDomain::Point, 2.0f).varray;
  const VArray<float> dampings =
      attributes.lookup_or_default<float>("motor_damping", AttrDomain::Point, 1.0f).varray;
  const VArray<float> frictions =
      attributes.lookup_or_default<float>("motor_friction", AttrDomain::Point, 0.0f).varray;
  for (const int i : IndexRange(count)) {
    RawJointControl joint_control;
    joint_control.joint_id = joint_ids[i];
    joint_control.piece_id = piece_ids[i];
    if (has_state) {
      joint_control.has_motor_state = true;
      joint_control.motor_state = states[i];
    }
    if (has_target) {
      joint_control.has_motor_target = true;
      joint_control.motor_target = targets[i];
    }
    if (has_max_force) {
      joint_control.has_motor_max_force = true;
      joint_control.motor_max_force = max_forces[i];
    }
    if (has_frequency) {
      joint_control.has_motor_frequency = true;
      joint_control.motor_frequency = frequencies[i];
    }
    if (has_damping) {
      joint_control.has_motor_damping = true;
      joint_control.motor_damping = dampings[i];
    }
    if (has_friction) {
      joint_control.has_motor_friction = true;
      joint_control.motor_friction = frictions[i];
    }
    r_controls.append(joint_control);
  }
}

/**
 * Overlay the live joint_control values onto the constraints. Matching is by `joint_id` when the joint_control
 * has one, by `piece_id` (either body of the joint) otherwise, and by index as the last resort.
 */
static void apply_joint_controls(Vector<RawConstraint> &r_constraints,
                                 Span<const RawJointControl> controls)
{
  for (const int control_i : controls.index_range()) {
    const RawJointControl &joint_control = controls[control_i];
    for (const int constraint_i : r_constraints.index_range()) {
      RawConstraint &constraint = r_constraints[constraint_i];
      bool matches = false;
      if (joint_control.joint_id >= 0) {
        matches = constraint.joint_id == joint_control.joint_id;
      }
      else if (joint_control.piece_id >= 0) {
        matches = constraint.body_a == joint_control.piece_id || constraint.body_b == joint_control.piece_id;
      }
      else {
        matches = constraint_i == control_i;
      }
      if (!matches) {
        continue;
      }
      if (joint_control.has_motor_state) {
        constraint.motor_state = joint_control.motor_state;
      }
      if (joint_control.has_motor_target) {
        constraint.motor_target = joint_control.motor_target;
      }
      if (joint_control.has_motor_max_force) {
        constraint.motor_max_force = joint_control.motor_max_force;
      }
      if (joint_control.has_motor_frequency) {
        constraint.motor_frequency = joint_control.motor_frequency;
      }
      if (joint_control.has_motor_damping) {
        constraint.motor_damping = joint_control.motor_damping;
      }
      if (joint_control.has_motor_friction) {
        constraint.motor_friction = joint_control.motor_friction;
      }
    }
  }
}

/** Returns true if the point cloud carries per-body motors (active ragdoll servo). */
static bool is_motor_cloud(const PointCloud &pointcloud)
{
  const bke::AttributeAccessor attributes = pointcloud.attributes();
  return attributes.contains("is_ragdoll_motor") && attributes.contains("target_rotation");
}

struct RawMotor {
  int piece_id = -1;
  math::Quaternion target = math::Quaternion::identity();
  float strength = 0.0f;
  float damping = 0.0f;
  float max_torque = 0.0f;
};

static void read_motors(const PointCloud &pointcloud, Vector<RawMotor> &r_motors)
{
  const bke::AttributeAccessor attributes = pointcloud.attributes();
  const VArray<int> piece_ids =
      attributes.lookup_or_default<int>("piece_id", AttrDomain::Point, -1).varray;
  const VArray<math::Quaternion> targets = attributes
                                               .lookup_or_default<math::Quaternion>(
                                                   "target_rotation",
                                                   AttrDomain::Point,
                                                   math::Quaternion::identity())
                                               .varray;
  const VArray<float> strengths =
      attributes.lookup_or_default<float>("strength", AttrDomain::Point, 0.0f).varray;
  const VArray<float> dampings =
      attributes.lookup_or_default<float>("damping", AttrDomain::Point, 0.0f).varray;
  const VArray<float> max_torques =
      attributes.lookup_or_default<float>("max_torque", AttrDomain::Point, 0.0f).varray;
  for (const int i : IndexRange(pointcloud.totpoint)) {
    if (piece_ids[i] < 0 || strengths[i] <= 0.0f) {
      continue;
    }
    RawMotor motor;
    motor.piece_id = piece_ids[i];
    motor.target = targets[i];
    motor.strength = strengths[i];
    motor.damping = std::max(dampings[i], 0.0f);
    motor.max_torque = std::max(max_torques[i], 0.0f);
    r_motors.append(motor);
  }
}

/** Read the `piece_id` of every body of a geometry set, so constraints can be mapped from ids
 * to the local body indices.
 */
static Array<int> read_body_ids(const GeometrySet &geometry, const int body_num)
{
  Array<int> ids(body_num);
  if (geometry.has_instances()) {
    const bke::Instances *instances = geometry.get_instances();
    const VArray<int> piece_ids = instances->attributes()
                                      .lookup_or_default<int>("piece_id", AttrDomain::Instance, -1)
                                      .varray;
    for (const int i : ids.index_range()) {
      ids[i] = piece_ids[i] < 0 ? i : piece_ids[i];
    }
  }
  else if (geometry.has_pointcloud()) {
    const PointCloud *pointcloud = geometry.get_pointcloud();
    const VArray<int> piece_ids =
        pointcloud->attributes().lookup_or_default<int>("piece_id", AttrDomain::Point, -1).varray;
    for (const int i : ids.index_range()) {
      ids[i] = piece_ids[i] < 0 ? i : piece_ids[i];
    }
  }
  else {
    for (const int i : ids.index_range()) {
      ids[i] = i;
    }
  }
  return ids;
}

/** \} */

/**
 * Collect static colliders from `Blender.Collider.Mesh` and `Blender.Collider.Box` bundles in the
 * world. The mesh ones become triangle meshes, the box ones a solid box around their bounds.
 */
static void collect_colliders(const Bundle &world,
                              Vector<StaticCollider> &r_colliders,
                              Vector<float3> &r_vertices,
                              Vector<int> &r_indices)
{
  struct ColliderPaths {
    Vector<std::string> paths;
    bool use_box;
  };
  ColliderPaths groups[2];
  groups[0].paths = gather_bundle_paths_by_bundle_type(
      world, [](StringRef type) { return type == MeshColliderBundle::name; });
  groups[0].use_box = false;
  groups[1].paths = gather_bundle_paths_by_bundle_type(
      world, [](StringRef type) { return type == BoxColliderBundle::name; });
  groups[1].use_box = true;
  for (ColliderPaths &group : groups) {
    std::ranges::sort(group.paths);
  }

  for (const ColliderPaths &group : groups) {
    const bool use_box = group.use_box;
    for (const StringRef path : group.paths) {
      const BundlePtr *bundle_ptr = world.lookup_path_ptr<BundlePtr>(path);
      if (!bundle_ptr || !*bundle_ptr) {
        continue;
      }
      const Bundle &bundle = **bundle_ptr;
      const std::optional<GeometrySet> geometry = bundle.lookup<GeometrySet>(
          *BundleKey::from_str("geometry"));
      if (!geometry) {
        continue;
      }
      const Mesh *mesh = geometry->get_mesh();
      if (!mesh) {
        continue;
      }

      StaticCollider collider;
      collider.use_box = use_box;
      collider.vertices_start = int(r_vertices.size());
      for (const float3 &p : mesh->vert_positions()) {
        r_vertices.append(p);
      }
      collider.vertices_count = int(r_vertices.size()) - collider.vertices_start;

      collider.indices_start = int(r_indices.size());
      /* `corner_tris()` contains corner indices; map them to vertex indices first. */
      Array<int3> vert_tris(mesh->corner_tris().size());
      bke::mesh::vert_tris_from_corner_tris(mesh->corner_verts(), mesh->corner_tris(), vert_tris);
      for (const int3 &tri : vert_tris) {
        r_indices.append(tri.x);
        r_indices.append(tri.y);
        r_indices.append(tri.z);
      }
      collider.indices_count = int(r_indices.size()) - collider.indices_start;

      collider.friction = bundle.lookup<float>(*BundleKey::from_str("friction")).value_or(0.5f);
      /* Convex hull colliders use the mesh bundle type with this flag set. */
      collider.convex = bundle.lookup<bool>(*BundleKey::from_str("convex")).value_or(false);
      const bool enough_geometry = use_box ? collider.vertices_count >= 3 :
                                             (collider.vertices_count >= 3 &&
                                              collider.indices_count >= 3);
      if (enough_geometry) {
        r_colliders.append(collider);
      }
    }
  }
}

/**
 * Write the current body positions back into the per-body force clouds. Position dependent force
 * fields are evaluated on those clouds, so without this they would keep sampling the positions the
 * bodies had when the simulation started.
 */
static void write_body_force_positions(Bundle &world,
                                       const Vector<std::string> &force_paths,
                                       const Vector<RawBodyForce> &forces,
                                       const Map<int, int> &id_to_index,
                                       const Span<BodyState> states)
{
  for (const std::string &path : force_paths) {
    GeometrySet *geometry = world.lookup_path_for_write_ptr<GeometrySet>(path);
    if (!geometry || !geometry->has_pointcloud()) {
      continue;
    }
    PointCloud *pointcloud = geometry->get_pointcloud_for_write();
    if (!pointcloud) {
      continue;
    }
    MutableSpan<float3> positions = pointcloud->positions_for_write();
    for (const RawBodyForce &body_force : forces) {
      if (body_force.source_path != path) {
        continue;
      }
      const int *index = id_to_index.lookup_ptr(body_force.piece_id);
      if (!index) {
        continue;
      }
      if (body_force.source_point >= 0 && body_force.source_point < positions.size()) {
        positions[body_force.source_point] = states[*index].position;
      }
    }
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world_ptr = params.get_input<BundlePtr>("World"_ustr);
  if (!world_ptr) {
    params.set_default_remaining_outputs();
    return;
  }

  RBD_TRACE("rbd trace: exec entry\n");
  const int substeps = params.get_input<int>("Substeps"_ustr);
  RBD_TRACE("rbd trace: substeps=%d\n", substeps);
  if (substeps <= 0) {
    params.set_output("World"_ustr, std::move(world_ptr));
    return;
  }

  const float delta_time = std::max(0.0f, params.get_input<float>("Delta Time"_ustr));
  const GeometrySet upstream_geometry = params.extract_input<GeometrySet>("Upstream"_ustr);
  const float3 gravity = params.get_input<float3>("Gravity"_ustr);
  const std::string geometry_tag_filter = params.extract_input<std::string>("Filter"_ustr);

  Bundle &world = world_ptr.ensure_mutable_inplace();

  Vector<StaticCollider> colliders;
  Vector<float3> collider_vertices;
  Vector<int> collider_indices;
  collect_colliders(world, colliders, collider_vertices, collider_indices);
  if (std::getenv("BLENDER_RBD_DEBUG") != nullptr) {
    printf("RBD_DEBUG colliders=%d z0=%.3f\n",
           int(colliders.size()),
           collider_vertices.is_empty() ? 0.0 : double(collider_vertices[0].z));
    fflush(stdout);
  }

  Vector<std::string> paths = gather_bundle_paths_by_data_type(world, SOCK_GEOMETRY);
  /* Ensure the order is deterministic. */
  std::ranges::sort(paths);

  /* A collider that already contains rigid bodies is almost always a collider built from an object
   * in *local* space (for example `Object Info > Geometry` without `Object Info > Transform`:
   * the geometry then sits at the object's original position instead of following it). The bodies
   * inside get pushed out every frame, which looks like a pile that twitches and whose glued
   * pieces break without anything touching them, so warn about it instead of leaving it silent. */
  if (!colliders.is_empty() && !paths.is_empty()) {
    int overlapping = 0;
    for (const int i : colliders.index_range()) {
      const StaticCollider &collider = colliders[i];
      if (collider.vertices_count <= 0) {
        continue;
      }
      float3 min_point(FLT_MAX, FLT_MAX, FLT_MAX);
      float3 max_point(-FLT_MAX, -FLT_MAX, -FLT_MAX);
      for (const int j : IndexRange(collider.vertices_count)) {
        const float3 &vertex = collider_vertices[collider.vertices_start + j];
        min_point = math::min(min_point, vertex);
        max_point = math::max(max_point, vertex);
      }
      bool hit = false;
      for (const StringRef path : paths) {
        const GeometrySet *geometry = world.lookup_path_ptr<GeometrySet>(path);
        if (!geometry || !geometry->has_instances()) {
          continue;
        }
        for (const float4x4 &transform : geometry->get_instances()->transforms()) {
          const float3 position = transform.location();
          if (position.x < min_point.x || position.y < min_point.y || position.z < min_point.z ||
              position.x > max_point.x || position.y > max_point.y || position.z > max_point.z)
          {
            continue;
          }
          hit = true;
          break;
        }
        if (hit) {
          break;
        }
      }
      overlapping += hit ? 1 : 0;
    }
    if (std::getenv("BLENDER_RBD_DEBUG") != nullptr) {
      printf("RBD_DEBUG collider_overlap check colliders=%d overlapping=%d bodies=%d\n",
             int(colliders.size()),
             overlapping,
             int(paths.size()));
      fflush(stdout);
    }
    if (overlapping > 0) {
      std::string message =
          std::to_string(overlapping) +
          " collider(s) already contain rigid bodies at their current position. "
          "If the collider is built from an object, connect Object Info > Transform "
          "to the shape's Transform input: without it the collider stays in the "
          "object's local space, sits in the wrong place and keeps pushing the "
          "bodies (this shows up as a twitching pile that breaks on its own).";
      params.error_message_add(NodeWarningType::Warning, message);
    }
  }

  /* Constraints and per-body forces may live in different geometry sets than the bodies, so gather
   * them first. */
  Vector<RawConstraint> raw_constraints;
  Vector<std::string> constraint_paths;
  Vector<RawBodyForce> raw_body_forces;
  Vector<std::string> body_force_paths;
  Vector<RawMotor> raw_motors;
  for (const StringRef path : paths) {
    /* The live joint controls are data for the constraints, not a body/constraint set. They are
     * read below; skip them here so a control cloud that copies the constraint attributes cannot
     * duplicate the constraints (or be simulated as bodies). */
    if (path == "joint_controls") {
      continue;
    }
    const GeometrySet *geometry = world.lookup_path_ptr<GeometrySet>(path);
    if (!geometry || !geometry->has_pointcloud()) {
      continue;
    }
    if (!tag_filter_matches(geometry_tag_filter, get_geometry_tags(*geometry))) {
      continue;
    }
    const PointCloud *pointcloud = geometry->get_pointcloud();
    if (!pointcloud) {
      continue;
    }
    if (is_constraint_cloud(*pointcloud)) {
      raw_constraints.extend(read_constraints(*pointcloud, path));
      constraint_paths.append(std::string(path));
    }
    else if (is_body_force_cloud(*pointcloud)) {
      read_body_forces(*pointcloud, path, raw_body_forces);
      body_force_paths.append(std::string(path));
    }
    else if (is_motor_cloud(*pointcloud)) {
      read_motors(*pointcloud, raw_motors);
    }
  }
  /* Live joint controls: a geometry in the world at `joint_controls`, re-stored every frame by the
   * asset. They only override the runtime motor fields, so the constraints stay structural. */
  Vector<RawJointControl> raw_joint_controls;
  if (const GeometrySet *controls = world.lookup_path_ptr<GeometrySet>("joint_controls")) {
    read_joint_controls(*controls, raw_joint_controls);
    apply_joint_controls(
        raw_constraints,
        Span<const RawJointControl>(raw_joint_controls.data(), raw_joint_controls.size()));
  }
  Array<ConstraintFeedback> constraint_feedback(raw_constraints.size());
  /* Joint frames re-based on the frame a body switches from animation to simulation. Indexed by
   * the raw constraint index; written back into the constraint point cloud at the end of the frame
   * so a later world rebuild keeps the captured pose. */
  Array<bool> frames_rebased(raw_constraints.size(), false);
  Vector<math::Quaternion> rebased_frame_a(raw_constraints.size());
  Vector<math::Quaternion> rebased_frame_b(raw_constraints.size());

  SimulateSettings settings;
  settings.gravity = gravity;
  settings.delta_time = delta_time;
  settings.substeps = substeps;
  settings.constraint_iterations = std::max(1,
                                            params.get_input<int>("Constraint Iterations"_ustr));
  settings.disable_glued_collisions = !params.get_input<bool>("Glued Pieces Collide"_ustr);
  settings.warm_start = params.get_input<bool>("Warm Start"_ustr);
  settings.threads = params.get_input<int>("Threads"_ustr);
  settings.allow_sleeping = params.get_input<bool>("Allow Sleeping"_ustr);
  settings.wake_all = params.get_input<bool>("Wake All"_ustr);
  settings.sleep_threshold = std::max(params.get_input<float>("Sleep Threshold"_ustr), 0.0f);
  settings.time_before_sleep = std::max(params.get_input<float>("Time Before Sleep"_ustr), 0.0f);
  settings.wake_on_break = params.get_input<bool>("Wake On Break"_ustr);
  settings.sweep_colliders = params.get_input<bool>("Sweep Colliders"_ustr);
  settings.ignore_initial_overlap = params.get_input<bool>("Ignore Initial Overlap"_ustr);
  settings.speed_limit = params.get_input<bool>("Speed Limit"_ustr);
  settings.max_speed = std::max(params.get_input<float>("Max Speed"_ustr), 0.0f);
  settings.animation_velocity_scale = math::clamp(
      params.get_input<float>("Velocity Transfer"_ustr), 0.0f, 1.0f);
  settings.animation_max_linear_speed = std::max(
      params.get_input<float>("Max Transfer Speed"_ustr), 0.0f);
  settings.animation_max_angular_speed = std::max(
      params.get_input<float>("Max Transfer Angular"_ustr), 0.0f);
  if (settings.speed_limit && settings.max_speed < 1.0e-3f) {
    /* A ceiling of 0 freezes every body (it can only be moved by penetration recovery), which is
     * never what the user wants, so the limit is ignored and the node says why. */
    params.error_message_add(
        NodeWarningType::Warning,
        "Max Speed is 0, ignoring the speed limit (nothing would move). Set a positive speed or "
        "uncheck Speed Limit");
    settings.speed_limit = false;
  }

  /* One persistent physics world per solver node. The key must not be the compute context: that
   * one changes while descending into nested node groups and between the evaluations of a frame,
   * which gave the node several worlds that all wrote the same state. Each of them then rebuilt
   * the world (losing warm starting and re-welding the glue to its original rest pose) every
   * frame, which showed up as a pile that twitched periodically. */
  SolverWorldKey solver_key;
  if (const GeoNodesUserData *user_data = params.user_data()) {
    if (user_data->call_data != nullptr) {
      solver_key.object = user_data->call_data->self_object();
      solver_key.object_uid = solver_key.object ?
                                  static_cast<const Object *>(solver_key.object)->id.session_uid :
                                  0;
      solver_key.tree = user_data->call_data->root_ntree;
      if (solver_key.tree != nullptr) {
        const bNodeTree *tree = static_cast<const bNodeTree *>(solver_key.tree);
        solver_key.tree_uid = tree->owner_id ? tree->owner_id->session_uid : tree->id.session_uid;
      }
      solver_key.node = &params.node();
    }
    else {
      solver_key.node = static_cast<const void *>(user_data->compute_context);
    }
  }
  SolverHandle *solver_handle = settings.warm_start ? acquire_solver_handle(solver_key) : nullptr;

  RBD_TRACE(
      "rbd trace: paths=%d raw_constraints=%d\n", int(paths.size()), int(raw_constraints.size()));
  for (const StringRef path : paths) {
    if (path == "joint_controls") {
      continue;
    }
    GeometrySet *geometry = world.lookup_path_for_write_ptr<GeometrySet>(path);
    if (!geometry) {
      continue;
    }
    if (!tag_filter_matches(geometry_tag_filter, get_geometry_tags(*geometry))) {
      continue;
    }
    /* A cloud with `piece_id` holds per-body data (forces), it is not a set of bodies. The pieces
     * geometry carries that cloud next to its instances now, so only skip it when there are no
     * instances. */
    if (geometry->has_pointcloud() && !geometry->has_instances()) {
      const PointCloud *pointcloud_read = geometry->get_pointcloud();
      if (pointcloud_read && is_constraint_cloud(*pointcloud_read)) {
        continue;
      }
      if (pointcloud_read && is_motor_cloud(*pointcloud_read)) {
        continue;
      }
      if (pointcloud_read && pointcloud_read->attributes().contains("piece_id")) {
        continue;
      }
    }

    const bool has_instances = geometry->has_instances();
    const bool has_points = geometry->has_pointcloud();
    if (!has_instances && !has_points) {
      continue;
    }

    Array<BodyState> states;
    /** Bodies that were animated last frame and are simulated now (see the pose copy below). */
    Array<bool> switched_bodies;
    bke::Instances *instances = nullptr;
    PointCloud *pointcloud = nullptr;
    if (has_instances) {
      instances = geometry->get_instances_for_write();
      if (!instances || instances->instances_num() == 0) {
        continue;
      }
      states = read_instance_body_states(*instances);
      switched_bodies = Array<bool>(states.size(), false);
      for (BodyState &state : states) {
        state.previous_position = state.position;
        state.previous_rotation = state.rotation;
        state.has_previous_pose = true;
      }
      {
        int massless = 0;
        for (const BodyState &state : states) {
          if (!(state.mass > 1.0e-6f)) {
            massless++;
          }
        }
        if (massless > 0) {
          std::string message =
              std::to_string(massless) +
              " rigid body/bodies have no mass (their pieces have no usable "
              "volume or area). They are given 10 g so they still fall, but check "
              "the geometry: empty or degenerate pieces can not be simulated "
              "properly";
          params.error_message_add(NodeWarningType::Warning, message);
        }
      }
      /* Animated bodies follow the pose that comes in through the `Animated` input, which is the
       * *un-simulated* pieces: the simulation zone keeps its state, so the animation of the
       * upstream geometry would otherwise only be seen on the first frame. */
      if (upstream_geometry.has_instances()) {
        const bke::Instances &upstream_instances = *upstream_geometry.get_instances();
        const Span<float4x4> upstream_transforms = upstream_instances.transforms();
        /* Both flags are taken from here: they live on the *pre-zone* pieces, and the zone state
         * would otherwise keep the values it had on the first frame (so switching the animation,
         * or the active flag, would never reach the solver). */
        const VArray<bool> animated_flags = upstream_instances.attributes()
                                                .lookup_or_default<bool>(
                                                    "animated", AttrDomain::Instance, false)
                                                .varray;
        const VArray<bool> active_flags = upstream_instances.attributes()
                                              .lookup_or_default<bool>(
                                                  "active", AttrDomain::Instance, true)
                                              .varray;
        const int upstream_num = std::min(int(upstream_transforms.size()), int(states.size()));
        for (const int i : IndexRange(upstream_num)) {
          /* The flag in the state is the one written back last frame, so this detects the switch
           * from animation to simulation. */
          const bool was_animated = states[i].animated;
          states[i].animated = animated_flags[i];
          states[i].active = active_flags[i];
          if (states[i].animated && !was_animated) {
            /* Recovery: the body becomes kinematic again. Re-base the angular joints for the
             * blended pose so a later ragdoll switch does not snap back to the bind pose. */
            switched_bodies[i] = true;
          }
          if (!states[i].animated) {
            if (was_animated) {
              /* First simulated frame: start at the pose the animation has *now* instead of the
               * previous frame's state (which is one frame behind). The velocity from the last
               * animated frame is already in the state. */
              states[i].position = upstream_transforms[i].location();
              states[i].rotation = math::to_quaternion(upstream_transforms[i]);
              switched_bodies[i] = true;
            }
            continue;
          }
          states[i].position = upstream_transforms[i].location();
          states[i].rotation = math::to_quaternion(upstream_transforms[i]);
        }
      }
    }
    else {
      pointcloud = geometry->get_pointcloud_for_write();
      if (!pointcloud || pointcloud->totpoint == 0) {
        continue;
      }
      states = read_point_body_states(*pointcloud);
      for (BodyState &state : states) {
        state.previous_position = state.position;
        state.previous_rotation = state.rotation;
        state.has_previous_pose = true;
      }
    }

    const int body_num = int(states.size());
    RBD_TRACE("rbd trace: path=%s body_num=%d inst=%d points=%d\n",
              path.data(),
              body_num,
              int(has_instances),
              int(has_points));
    const Array<int> body_ids = read_body_ids(*geometry, body_num);
    RBD_TRACE("rbd trace: body_ids done constraint_num=%d\n", int(raw_constraints.size()));
    Map<int, int> id_to_index;
    for (const int i : IndexRange(body_num)) {
      id_to_index.add(body_ids[i], i);
    }

    /* Per-body forces from point clouds (e.g. evaluated from `Blender.Force` bundles by the
     * official `Evaluate Forces` asset) are added on top of the instance/point attributes. */
    for (const RawBodyForce &body_force : raw_body_forces) {
      const int *index = id_to_index.lookup_ptr(body_force.piece_id);
      if (!index) {
        continue;
      }
      states[*index].external_force += body_force.force;
      states[*index].external_torque += body_force.torque;
    }

    /* Active ragdoll servos: the target orientation comes from the live armature and may change
     * every frame, so it is applied as a torque and deliberately not part of the world signature.
     */
    for (const RawMotor &motor : raw_motors) {
      const int *index = id_to_index.lookup_ptr(motor.piece_id);
      if (!index) {
        continue;
      }
      BodyState &state = states[*index];
      state.has_servo = true;
      state.servo_target = motor.target;
      state.servo_strength = motor.strength;
      state.servo_damping = motor.damping;
      state.servo_max_torque = motor.max_torque;
    }

    Vector<ConstraintDef> constraints;
    Array<int> constraint_source(raw_constraints.size());
    for (const int raw_i : raw_constraints.index_range()) {
      const RawConstraint &raw = raw_constraints[raw_i];
      const int *index_a = id_to_index.lookup_ptr(raw.body_a);
      const int *index_b = id_to_index.lookup_ptr(raw.body_b);
      if (!index_a || !index_b || *index_a == *index_b) {
        continue;
      }
      ConstraintDef def;
      def.body_a = *index_a;
      def.body_b = *index_b;
      def.enabled = raw.enabled;
      def.type = raw.type;
      def.has_anchors = raw.has_anchors;
      def.anchor_a = raw.anchor_a;
      def.anchor_b = raw.anchor_b;
      def.break_impulse = raw.break_impulse;
      def.break_distance = raw.break_distance;
      def.break_angle = raw.break_angle;
      def.frequency = raw.frequency;
      def.damping = raw.damping;
      def.fallback = raw.fallback;
      def.harden_time = std::max(raw.harden_time, 0.0f);
      def.harden_accum = std::max(raw.harden_accum, 0.0f);
      def.has_frames = raw.has_frames;
      def.frame_a = raw.frame_a;
      def.frame_b = raw.frame_b;
      def.swing_limit = std::max(raw.swing_limit, 0.0f);
      def.twist_limit = std::max(raw.twist_limit, 0.0f);
      def.hinge_min = raw.hinge_min;
      def.hinge_max = raw.hinge_max;
      def.hinge_axis = raw.hinge_axis;
      def.distance_min = std::max(raw.distance_min, 0.0f);
      def.distance_max = std::max(raw.distance_max, def.distance_min);
      def.slider_min = std::min(raw.slider_min, 0.0f);
      def.slider_max = std::max(raw.slider_max, 0.0f);
      def.motor_state = raw.motor_state;
      def.motor_target = raw.motor_target;
      def.motor_max_force = raw.motor_max_force;
      def.motor_frequency = raw.motor_frequency;
      def.motor_damping = raw.motor_damping;
      def.motor_friction = raw.motor_friction;
      def.joint_id = raw.joint_id;
      def.disable_collision = raw.disable_collision;
      constraint_source[constraints.size()] = raw_i;
      constraints.append(def);
    }

    /* Joint re-base: angular joints derive their zero from the relative orientation captured when
     * they were authored (the bind pose). When a body switches from animation to simulation in a
     * different pose, keeping that zero would snap the ragdoll back. On the switch frame the joint
     * frames are re-expressed so the current relative orientation becomes the new zero; the result
     * is written back into the constraint point cloud below, so later world rebuilds keep it. */
    if (!switched_bodies.is_empty() && !constraints.is_empty() &&
        params.get_input<bool>("Rebase Joints"_ustr))
    {
      int rebased = 0;
      for (const int def_i : constraints.index_range()) {
        ConstraintDef &def = constraints[def_i];
        /* Only joints whose limits are expressed in the joint frame can be re-based: a hinge keeps
         * its authored axis and a distance joint has no orientation at all. */
        if (!def.has_frames || (def.type != 2 && def.type != 4)) {
          continue;
        }
        if (!switched_bodies[def.body_a] && !switched_bodies[def.body_b]) {
          continue;
        }
        const math::Quaternion rot_a = math::normalize(states[def.body_a].rotation);
        const math::Quaternion rot_b = math::normalize(states[def.body_b].rotation);
        def.frame_a = math::normalize(math::conjugate(rot_a) * rot_b * def.frame_b);
        const int raw_i = constraint_source[def_i];
        frames_rebased[raw_i] = true;
        rebased_frame_a[raw_i] = def.frame_a;
        rebased_frame_b[raw_i] = def.frame_b;
        rebased++;
      }
      if (rebased > 0 && std::getenv("BLENDER_RBD_DEBUG") != nullptr) {
        printf("RBD_DEBUG joint rebase constraints=%d\n", rebased);
        fflush(stdout);
      }
    }

    Array<ConstraintFeedback> broken(constraints.size());

    Vector<BodyShape> shapes;
    Vector<float3> shape_points;
    collect_body_shapes(*geometry, body_num, shapes, shape_points);

    RBD_TRACE("rbd trace: before simulate bodies=%d shapes=%d points=%d\n",
              int(states.size()),
              int(shapes.size()),
              int(shape_points.size()));
    simulate_bodies(states,
                    Span<BodyShape>(shapes.data(), shapes.size()),
                    Span<const float3>(shape_points.data(), shape_points.size()),
                    Span<const StaticCollider>(colliders.data(), colliders.size()),
                    Span<const float3>(collider_vertices.data(), collider_vertices.size()),
                    Span<const int>(collider_indices.data(), collider_indices.size()),
                    Span<const ConstraintDef>(constraints.data(), constraints.size()),
                    broken,
                    solver_handle,
                    settings);

    /* Remember which glue constraints broke, they are written back into the attributes below so
     * they stay broken on the next frame. */
    for (const int i : broken.index_range()) {
      constraint_feedback[constraint_source[i]] = broken[i];
    }

    if (instances) {
      write_instance_body_states(*instances, states);
    }
    else if (pointcloud) {
      write_point_body_states(*pointcloud, states);
    }

    write_body_force_positions(world, body_force_paths, raw_body_forces, id_to_index, states);
  }

  /* Write the broken state back into the constraint clouds (the world bundle persists across
   * frames in a simulation zone, so a broken constraint stays broken). */
  if (!constraint_paths.is_empty()) {
    for (const std::string &path : constraint_paths) {
      GeometrySet *geometry = world.lookup_path_for_write_ptr<GeometrySet>(path);
      if (!geometry || !geometry->has_pointcloud()) {
        continue;
      }
      PointCloud *pointcloud = geometry->get_pointcloud_for_write();
      if (!pointcloud) {
        continue;
      }
      bke::MutableAttributeAccessor attributes = pointcloud->attributes_for_write();
      /* A freshly created attribute is zero initialized, which would read as "every constraint is
       * broken". Constraint clouds built by hand may not have the attribute yet. */
      const bool had_enabled = attributes.contains("enabled");
      bke::SpanAttributeWriter<bool> enabled = attributes.lookup_or_add_for_write_span<bool>(
          "enabled", AttrDomain::Point);
      if (!had_enabled) {
        enabled.span.fill(true);
      }
      /* True only on the frame the constraint broke (or fell back to a spring). The cloud persists
       * in the simulation zone, so the flag is cleared first: consumers (an effect that spawns
       * debris at the seam, for example) can rely on it being a one frame event. */
      bke::SpanAttributeWriter<bool> just_broke = attributes.lookup_or_add_for_write_span<bool>(
          "just_broke", AttrDomain::Point);
      just_broke.span.fill(false);
      bke::SpanAttributeWriter<int> types = attributes.lookup_or_add_for_write_span<int>(
          "type", AttrDomain::Point);
      bke::SpanAttributeWriter<float3> anchor_a = attributes.lookup_or_add_for_write_span<float3>(
          "anchor_a", AttrDomain::Point);
      bke::SpanAttributeWriter<float3> anchor_b = attributes.lookup_or_add_for_write_span<float3>(
          "anchor_b", AttrDomain::Point);
      bke::SpanAttributeWriter<float> harden_accums =
          attributes.lookup_or_add_for_write_span<float>("harden_accum", AttrDomain::Point);
      /* World space anchors, so a preview node can draw the connections between the pieces. */
      bke::SpanAttributeWriter<float3> anchor_a_world =
          attributes.lookup_or_add_for_write_span<float3>("anchor_a_world", AttrDomain::Point);
      bke::SpanAttributeWriter<float3> anchor_b_world =
          attributes.lookup_or_add_for_write_span<float3>("anchor_b_world", AttrDomain::Point);
      bke::SpanAttributeWriter<float3> body_a_world =
          attributes.lookup_or_add_for_write_span<float3>("body_a_world", AttrDomain::Point);
      bke::SpanAttributeWriter<float3> body_b_world =
          attributes.lookup_or_add_for_write_span<float3>("body_b_world", AttrDomain::Point);
      /* Joint state (hinge angle / slider travel and their velocities / motor force), so a HUD or a
       * controller can read it from the Constraints output. Zero for constraints without one. */
      bke::SpanAttributeWriter<float> joint_positions =
          attributes.lookup_or_add_for_write_span<float>("joint_position", AttrDomain::Point);
      bke::SpanAttributeWriter<float> joint_velocities =
          attributes.lookup_or_add_for_write_span<float>("joint_velocity", AttrDomain::Point);
      bke::SpanAttributeWriter<float> joint_forces =
          attributes.lookup_or_add_for_write_span<float>("joint_force", AttrDomain::Point);
      for (const int raw_i : raw_constraints.index_range()) {
        const ConstraintFeedback &feedback = constraint_feedback[raw_i];
        const RawConstraint &raw = raw_constraints[raw_i];
        if (raw.source_path != path) {
          continue;
        }
        const int point = raw.source_point;
        if (point < 0 || point >= enabled.span.size()) {
          continue;
        }
        if (feedback.result == ConstraintResult::Disabled) {
          /* `enabled` still holds the value of the previous frame here, so this is exactly the
           * "was glued, is broken now" transition. */
          just_broke.span[point] = enabled.span[point];
          enabled.span[point] = false;
        }
        else if (feedback.result == ConstraintResult::SoftFallback) {
          /* A soft fallback is permanent: the constraint becomes a spring and does not break
           * again. The first frame of the spring counts as a break too. */
          just_broke.span[point] = types.span[point] != 1;
          types.span[point] = 1;
          enabled.span[point] = true;
        }
        if (feedback.rest_pose_changed) {
          anchor_a.span[point] = feedback.anchor_a;
          anchor_b.span[point] = feedback.anchor_b;
        }
        harden_accums.span[point] = feedback.harden_accum;
        if (feedback.has_world_anchors) {
          anchor_a_world.span[point] = feedback.anchor_a_world;
          anchor_b_world.span[point] = feedback.anchor_b_world;
          body_a_world.span[point] = feedback.body_a_world;
          body_b_world.span[point] = feedback.body_b_world;
        }
        joint_positions.span[point] = feedback.has_joint_state ? feedback.joint_position : 0.0f;
        joint_velocities.span[point] = feedback.has_joint_state ? feedback.joint_velocity : 0.0f;
        joint_forces.span[point] = feedback.has_joint_state ? feedback.joint_force : 0.0f;
      }
      /* The re-based joint frames are written back as well, so a world rebuild later (warm start
       * disabled, a collider edited, a scrub) does not fall back to the bind pose and snap the
       * ragdoll. Only clouds that actually carry joint frames get touched. */
      if (attributes.contains("frame_a") && attributes.contains("frame_b")) {
        bke::SpanAttributeWriter<math::Quaternion> frame_a =
            attributes.lookup_or_add_for_write_span<math::Quaternion>("frame_a",
                                                                      AttrDomain::Point);
        bke::SpanAttributeWriter<math::Quaternion> frame_b =
            attributes.lookup_or_add_for_write_span<math::Quaternion>("frame_b",
                                                                      AttrDomain::Point);
        for (const int raw_i : raw_constraints.index_range()) {
          if (!frames_rebased[raw_i]) {
            continue;
          }
          const RawConstraint &raw = raw_constraints[raw_i];
          if (raw.source_path != path) {
            continue;
          }
          const int point = raw.source_point;
          if (point < 0 || point >= frame_a.span.size()) {
            continue;
          }
          frame_a.span[point] = rebased_frame_a[raw_i];
          frame_b.span[point] = rebased_frame_b[raw_i];
        }
        frame_a.finish();
        frame_b.finish();
      }
      enabled.finish();
      just_broke.finish();
      types.finish();
      anchor_a.finish();
      anchor_b.finish();
      harden_accums.finish();
      anchor_a_world.finish();
      anchor_b_world.finish();
      body_a_world.finish();
      body_b_world.finish();
      joint_positions.finish();
      joint_velocities.finish();
      joint_forces.finish();
    }
  }

  params.set_output("World"_ustr, std::move(world_ptr));
}

static void node_label(const bNodeTree * /*ntree*/,
                       const bNode * /*node*/,
                       char *label,
                       const int label_maxncpy)
{
  BLI_strncpy_utf8(
      label, CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Rigid Body Solver (WIP)"), label_maxncpy);
}

static void node_register()
{
  static blender::bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeRigidBodySolver"_ustr);
  ntype.ui_name = "Rigid Body Solver";
  ntype.ui_description = "Simulate rigid body dynamics using Jolt";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  ntype.default_width = bke::NodeWidth::_200;
  ntype.labelfunc = node_label;
  blender::bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rigid_body_solver_cc
