/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_math_quaternion_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender::geometry::rigid_body {

/**
 * State of a single rigid body. The member names mirror the attribute names used by the
 * geometry nodes physics system, so values can be copied from and to geometry attributes
 * without any translation.
 *
 * This is intentionally a plain data struct: it keeps the Jolt API out of the headers, so
 * node code and other callers do not have to include any Jolt header.
 */
struct BodyState {
  float3 position = float3(0.0f);
  math::Quaternion rotation = math::Quaternion::identity();
  float3 linear_velocity = float3(0.0f);
  float3 angular_velocity = float3(0.0f);
  float3 external_force = float3(0.0f);
  float3 external_torque = float3(0.0f);
  float radius = 0.1f;
  float mass = 1.0f;
  /** Velocity damping per second, matching Jolt's `mLinearDamping` / `mAngularDamping`. */
  float linear_damping = 0.05f;
  float angular_damping = 0.05f;
  /** Contact material of the body. The collider's friction is combined with this by Jolt. */
  float friction = 0.6f;
  float restitution = 0.0f;
  /** True when the body is asleep (not integrated until something wakes it). */
  bool sleeping = false;
  /**
   * True when the body follows its animated pose instead of the simulation (a kinematic body). It
   * still collides with the other bodies and pushes them, but nothing can move it. Unchecking the
   * animation in the `Init Rigid Body` node turns it into a normal body, which then keeps the
   * velocity it had while it was animated.
   */
  bool animated = false;
  /**
   * Active ragdoll servo: when #has_servo is true, the solver applies a PD torque towards
   * #servo_target every substep. The target is the animated bone rotation; strength and damping
   * are in N m / rad and N m s / rad. A strength of 0 leaves the body passive.
   */
  bool has_servo = false;
  math::Quaternion servo_target = math::Quaternion::identity();
  float servo_strength = 0.0f;
  float servo_damping = 0.0f;
  /** 0 = no limit. */
  float servo_max_torque = 0.0f;
  /**
   * Pose the body had in the previous state (the geometry state before the animation pose is
   * copied in). Used to derive the animation velocity without relying on the warm-start handle.
   */
  bool has_previous_pose = false;
  float3 previous_position = float3(0.0f);
  math::Quaternion previous_rotation = math::Quaternion::identity();
  /**
   * False when the user switched the body off: it is not simulated (nothing can move it), but the
   * other bodies still collide with it, like an animated body without a new pose. Unlike
   * #animated this can change while the simulation runs: the Jolt motion type of the body is
   * switched in place, so the rest of the world keeps its warm started contacts.
   */
  bool active = true;
};

enum class ShapeType : int {
  Sphere = 0,
  Box = 1,
  ConvexHull = 2,
  /** Capsule along the body's local Y axis, optionally shifted by #BodyShape::local_offset. */
  Capsule = 3,
  /** Cylinder along the body's local Y axis, optionally shifted by #BodyShape::local_offset. */
  Cylinder = 4,
};

/**
 * Collision shape of a body. Convex hulls reference a slice of the point span that is passed
 * to #simulate_bodies, to avoid allocating per body.
 */
struct BodyShape {
  ShapeType type = ShapeType::Sphere;
  /** Used by #ShapeType::Box. */
  float3 half_extents = float3(0.5f);
  /** Used by #ShapeType::ConvexHull, indexes into the `shape_points` span. */
  int points_start = 0;
  int points_count = 0;
  /** Used by #ShapeType::Capsule: half the length of the cylindrical part. */
  float capsule_half_height = 0.0f;
  /** Used by #ShapeType::Capsule. */
  float capsule_radius = 0.05f;
  /** Used by #ShapeType::Cylinder: half the height (along local Y) and the radius. */
  float cylinder_half_height = 0.0f;
  float cylinder_radius = 0.05f;
  /**
   * Translation of the shape relative to the body origin. A bone body keeps its origin at the bone
   * head, so its capsule is shifted by half the bone length along local Y.
   */
  float3 local_offset = float3(0.0f);
};

/**
 * A static mesh collider. Triangles are stored as index triples.
 */
struct StaticCollider {
  int vertices_start = 0;
  int vertices_count = 0;
  int indices_start = 0;
  int indices_count = 0;
  float friction = 0.5f;
  /** Build a solid box around the bounds instead of a triangle mesh (meshes are shells). */
  bool use_box = false;
  /**
   * Build the convex hull of the vertices. Also solid (so bodies can not end up behind the
   * surface), but it follows the shape of the geometry instead of its bounds, and it is much
   * cheaper to collide with than a triangle mesh.
   */
  bool convex = false;
};

struct SimulateSettings {
  float3 gravity = float3(0.0f, 0.0f, -9.81f);
  float delta_time = 1.0f / 60.0f;
  int substeps = 1;
  /** Solver iterations used for constraints (Jolt's velocity steps). */
  int constraint_iterations = 10;
  /**
   * Skip collision detection between two bodies that are glued together. Fragments that were cut
   * apart share their cut faces, so without this the contact solver keeps pushing them apart while
   * the glue pulls them back, which shows up as a pile that slowly spreads out.
   */
  bool disable_glued_collisions = true;
  /**
   * Keep the physics world alive between frames so Jolt can warm start (reuse contacts and
   * constraint impulses). The world is rebuilt whenever the structure or the incoming body state
   * changes, so this only trades frame-to-frame reproducibility for stability, never correctness.
   */
  bool warm_start = true;
  /**
   * Number of threads the solver may use. 0 means "all available cores". One thread makes the
   * result fully reproducible; more threads are usually a large speedup, because Jolt solves the
   * islands of the contact graph in parallel.
   */
  int threads = 0;
  /** Let Jolt put resting bodies to sleep. Sleeping bodies cost almost nothing until they are
   * woken. */
  bool allow_sleeping = true;
  /** Wake every body every frame, which keeps a settled pile from going to sleep. */
  bool wake_all = false;
  /** Point velocity below which a body may fall asleep (m/s). Jolt's default is 0.03. */
  float sleep_threshold = 0.03f;
  /** How long a body has to stay below the threshold before it sleeps (seconds). */
  float time_before_sleep = 0.5f;
  /** Wake both bodies of a constraint when it breaks, so a breaking glue can not leave a body
   * asleep in mid air. */
  bool wake_on_break = true;
  /**
   * Clamp how fast a body may move. Off means "no clamp" (Jolt still has an internal ceiling far
   * above anything a scene does), which is what a fast projectile or a whipped object needs.
   */
  bool speed_limit = false;
  /** Linear speed ceiling in m/s when #speed_limit is on (the angular one is 0.6x this). */
  float max_speed = 50.0f;
  /** Sweep a collider that moved between frames through the substeps instead of teleporting it
   * once per frame. Without it a fast moving collider passes through the bodies. */
  bool sweep_colliders = true;
  /** Scale applied to the linear/angular velocity derived from an animated body before it is
   * switched to a dynamic body. 0 starts the ragdoll at rest, 1 keeps the full animation motion. */
  float animation_velocity_scale = 1.0f;
  /** Safety clamps for the animation-derived velocity (m/s and rad/s). 0 disables the clamp. */
  float animation_max_linear_speed = 50.0f;
  float animation_max_angular_speed = 30.0f;
  /**
   * Take body pairs that already interpenetrate when the world is built out of collision. The
   * contact solver would push them apart with a huge impulse on the first frame, which looks like
   * the pile exploding on its own.
   */
  bool ignore_initial_overlap = true;
};

/** What happened to a constraint during the frame; the caller writes this back into the geometry.
 */
enum class ConstraintResult : uint8_t {
  /** Still holding (or not broken yet). */
  Active = 0,
  /** Broken and disabled. */
  Disabled = 1,
  /** Broken but replaced by a soft constraint: write `type = 1` back. */
  SoftFallback = 2,
};

struct ConstraintFeedback {
  ConstraintResult result = ConstraintResult::Active;
  /**
   * Set when the rest pose was re-baselined by the hardening (the anchors below are then the new
   * rest pose, in body local space relative to the body origin).
   */
  bool rest_pose_changed = false;
  /** Accumulated time the constraint has been deformed, so it survives a world rebuild. */
  float harden_accum = 0.0f;
  float3 anchor_a = float3(0.0f);
  float3 anchor_b = float3(0.0f);
  /**
   * The same anchors in world space (this frame). A preview needs them to draw the connection
   * between the two pieces: the local anchors alone are not enough, and the pieces keep moving.
   */
  float3 anchor_a_world = float3(0.0f);
  float3 anchor_b_world = float3(0.0f);
  /**
   * The centers of the two bodies in world space. The anchors above are the *same* point (the joint
   * of the two pieces), so a line between them would have zero length: a preview draws the line
   * between the centers instead.
   */
  float3 body_a_world = float3(0.0f);
  float3 body_b_world = float3(0.0f);
  bool has_world_anchors = false;
  /**
   * State of a hinge or slider joint, for HUDs and closed loop controllers. Not every constraint
   * has one (a weld or a distance joint leaves #has_joint_state false).
   *
   * - joint_position: hinge angle in radians, slider travel in metres.
   * - joint_velocity: relative angular velocity (rad/s) or linear velocity along the slider (m/s).
   * - joint_force: motor impulse of the last step converted to N m / N (0 when no motor is set).
   */
  bool has_joint_state = false;
  float joint_position = 0.0f;
  float joint_velocity = 0.0f;
  float joint_force = 0.0f;
};

/**
 * Opaque handle of the persistent physics world of one solver node. Acquire it once per node with
 * a stable key (e.g. the node's compute context) and pass it to #simulate_bodies; pass nullptr to
 * simulate without warm starting.
 */
struct SolverHandle;

/**
 * Identity of one solver node's persistent physics world.
 *
 * It must not depend on the *compute context*: that changes while descending into nested node
 * groups and between the evaluations of a frame, so the node got several worlds that all wrote the
 * same state. Each of them then rebuilt the world (losing warm starting and re-welding the glue) on
 * every frame, which showed up as a pile that twitched periodically. Object + root tree + node is
 * stable across all evaluations of the same node.
 */
struct SolverWorldKey {
  const void *object = nullptr;
  const void *tree = nullptr;
  const void *node = nullptr;
  /**
   * Session UIDs of the owning object and node tree. Raw pointers alone are not enough: a scene
   * can be freed and a new one allocated at the same addresses, which used to hand the new
   * simulation the warm started world (and history) of the previous one.
   */
  unsigned int object_uid = 0;
  unsigned int tree_uid = 0;

  bool operator==(const SolverWorldKey &other) const
  {
    return object == other.object && tree == other.tree && node == other.node &&
           object_uid == other.object_uid && tree_uid == other.tree_uid;
  }
};

SolverHandle *acquire_solver_handle(const SolverWorldKey &key);
void release_solver_handle(const SolverWorldKey &key);

/** Constraint between two bodies, referencing body indices of the `bodies` span. */
struct ConstraintDef {
  int body_a = -1;
  int body_b = -1;
  bool enabled = true;
  /**
   * 0 = fixed (weld), 1 = soft (springy translation, rigid rotation), 2 = swing-twist (ball joint
   * with a cone and a twist limit), 3 = hinge (one axis with angular limits), 4 = cone,
   * 5 = distance, 6 = slider (prismatic: one translation axis, no rotation).
   */
  int type = 0;
  /**
   * What happens when this constraint breaks: 0 disables it, 1 replaces it with a soft constraint
   * (a weld that tears but keeps pulling, instead of letting go completely).
   */
  int fallback = 0;
  /**
   * When > 0, a constraint that stays deformed (but does not break) for this many seconds has its
   * rest pose re-baselined to the current pose, so the deformation becomes the new rest state.
   */
  float harden_time = 0.0f;
  /** Time this constraint has already been deformed (persisted from the previous frame). */
  float harden_accum = 0.0f;
  /**
   * When set, the anchors below are used (in body local space, relative to the body origin).
   * Otherwise Jolt derives the anchor from the current relative pose, which makes the constraint
   * follow any drift that happened before (bad when the physics world is rebuilt every frame).
   */
  bool has_anchors = false;
  float3 anchor_a = float3(0.0f);
  float3 anchor_b = float3(0.0f);
  /**
   * Orientation of the joint frame in body local space (only used by the angular joints). At the
   * bind pose the two frames line up, so all limit angles are measured from that relative pose.
   */
  bool has_frames = false;
  math::Quaternion frame_a = math::Quaternion::identity();
  math::Quaternion frame_b = math::Quaternion::identity();
  /** Half cone angle of a swing-twist or cone joint, in radians. */
  float swing_limit = 0.0f;
  /** Symmetric twist limit of a swing-twist joint, in radians. */
  float twist_limit = 0.0f;
  /** Hinge limits in radians, around #hinge_axis (joint frame). */
  float hinge_min = -float(M_PI);
  float hinge_max = float(M_PI);
  float3 hinge_axis = float3(1.0f, 0.0f, 0.0f);
  /** Distance joint range in metres (0/0 keeps the two anchors together). */
  float distance_min = 0.0f;
  float distance_max = 0.0f;
  /**
   * Slider (type 6) travel along the joint frame's X axis, in metres. The rest position is 0; a
   * suspension usually uses a negative compression range and a positive extension range. Both
   * values 0 mean "no limits" (a slider without end stops).
   */
  float slider_min = 0.0f;
  float slider_max = 0.0f;
  /**
   * Runtime motor settings. These are deliberately *not* part of the world signature: a driver
   * changes them every frame, and rebuilding the world for that would throw away the warm started
   * contacts (and re-weld every glue constraint). They are applied to the live Jolt constraint
   * before every frame instead.
   *
   * - state 0 = off, 1 = velocity motor, 2 = position motor.
   * - target is rad/s or rad for angular joints, m/s or m for the slider.
   * - max_force is N m for angular joints and N for the slider; 0 means "no limit".
   * - frequency / damping configure the spring of a position motor (Hz, damping ratio).
   * - friction is the maximum friction torque/force while the motor is off (brakes, handbrake).
   */
  int motor_state = 0;
  float motor_target = 0.0f;
  float motor_max_force = 0.0f;
  float motor_frequency = 2.0f;
  float motor_damping = 1.0f;
  float motor_friction = 0.0f;
  /**
   * Stable identifier of the joint point the constraint was created from. Live `Joint Controls`
   * are matched against this, so a controller does not depend on the ordering of the constraint
   * cloud. Not used by the physics world itself.
   */
  int joint_id = -1;
  /**
   * Disable collision between the two bodies while this constraint exists. Joint-connected bones
   * would otherwise push each other apart at the joint.
   */
  bool disable_collision = true;
  /** Break conditions of a glue constraint. Zero or negative disables the check. */
  float break_impulse = 0.0f;
  float break_distance = 0.0f;
  float break_angle = 0.0f;
  /**
   * Soft constraint settings: the oscillation frequency in Hz (higher = stiffer, 0 = hard) and the
   * damping ratio (0 = undamped, 1 = critically damped). A frequency is used instead of a
   * stiffness because it does not depend on the mass of the fragments.
   */
  float frequency = 5.0f;
  float damping = 0.5f;
};

/**
 * Simulate one frame of rigid body dynamics using Jolt.
 *
 * The physics world is rebuilt from the inputs on every call. That keeps the simulation
 * stateless from the caller's side: all state lives in the geometry attributes, which avoids
 * having to store a non-copyable physics world somewhere in the geometry nodes data model.
 * The trade-off is that warm starting and sleeping do not carry over between frames yet.
 *
 * \param bodies: state of the dynamic bodies, updated in place.
 * \param shapes: collision shape per body. If empty, every body is a sphere with its radius.
 * \param shape_points: point pool referenced by convex hull shapes.
 * \param colliders: static mesh colliders (already in world space).
 * \param collider_vertices: vertex pool for the colliders.
 * \param collider_indices: index pool for the colliders (triples).
 * \param constraints: constraints between the bodies, referencing indices into \a bodies.
 * \param r_constraints_broken: output, one flag per entry of \a constraints, true when the
 *   constraint broke this step (glue constraints with a break threshold).
 */
void simulate_bodies(MutableSpan<BodyState> bodies,
                     Span<BodyShape> shapes,
                     Span<const float3> shape_points,
                     Span<const StaticCollider> colliders,
                     Span<const float3> collider_vertices,
                     Span<const int> collider_indices,
                     Span<const ConstraintDef> constraints,
                     MutableSpan<ConstraintFeedback> r_constraint_feedback,
                     SolverHandle *handle,
                     const SimulateSettings &settings);

}  // namespace blender::geometry::rigid_body
