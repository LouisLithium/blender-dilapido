/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <atomic>
#include <cmath>

#include "GEO_xpbd_constraint_coloring_utils.hh"
#include "GEO_xpbd_constraint_set_templated.hh"

namespace blender::xpbd {

struct GlueBondResult {
  /** Whether the constraint does anything (false when both points have infinite mass). */
  bool is_active = false;
  /**
   * Whether the bond has to be disabled after this iteration. Set when the bond is stretched
   * further than the break distance or when the constraint force exceeds the break force.
   */
  bool is_broken = false;
  float delta_lambda = 0.0f;
  /** Offsets of the two glued points, split by inverse mass. */
  float3 offset_a = float3(0.0f);
  float3 offset_b = float3(0.0f);
  /** Signed distance error: current length minus rest length (positive when stretched). */
  float stretch = 0.0f;
  float residual_error_squared = 0.0f;
};

/**
 * Compliant glue bond between two points.
 *
 * The constraint is the *distance* between the two points: `C = |p_b - p_a| - rest_length`. The
 * correction is distributed by inverse mass, so the glue is two way: it holds a light piece on a
 * heavy one as well as two sheets of cloth together, and a piece that a collision pushes away
 * pulls the other one with it.
 *
 * A distance is used instead of a full three component offset (`p_b - p_a = rest_offset`) on
 * purpose: a world space offset would also lock the *orientation* of the glued assembly to the
 * rest pose, so a glued assembly could translate but never tumble (measured: a spinning pair of
 * rigid pieces stopped dead). The distance only constrains how far the points are apart, which is
 * invariant under a rotation of the whole assembly. The relative orientation of two glued bodies
 * is then held by the *network* of bonds: two coincident points pin each other, and six or more
 * spread out bonds determine the relative pose as well as a rigid weld would.
 *
 * The compliance is the usual XPBD compliance in m/N (the solver already divides it by dt^2).
 * A bond breaks when the stretch exceeds `break_distance` or when the accumulated multiplier turned
 * into a force (`|lambda| / dt^2`) exceeds `break_force`; a value of zero disables the respective
 * check. Note that both the compliance and the break force depend on the constraint iteration
 * count, like every other XPBD constraint of the solver.
 */
inline GlueBondResult evaluate_glue(const float3 &p_a,
                                    const float3 &p_b,
                                    const float rest_length,
                                    const float3 &rest_direction,
                                    const float inv_mass_a,
                                    const float inv_mass_b,
                                    const float compliance_term,
                                    const float lambda_prev,
                                    const float break_distance,
                                    const float break_force,
                                    const float inv_dt_squared)
{
  GlueBondResult result;
  const float effective_inv_mass = inv_mass_a + inv_mass_b;
  if (!(effective_inv_mass + compliance_term > 0.0f)) {
    return result;
  }

  const float3 difference = p_b - p_a;
  float length;
  float3 direction = math::normalize_and_get_length(difference, length);
  if (length < 1.0e-8f) {
    /* Two coincident points cannot be pushed apart along a direction that does not exist. Use the
     * direction of the rest pose, so a pair that has to be at a distance can still be separated
     * (the plain distance constraint would silently do nothing here). */
    direction = rest_direction;
    length = 0.0f;
  }
  const float stretch = length - rest_length;
  result.stretch = stretch;
  result.residual_error_squared = stretch * stretch;

  if (break_distance > 0.0f && std::abs(stretch) > break_distance) {
    result.is_broken = true;
    return result;
  }
  if (break_force > 0.0f && std::abs(lambda_prev) * inv_dt_squared > break_force) {
    result.is_broken = true;
    return result;
  }

  const float delta_lambda = (-stretch - compliance_term * lambda_prev) /
                             (effective_inv_mass + compliance_term);
  if (break_force > 0.0f &&
      std::abs(lambda_prev + delta_lambda) * inv_dt_squared > break_force)
  {
    result.is_broken = true;
    return result;
  }

  result.is_active = true;
  result.delta_lambda = delta_lambda;
  result.offset_a = -delta_lambda * inv_mass_a * direction;
  result.offset_b = delta_lambda * inv_mass_b * direction;
  return result;
}

/**
 * The glue bonds of the world.
 *
 * Every bond connects two points of the *same group*, which may live in different geometries (a
 * cloth glued to a soft body) as well as in different islands of one geometry (two rigid pieces
 * that were joined). The pairs are built once per frame from the rest pose, because the glue
 * definition is "these two points belong together"; which of them touch in the current pose is not
 * part of the constraint. Only the `enabled` flag changes at runtime, when a bond breaks.
 */
class GlueConstraintSet : public TemplatedConstraintSet<GlueConstraintSet> {
 private:
  /** Global point indices of the two glued points. */
  Span<int2> point_pairs_;
  Span<float> rest_lengths_;
  /** Direction of the rest offset, only used when two points coincide (see `evaluate_glue`). */
  Span<float3> rest_directions_;
  Span<float> compliances_;
  /** Zero disables the respective break condition. */
  Span<float> break_distances_;
  Span<float> break_forces_;
  Span<int> point_geo_;
  Span<int> point_local_;
  Span<float> inv_masses_;
  float inv_dt_squared_;
  float error_scale_;
  MutableSpan<float> lambdas_;
  /** Persistent across frames: a broken bond stays broken (unless `Repair` re-creates it). */
  MutableSpan<bool> enabled_;
  /** Set by the solve, consumed by the solver after the iteration (one byte per bond). */
  MutableSpan<uint8_t> break_flags_;
  std::atomic<bool> *any_break_;

 public:
  static constexpr StringRefNull debug_name = "Glue";

  GlueConstraintSet(const Vector<int> &affected_geo_indices,
                    const Span<int2> point_pairs,
                    const Span<float> rest_lengths,
                    const Span<float3> rest_directions,
                    const Span<float> compliances,
                    const Span<float> break_distances,
                    const Span<float> break_forces,
                    const Span<int> point_geo,
                    const Span<int> point_local,
                    const Span<float> inv_masses,
                    const float inv_dt_squared,
                    const float error_scale,
                    MutableSpan<float> lambdas,
                    MutableSpan<bool> enabled,
                    MutableSpan<uint8_t> break_flags,
                    std::atomic<bool> *any_break)
      : TemplatedConstraintSet<GlueConstraintSet>(point_pairs.size(), affected_geo_indices),
        point_pairs_(point_pairs),
        rest_lengths_(rest_lengths),
        rest_directions_(rest_directions),
        compliances_(compliances),
        break_distances_(break_distances),
        break_forces_(break_forces),
        point_geo_(point_geo),
        point_local_(point_local),
        inv_masses_(inv_masses),
        inv_dt_squared_(inv_dt_squared),
        error_scale_(error_scale),
        lambdas_(lambdas),
        enabled_(enabled),
        break_flags_(break_flags),
        any_break_(any_break)
  {
  }

  void reset_force(const int constraint_i) const
  {
    lambdas_[constraint_i] = 0.0f;
  }

  template<typename UpdaterT>
  void solve_single(const ConstraintSetParams &params,
                    UpdaterT &updater,
                    const int constraint_i) const
  {
    if (!enabled_[constraint_i]) {
      return;
    }
    const int2 &point_pair = point_pairs_[constraint_i];
    const int geo_i_a = point_geo_[point_pair[0]];
    const int geo_i_b = point_geo_[point_pair[1]];
    const int point_i_a = point_local_[point_pair[0]];
    const int point_i_b = point_local_[point_pair[1]];
    const int geometries_num = params.geometry_refs().size();
    if (geo_i_a < 0 || geo_i_a >= geometries_num || geo_i_b < 0 || geo_i_b >= geometries_num) {
      return;
    }
    if (point_i_a < 0 || point_i_a >= params.positions(geo_i_a).size() || point_i_b < 0 ||
        point_i_b >= params.positions(geo_i_b).size())
    {
      return;
    }

    const GlueBondResult result = evaluate_glue(
        params.position(geo_i_a, point_i_a),
        params.position(geo_i_b, point_i_b),
        rest_lengths_[constraint_i],
        rest_directions_[constraint_i],
        inv_masses_[point_pair[0]],
        inv_masses_[point_pair[1]],
        compliances_[constraint_i] * params.compliance_term_factor,
        lambdas_[constraint_i],
        break_distances_[constraint_i],
        break_forces_[constraint_i],
        inv_dt_squared_);
    if (result.is_broken) {
      break_flags_[constraint_i] = 1;
      any_break_->store(true, std::memory_order_relaxed);
      return;
    }
    if (!result.is_active) {
      return;
    }

    lambdas_[constraint_i] += result.delta_lambda;
    updater.update_position(geo_i_a, point_i_a, result.offset_a);
    updater.update_position(geo_i_b, point_i_b, result.offset_b);
    updater.add_residual_error(geo_i_a, result.residual_error_squared * error_scale_);
  }

  ConstraintColoring color_constraints(LinearAllocator<> &memory) const override
  {
    return color_constraints__binary(point_pairs_, memory);
  }
};

}  // namespace blender::xpbd
