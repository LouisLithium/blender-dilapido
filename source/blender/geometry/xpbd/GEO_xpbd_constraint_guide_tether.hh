/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GEO_xpbd_constraint_coloring_utils.hh"
#include "GEO_xpbd_constraint_set.hh"

namespace blender::xpbd {

struct GuideTetherResult {
  /** Whether the attachment does anything (always true unless both points are infinite mass). */
  bool is_active = false;
  float3 delta_lambda = float3(0.0f);
  float3 offset_child = float3(0.0f);
  float3 offset_guide = float3(0.0f);
  /** Squared distance from the rest offset. */
  float residual_error_squared = 0.0f;
};

/**
 * Compliant position attachment between a child hair point and the point of its guide.
 *
 * This is a three component XPBD constraint: `C = p_child - p_guide - rest_offset`. The correction
 * is distributed by inverse mass, so it has two jobs at the same time:
 *
 *  - the guide drags the child along (the usual guide hair workflow),
 *  - a child that is displaced by a collision pulls the guide with it, which is what lets the
 *    collisions of the children affect the guide.
 *
 * The compliance is the usual XPBD compliance in m/N (the solver already divides it by dt²).
 */
inline GuideTetherResult evaluate_guide_tether(const float3 &p_child,
                                               const float3 &p_guide,
                                               const float3 &rest_offset,
                                               const float inv_m_child,
                                               const float inv_m_guide,
                                               const float compliance_term,
                                               const float3 &lambda_prev)
{
  const float effective_inv_mass = inv_m_child + inv_m_guide;
  if (!(effective_inv_mass + compliance_term > 0.0f)) {
    return {};
  }
  const float3 error = p_child - p_guide - rest_offset;
  const float3 delta_lambda = (-error - compliance_term * lambda_prev) /
                              (effective_inv_mass + compliance_term);

  GuideTetherResult result;
  result.is_active = true;
  result.delta_lambda = delta_lambda;
  result.offset_child = delta_lambda * inv_m_child;
  result.offset_guide = -delta_lambda * inv_m_guide;
  result.residual_error_squared = math::length_squared(error);
  return result;
}

/**
 * The guide tether attaches child hair points to the points of their guides.
 *
 * `guide_curve_index` (the standard hair attribute) selects the guide curve of every child curve;
 * curves with the `Guide Tether` attribute off are the guides. Each child point is attached to the
 * guide point at the same normalized curve parameter.
 *
 * # Solving
 *
 * A guide point is usually shared by many children (a wisp), so solving the tethers one by one
 * makes them fight over the guide: each tether moves the guide again, the last one wins and the
 * velocity integrates the oscillation, which grows without bound with 12 or more children per
 * guide. Instead every guide point and all of its tethers are solved together as one block:
 *
 *     G = -sum_i wg_i * A_i * (C_i + alpha_i * lambda_i) / (1 + sum_i wg_i * A_i)
 *     delta_guide = -G
 *     lambda_i   = -(C_i + alpha_i * lambda_i + G) * A_i
 *     delta_child_i = w_child_i * lambda_i
 *
 * with `A_i = 1 / (w_child_i + alpha_i)` and `wg_i` the inverse mass of the guide when the tether
 * is two way, or zero for a one way tether (the guide is then a kinematic target and never
 * receives an impulse). This is the exact Gauss-Seidel block solution of the star, so all tethers
 * of a guide are satisfied at the same time and the iteration does not oscillate. Groups are
 * disjoint in both the guide and the child points, so they can be solved in parallel and the
 * result stays deterministic.
 *
 * A one way tether only moves the child, which is cheaper and is enough whenever the collisions
 * of the children do not have to affect the guides.
 */
class GuideTetherConstraintSet : public ConstraintSet {
 private:
  /** Child point and guide point (global index in the flat point space) per tether. */
  Span<int2> point_pairs_;
  Span<float3> rest_offsets_;
  /** Rest rotation of each guide (per tether), for the generic per tether path. */
  Span<math::Quaternion> rest_rotations_;
  Span<float> compliances_;
  /** Whether the tether may push its guide (two way) or only move the child (one way). */
  Span<bool> two_way_;
  Span<int> point_geo_;
  Span<int> point_local_;
  Span<float> inv_masses_;

  /** Global point index of the guide of every group. */
  Span<int> group_guides_;
  /** CSR of the tether indices of every group (`group_num() + 1` offsets). */
  Span<int> group_offsets_;
  Span<int> group_tethers_;
  /** Rest rotation of the guide of every group (identity when the hair has no rotations). */
  Span<math::Quaternion> group_rest_rotations_; 

  float error_scale_;
  MutableSpan<float3> lambdas_;

 public:
  GuideTetherConstraintSet(const Vector<int> &affected_geo_indices,
                           const Span<int2> point_pairs,
                           const Span<float3> rest_offsets,
                           const Span<math::Quaternion> rest_rotations,
                           const Span<float> compliances,
                           const Span<bool> two_way,
                           const Span<int> point_geo,
                           const Span<int> point_local,
                           const Span<float> inv_masses,
                           const Span<int> group_guides,
                           const Span<int> group_offsets,
                           const Span<int> group_tethers,
                           const Span<math::Quaternion> group_rest_rotations,
                           const float error_scale,
                           MutableSpan<float3> lambdas)
      : ConstraintSet(int(point_pairs.size()), affected_geo_indices),
        point_pairs_(point_pairs),
        rest_offsets_(rest_offsets),
        rest_rotations_(rest_rotations),
        compliances_(compliances),
        two_way_(two_way),
        point_geo_(point_geo),
        point_local_(point_local),
        inv_masses_(inv_masses),
        group_guides_(group_guides),
        group_offsets_(group_offsets),
        group_tethers_(group_tethers),
        group_rest_rotations_(group_rest_rotations),
        error_scale_(error_scale),
        lambdas_(lambdas)
  {
  }

  int group_num() const
  {
    return int(group_guides_.size());
  }

  StringRefNull debug_name() const final
  {
    return "Guide Tether";
  }

  void reset_forces() override
  {
    for (float3 &lambda : lambdas_) {
      lambda = float3(0.0f);
    }
  }

  /**
   * Solves the tethers of a range of guide groups. The groups of the range have to be disjoint,
   * which is the case for every guide point: a child point is only attached to one guide.
   */
  void solve_groups(const ConstraintSetParams &params,
                    GaussSeidelUpdater &updater,
                    const IndexRange group_range) const
  {
    const int geometries_num = int(params.geometry_refs().size());
    const float compliance_factor = params.compliance_term_factor;
    for (const int group_i : group_range) {
      const int guide_point = group_guides_[group_i];
      const int guide_geo = point_geo_[guide_point];
      const int guide_local = point_local_[guide_point];
      if (guide_geo < 0 || guide_geo >= geometries_num) {
        continue;
      }
      const Span<float3> guide_positions = params.positions(guide_geo);
      if (guide_local < 0 || guide_local >= guide_positions.size()) {
        continue;
      }
      const float3 p_guide = guide_positions[guide_local];
      const float w_guide = inv_masses_[guide_point];
      const int first_tether = group_offsets_[group_i];
      const int last_tether = group_offsets_[group_i + 1];

      /* The rest offset of a child is stored relative to the rest frame of its guide, so the wisp
       * rotates with the guide instead of being pulled back into its rest world orientation. Hair
       * without a `rotation` attribute (or without `rest_rotation`) keeps the plain world offset. */
      const Span<math::Quaternion> guide_rotations = params.rotations(guide_geo);
      const math::Quaternion current_rotation = guide_rotations.is_empty() ?
                                                    math::Quaternion::identity() :
                                                    guide_rotations[guide_local];
      const math::Quaternion delta_rotation = math::normalize(
          current_rotation * math::invert(group_rest_rotations_[group_i]));

      /* How far the guide moves for all tethers of the group together. */
      float sum_wg_a = 0.0f;
      float3 sum_wg_a_c = float3(0.0f);
      for (int tether_i = first_tether; tether_i < last_tether; tether_i++) {
        const int constraint_i = group_tethers_[tether_i];
        const int child_point = point_pairs_[constraint_i][0];
        const int child_geo = point_geo_[child_point];
        const int child_local = point_local_[child_point];
        if (child_geo < 0 || child_geo >= geometries_num) {
          continue;
        }
        const Span<float3> child_positions = params.positions(child_geo);
        if (child_local < 0 || child_local >= child_positions.size()) {
          continue;
        }
        const float w_child = inv_masses_[child_point];
        const float alpha = compliances_[constraint_i] * compliance_factor;
        if (!(w_child + alpha > 0.0f)) {
          continue;
        }
        const float inv_weight = 1.0f / (w_child + alpha);
        const float wg = two_way_[constraint_i] ? w_guide : 0.0f;
        const float3 rest_offset = math::transform_point(delta_rotation,
                                                        rest_offsets_[constraint_i]);
        const float3 error = child_positions[child_local] - p_guide - rest_offset +
                             alpha * lambdas_[constraint_i];
        sum_wg_a += wg * inv_weight;
        sum_wg_a_c += error * (wg * inv_weight);
      }
      const float3 G = sum_wg_a > 0.0f ? -sum_wg_a_c / (1.0f + sum_wg_a) : float3(0.0f);

      /* Move the children (and collect the residual error). */
      for (int tether_i = first_tether; tether_i < last_tether; tether_i++) {
        const int constraint_i = group_tethers_[tether_i];
        const int child_point = point_pairs_[constraint_i][0];
        const int child_geo = point_geo_[child_point];
        const int child_local = point_local_[child_point];
        if (child_geo < 0 || child_geo >= geometries_num) {
          continue;
        }
        const Span<float3> child_positions = params.positions(child_geo);
        if (child_local < 0 || child_local >= child_positions.size()) {
          continue;
        }
        const float w_child = inv_masses_[child_point];
        const float alpha = compliances_[constraint_i] * compliance_factor;
        if (!(w_child + alpha > 0.0f)) {
          continue;
        }
        const float3 delta = child_positions[child_local] - p_guide -
                             math::transform_point(delta_rotation, rest_offsets_[constraint_i]);
        const float3 error = delta + alpha * lambdas_[constraint_i];
        const float3 lambda = -(error + G) / (w_child + alpha);
        lambdas_[constraint_i] += lambda;
        updater.update_position(child_geo, child_local, w_child * lambda);
        updater.add_residual_error(child_geo, math::length_squared(delta) * error_scale_);
      }

      if (!math::is_zero(G)) {
        updater.update_position(guide_geo, guide_local, -G);
      }
    }
  }

  /** Generic per tether solve, used when the set is solved through the color interface. */
  void solve_sequential(const ConstraintSetParams &params,
                        GaussSeidelUpdater &updater,
                        const IndexMask &mask) override
  {
    mask.foreach_index([&](const int64_t tether_i) {
      const int child_point = point_pairs_[tether_i][0];
      const int guide_point = point_pairs_[tether_i][1];
      const int child_geo = point_geo_[child_point];
      const int guide_geo = point_geo_[guide_point];
      const int child_local = point_local_[child_point];
      const int guide_local = point_local_[guide_point];
      if (child_geo < 0 || guide_geo < 0 ||
          child_local >= params.positions(child_geo).size() ||
          guide_local >= params.positions(guide_geo).size())
      {
        return;
      }
      const float inv_m_guide = two_way_[tether_i] ? inv_masses_[guide_point] : 0.0f;
      const Span<math::Quaternion> guide_rotations = params.rotations(guide_geo);
      const math::Quaternion current_rotation = guide_rotations.is_empty() ?
                                                    math::Quaternion::identity() :
                                                    guide_rotations[guide_local];
      const math::Quaternion delta_rotation = math::normalize(
          current_rotation * math::invert(rest_rotations_[tether_i]));
      const float3 rest_offset = math::transform_point(delta_rotation, rest_offsets_[tether_i]);
      const GuideTetherResult result = evaluate_guide_tether(
          params.position(child_geo, child_local),
          params.position(guide_geo, guide_local),
          rest_offset,
          inv_masses_[child_point],
          inv_m_guide,
          compliances_[tether_i] * params.compliance_term_factor,
          lambdas_[tether_i]);
      if (!result.is_active) {
        return;
      }
      lambdas_[tether_i] += result.delta_lambda;
      updater.update_position(child_geo, child_local, result.offset_child);
      if (!math::is_zero(result.offset_guide)) {
        updater.update_position(guide_geo, guide_local, result.offset_guide);
      }
      updater.add_residual_error(child_geo, result.residual_error_squared * error_scale_);
    });
  }

  ConstraintColoring color_constraints(LinearAllocator<> &memory) const override
  {
    return color_constraints__binary(point_pairs_, memory);
  }
};

}  // namespace blender::xpbd
