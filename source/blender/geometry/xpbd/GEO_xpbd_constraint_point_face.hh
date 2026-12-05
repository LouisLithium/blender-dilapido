/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_offset_indices.hh"

#include "GEO_xpbd_constraint_coloring_utils.hh"
#include "GEO_xpbd_constraint_set_templated.hh"

namespace blender::xpbd {

/* Same compliant contact formulation as the grain/grain contacts, but between a granular particle
 * and a triangle of a cloth or a soft body. The normal part is one unilateral distance constraint;
 * the tangential part cancels the relative motion of the substep, limited by the Coulomb friction
 * of the pair. Both sides move: the correction is distributed to the particle and to the three
 * triangle vertices with their barycentric weights. */
struct PointFaceContactResult {
  bool is_active = false;
  float delta_lambda = 0.0f;
  float3 offset_point = float3(0.0f);
  float3 offset0 = float3(0.0f);
  float3 offset1 = float3(0.0f);
  float3 offset2 = float3(0.0f);
  float residual_error_squared = 0.0f;
};

inline PointFaceContactResult evaluate_point_face_contact(const float3 &p_point,
                                                          const float3 &v0,
                                                          const float3 &v1,
                                                          const float3 &v2,
                                                          const float3 &normal,
                                                          const float3 &face_weights,
                                                          const float3 &prev_point,
                                                          const float3 &prev0,
                                                          const float3 &prev1,
                                                          const float3 &prev2,
                                                          const float inv_m_point,
                                                          const float inv_m0,
                                                          const float inv_m1,
                                                          const float inv_m2,
                                                          const float min_distance,
                                                          const float compliance_term,
                                                          const float friction,
                                                          const float lambda_prev)
{
  const float3 q_face = v0 * face_weights.x + v1 * face_weights.y + v2 * face_weights.z;
  const float distance = math::dot(p_point - q_face, normal);
  const float error = distance - min_distance;

  PointFaceContactResult result;
  const float effective_inv_mass = inv_m_point + face_weights.x * face_weights.x * inv_m0 +
                                   face_weights.y * face_weights.y * inv_m1 +
                                   face_weights.z * face_weights.z * inv_m2;
  if (!(effective_inv_mass + compliance_term > 0.0f)) {
    return result;
  }

  float normal_lambda = lambda_prev;
  const bool has_normal_contact = error < 0.0f;
  if (has_normal_contact) {
    const float error_with_lambda = error + compliance_term * lambda_prev;
    const float delta_lambda = -error_with_lambda / (effective_inv_mass + compliance_term);
    normal_lambda += delta_lambda;
    result.delta_lambda = delta_lambda;
    result.offset_point = normal * (inv_m_point * delta_lambda);
    result.offset0 = normal * (-face_weights.x * inv_m0 * delta_lambda);
    result.offset1 = normal * (-face_weights.y * inv_m1 * delta_lambda);
    result.offset2 = normal * (-face_weights.z * inv_m2 * delta_lambda);
    result.residual_error_squared = math::square(error_with_lambda);
    result.is_active = true;
  }

  if (!has_normal_contact || !(friction > 0.0f)) {
    return result;
  }
  const float3 point_new = p_point + result.offset_point;
  const float3 face_new = (v0 + result.offset0) * face_weights.x +
                          (v1 + result.offset1) * face_weights.y +
                          (v2 + result.offset2) * face_weights.z;
  const float3 face_prev = prev0 * face_weights.x + prev1 * face_weights.y +
                           prev2 * face_weights.z;
  const float3 relative = (point_new - face_new) - (prev_point - face_prev);
  const float3 tangential = relative - normal * math::dot(relative, normal);
  float tangent_length;
  const float3 tangent = math::normalize_and_get_length(tangential, tangent_length);
  if (tangent_length <= 1e-8f) {
    return result;
  }
  const float limit = friction * std::abs(normal_lambda);
  if (!(limit > 0.0f)) {
    return result;
  }
  float delta_lambda_t = -tangent_length / (effective_inv_mass + compliance_term);
  delta_lambda_t = math::clamp(delta_lambda_t, -limit, limit);
  result.offset_point += tangent * (inv_m_point * delta_lambda_t);
  result.offset0 += tangent * (-face_weights.x * inv_m0 * delta_lambda_t);
  result.offset1 += tangent * (-face_weights.y * inv_m1 * delta_lambda_t);
  result.offset2 += tangent * (-face_weights.z * inv_m2 * delta_lambda_t);
  result.is_active = true;
  return result;
}

/**
 * Contacts between the granular particles and the triangles of the cloth and soft bodies.
 *
 * Every contact is four points: the grain particle followed by the three triangle vertices. The
 * constraints are colored by all four points, so two contacts that share a triangle vertex (or a
 * grain) are never solved in parallel.
 */
class PointFaceContactConstraintSet : public TemplatedConstraintSet<PointFaceContactConstraintSet> {
 private:
  GroupedSpan<int> points_;
  Span<float3> normals_;
  Span<float3> face_weights_;
  Span<float> min_distances_;
  Span<float> compliances_;
  Span<float> frictions_;
  Span<int> point_geo_;
  Span<int> point_local_;
  Span<float> inv_masses_;
  float error_scale_;
  MutableSpan<float> lambdas_;

 public:
  static constexpr StringRefNull debug_name = "Point Face Contact";

  PointFaceContactConstraintSet(const Vector<int> &affected_geo_indices,
                                const GroupedSpan<int> points,
                                const Span<float3> normals,
                                const Span<float3> face_weights,
                                const Span<float> min_distances,
                                const Span<float> compliances,
                                const Span<float> frictions,
                                const Span<int> point_geo,
                                const Span<int> point_local,
                                const Span<float> inv_masses,
                                const float error_scale,
                                MutableSpan<float> lambdas)
      : TemplatedConstraintSet<PointFaceContactConstraintSet>(points.size(), affected_geo_indices),
        points_(points),
        normals_(normals),
        face_weights_(face_weights),
        min_distances_(min_distances),
        compliances_(compliances),
        frictions_(frictions),
        point_geo_(point_geo),
        point_local_(point_local),
        inv_masses_(inv_masses),
        error_scale_(error_scale),
        lambdas_(lambdas)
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
    const Span<int> points = points_[constraint_i];
    if (points.size() != 4) {
      return;
    }
    for (const int point : points) {
      if (point < 0 || point >= point_geo_.size()) {
        return;
      }
    }
    const int gp = point_geo_[points[0]];
    const int g0 = point_geo_[points[1]];
    const int g1 = point_geo_[points[2]];
    const int g2 = point_geo_[points[3]];
    const int ip = point_local_[points[0]];
    const int i0 = point_local_[points[1]];
    const int i1 = point_local_[points[2]];
    const int i2 = point_local_[points[3]];
    const int geometries_num = params.geometry_refs().size();
    for (const int geo_i : {gp, g0, g1, g2}) {
      if (geo_i < 0 || geo_i >= geometries_num) {
        return;
      }
    }
    if (ip < 0 || ip >= params.positions(gp).size() || i0 < 0 || i0 >= params.positions(g0).size() ||
        i1 < 0 || i1 >= params.positions(g1).size() || i2 < 0 || i2 >= params.positions(g2).size())
    {
      return;
    }

    const PointFaceContactResult result = evaluate_point_face_contact(
        params.position(gp, ip),
        params.position(g0, i0),
        params.position(g1, i1),
        params.position(g2, i2),
        normals_[constraint_i],
        face_weights_[constraint_i],
        params.prev_position(gp, ip),
        params.prev_position(g0, i0),
        params.prev_position(g1, i1),
        params.prev_position(g2, i2),
        inv_masses_[points[0]],
        inv_masses_[points[1]],
        inv_masses_[points[2]],
        inv_masses_[points[3]],
        min_distances_[constraint_i],
        compliances_[constraint_i] * params.compliance_term_factor,
        frictions_[constraint_i],
        lambdas_[constraint_i]);
    if (!result.is_active) {
      return;
    }

    lambdas_[constraint_i] += result.delta_lambda;
    updater.update_position(gp, ip, result.offset_point);
    updater.update_position(g0, i0, result.offset0);
    updater.update_position(g1, i1, result.offset1);
    updater.update_position(g2, i2, result.offset2);
    updater.add_residual_error(gp, result.residual_error_squared * error_scale_);
  }

  ConstraintColoring color_constraints(LinearAllocator<> &memory) const override
  {
    return color_constraints__n_ary(points_, memory);
  }
};

}  // namespace blender::xpbd
