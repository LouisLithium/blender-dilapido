/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Rasterization of emitters into the grids of `Init Ignis Data`.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"

#include "BKE_lib_id.hh"
#include "BKE_volume.hh"

#include "GEO_ignis_source.hh"
#include "GEO_ignis_solver.hh"

#ifdef WITH_OPENVDB
#  include "BKE_volume_grid.hh"
#  include "BKE_volume_openvdb.hh"

#  include "GEO_mesh_to_volume.hh"

#  include <openvdb/openvdb.h>
#  include <openvdb/tools/Morphology.h>
#endif

namespace blender::geometry::ignis {

#ifdef WITH_OPENVDB

namespace {

using openvdb::Coord;

openvdb::FloatGrid::Ptr create_float_grid(const openvdb::math::Transform::Ptr &transform)
{
  openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(0.0f);
  grid->setTransform(transform);
  grid->setGridClass(openvdb::GRID_FOG_VOLUME);
  return grid;
}

/**
 * Calls `fn(coord, weight)` for every voxel the kernel of a sample covers. The weight is one at the
 * center and falls to zero at the radius, smoothly, so a source does not show the voxel grid.
 */
template<typename Function>
void foreach_kernel_voxel(const openvdb::math::Transform &transform,
                          const float3 position,
                          const float radius,
                          const Function &fn)
{
  if (radius <= 0.0f) {
    return;
  }
  const double voxel = transform.voxelSize()[0];
  const openvdb::Vec3d center = transform.worldToIndex(
      openvdb::Vec3d(double(position.x), double(position.y), double(position.z)));
  const int reach = int(std::ceil(double(radius) / voxel)) + 1;
  const int base_i = int(std::floor(center.x()));
  const int base_j = int(std::floor(center.y()));
  const int base_k = int(std::floor(center.z()));
  const double radius_sq = double(radius) * double(radius);
  for (int k = base_k - reach; k <= base_k + reach; k++) {
    const double dz = (double(k) - center.z()) * voxel;
    for (int j = base_j - reach; j <= base_j + reach; j++) {
      const double dy = (double(j) - center.y()) * voxel;
      const double dyz_sq = dy * dy + dz * dz;
      if (dyz_sq >= radius_sq) {
        continue;
      }
      for (int i = base_i - reach; i <= base_i + reach; i++) {
        const double dx = (double(i) - center.x()) * voxel;
        const double distance_sq = dyz_sq + dx * dx;
        if (distance_sq >= radius_sq) {
          continue;
        }
        const double falloff = 1.0 - distance_sq / radius_sq;
        fn(Coord(i, j, k), float(falloff * falloff));
      }
    }
  }
}

struct Accessors {
  openvdb::FloatGrid::Accessor density;
  openvdb::FloatGrid::Accessor temperature;
  openvdb::FloatGrid::Accessor fuel;
  openvdb::Vec3fGrid::Accessor velocity;
};

void splat_value(openvdb::FloatGrid::Accessor &accessor,
                 const Coord &coord,
                 const float value,
                 const float weight)
{
  const float incoming = value * weight;
  if (incoming <= 0.0f) {
    return;
  }
  accessor.setValue(coord, std::max(accessor.getValue(coord), incoming));
}

/**
 * Like #splat_value, but keeps the strongest value of either sign.
 *
 * The temperature is an anomaly relative to the ambient, so a source may be hotter *or* colder than
 * the air around it; `splat_value` would drop everything below zero and a cooling emitter would do
 * nothing.
 */
void splat_signed_value(openvdb::FloatGrid::Accessor &accessor,
                        const Coord &coord,
                        const float value,
                        const float weight)
{
  const float incoming = value * weight;
  if (incoming == 0.0f) {
    return;
  }
  const float current = accessor.getValue(coord);
  accessor.setValue(coord,
                    incoming > 0.0f ? std::max(current, incoming) : std::min(current, incoming));
}

void splat_sample(Accessors &accessors,
                  const openvdb::math::Transform &transform,
                  const SourceSample &sample,
                  const float radius,
                  const float scale)
{
  const bool has_velocity = math::length_squared(sample.velocity) > 0.0f;
  foreach_kernel_voxel(transform, sample.position, radius, [&](const Coord &coord,
                                                              const float weight) {
    splat_value(accessors.density, coord, sample.density * scale, weight);
    splat_signed_value(accessors.temperature, coord, sample.temperature * scale, weight);
    splat_value(accessors.fuel, coord, sample.fuel * scale, weight);
    if (has_velocity) {
      const openvdb::Vec3f current = accessors.velocity.getValue(coord);
      const openvdb::Vec3f incoming(sample.velocity.x, sample.velocity.y, sample.velocity.z);
      accessors.velocity.setValue(coord, current + (incoming - current) * weight);
    }
  });
}

/** Samples the triangles at roughly half a voxel so a surface emits continuously. */
void rasterize_surface(const Span<const SourceSample> samples,
                       const Span<const int3> corner_tris,
                       const Span<const int> corner_verts,
                       Accessors &accessors,
                       const openvdb::math::Transform &transform,
                       const SourceSettings &settings)
{
  const float spacing = std::max(settings.voxel_size * 0.5f, 1e-5f);
  for (const int3 &tri : corner_tris) {
    const SourceSample &a = samples[corner_verts[tri.x]];
    const SourceSample &b = samples[corner_verts[tri.y]];
    const SourceSample &c = samples[corner_verts[tri.z]];
    const float longest = std::max({math::distance(a.position, b.position),
                                    math::distance(b.position, c.position),
                                    math::distance(c.position, a.position)});
    const int steps = std::max(1, int(std::ceil(longest / spacing)));
    const float step = 1.0f / float(steps);
    for (int i = 0; i <= steps; i++) {
      for (int j = 0; j <= steps - i; j++) {
        const float u = float(i) * step;
        const float v = float(j) * step;
        const float w = 1.0f - u - v;
        SourceSample sample;
        sample.position = a.position * u + b.position * v + c.position * w;
        sample.density = a.density * u + b.density * v + c.density * w;
        sample.temperature = a.temperature * u + b.temperature * v + c.temperature * w;
        sample.fuel = a.fuel * u + b.fuel * v + c.fuel * w;
        sample.velocity = a.velocity * u + b.velocity * v + c.velocity * w;
        splat_sample(accessors, transform, sample, settings.radius, settings.scale);
      }
    }
  }
}

/** Fills everything inside the closed mesh with the average of the surface values. */
void fill_solid(const Span<const SourceSample> samples,
                const Span<const int3> corner_tris,
                const Span<const int> corner_verts,
                Accessors &accessors,
                const openvdb::math::Transform &transform,
                const SourceValues &mean_values,
                const SourceSettings &settings)
{
  Vector<float3> positions(samples.size());
  for (const int i : samples.index_range()) {
    positions[i] = samples[i].position;
  }
  /* `mesh_to_sdf_grid` takes mutable spans, so the shared arrays are copied here once. */
  Vector<int> verts(corner_verts.size());
  for (const int i : verts.index_range()) {
    verts[i] = corner_verts[i];
  }
  Vector<int3> tris(corner_tris.size());
  for (const int i : tris.index_range()) {
    tris[i] = corner_tris[i];
  }
  const bke::VolumeGrid<float> sdf = geometry::mesh_to_sdf_grid(
      positions,
      verts,
      tris,
      settings.voxel_size,
      std::max(settings.band_width, 2.0f * settings.voxel_size));
  if (!sdf) {
    return;
  }
  bke::VolumeTreeAccessToken token;
  const openvdb::GridBase &base = sdf.grid(token);
  if (base.type() != openvdb::FloatGrid::gridType()) {
    return;
  }
  const openvdb::FloatGrid &grid = static_cast<const openvdb::FloatGrid &>(base);
  openvdb::FloatGrid::ConstAccessor reader = grid.getConstAccessor();
  const openvdb::Vec3f velocity(mean_values.velocity.x,
                                mean_values.velocity.y,
                                mean_values.velocity.z);
  for (auto iter = grid.cbeginValueOn(); iter; ++iter) {
    if (iter.getValue() > 0.0f) {
      /* The SDF band reaches outwards, only the inside is a solid. */
      continue;
    }
    const Coord coord = iter.getCoord();
    const float density = mean_values.density * settings.scale;
    splat_value(accessors.density, coord, density, 1.0f);
    splat_signed_value(accessors.temperature, coord, mean_values.temperature * settings.scale, 1.0f);
    splat_value(accessors.fuel, coord, mean_values.fuel * settings.scale, 1.0f);
    accessors.velocity.setValue(coord, velocity);
  }
}

/** The values of one source voxel, stamped along a streak. */
struct StreakValues {
  float density = 0.0f;
  float temperature = 0.0f;
  float fuel = 0.0f;
  openvdb::Vec3f velocity{0.0f};
};

void stamp_streak(openvdb::FloatGrid::Accessor &density,
                  openvdb::FloatGrid::Accessor &temperature,
                  openvdb::FloatGrid::Accessor &fuel,
                  openvdb::Vec3fGrid::Accessor &velocity,
                  const Coord &coord,
                  const StreakValues &values)
{
  splat_value(density, coord, values.density, 1.0f);
  splat_signed_value(temperature, coord, values.temperature, 1.0f);
  splat_value(fuel, coord, values.fuel, 1.0f);
  if (values.velocity.lengthSqr() > 0.0f) {
    velocity.setValue(coord, values.velocity);
  }
}

Coord round_coord(const openvdb::Vec3d &index)
{
  return Coord(int(std::lround(index.x())),
               int(std::lround(index.y())),
               int(std::lround(index.z())));
}

/**
 * Stretches the rasterized grids along the velocity field.
 *
 * Every voxel that carries a velocity is stamped `Samples` times along `-velocity`, from the voxel
 * itself (so the current pose keeps its full value) back to the position it had at the start of the
 * shutter. The streak of a voxel is `|velocity| * shutter_time` meters long, so with a full frame
 * shutter it covers exactly the distance the emitter travelled since the previous frame and no gap
 * is left between two frames. A voxel whose streak is shorter than half a voxel is written as is.
 *
 * The velocity is written along with the scalars, so the solver advects the trail forward instead
 * of leaving it behind. Values are merged with the same rules as the rasterizer (`max` for the
 * positive fields, strongest value of either sign for the temperature), so overlapping streaks do
 * not add up and the source keeps its strength.
 */
void apply_motion_blur(openvdb::FloatGrid::Ptr &density,
                       openvdb::FloatGrid::Ptr &temperature,
                       openvdb::FloatGrid::Ptr &fuel,
                       openvdb::Vec3fGrid::Ptr &velocity,
                       const SourceSettings &settings,
                       SourceReport &report)
{
  const SourceMotionBlur &blur = settings.motion_blur;
  if (!blur.enabled || blur.shutter_time <= 0.0f) {
    return;
  }
  int samples = std::clamp(blur.samples, 1, 64);
  if (samples <= 1) {
    return;
  }
  const openvdb::math::Transform &transform = density->transform();
  const openvdb::Vec3d voxel_size = transform.voxelSize();
  if (voxel_size.x() <= 0.0 || voxel_size.y() <= 0.0 || voxel_size.z() <= 0.0) {
    return;
  }

  /* Every seed writes up to `samples` voxels into four grids. Solid sources can have millions of
   * interior voxels, so the requested count is clamped instead of freezing the node. */
  constexpr int64_t budget = 40'000'000;
  const int64_t seed_estimate = density->activeVoxelCount() +
                                temperature->activeVoxelCount() + fuel->activeVoxelCount() +
                                velocity->activeVoxelCount();
  if (seed_estimate > 0 && seed_estimate * int64_t(samples) > budget) {
    samples = int(std::max<int64_t>(1, budget / seed_estimate));
    report.motion_blur_clamped = true;
  }
  report.motion_blur_samples = samples;
  if (samples <= 1) {
    return;
  }

  openvdb::FloatGrid::Ptr blurred_density;
  openvdb::FloatGrid::Ptr blurred_temperature;
  openvdb::FloatGrid::Ptr blurred_fuel;
  openvdb::Vec3fGrid::Ptr blurred_velocity;
  {
    blurred_density = create_float_grid(transform.copy());
    blurred_temperature = create_float_grid(transform.copy());
    blurred_fuel = create_float_grid(transform.copy());
    blurred_velocity = openvdb::Vec3fGrid::create(openvdb::Vec3f(0.0f));
    blurred_velocity->setTransform(transform.copy());

    openvdb::FloatGrid::Accessor out_density = blurred_density->getAccessor();
    openvdb::FloatGrid::Accessor out_temperature = blurred_temperature->getAccessor();
    openvdb::FloatGrid::Accessor out_fuel = blurred_fuel->getAccessor();
    openvdb::Vec3fGrid::Accessor out_velocity = blurred_velocity->getAccessor();

    const openvdb::FloatGrid::ConstAccessor src_density = density->getConstAccessor();
    const openvdb::FloatGrid::ConstAccessor src_temperature = temperature->getConstAccessor();
    const openvdb::FloatGrid::ConstAccessor src_fuel = fuel->getConstAccessor();
    const openvdb::Vec3fGrid::ConstAccessor src_velocity = velocity->getConstAccessor();

    /* Four grids usually share their active voxels; a marker keeps the work at one streak each. */
    openvdb::Int32Grid::Ptr visited_grid = openvdb::Int32Grid::create(0);
    openvdb::Int32Grid::Accessor visited = visited_grid->getAccessor();

    const double shutter = double(blur.shutter_time);
    auto process = [&](const Coord &coord) {
      if (visited.getValue(coord) != 0) {
        return;
      }
      visited.setValue(coord, 1);

      StreakValues values;
      values.density = src_density.getValue(coord);
      values.temperature = src_temperature.getValue(coord);
      values.fuel = src_fuel.getValue(coord);
      values.velocity = src_velocity.getValue(coord);

      report.motion_blur_streak = std::max(report.motion_blur_streak,
                                           float(double(values.velocity.length()) * shutter));

      /* The displacement in index units, so no world<->index conversion is needed per sample. */
      const openvdb::Vec3d offset(values.velocity.x() / voxel_size.x() * shutter,
                                  values.velocity.y() / voxel_size.y() * shutter,
                                  values.velocity.z() / voxel_size.z() * shutter);
      const double reach = std::max({std::fabs(offset.x()),
                                     std::fabs(offset.y()),
                                     std::fabs(offset.z())});
      if (!(reach >= 0.5)) {
        stamp_streak(out_density, out_temperature, out_fuel, out_velocity, coord, values);
        return;
      }
      /* More samples than needed would only write the same voxel again. */
      const int steps = std::min(samples, int(std::ceil(reach)) + 1);
      for (int k = 0; k < steps; k++) {
        const double t = double(k) / double(steps - 1);
        const openvdb::Vec3d index(double(coord.x()) - offset.x() * t,
                                   double(coord.y()) - offset.y() * t,
                                   double(coord.z()) - offset.z() * t);
        stamp_streak(
            out_density, out_temperature, out_fuel, out_velocity, round_coord(index), values);
      }
    };

    for (auto iter = density->cbeginValueOn(); iter; ++iter) {
      process(iter.getCoord());
    }
    for (auto iter = temperature->cbeginValueOn(); iter; ++iter) {
      process(iter.getCoord());
    }
    for (auto iter = fuel->cbeginValueOn(); iter; ++iter) {
      process(iter.getCoord());
    }
    for (auto iter = velocity->cbeginValueOn(); iter; ++iter) {
      process(iter.getCoord());
    }
  }

  density = blurred_density;
  temperature = blurred_temperature;
  fuel = blurred_fuel;
  velocity = blurred_velocity;
}

}  // namespace

Volume *rasterize_source(const Span<const SourceSample> samples,
                         const Span<const int3> corner_tris,
                         const Span<const int> corner_verts,
                         const SourceValues &mean_values,
                         const SourceSettings &settings,
                         SourceReport *r_report)
{
  if (samples.is_empty()) {
    return nullptr;
  }
  const float voxel_size = std::max(1e-4f, settings.voxel_size);
  const float radius = std::max(settings.radius, 1e-5f);

  const openvdb::math::Transform::Ptr transform =
      openvdb::math::Transform::createLinearTransform(double(voxel_size));
  openvdb::FloatGrid::Ptr density = create_float_grid(transform);
  openvdb::FloatGrid::Ptr temperature = create_float_grid(transform);
  openvdb::FloatGrid::Ptr fuel = create_float_grid(transform);
  openvdb::Vec3fGrid::Ptr velocity = openvdb::Vec3fGrid::create(openvdb::Vec3f(0.0f));
  velocity->setTransform(transform);

  Accessors accessors{density->getAccessor(),
                      temperature->getAccessor(),
                      fuel->getAccessor(),
                      velocity->getAccessor()};

  const bool has_triangles = !corner_tris.is_empty() && !corner_verts.is_empty();
  switch (settings.mode) {
    case SourceMode::Points: {
      for (const SourceSample &sample : samples) {
        splat_sample(accessors, *transform, sample, radius, settings.scale);
      }
      break;
    }
    case SourceMode::Surface: {
      if (has_triangles) {
        rasterize_surface(samples, corner_tris, corner_verts, accessors, *transform, settings);
      }
      else {
        for (const SourceSample &sample : samples) {
          splat_sample(accessors, *transform, sample, radius, settings.scale);
        }
      }
      break;
    }
    case SourceMode::Solid: {
      if (has_triangles) {
        rasterize_surface(samples, corner_tris, corner_verts, accessors, *transform, settings);
        fill_solid(samples,
                   corner_tris,
                   corner_verts,
                   accessors,
                   *transform,
                   mean_values,
                   settings);
      }
      else {
        for (const SourceSample &sample : samples) {
          splat_sample(accessors, *transform, sample, radius, settings.scale);
        }
      }
      break;
    }
  }

  Volume *volume = BKE_id_new_nomain<Volume>(nullptr);
  SourceReport report_local;
  SourceReport &report = r_report != nullptr ? *r_report : report_local;
  apply_motion_blur(density, temperature, fuel, velocity, settings, report);
  density->tree().prune(1e-6f);
  temperature->tree().prune(1e-6f);
  fuel->tree().prune(1e-6f);
  velocity->tree().prune(openvdb::Vec3f(1e-6f));
  BKE_volume_grid_add_vdb(*volume, grids::density, density);
  BKE_volume_grid_add_vdb(*volume, grids::temperature, temperature);
  BKE_volume_grid_add_vdb(*volume, grids::fuel, fuel);
  BKE_volume_grid_add_vdb(*volume, grids::velocity, velocity);
  return volume;
}

#else /* WITH_OPENVDB */

Volume *rasterize_source(const Span<const SourceSample> /*samples*/,
                         const Span<const int3> /*corner_tris*/,
                         const Span<const int> /*corner_verts*/,
                         const SourceValues & /*mean_values*/,
                         const SourceSettings & /*settings*/,
                         SourceReport * /*r_report*/)
{
  return nullptr;
}

#endif /* WITH_OPENVDB */

}  // namespace blender::geometry::ignis
