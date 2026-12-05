/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo_nodes
 *
 * `Puncliga Glue`: marks the points of the simulated geometries so that the XPBD solver glues them
 * together.
 *
 * The node is the front end of a pair of compliant position constraints: every point with a
 * `puncliga_glue_group` of at least zero is attached to the points of the *other* bodies that share
 * its group id and lay within the glue radius in the rest pose. The solver builds the bonds, so the
 * node stays a pure attribute writer: it never refers to point indices, which is what makes the
 * glue survive `Join Geometry`, the type split of the `Puncliga Dynamics` asset and cloth tearing.
 *
 * The points of one connected island (one cloth, one soft body, one shape matched rigid piece) are
 * never glued to each other, so a lone cloth does not get stiffer and a sphere packed piece keeps
 * its shape matching instead of being welded point by point. Glue only acts *between* bodies.
 */

#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "BLI_math_vector.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_puncliga_glue_cc {

namespace attribute_names {
constexpr StringRefNull glue_group = "puncliga_glue_group";
constexpr StringRefNull glue_radius = "puncliga_glue_radius";
constexpr StringRefNull glue_compliance = "puncliga_glue_compliance";
constexpr StringRefNull glue_break_distance = "puncliga_glue_break_distance";
constexpr StringRefNull glue_break_force = "puncliga_glue_break_force";
constexpr StringRefNull glue_max_bonds = "puncliga_glue_max_bonds";
constexpr StringRefNull glue_repair = "puncliga_glue_repair";
constexpr StringRefNull glue_collide = "puncliga_glue_collide";
}  // namespace attribute_names

/**
 * Maps the `Softness` input to the XPBD compliance of the bonds.
 *
 * `Softness` is squared so the low end stays useful: 0.1 is still almost rigid, while 1.0 is a
 * compliant glue that sags under a few newtons. The scale is in m/N, the same unit as every other
 * compliance of the solver; like those, the effective stiffness also depends on the constraint
 * iteration count.
 */
constexpr float MAX_GLUE_COMPLIANCE = 1.0e-3f;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Geometry>("Geometry"_ustr)
      .propagate_all()
      .description("The input geometry with the glue attributes that `Puncliga Dynamics` reads");

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .is_default_link_socket()
      .description(
          "All simulated geometries that should stick together, usually the output of one or more "
          "`Init Puncliga Data` nodes joined into one geometry. Only points of *different* bodies "
          "are glued; a cloth or a rigid piece does not glue to itself");

  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .structure_type(StructureType::Field)
      .description("Points where this is true take part in the glue");
  b.add_input<decl::Int>("Group"_ustr)
      .default_value(0)
      .min(0)
      .structure_type(StructureType::Field)
      .description(
          "Only points with the same group id are glued to each other. Leave it at 0 to glue "
          "everything that touches, or feed a field (a `cluster_id`, a `piece_id` or a named "
          "attribute) to glue only the pieces of one cluster");

  {
    auto &panel = b.add_panel("Glue"_ustr).default_closed(false);
    panel.add_input<decl::Float>("Glue Radius"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Attach two points when they are closer than this in the rest pose. 0 uses the sum of "
            "their collision radii, i.e. points that touch also glue");
    panel.add_input<decl::Int>("Max Bonds Per Point"_ustr)
        .default_value(8)
        .min(1)
        .max(64)
        .description(
            "Upper bound of the bonds a point starts. Every pair of points is created once, by the "
            "point with the lower index, so this caps the bonds of that side; the number of bonds "
            "of a glued area is what makes it stiff, eight are much stiffer than one");
    panel.add_input<decl::Float>("Softness"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .description(
            "Compliance of the bonds. 0 welds the points together, 1 is a soft glue that sags. "
            "Like every XPBD compliance the effective stiffness also depends on `Constraint "
            "Iterations`");
    panel.add_input<decl::Bool>("Disable Collision"_ustr)
        .default_value(true)
        .description(
            "Skip the self contacts between the points of one glued assembly, so a glued fragment "
            "assembly behaves like one body and the contacts do not fight the glue. Turn it off to "
            "keep the pieces colliding while they are glued");
  }

  {
    auto &panel = b.add_panel("Break"_ustr).default_closed(false);
    panel.add_input<decl::Float>("Break Distance"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Break a bond when it is stretched further than this from its rest length (0 never "
            "breaks). A broken bond stays broken unless `Repair` is on");
    panel.add_input<decl::Float>("Break Force"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description(
            "Break a bond when the force it carries exceeds this in newtons (0 never breaks). The "
            "force is the XPBD multiplier divided by the substep time squared, so the threshold "
            "depends on the substep count like the compliance does");
    panel.add_input<decl::Bool>("Repair"_ustr)
        .default_value(false)
        .description(
            "Let a broken bond form again when the two points come back within the break distance "
            "of their rest pose. Without it a torn assembly stays torn");
  }
}

struct GlueSettings {
  float compliance;
  float break_distance;
  float break_force;
  float glue_radius;
  int max_bonds;
  bool repair;
  bool collide;
};

static void write_glue_component(bke::MutableAttributeAccessor attributes,
                                 const fn::FieldContext &field_context,
                                 const int points_num,
                                 const fn::Field<bool> &selection_field,
                                 const fn::Field<int> &group_field,
                                 const GlueSettings &settings,
                                 int64_t &r_selected_num)
{
  if (points_num == 0) {
    return;
  }
  fn::FieldEvaluator evaluator{field_context, points_num};
  evaluator.add(selection_field);
  evaluator.add(group_field);
  evaluator.evaluate();
  const VArray<bool> selection = evaluator.get_evaluated<bool>(0);
  const VArray<int> groups = evaluator.get_evaluated<int>(1);

  bke::SpanAttributeWriter<int> group_writer =
      attributes.lookup_or_add_for_write_only_span<int>(attribute_names::glue_group,
                                                        bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> radius_writer =
      attributes.lookup_or_add_for_write_only_span<float>(attribute_names::glue_radius,
                                                          bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> compliance_writer =
      attributes.lookup_or_add_for_write_only_span<float>(attribute_names::glue_compliance,
                                                          bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> break_distance_writer =
      attributes.lookup_or_add_for_write_only_span<float>(attribute_names::glue_break_distance,
                                                          bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> break_force_writer =
      attributes.lookup_or_add_for_write_only_span<float>(attribute_names::glue_break_force,
                                                          bke::AttrDomain::Point);
  bke::SpanAttributeWriter<int> max_bonds_writer =
      attributes.lookup_or_add_for_write_only_span<int>(attribute_names::glue_max_bonds,
                                                        bke::AttrDomain::Point);
  bke::SpanAttributeWriter<bool> repair_writer =
      attributes.lookup_or_add_for_write_only_span<bool>(attribute_names::glue_repair,
                                                         bke::AttrDomain::Point);
  bke::SpanAttributeWriter<bool> collide_writer =
      attributes.lookup_or_add_for_write_only_span<bool>(attribute_names::glue_collide,
                                                         bke::AttrDomain::Point);
  if (!group_writer || !radius_writer || !compliance_writer || !break_distance_writer ||
      !break_force_writer || !max_bonds_writer || !repair_writer || !collide_writer)
  {
    return;
  }

  int64_t selected_num = 0;
  for (const int i : IndexRange(points_num)) {
    const bool selected = selection[i];
    /* A group of -1 means "not glued", so a deselected point is simply left out. */
    group_writer.span[i] = selected ? std::max(groups[i], 0) : -1;
    radius_writer.span[i] = settings.glue_radius;
    compliance_writer.span[i] = settings.compliance;
    break_distance_writer.span[i] = settings.break_distance;
    break_force_writer.span[i] = settings.break_force;
    max_bonds_writer.span[i] = settings.max_bonds;
    repair_writer.span[i] = settings.repair;
    collide_writer.span[i] = settings.collide;
    selected_num += selected ? 1 : 0;
  }
  group_writer.finish();
  radius_writer.finish();
  compliance_writer.finish();
  break_distance_writer.finish();
  break_force_writer.finish();
  max_bonds_writer.finish();
  repair_writer.finish();
  collide_writer.finish();
  r_selected_num += selected_num;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Geometry"_ustr);
  const fn::Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const fn::Field<int> group_field = params.extract_input<Field<int>>("Group"_ustr);

  const float softness = math::clamp(params.get_input<float>("Softness"_ustr), 0.0f, 1.0f);
  GlueSettings settings;
  settings.compliance = softness * softness * MAX_GLUE_COMPLIANCE;
  settings.break_distance = std::max(params.get_input<float>("Break Distance"_ustr), 0.0f);
  settings.break_force = std::max(params.get_input<float>("Break Force"_ustr), 0.0f);
  settings.glue_radius = std::max(params.get_input<float>("Glue Radius"_ustr), 0.0f);
  settings.max_bonds = math::clamp(params.get_input<int>("Max Bonds Per Point"_ustr), 1, 64);
  settings.repair = params.get_input<bool>("Repair"_ustr);
  settings.collide = !params.get_input<bool>("Disable Collision"_ustr);

  int64_t selected_num = 0;
  if (Mesh *mesh = geometry.get_mesh_for_write()) {
    const bke::GeometryFieldContext field_context{*mesh, bke::AttrDomain::Point};
    write_glue_component(mesh->attributes_for_write(),
                         field_context,
                         mesh->verts_num,
                         selection_field,
                         group_field,
                         settings,
                         selected_num);
  }
  if (PointCloud *pointcloud = geometry.get_pointcloud_for_write()) {
    const bke::GeometryFieldContext field_context{*pointcloud};
    write_glue_component(pointcloud->attributes_for_write(),
                         field_context,
                         pointcloud->totpoint,
                         selection_field,
                         group_field,
                         settings,
                         selected_num);
  }
  if (Curves *curves_id = geometry.get_curves_for_write()) {
    bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const bke::CurvesFieldContext field_context{curves, bke::AttrDomain::Point};
    write_glue_component(curves.attributes_for_write(),
                         field_context,
                         curves.points_num(),
                         selection_field,
                         group_field,
                         settings,
                         selected_num);
  }

  if (selected_num == 0) {
    params.error_message_add(
        NodeWarningType::Info,
        TIP_("Puncliga Glue: no point was selected, nothing is glued"));
  }

  params.set_output("Geometry"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodePuncligaGlue"_ustr);
  ntype.ui_name = "Puncliga Glue";
  ntype.ui_description =
      "Glue the simulated cloth, soft body and rigid pieces together with compliant, breakable "
      "attachments";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  ntype.default_width = bke::NodeWidth::_240;
  blender::bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_puncliga_glue_cc
