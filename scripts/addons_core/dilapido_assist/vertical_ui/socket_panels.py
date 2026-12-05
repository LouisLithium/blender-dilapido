"""Panel membership of node sockets.

Blender does not expose which *panel* a socket lives in through RNA for
built-in nodes, so this module combines three sources:

* node groups and group input/output nodes: the interface item's parent chain
  (`NodeTreeInterfaceSocket.parent`), exact and including nested panels,
* the For Each Element zone output: its generated sockets are recognized by
  their `Generation_` identifier prefix,
* `BUILTIN_PANELS`, generated once from the node declaration sources of this
  fork (panel name -> socket names). Re-generate it when a panel changes.
"""

from __future__ import annotations

BUILTIN_PANELS = {

    "GeometryNodeDilapidoForce": (
        ("Disturbance", ("Disturbance", "Disturbance Scale", "Disturbance Speed", "Disturbance Octaves", "Disturbance Lacunarity", "Disturbance Roughness", "Disturbance Seed", "Disturbance Remap")),
        ("Turbulence", ("Turbulence", "Turbulence Scale", "Turbulence Speed", "Turbulence Octaves", "Turbulence Lacunarity", "Turbulence Roughness", "Turbulence Seed", "Turbulence Remap")),
    ),
    "GeometryNodeDistributePoints": (
        ("Surface", ("Relax", "Relax Iterations", "Relax Strength")),
        ("Volume", ("Lattice")),
        ("Jitter", ("Jitter", "Jitter Layer", "Seed")),
    ),
    "GeometryNodeFractureCluster": (
        ("Cluster Constraints", ("Inter Cluster Tolerance", "Constraint Type", "Soft Frequency", "Soft Damping", "Fallback", "Harden Time", "Break Impulse", "Break Distance", "Break Angle")),
    ),
    "GeometryNodeGetAttributeNames": (
        ("Filter Data Type", ("Filter Data Type", "Data Type")),
        ("Filter Domain", ("Filter Domain", "Domain")),
    ),
    "GeometryNodeGridToPoints": (
        ("Voxel Index", ("X", "Y", "Z", "Is Tile", "Extent")),
    ),
    "GeometryNodeInitIgnisData": (
        ("Fields", ("Density", "Temperature", "Fuel", "Velocity")),
    ),
    "GeometryNodeInitPuncligaData": (
        ("Shared", ("Mass", "Friction", "Collision Radius", "Piece ID", "Emission", "Emission Spacing", "Emission Velocity Jitter", "Pin", "Invert Pin")),
        ("Cloth", ("Stretchiness", "Bendiness", "Linear Damping", "Self Collision", "Contact Thickness", "Tear", "Tear Mode", "Tear Threshold", "Tear Edge Group", "Voronoi Scale")),
        ("Fluid", ("Rest Density", "Particle Radius", "Viscosity", "Damping", "Vorticity", "Surface Tension", "Boundary Particles", "Boundary Friction", "Negative Pressure Limit", "Coupling", "Coupling Compliance")),
        ("Soft Body", ("Density", "Volume Compliance", "Edge Compliance", "Soft Body Self Collision", "Soft Body Contact Thickness")),
        ("Hair", ("Hair Stretchiness", "Hair Bendiness", "Hair Root Bendiness", "Hair Linear Damping", "Hair Angular Damping", "Hair Self Collision", "Hair Contact Thickness", "Same Strand Collision", "Guide Tether", "Tether Compliance", "Hair Thickness", "Root Pin", "Root Rotation Pin")),
        ("Rigid", ("Rigid Density", "Rigid Linear Damping", "Rigid Self Collision", "Rigid Contact Thickness")),
        ("Shape Matching", ("Shape Matching", "Shape Group", "Shape Stiffness")),
        ("Grain", ("Grain Density", "Grain Linear Damping", "Grain Contact Softness", "Grain Contact Thickness", "Grain Restitution", "Clump", "Clump Radius", "Clump Strength", "Break Strain", "Break Fraction", "Re-clump Delay", "Clump Min Size", "Clump Max Size", "Clump Speed")),
    ),
    "GeometryNodeInitTexturaData": (
        ("Shared", ("Density", "Particle Radius", "Particle Volume", "Mass", "Damping", "Initial Velocity", "Emission", "Emission Spacing", "Emission Velocity Jitter")),
        ("Fluid", ("Bulk Modulus", "Viscosity", "Tensile Stress", "Surface Tension")),
        ("Sand", ("Young's Modulus", "Poisson Ratio", "Friction Angle", "Cohesion", "Damage Rate")),
        ("Snow", ("Snow Young's Modulus", "Snow Poisson Ratio", "Snow Friction Angle", "Snow Cohesion", "Snow Wall Friction", "Adhesion", "Tensile Strength", "Compression Limit", "Stretch Limit", "Hardening", "Snow Damage Rate")),
    ),
    "GeometryNodeInputVoxelIndex": (
        ("Tile", ("Is Tile", "Extent X", "Extent Y", "Extent Z")),
    ),
    "GeometryNodePointDeform": (
        ("Capture", ("Radius", "Minimum Points", "Maximum Points", "Falloff", "Use Connectivity", "Group ID")),
        ("Deform", ("Mode", "Blend")),
    ),
    "GeometryNodePuncligaGlue": (
        ("Glue", ("Glue Radius", "Max Bonds Per Point", "Softness", "Disable Collision")),
        ("Break", ("Break Distance", "Break Force", "Repair")),
    ),
    "GeometryNodePuncligaSpherePacking": (
        ("Packing", ("Spacing", "Min Radius", "Max Radius", "Radius Scale", "Surface Offset", "Overlap", "Jitter", "Seed", "Shape Group")),
        ("Limits", ("Max Spheres")),
    ),
    "GeometryNodeRBDCollider": (
        ("Physics", ("Sweep", "Deforming", "Boundary", "Invert", "Edge Contacts", "Margin", "Softness", "Error Threshold", "Filter")),
    ),
    "GeometryNodeRBDConstraintFromPieces": (
        ("Constraints", ("Constraint Type", "Soft Frequency", "Soft Damping", "Fallback", "Harden Time", "Break Impulse", "Break Distance", "Break Angle")),
    ),
    "GeometryNodeRBDJoint": (
        ("Joint", ("Joint Type", "Hinge Min", "Hinge Max", "Slider Min", "Slider Max", "Soft Frequency", "Soft Damping")),
        ("Motor", ("Motor State", "Motor Target", "Motor Max Force", "Motor Frequency", "Motor Damping", "Motor Friction")),
        ("Bodies", ("Body A", "Body B", "Axis", "Normal")),
        ("Break", ("Break Impulse", "Break Distance", "Break Angle")),
        ("Options", ("Disable Collision", "Joint Role", "Joint ID Offset")),
    ),
    "GeometryNodeRBDVehicleController": (
        ("Vehicle", ("Chassis Piece ID", "Wheel Radius", "Forward Axis")),
        ("Control", ("Target Speed", "Throttle", "Brake", "Steer")),
        ("Path", ("Path Follow", "Lookahead", "Steer Gain", "Max Steer", "Steer Smoothing", "Arrive Radius")),
        ("Joints", ("Drive Role", "Steer Role")),
    ),
    "GeometryNodeRemesh": (
        ("Element Sizing", ("Edge Lengths", "Target Size", "Relative Density", "Min Size", "Max Size", "Gradation")),
        ("Meshing", ("Iterations", "Smoothing", "Preserve Sharp Edges", "Sharp Angle", "Preserve UV Seams")),
    ),
    "GeometryNodeRigidBodySolver": (
        ("Solver", ("Substeps", "Constraint Iterations", "Speed Limit", "Max Speed", "Velocity Transfer", "Max Transfer Speed", "Max Transfer Angular", "Threads", "Allow Sleeping", "Wake All", "Sleep Threshold", "Time Before Sleep", "Ignore Initial Overlap", "Sweep Colliders", "Wake On Break", "Warm Start", "Glued Pieces Collide", "Rebase Joints", "Gravity", "Solver Path")),
    ),
    "GeometryNodeSampleSoundFrequencies": (
        ("FFT", ("FFT Size", "Window Function")),
    ),
    "GeometryNodeStringToCurves": (
        ("Alignment", ("Align X", "Align Y", "Pivot Point")),
        ("Spacing", ("Character Spacing", "Word Spacing", "Line Spacing")),
        ("Text Box", ("Overflow", "Text Box Width", "Text Box Height")),
    ),
    "GeometryNodeTransferAttributes": (
        ("Target IDs", ("Target Point ID", "Target Edge ID", "Target Face ID", "Target Corner ID", "Target Curve ID", "Target Instance ID")),
        ("Source IDs", ("Source Point ID", "Source Edge ID", "Source Face ID", "Source Corner ID", "Source Curve ID", "Source Instance ID")),
    ),
    "GeometryNodeXPBDSolver": (
        ("Solver", ("Substeps", "Constraint Iterations", "Self Collision", "Contact Thickness", "Hair Self Collision", "Hair Contact Thickness", "Same Strand Collision", "Solver Path")),
        ("Interpolation Range", ("Begin", "End")),
    ),
}

#: Panels whose sockets are created dynamically (identifier prefixes).
PANEL_IDENTIFIER_HINTS = {
    "GeometryNodeForeachGeometryElementOutput": (
        ("Generated", ("Generation_", "__extend__generation")),
    ),
}

GROUP_NODES = {"NodeGroupInput", "NodeGroupOutput"}


def _interface_panel(tree, identifier):
    """Panel path of an interface socket, following nested panels."""
    if tree is None or not identifier:
        return ""
    try:
        items = list(tree.interface.items_tree)
    except Exception:
        return ""
    item = None
    for candidate in items:
        if getattr(candidate, "item_type", "") != "SOCKET":
            continue
        if getattr(candidate, "identifier", "") == identifier:
            item = candidate
            break
    if item is None:
        return ""
    names = []
    parent = getattr(item, "parent", None)
    while parent is not None:
        name = getattr(parent, "name", "")
        if name:
            names.append(name)
        parent = getattr(parent, "parent", None)
    names.reverse()
    return " / ".join(names)


def socket_panel(tree, node, socket):
    """Name of the panel the socket belongs to ("" when it is not in one)."""
    if node is None or socket is None:
        return ""
    idname = node.bl_idname
    if idname in GROUP_NODES:
        return _interface_panel(node.id_data, socket.identifier)
    if getattr(node, "type", "") == "GROUP" or idname == "NodeGroup":
        return _interface_panel(getattr(node, "node_tree", None), socket.identifier)

    hints = PANEL_IDENTIFIER_HINTS.get(idname)
    if hints:
        identifier = socket.identifier or ""
        for panel_name, prefixes in hints:
            if any(identifier.startswith(prefix) for prefix in prefixes):
                return panel_name

    for panel_name, names in BUILTIN_PANELS.get(idname, ()):
        if socket.name in names:
            return panel_name
    return ""


def socket_label(tree, node, socket):
    """`Name (Panel)` for labels and tooltips."""
    name = (socket.name if socket is not None else "") or "Socket"
    panel = socket_panel(tree, node, socket)
    return f"{name} ({panel})" if panel else name

