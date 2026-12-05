"""Colors and metrics for the vertical node UI.

The node boxes follow the native node editor: the body uses the theme's
`node_backdrop`, the name band uses the theme color of the node class (the
"color tag"), and the socket dots use Blender's socket palette.

Everything here is expressed in graph units, which equal screen pixels at
``zoom == 1.0``.
"""

# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
NODE_MIN_WIDTH = 156.0
NODE_MAX_WIDTH = 560.0
NODE_CORNER = 5.0
GROUP_STACK_H = 12.0
FRAME_TITLE_H = 24.0
FRAME_PAD = 12.0
ZONE_NODE_PAD = 18.0
ZONE_ZONE_PAD = 6.0
ZONE_FILLET_RAD = 10.0
ZONE_FILL_ALPHA = 0.10
GROUP_STACK_STEP = 3.2
GROUP_STACK_INSET = 4.0
GROUP_STACK_CARD = 8.0

SOCKET_BAND_H = 11.0
NAME_BAND_H = 44.0

SOCKET_RADIUS = 4.5
SOCKET_SPACING = 62.0
SOCKET_HIT_PADDING = 4.0

ROW_GAP = 92.0
COL_GAP = 40.0
CLUSTER_GAP = 64.0
SNAP_GRID = 20.0
SNAP_THRESHOLD = 8.0

# --- horizontal ("field island") nodes -----------------------------------
# Value-only nodes are laid out left -> right like a VOP network: inputs on
# the left edge, outputs on the right edge, the title band on top.
H_NODE_MIN_WIDTH = 132.0
H_NODE_MAX_WIDTH = 520.0
H_NODE_MIN_HEIGHT = 60.0
H_TITLE_H = 30.0
H_SOCKET_SPACING = 21.0
H_SOCKET_PAD = 8.0
H_ROW_GAP = 22.0
H_COL_GAP = 46.0
H_ISLAND_GAP = 56.0
H_ELBOW_LEAD = 18.0
H_ELBOW_RADIUS = 12.0
VALUE_SIZE = 9.0

# --- collapsed islands ("chips") -----------------------------------------
CHIP_MIN_NODES = 6
CHIP_PAD = 10.0
CHIP_TITLE_H = 24.0
CHIP_MAX_WIDTH = 720.0
CHIP_LOD_ZOOM = 0.55
CHIP_SUMMARY_SIZE = 9.0
CHIP_TITLE_SIZE = 15.0

NAME_SIZE = 26.0
H_NAME_SIZE = 18.0
FRAME_TEXT_SIZE = 13.0
LABEL_SIZE = 9.5
HUD_SIZE = 11.0

# --- in-place top bar ----------------------------------------------------
# The vertical UI hides the native node editor header (it cannot be painted
# over and its buttons would sit behind our modal), so it draws its own bar
# in the top of the canvas with the only way back to the native graph.
TOPBAR_H = 30.0
TOPBAR_BUTTON_W = 148.0
TOPBAR_BUTTON_H = 20.0
TOPBAR_PAD = 10.0
TOPBAR_TEXT_SIZE = 12.0


def topbar_button_rect(region_w, region_h):
    """`Back to Native` button in region-local coordinates (bottom-left)."""
    x1 = region_w - TOPBAR_PAD
    x0 = x1 - TOPBAR_BUTTON_W
    cy = region_h - TOPBAR_H * 0.5
    return (x0, cy - TOPBAR_BUTTON_H * 0.5, x1, cy + TOPBAR_BUTTON_H * 0.5)

MIN_ZOOM = 0.2
MAX_ZOOM = 2.5
FIT_PADDING = 0.9
FIT_MAX_ZOOM = 1.35

# Below these zoom levels some details are skipped.
ZOOM_HIDE_LABELS = 0.55
ZOOM_HIDE_TEXT = 0.34


# --------------------------------------------------------------------------
# Fallbacks (default dark theme values, sampled from the native node editor)
# --------------------------------------------------------------------------
BACKGROUND = (0.086, 0.086, 0.086, 1.0)
GRID_DOT = (0.128, 0.128, 0.128, 1.0)
NODE_BODY = (0.188, 0.188, 0.188, 1.0)
NODE_OUTLINE = (1.0, 1.0, 1.0, 0.149)
NODE_SELECTED = (0.929, 0.341, 0.0, 1.0)
WIRE = (0.45, 0.45, 0.45, 1.0)

TEXT = (0.92, 0.92, 0.92, 1.0)
TEXT_NAME = (0.95, 0.95, 0.95, 1.0)
TEXT_LABEL = (0.80, 0.80, 0.80, 1.0)
TEXT_DIM = (0.55, 0.55, 0.55, 1.0)

BOX_SELECT = (0.929, 0.341, 0.0, 0.12)
BOX_SELECT_BORDER = (0.929, 0.341, 0.0, 0.85)
HUD_BG = (0.0, 0.0, 0.0, 0.35)
GUIDE_COLOR = (0.929, 0.341, 0.0, 0.55)

#: Frame ("Frame" node) body and title strip.
FRAME_BODY = (0.24, 0.24, 0.24, 0.55)
FRAME_TITLE = (0.32, 0.32, 0.32, 0.9)

# Theme property used for the name band ("color tag") of each node class.
CLASS_THEME_COLOR = {
    "geometry": "geometry_node",
    "input": "input_node",
    "output": "output_node",
    "converter": "converter_node",
    "vector": "vector_node",
    "attribute": "attribute_node",
    "group": "group_node",
    "interface": "group_socket_node",
    "shader": "shader_node",
    "texture": "texture_node",
    "color": "color_node",
    "filter": "filter_node",
    "matte": "matte_node",
    "distort": "distor_node",
    "script": "script_node",
    "zone": "simulation_zone",
    "other": "group_socket_node",
}

#: Fallback name band colors (used when the theme value is unavailable).
CLASS_FALLBACK_COLOR = {
    "geometry": (0.114, 0.447, 0.369, 1.0),
    "input": (0.510, 0.208, 0.298, 1.0),
    "output": (0.243, 0.137, 0.165, 1.0),
    "converter": (0.141, 0.384, 0.514, 1.0),
    "vector": (0.235, 0.235, 0.514, 1.0),
    "attribute": (0.114, 0.145, 0.275, 1.0),
    "group": (0.216, 0.278, 0.145, 1.0),
    "interface": (0.114, 0.114, 0.114, 1.0),
    "zone": (0.400, 0.255, 0.384, 1.0),
    "texture": (0.240, 0.200, 0.450, 1.0),
    "other": (0.114, 0.114, 0.114, 1.0),
}

#: Socket dot colors, straight from the native editor
#: (`std_node_socket_colors[]` in `editors/space_node/drawnode.cc`).
SOCKET_COLORS = {
    "VALUE": (0.630, 0.630, 0.630, 1.0),
    "VECTOR": (0.390, 0.390, 0.780, 1.0),
    "RGBA": (0.780, 0.780, 0.160, 1.0),
    "SHADER": (0.390, 0.780, 0.390, 1.0),
    "BOOLEAN": (0.800, 0.650, 0.840, 1.0),
    "INT": (0.350, 0.550, 0.360, 1.0),
    "STRING": (0.440, 0.700, 1.000, 1.0),
    "OBJECT": (0.930, 0.620, 0.360, 1.0),
    "IMAGE": (0.390, 0.220, 0.390, 1.0),
    "GEOMETRY": (0.000, 0.840, 0.640, 1.0),
    "COLLECTION": (0.960, 0.960, 0.960, 1.0),
    "TEXTURE": (0.620, 0.310, 0.640, 1.0),
    "MATERIAL": (0.920, 0.460, 0.510, 1.0),
    "ROTATION": (0.650, 0.390, 0.780, 1.0),
    "MENU": (0.400, 0.400, 0.400, 1.0),
    "MATRIX": (0.720, 0.200, 0.520, 1.0),
    "BUNDLE": (0.300, 0.500, 0.500, 1.0),
    "CLOSURE": (0.490, 0.490, 0.230, 1.0),
    "FONT": (0.390, 0.340, 0.260, 1.0),
    "INT_VECTOR": (0.360, 0.470, 0.610, 1.0),
}
SOCKET_COLOR_DEFAULT = (0.600, 0.600, 0.640, 1.0)


# --------------------------------------------------------------------------
# Node class detection (mirrors `node_get_colorid()` in the node editor)
# --------------------------------------------------------------------------
_ATTRIBUTE_NODES = {
    "GeometryNodeStoreNamedAttribute",
    "GeometryNodeInputNamedAttribute",
    "GeometryNodeRemoveAttribute",
    "GeometryNodeCaptureAttribute",
    "GeometryNodeInputNamedLayerSelection",
}

_CONVERTER_NODES = {
    "ShaderNodeMath",
    "ShaderNodeClamp",
    "ShaderNodeMapRange",
    "ShaderNodeMix",
    "ShaderNodeFloatCurve",
    "ShaderNodeValToRGB",
    "ShaderNodeCombineXYZ",
    "ShaderNodeSeparateXYZ",
    "ShaderNodeSeparateColor",
    "ShaderNodeCombineColor",
    "FunctionNodeCompare",
    "FunctionNodeBooleanMath",
    "FunctionNodeFloatToInt",
    "FunctionNodeRandomValue",
    "FunctionNodeAlignRotationToVector",
    "FunctionNodeRotateRotation",
    "FunctionNodeRotateVector",
    "FunctionNodeAxesToRotation",
    "FunctionNodeEulerToRotation",
    "FunctionNodeRotationToEuler",
    "FunctionNodeRotationToAxisAngle",
    "FunctionNodeAxisAngleToRotation",
    "FunctionNodeQuaternionToRotation",
    "GeometryNodeSwitch",
    "GeometryNodeIndexSwitch",
    "GeometryNodeMenuSwitch",
}

_VECTOR_NODES = {
    "ShaderNodeVectorMath",
    "ShaderNodeVectorRotate",
    "ShaderNodeVectorTransform",
    "ShaderNodeVectorCurve",
}

_ZONE_NODES = {
    "GeometryNodeSimulationInput",
    "GeometryNodeSimulationOutput",
    "GeometryNodeRepeatInput",
    "GeometryNodeRepeatOutput",
    "GeometryNodeForeachGeometryElementInput",
    "GeometryNodeForeachGeometryElementOutput",
    "GeometryNodeClosureInput",
    "GeometryNodeClosureOutput",
}


def node_class(node) -> str:
    idname = node.bl_idname
    if idname in _ZONE_NODES:
        return "zone"
    if idname in {"NodeGroupInput", "NodeGroupOutput"}:
        return "interface"
    if idname in _ATTRIBUTE_NODES:
        return "attribute"
    if idname in _CONVERTER_NODES:
        return "converter"
    if idname in _VECTOR_NODES:
        return "vector"
    if idname.startswith("ShaderNodeTex"):
        return "texture"
    if idname == "GeometryNodeViewer":
        return "output"
    if idname.startswith("GeometryNodeInput") or idname.startswith("FunctionNodeInput"):
        return "input"
    if node.type == 'GROUP' or idname == "NodeGroup":
        return "group"
    if idname.startswith("GeometryNode"):
        return "geometry"
    if idname.startswith("ShaderNode"):
        return "shader"
    if idname.startswith("FunctionNode"):
        return "converter"
    if idname == "NodeFrame":
        return "other"
    if idname == "NodeReroute":
        return "other"
    return "other"


def is_group(node) -> bool:
    """True for group instance nodes (they show the group's color tag)."""
    return getattr(node, "type", "") == 'GROUP' or node.bl_idname == "NodeGroup"


#: Node group color tag (the "Color Tag" of the group asset) -> theme color.
COLOR_TAG_THEME = {
    "GEOMETRY": "geometry_node",
    "INPUT": "input_node",
    "OUTPUT": "output_node",
    "CONVERTER": "converter_node",
    "VECTOR": "vector_node",
    "ATTRIBUTE": "attribute_node",
    "GROUP": "group_node",
    "INTERFACE": "group_socket_node",
    "COLOR": "color_node",
    "FILTER": "filter_node",
    "MATTE": "matte_node",
    "DISTORT": "distor_node",
    "TEXTURE": "texture_node",
    "SHADER": "shader_node",
    "SCRIPT": "script_node",
    "PATTERN": "converter_node",
    "NONE": "group_node",
}

COLOR_TAG_CLASS = {
    "GEOMETRY": "geometry",
    "INPUT": "input",
    "OUTPUT": "output",
    "CONVERTER": "converter",
    "VECTOR": "vector",
    "ATTRIBUTE": "attribute",
    "GROUP": "group",
    "INTERFACE": "interface",
    "COLOR": "converter",
    "FILTER": "converter",
    "MATTE": "other",
    "DISTORT": "other",
    "TEXTURE": "other",
    "SHADER": "shader",
    "SCRIPT": "other",
    "PATTERN": "converter",
    "NONE": "group",
}


#: Zone node types: input idname -> (theme color property, display label).
ZONE_TYPES = {
    "GeometryNodeSimulationInput": ("simulation_zone", "Simulation"),
    "GeometryNodeRepeatInput": ("repeat_zone", "Repeat"),
    "GeometryNodeForeachGeometryElementInput": ("foreach_zone", "For Each Element"),
    "GeometryNodeHWAccelerateInput": ("hw_accelerate_zone", "HW Accelerate"),
}


def zone_info(node):
    """(theme property, label) for zone input/output nodes, else None."""
    idname = node.bl_idname
    info = ZONE_TYPES.get(idname)
    if info is None and idname.endswith("Output"):
        info = ZONE_TYPES.get(idname[:-len("Output")] + "Input")
    return info


def is_zone_node(node) -> bool:
    return zone_info(node) is not None


def is_zone_input(node) -> bool:
    return node.bl_idname in ZONE_TYPES


def zone_label(node) -> str:
    info = zone_info(node)
    if info is None:
        return ""
    label = getattr(node, "label", "")
    return label if label else info[1]


def zone_color(node, theme_ed=None) -> tuple:
    info = zone_info(node)
    prop = info[0] if info else "simulation_zone"
    if theme_ed is not None:
        try:
            c = getattr(theme_ed, prop)
            return (c[0], c[1], c[2], c[3] if len(c) > 3 else 1.0)
        except Exception:
            pass
    return CLASS_FALLBACK_COLOR["zone"]


def socket_color(socket) -> tuple:
    return SOCKET_COLORS.get(socket.type, SOCKET_COLOR_DEFAULT)


def name_band_color(node, theme=None) -> tuple:
    """Name band ("color tag") color, following the node class.

    Group instance nodes use the color tag of the group they reference.
    Zone nodes use the color of their zone type (simulation / repeat / ...).
    """
    if is_zone_node(node):
        return zone_color(node, theme)
    tag = None
    if is_group(node):
        group_tree = getattr(node, "node_tree", None)
        if group_tree is not None:
            tag = getattr(group_tree, "color_tag", "NONE")
    if tag is not None:
        prop = COLOR_TAG_THEME.get(tag, "group_node")
        if theme is not None:
            try:
                c = getattr(theme, prop)
                return (c[0], c[1], c[2], c[3] if len(c) > 3 else 1.0)
            except Exception:
                pass
        cls = COLOR_TAG_CLASS.get(tag, "group")
        return CLASS_FALLBACK_COLOR.get(cls, CLASS_FALLBACK_COLOR["group"])

    cls = node_class(node)
    if theme is not None:
        prop = CLASS_THEME_COLOR.get(cls)
        if prop:
            try:
                c = getattr(theme, prop)
                return (c[0], c[1], c[2], c[3] if len(c) > 3 else 1.0)
            except Exception:
                pass
    return CLASS_FALLBACK_COLOR.get(cls, CLASS_FALLBACK_COLOR["other"])
