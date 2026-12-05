"""Sidebar panels: node parameters (with promote buttons) and view controls."""

from __future__ import annotations

import bpy
from bpy.types import Panel

from . import layout as layout_mod
from . import ops as ops_mod
from . import registry
from . import socket_panels
from . import theme


_BASE_NODE_PROPS = None

#: Node properties that are handled elsewhere or are not useful in a panel.
_SKIP_NODE_PROPS = {
    "node_tree", "parent", "id_data", "internal_links", "inputs", "outputs",
    "panel_states", "rna_type", "type", "location", "location_absolute", "width",
    "height", "dimensions", "name", "label", "select", "show_options", "show_preview",
    "hide", "mute", "use_custom_color", "color", "color_tag", "warning_propagation",
    "show_texture", "bl_idname", "bl_label", "bl_description", "bl_icon",
    "bl_static_type", "bl_width_default", "bl_width_min", "bl_width_max",
    "bl_height_default", "bl_height_min", "bl_height_max",
}


def _node_setting_props(node):
    """RNA properties defined by the node type itself (menus, toggles, values)."""
    global _BASE_NODE_PROPS
    if _BASE_NODE_PROPS is None:
        _BASE_NODE_PROPS = set(bpy.types.Node.bl_rna.properties.keys())
    props = []
    for prop in node.bl_rna.properties:
        if prop.identifier in _BASE_NODE_PROPS or prop.identifier in _SKIP_NODE_PROPS:
            continue
        if prop.type not in {'BOOLEAN', 'INT', 'FLOAT', 'ENUM', 'STRING', 'VECTOR',
                             'COLOR'}:
            continue
        if prop.is_readonly:
            continue
        props.append(prop)
    return props


def _removable_sockets(tree, node):
    """Names of the dynamic sockets shown with a remove button."""
    if node.bl_idname in ops_mod.GROUP_NODES:
        in_out = "INPUT" if node.bl_idname == "NodeGroupInput" else "OUTPUT"
        names = []
        try:
            items = list(tree.interface.items_tree)
        except Exception:
            return names
        for item in items:
            if getattr(item, "item_type", "") != "SOCKET":
                continue
            if getattr(item, "in_out", "") == in_out:
                names.append(item.name)
        return names
    spec = ops_mod.ITEM_SPECS.get(node.bl_idname)
    if spec is None:
        return []
    collection, _attr, _style = ops_mod._item_owner(node, spec)
    if collection is None:
        return []
    names = [item.name for item in collection]
    if node.bl_idname in {"GeometryNodeSimulationOutput", "GeometryNodeSimulationInput",
                          "GeometryNodeRepeatOutput", "GeometryNodeRepeatInput"}:
        # The first state item is the fixed "Geometry" state.
        names = names[1:]
    return names


def _is_geometry_node_editor(context):
    space = context.space_data
    return (space is not None and space.type == 'NODE_EDITOR' and
            space.tree_type == 'GeometryNodeTree')


def _has_default_value(socket) -> bool:
    try:
        return "default_value" in socket.bl_rna.properties
    except Exception:
        return False


def _is_forced_visible(node, socket) -> bool:
    """Sockets that can not be hidden (geometry, interface nodes, ...)."""
    if socket.type == 'GEOMETRY':
        return True
    if node.bl_idname in {"NodeGroupInput", "NodeGroupOutput"}:
        return True
    return not layout_mod.node_has_geometry(node)


class DILAPIDO_PT_vertical_parameters(Panel):
    """Parameters of the active node (shown instead of drawing them in the node)"""

    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Dilapido"
    bl_label = "Parameters"

    @classmethod
    def poll(cls, context):
        return _is_geometry_node_editor(context)

    def draw(self, context):
        layout = self.layout
        node = context.active_node
        if node is None:
            layout.label(text="Select a node", icon='INFO')
            return

        tree = node.id_data
        editable = bool(getattr(tree, "is_editable", True))
        col = layout.column()
        col.enabled = editable

        header = col.row(align=True)
        header.label(text=node.bl_label, icon=node.bl_icon)
        col.prop(node, "name", text="Name")
        col.prop(node, "label", text="Label")
        row = col.row(align=True)
        row.prop(node, "mute", text="Mute")
        row.prop(node, "show_options", text="Options")

        if theme.is_group(node):
            try:
                col.prop(node, "node_tree", text="Group")
            except Exception:
                pass

        # Node type properties: operation / dimension / pattern dropdowns and
        # toggles such as "Normalize" on the noise textures.
        settings = _node_setting_props(node)
        if settings:
            col.separator()
            col.label(text="Settings")
            for prop in settings:
                try:
                    col.prop(node, prop.identifier, text=prop.name)
                except Exception:
                    pass

        col.separator()
        col.label(text="Inputs")
        for socket in node.inputs:
            if socket.hide or socket.is_unavailable:
                continue
            if layout_mod.is_extend_socket(socket):
                row = col.row(align=True)
                row.label(text="New socket (drag a link here)", icon='ADD')
                continue
            row = col.row(align=True)
            self._draw_promote_button(row, node, socket)
            label = socket_panels.socket_label(tree, node, socket)
            if socket.is_linked:
                row.label(text=f"{label}  (linked)", icon='LINKED')
            elif socket.type == 'MENU':
                try:
                    row.prop(socket, "default_value", text=label)
                except Exception:
                    row.label(text=label)
            elif _has_default_value(socket):
                row.prop(socket, "default_value", text=label)
            else:
                row.label(text=label)

        outputs = [s for s in node.outputs
                   if not s.hide and not s.is_unavailable and
                   not layout_mod.is_extend_socket(s)]
        if outputs:
            col.separator()
            col.label(text="Outputs")
            for socket in outputs:
                row = col.row(align=True)
                self._draw_promote_button(row, node, socket)
                row.label(text=socket_panels.socket_label(tree, node, socket))

        # Dynamic sockets (group interface / simulation / repeat / capture / ...).
        supports_sockets = (node.bl_idname in ops_mod.GROUP_NODES or
                            node.bl_idname in ops_mod.ITEM_SPECS)
        if supports_sockets:
            col.separator()
            header = col.row(align=True)
            header.label(text="Sockets")
            op = header.operator("dilapido.vertical_ui_socket_add", text="Add",
                                 icon='ADD')
            op.node_name = node.name
            op.socket_type = 'FLOAT'
            for name in _removable_sockets(tree, node):
                row = col.row(align=True)
                row.label(text=name)
                op = row.operator("dilapido.vertical_ui_socket_remove", text="",
                                  icon='REMOVE')
                op.node_name = node.name
                op.socket_name = name

        # A few native nodes draw their own widgets (e.g. the HW Accelerate
        # backend dropdown); keep them reachable.
        if "Accelerate" in node.bl_idname:
            col.separator()
            sub = col.column()
            sub.label(text="Node Panel")
            sub.template_node_inputs(node)

    @staticmethod
    def _draw_promote_button(row, node, socket):
        visible = layout_mod.socket_visible(node, socket)
        forced = _is_forced_visible(node, socket)
        sub = row.row(align=True)
        sub.enabled = not forced
        op = sub.operator(
            "dilapido.vertical_ui_promote",
            text="",
            icon='RADIOBUT_ON' if visible else 'RADIOBUT_OFF',
            emboss=False,
        )
        op.node_name = node.name
        op.socket_identifier = socket.identifier


class DILAPIDO_PT_vertical_frame_rename(Panel):
    """Small popup to name a frame right after `F` created it"""

    bl_label = "Rename Frame"
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'WINDOW'

    @classmethod
    def poll(cls, context):
        node = context.active_node
        return node is not None and node.bl_idname == "NodeFrame"

    def draw(self, context):
        node = context.active_node
        self.layout.prop(node, "label", text="Name")


class DILAPIDO_PT_vertical_view(Panel):
    """Vertical node graph window"""

    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Dilapido"
    bl_label = "Vertical UI"

    @classmethod
    def poll(cls, context):
        return _is_geometry_node_editor(context)

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        state = registry.get(context.area)

        if state is None:
            col.operator("dilapido.open_vertical_ui", icon='WINDOW')
            col.label(text="Shows this editor as a vertical graph", icon='BLANK1')
            return

        col.operator("dilapido.vertical_ui_relayout", icon='NODETREE')
        col.operator("dilapido.vertical_ui_respect_original", icon='SORTALPHA')
        col.operator("dilapido.vertical_ui_fit", icon='VIEWZOOM')
        col.separator()
        col.operator("dilapido.close_vertical_ui", text="Back to Native",
                     icon='BACK')

        space = context.space_data
        tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
        if tree is not None:
            box = col.box()
            box.label(text=f"Tree: {tree.name}")
            box.label(text=f"Nodes: {len(tree.nodes)}")
            box.label(text=f"Zoom: {state.zoom * 100:.0f}%")

            field = col.box()
            field.label(text="Field Islands")
            try:
                tree_keys = set(tree.keys())
            except Exception:
                tree_keys = set()
            if layout_mod.TREE_FIELD_LAYOUT in tree_keys:
                field.prop(tree, '["%s"]' % layout_mod.TREE_FIELD_LAYOUT,
                           text="Horizontal")
            else:
                field.label(text="Horizontal: On")
            if layout_mod.TREE_CHIP_THRESHOLD in tree_keys:
                field.prop(tree, '["%s"]' % layout_mod.TREE_CHIP_THRESHOLD,
                           text="Chip above")
            else:
                field.label(text="Chip above: %d" % layout_mod.chip_threshold(tree))
            if state.focus is not None:
                field.operator("dilapido.vertical_ui_exit_island", icon='BACK')
                field.operator("dilapido.vertical_ui_toggle_chip",
                               text="Expand Island", icon='FULLSCREEN_EXIT')
            else:
                field.operator("dilapido.vertical_ui_enter_island",
                               icon='FULLSCREEN_ENTER')
                field.operator("dilapido.vertical_ui_toggle_chip",
                               text="Collapse / Expand", icon='SORTALPHA')

            original = col.box()
            original.label(text="Original Layout")
            if "dilapido_spacing" in tree.keys():
                original.prop(tree, '["dilapido_spacing"]', text="Spacing")
            else:
                original.label(text="Spacing: 1.00")
            op = original.operator("dilapido.vertical_ui_respect_original",
                                   icon='SORTALPHA')
            try:
                op.spacing = float(tree.get("dilapido_spacing", 1.0))
            except Exception:
                pass


classes = (
    DILAPIDO_PT_vertical_parameters,
    DILAPIDO_PT_vertical_frame_rename,
    DILAPIDO_PT_vertical_view,
)
