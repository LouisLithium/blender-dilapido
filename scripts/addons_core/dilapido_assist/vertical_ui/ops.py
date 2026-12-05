"""Operators: open the vertical window, its modal handler and small helpers."""

from __future__ import annotations

import time

import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy.types import Menu, Operator

from . import layout, registry, theme, view


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _tree_of(space):
    return getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)


def _same_tree_areas(window, tree):
    """Node editor areas in this window that show the same tree."""
    areas = []
    if window is None or window.screen is None or tree is None:
        return areas
    for candidate in window.screen.areas:
        if candidate.type != 'NODE_EDITOR':
            continue
        space = candidate.spaces.active
        if space is None or getattr(space, "tree_type", "") != 'GeometryNodeTree':
            continue
        if _tree_of(space) is tree:
            areas.append(candidate)
    return areas


def _enter_vertical(context):
    """Turn the current node editor (and same-tree siblings) into the vertical UI."""
    area = context.area
    if area is None or area.type != 'NODE_EDITOR':
        return False
    space = area.spaces.active
    if space is None or getattr(space, "tree_type", "") != 'GeometryNodeTree':
        return False
    tree = _tree_of(space)
    if tree is None:
        return False
    window = context.window
    if window is None:
        return False

    try:
        if "dilapido_spacing" not in tree.keys():
            tree["dilapido_spacing"] = 1.0
    except Exception:
        pass
    layout.ensure_tree_settings(tree)

    # A split node editor may show the same tree in several areas. Enter the
    # vertical UI in all of them, otherwise the other area keeps showing the
    # native graph (the "bottom strip" in split layouts).
    targets = [area]
    for candidate in _same_tree_areas(window, tree):
        if candidate is not area:
            targets.append(candidate)

    entered = False
    for target in targets:
        if registry.get(target) is not None:
            continue
        target_space = target.spaces.active
        state = registry.add(target, window)
        state.zoom = 1.0
        state.needs_fit = True
        state.focus = None
        state.hover = None
        state.mouse = None
        try:
            state.prev_show_region_ui = bool(target_space.show_region_ui)
            target_space.show_region_ui = True
        except Exception:
            pass
        # The native header cannot be painted over (it is its own region) and
        # its buttons would sit behind our modal, so hide it and draw our own
        # bar with the "Back to Native" button instead.
        registry.set_vertical_chrome(state, target_space)

        region = registry.window_region(target)
        if region is None:
            continue
        with context.temp_override(window=window, area=target, region=region):
            bpy.ops.dilapido.vertical_ui_modal('INVOKE_DEFAULT')
        _schedule_sidebar_category(target.as_pointer())
        target.tag_redraw()
        entered = True

        # Hiding the header makes Blender re-run the region layout. With a
        # toolbar/shelf that was open before, that update restores it, leaving
        # an uncovered strip; fix it once more after the layout settles. Do
        # this for every area (a split editor can have several).
        def _chrome_tick(state=state):
            if registry.is_shutting_down():
                return None
            current = registry.get_by_ptr(state.area_ptr)
            if current is None:
                return None
            registry.request_chrome_fix(current)
            return None

        bpy.app.timers.register(_chrome_tick, first_interval=0.25)

    return entered


def _schedule_fit(state, delay=0.35):
    """Fit once more after the first redraw (the region size is stale before)."""

    def _tick():
        if registry.is_shutting_down():
            return None
        current = registry.get_by_ptr(state.area_ptr)
        if current is None:
            return None
        registry.fit_state(current)
        area = registry.find_area(current)
        if area is not None:
            area.tag_redraw()
        return None

    bpy.app.timers.register(_tick, first_interval=delay)


def _schedule_sidebar_category(area_ptr, attempts=8):
    """Select the Dilapido sidebar tab once the panels have been registered."""

    def _tick():
        if registry.is_shutting_down():
            return None
        for window in bpy.context.window_manager.windows:
            screen = window.screen
            if screen is None:
                continue
            for area in screen.areas:
                if area.as_pointer() != area_ptr:
                    continue
                for region in area.regions:
                    if region.type != 'UI':
                        continue
                    try:
                        if region.active_panel_category != "Dilapido":
                            region.active_panel_category = "Dilapido"
                    except Exception:
                        pass
                    # The sidebar now exists: ask the draw pass to fit again
                    # (the first fit ran before the sidebar shrank the region).
                    state = registry.get_by_ptr(area_ptr)
                    if state is not None:
                        state.needs_fit = True
                    area.tag_redraw()
                    return None
        _tick.tries += 1
        if _tick.tries >= attempts:
            return None
        return 0.15

    _tick.tries = 0
    bpy.app.timers.register(_tick, first_interval=0.15)


def _active_tree(context):
    space = context.space_data
    if space is None or space.type != 'NODE_EDITOR':
        return None
    if space.tree_type != 'GeometryNodeTree':
        return None
    return getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)


def _state_of(context):
    return registry.get(context.area)


def _region_height(context):
    region = context.region
    return region.height if region is not None else 1


# --------------------------------------------------------------------------
# Open / close
# --------------------------------------------------------------------------
class DILAPIDO_OT_open_vertical_ui(Operator):
    """Show this geometry node tree as a vertical graph in place of the editor"""

    bl_idname = "dilapido.open_vertical_ui"
    bl_label = "Open Vertical UI"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return _active_tree(context) is not None

    def execute(self, context):
        if _enter_vertical(context):
            return {'FINISHED'}
        self.report({'WARNING'}, "Open a Geometry Node editor first")
        return {'CANCELLED'}


class DILAPIDO_OT_close_vertical_ui(Operator):
    """Go back to the native node editor"""

    bl_idname = "dilapido.close_vertical_ui"
    bl_label = "Back to Native Editor"
    bl_options = {'REGISTER'}

    def execute(self, context):
        state = _state_of(context)
        if state is None:
            return {'CANCELLED'}
        window = context.window
        states = registry.states_in_window(window) if window is not None else [state]
        if not states:
            return {'CANCELLED'}
        for current in list(states):
            area = registry.find_area(current)
            space = area.spaces.active if area is not None else None
            if space is not None:
                try:
                    space.show_region_ui = bool(current.prev_show_region_ui)
                except Exception:
                    pass
            registry.restore_chrome(current)
            registry.remove(current.area_ptr)
            if area is not None:
                area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_relayout(Operator):
    """Re-run the automatic vertical layout"""

    bl_idname = "dilapido.vertical_ui_relayout"
    bl_label = "Vertical: Re-Layout"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        state = _state_of(context)
        tree = _active_tree(context)
        if state is None or tree is None:
            return {'CANCELLED'}
        layout.relayout(tree)
        registry.fit_state(state)
        context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_fit(Operator):
    """Fit the whole graph into the view"""

    bl_idname = "dilapido.vertical_ui_fit"
    bl_label = "Vertical: Fit View"
    bl_options = {'REGISTER'}

    def execute(self, context):
        state = _state_of(context)
        if state is None:
            return {'CANCELLED'}
        registry.fit_state(state)
        context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_promote(Operator):
    """Show or hide this socket in the vertical node"""

    bl_idname = "dilapido.vertical_ui_promote"
    bl_label = "Promote Socket"
    bl_options = {'INTERNAL', 'UNDO'}

    node_name: StringProperty()
    socket_identifier: StringProperty()

    def execute(self, context):
        space = context.space_data
        if space is None:
            return {'CANCELLED'}
        tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
        if tree is None:
            return {'CANCELLED'}
        node = tree.nodes.get(self.node_name)
        if node is None:
            return {'CANCELLED'}
        socket = next((s for s in list(node.inputs) + list(node.outputs)
                       if s.identifier == self.socket_identifier), None)
        if socket is None:
            return {'CANCELLED'}
        layout.set_promoted(node, socket, not layout.is_promoted(node, socket))
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_enter_group(Operator):
    """Enter the node group of the active node"""

    bl_idname = "dilapido.vertical_ui_enter_group"
    bl_label = "Vertical: Enter Group"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        space = context.space_data
        if space is None:
            return {'CANCELLED'}
        tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
        node = tree.nodes.active if tree is not None else None
        if node is None or not theme.is_group(node) or node.node_tree is None:
            return {'CANCELLED'}
        for other in tree.nodes:
            other.select = False
        node.select = True
        try:
            bpy.ops.node.group_edit(exit=False)
        except Exception:
            return {'CANCELLED'}
        state = registry.get(context.area)
        if state is not None:
            state.needs_fit = True
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_exit_group(Operator):
    """Leave the current node group"""

    bl_idname = "dilapido.vertical_ui_exit_group"
    bl_label = "Vertical: Exit Group"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            bpy.ops.node.group_edit(exit=True)
        except Exception:
            return {'CANCELLED'}
        state = registry.get(context.area)
        if state is not None:
            state.needs_fit = True
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_enter_island(Operator):
    """Show only this field island, laid out left to right"""

    bl_idname = "dilapido.vertical_ui_enter_island"
    bl_label = "Vertical: Enter Field Island"
    bl_options = {'REGISTER'}

    island_key: StringProperty(default="")

    def execute(self, context):
        state = _state_of(context)
        tree = _active_tree(context)
        if state is None or tree is None:
            return {'CANCELLED'}
        key = self.island_key
        if not key:
            node = context.active_node
            if node is None:
                return {'CANCELLED'}
            islands = layout.field_islands(tree)
            island = next((item for item in islands if node in item.nodes), None)
            if island is None:
                return {'CANCELLED'}
            key = island.key
        state.focus = key
        state.hover = None
        state.needs_fit = True
        registry.fit_state(state)
        context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_exit_island(Operator):
    """Go back to the whole graph"""

    bl_idname = "dilapido.vertical_ui_exit_island"
    bl_label = "Vertical: Exit Field Island"
    bl_options = {'REGISTER'}

    def execute(self, context):
        state = _state_of(context)
        if state is None:
            return {'CANCELLED'}
        state.focus = None
        state.hover = None
        state.needs_fit = True
        registry.fit_state(state)
        context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_toggle_chip(Operator):
    """Collapse or expand a field island"""

    bl_idname = "dilapido.vertical_ui_toggle_chip"
    bl_label = "Vertical: Collapse / Expand Field Island"
    bl_options = {'REGISTER', 'UNDO'}

    island_key: StringProperty(default="")

    def execute(self, context):
        tree = _active_tree(context)
        if tree is None:
            return {'CANCELLED'}
        islands = layout.field_islands(tree)
        island = None
        if self.island_key:
            island = next((item for item in islands if item.key == self.island_key), None)
        if island is None:
            node = context.active_node
            if node is not None:
                island = next((item for item in islands if node in item.nodes), None)
        if island is None:
            return {'CANCELLED'}
        collapsed = None
        try:
            if layout.CHIP_NODE_FLAG in island.nodes[0].keys():
                collapsed = bool(island.nodes[0][layout.CHIP_NODE_FLAG])
        except Exception:
            collapsed = None
        if collapsed is None:
            collapsed = island.size > layout.chip_threshold(tree)
        for node in island.nodes:
            node[layout.CHIP_NODE_FLAG] = not collapsed
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_socket_add(Operator):
    """Add a socket to a group or dynamic node"""

    bl_idname = "dilapido.vertical_ui_socket_add"
    bl_label = "Add Socket"
    bl_options = {'REGISTER', 'UNDO'}

    node_name: StringProperty()
    socket_type: StringProperty(default='FLOAT')

    def execute(self, context):
        tree = _active_tree(context)
        if tree is None:
            return {'CANCELLED'}
        node = tree.nodes.get(self.node_name)
        if node is None:
            return {'CANCELLED'}
        if not add_dynamic_socket(tree, node, self.socket_type):
            return {'CANCELLED'}
        tree.update_tag()
        try:
            bpy.ops.ed.undo_push(message="Add Socket (Vertical)")
        except Exception:
            pass
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_socket_remove(Operator):
    """Remove a socket from a group or dynamic node"""

    bl_idname = "dilapido.vertical_ui_socket_remove"
    bl_label = "Remove Socket"
    bl_options = {'REGISTER', 'UNDO'}

    node_name: StringProperty()
    socket_name: StringProperty()

    def execute(self, context):
        tree = _active_tree(context)
        if tree is None:
            return {'CANCELLED'}
        node = tree.nodes.get(self.node_name)
        if node is None:
            return {'CANCELLED'}
        if not remove_dynamic_socket(tree, node, self.socket_name):
            return {'CANCELLED'}
        tree.update_tag()
        try:
            bpy.ops.ed.undo_push(message="Remove Socket (Vertical)")
        except Exception:
            pass
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


# --------------------------------------------------------------------------
# Modal
# --------------------------------------------------------------------------
#: Key combinations that are forwarded to Blender (global shortcuts).
_PASS_KEYS = {
    ("Z", "CTRL"), ("Z", "CTRL+SHIFT"), ("Y", "CTRL"),
    ("S", "CTRL"), ("S", "CTRL+SHIFT"), ("O", "CTRL"),
    ("F12", ""), ("F12", "CTRL"),
    ("SPACE", ""),
}


def _mods(event):
    mods = []
    if event.ctrl:
        mods.append("CTRL")
    if event.shift:
        mods.append("SHIFT")
    if event.alt:
        mods.append("ALT")
    if event.oskey:
        mods.append("OS")
    return "+".join(mods)


def _in_overlay_region(area, x, y):
    """True when the window coordinates (x, y) are over an overlapping region.

    The node editor sidebar is an *overlapping* region: the window region keeps
    its full width, so `context.region` may still be the canvas even though the
    mouse is over the sidebar. Clicks there must reach the panel widgets.
    """
    if area is None:
        return False
    for region in area.regions:
        if region.type != 'UI' or region.width <= 0:
            continue
        if (region.x <= x < region.x + region.width and
                region.y <= y < region.y + region.height):
            return True
    return False


def _visible_canvas_width(area, region):
    """Width of the window region left of the overlapping UI sidebar."""
    width = region.width if region is not None else 0
    if area is None:
        return width
    for candidate in area.regions:
        if candidate.type == 'UI' and candidate.width > 0:
            return max(160, candidate.x - region.x)
    return width


def topbar_hit(region, mx, my, width=None):
    """Classify region-local coordinates: ``"button"`` / ``"bar"`` / ``None``."""
    if region is None:
        return None
    topbar_h = min(theme.TOPBAR_H, region.height * 0.5)
    if my < region.height - topbar_h:
        return None
    bar_w = region.width if width is None else width
    bx0, by0, bx1, by1 = theme.topbar_button_rect(bar_w, region.height)
    if bx0 <= mx <= bx1 and by0 <= my <= by1:
        return "button"
    return "bar"


def connect_sockets(tree, out_socket, in_socket) -> bool:
    """Link two sockets (out -> in). Returns True when a link was created."""
    if tree is None or out_socket is None or in_socket is None:
        return False
    if out_socket.is_output == in_socket.is_output:
        return False
    if out_socket.node == in_socket.node:
        return False
    try:
        tree.links.new(out_socket, in_socket)
    except Exception:
        return False
    return True


# --------------------------------------------------------------------------
# Dynamic sockets (group interface + node item lists)
# --------------------------------------------------------------------------
#: `socket.type` -> NodeTreeInterfaceSocket idname.
INTERFACE_SOCKET_TYPES = {
    'VALUE': 'NodeSocketFloat',
    'INT': 'NodeSocketInt',
    'BOOLEAN': 'NodeSocketBool',
    'VECTOR': 'NodeSocketVector',
    'RGBA': 'NodeSocketColor',
    'ROTATION': 'NodeSocketRotation',
    'MATRIX': 'NodeSocketMatrix',
    'STRING': 'NodeSocketString',
    'GEOMETRY': 'NodeSocketGeometry',
    'OBJECT': 'NodeSocketObject',
    'COLLECTION': 'NodeSocketCollection',
    'TEXTURE': 'NodeSocketTexture',
    'MATERIAL': 'NodeSocketMaterial',
    'IMAGE': 'NodeSocketImage',
    'MENU': 'NodeSocketMenu',
    'BUNDLE': 'NodeSocketBundle',
    'FONT': 'NodeSocketFont',
}

#: `socket.type` -> short enum used by the socket item collections.
ITEM_SOCKET_TYPES = {
    'VALUE': 'FLOAT',
    'INT': 'INT',
    'BOOLEAN': 'BOOLEAN',
    'VECTOR': 'VECTOR',
    'RGBA': 'RGBA',
    'ROTATION': 'ROTATION',
    'MATRIX': 'MATRIX',
    'STRING': 'STRING',
    'GEOMETRY': 'GEOMETRY',
    'OBJECT': 'OBJECT',
    'COLLECTION': 'COLLECTION',
    'TEXTURE': 'TEXTURE',
    'MATERIAL': 'MATERIAL',
    'IMAGE': 'IMAGE',
    'MENU': 'MENU',
    'BUNDLE': 'BUNDLE',
    'FONT': 'FONT',
}

#: node idname -> (item collection, owner, `new()` style).
ITEM_SPECS = {
    "GeometryNodeSimulationOutput": ("state_items", "self", "typed"),
    "GeometryNodeSimulationInput": ("state_items", "paired", "typed"),
    "GeometryNodeRepeatOutput": ("repeat_items", "self", "typed"),
    "GeometryNodeRepeatInput": ("repeat_items", "paired", "typed"),
    "GeometryNodeCaptureAttribute": ("capture_items", "self", "typed"),
    "GeometryNodeIndexSwitch": ("index_switch_items", "self", "none"),
    "GeometryNodeMenuSwitch": ("enum_items", "self", "name"),
}

GROUP_NODES = {"NodeGroupInput", "NodeGroupOutput"}


def _socket_by_identifier(node, identifier):
    if node is None or not identifier:
        return None
    for socket in list(node.inputs) + list(node.outputs):
        if socket.identifier == identifier:
            return socket
    return None


def _item_owner(node, spec):
    attr, owner, style = spec
    owner_node = node
    if owner == "paired":
        owner_node = getattr(node, "paired_output", None)
    if owner_node is None:
        return None, attr, style
    return getattr(owner_node, attr, None), attr, style


def create_extend_socket(tree, node, other_socket):
    """Turn an `__extend__` placeholder into a real socket typed like `other_socket`."""
    if tree is None or node is None or other_socket is None:
        return None
    if node.bl_idname in GROUP_NODES:
        in_out = "INPUT" if node.bl_idname == "NodeGroupInput" else "OUTPUT"
        socket_idname = INTERFACE_SOCKET_TYPES.get(other_socket.type)
        if socket_idname is None:
            return None
        try:
            item = tree.interface.new_socket(name=other_socket.name or "Socket",
                                             in_out=in_out, socket_type=socket_idname)
        except Exception:
            return None
        return _socket_by_identifier(node, getattr(item, "identifier", ""))

    spec = ITEM_SPECS.get(node.bl_idname)
    if spec is None:
        return None
    collection, _attr, style = _item_owner(node, spec)
    if collection is None:
        return None
    before = {socket.identifier for socket in list(node.inputs) + list(node.outputs)}
    name = other_socket.name or "Socket"
    try:
        if style == "typed":
            collection.new(ITEM_SOCKET_TYPES.get(other_socket.type, 'FLOAT'), name)
        elif style == "name":
            collection.new(name)
        else:
            collection.new()
    except Exception:
        return None
    added = [socket for socket in list(node.inputs) + list(node.outputs)
             if socket.identifier not in before]
    return added[-1] if added else None


def add_dynamic_socket(tree, node, socket_type='FLOAT', name=None) -> bool:
    """Add a socket from the sidebar (defaults to a float)."""
    if tree is None or node is None:
        return False
    name = name or "Socket"
    if node.bl_idname in GROUP_NODES:
        in_out = "INPUT" if node.bl_idname == "NodeGroupInput" else "OUTPUT"
        socket_idname = None
        for type_id, idname in INTERFACE_SOCKET_TYPES.items():
            if ITEM_SOCKET_TYPES.get(type_id) == socket_type:
                socket_idname = idname
                break
        if socket_idname is None:
            return False
        try:
            tree.interface.new_socket(name=name, in_out=in_out, socket_type=socket_idname)
        except Exception:
            return False
        return True
    spec = ITEM_SPECS.get(node.bl_idname)
    if spec is None:
        return False
    collection, _attr, style = _item_owner(node, spec)
    if collection is None:
        return False
    try:
        if style == "typed":
            collection.new(socket_type, name)
        elif style == "name":
            collection.new(name)
        else:
            collection.new()
    except Exception:
        return False
    return True


def remove_dynamic_socket(tree, node, socket_name) -> bool:
    """Remove the socket (and its interface/item entry) by name."""
    if tree is None or node is None or not socket_name:
        return False
    if node.bl_idname in GROUP_NODES:
        in_out = "INPUT" if node.bl_idname == "NodeGroupInput" else "OUTPUT"
        try:
            items = list(tree.interface.items_tree)
        except Exception:
            return False
        for item in items:
            if getattr(item, "item_type", "") != "SOCKET":
                continue
            if getattr(item, "in_out", "") != in_out:
                continue
            if getattr(item, "name", "") != socket_name:
                continue
            try:
                tree.interface.remove(item)
                return True
            except Exception:
                return False
        return False
    spec = ITEM_SPECS.get(node.bl_idname)
    if spec is None:
        return False
    collection, _attr, _style = _item_owner(node, spec)
    if collection is None:
        return False
    for item in list(collection):
        if getattr(item, "name", None) == socket_name:
            try:
                collection.remove(item)
                return True
            except Exception:
                return False
    return False


def frame_selected_nodes(context, tree) -> str:
    """`F`: native frame behaviour.

    * selection already inside a frame -> take it out ("Remove from Frame")
    * otherwise -> "Join in new Frame" and select the new frame
    """
    selected = [n for n in tree.nodes if n.select and not layout.is_frame(n)]
    if not selected:
        return "none"
    parents = {n.parent for n in selected}
    common = next(iter(parents)) if len(parents) == 1 else None
    override = dict(window=context.window, area=context.area, region=context.region)
    if common is not None:
        try:
            with context.temp_override(**override):
                bpy.ops.node.detach()
            return "detach"
        except Exception:
            pass
        for node in selected:
            try:
                node.parent = None
            except Exception:
                pass
        return "detach"
    try:
        with context.temp_override(**override):
            result = bpy.ops.node.join()
        if 'FINISHED' not in result:
            raise RuntimeError("join failed")
    except Exception:
        frame = tree.nodes.new("NodeFrame")
        frame.label = "Frame"
        for node in selected:
            try:
                node.parent = frame
            except Exception:
                pass
        for node in tree.nodes:
            node.select = node == frame
        tree.nodes.active = frame
        return "join"
    frame = tree.nodes.active
    if frame is not None and layout.is_frame(frame):
        for node in tree.nodes:
            node.select = node == frame
        # Native `F` is "join_named": offer the rename popup right away.
        try:
            with context.temp_override(**override):
                bpy.ops.wm.call_panel(
                    name="DILAPIDO_PT_vertical_frame_rename", keep_open=False)
        except Exception:
            pass
    return "join"


def _segments_cross(p1, p2, p3, p4):
    """Intersection point of two 2D segments, or None."""
    d = ((p2[0] - p1[0]) * (p4[1] - p3[1]) -
         (p2[1] - p1[1]) * (p4[0] - p3[0]))
    if abs(d) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * (p4[1] - p3[1]) -
         (p3[1] - p1[1]) * (p4[0] - p3[0])) / d
    u = ((p3[0] - p1[0]) * (p2[1] - p1[1]) -
         (p3[1] - p1[1]) * (p2[0] - p1[0])) / d
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
    return None


def _polyline_crosses(points, a, b):
    for index in range(len(points) - 1):
        hit = _segments_cross(points[index], points[index + 1], a, b)
        if hit is not None:
            return hit
    return None


def _point_in_box(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _polyline_hits_box(points, box):
    if any(_point_in_box(p, box) for p in points):
        return True
    corners = [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
    for index in range(len(points) - 1):
        a = points[index]
        b = points[index + 1]
        for edge in range(4):
            if _segments_cross(a, b, corners[edge], corners[(edge + 1) % 4]) is not None:
                return True
    return False


#: Socket types that Blender converts implicitly into each other.
_NUMERIC_SOCKETS = {"VALUE", "INT", "BOOLEAN", "VECTOR", "RGBA", "ROTATION", "MATRIX"}


def _sockets_compatible(a, b) -> bool:
    if a.type == b.type:
        return True
    return a.type in _NUMERIC_SOCKETS and b.type in _NUMERIC_SOCKETS


class DILAPIDO_OT_vertical_ui_respect_original(Operator):
    """Rebuild the native node arrangement as a vertical layout"""

    bl_idname = "dilapido.vertical_ui_respect_original"
    bl_label = "Respect Original Node Positions"
    bl_options = {'REGISTER', 'UNDO'}

    spacing: FloatProperty(
        name="Spacing",
        description="Multiplier of the original node distances (1.0 = as authored)",
        default=1.0, min=0.2, max=4.0, soft_min=0.5, soft_max=2.0,
    )
    avoid_overlaps: BoolProperty(
        name="Avoid Overlaps",
        description="Push overlapping nodes apart after rotating the layout",
        default=True,
    )
    snap_grid: BoolProperty(
        name="Snap to Grid",
        description="Snap the rotated positions to the vertical grid",
        default=False,
    )

    def execute(self, context):
        tree = _active_tree(context)
        if tree is None:
            return {'CANCELLED'}
        scale = layout.respect_original_positions(
            tree, self.spacing, self.avoid_overlaps, self.snap_grid)
        try:
            tree["dilapido_spacing"] = float(self.spacing)
        except Exception:
            pass
        state = registry.get(context.area)
        if state is not None:
            state.needs_fit = True
        if context.area is not None:
            context.area.tag_redraw()
        self.report({'INFO'}, f"Original arrangement restored (spacing x{scale:.2f})")
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_align(Operator):
    """Align the selected nodes"""

    bl_idname = "dilapido.vertical_ui_align"
    bl_label = "Align Nodes"
    bl_options = {'REGISTER', 'UNDO'}

    mode: StringProperty()

    def execute(self, context):
        tree = _active_tree(context)
        if tree is None:
            return {'CANCELLED'}
        nodes = [n for n in tree.nodes if n.select and not layout.is_frame(n)]
        if not layout.align_nodes(nodes, self.mode):
            return {'CANCELLED'}
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_OT_vertical_ui_distribute(Operator):
    """Distribute the selected nodes evenly"""

    bl_idname = "dilapido.vertical_ui_distribute"
    bl_label = "Distribute Nodes"
    bl_options = {'REGISTER', 'UNDO'}

    axis: StringProperty(default='X')

    def execute(self, context):
        tree = _active_tree(context)
        if tree is None:
            return {'CANCELLED'}
        nodes = [n for n in tree.nodes if n.select and not layout.is_frame(n)]
        if not layout.distribute_nodes(nodes, self.axis):
            return {'CANCELLED'}
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


class DILAPIDO_MT_vertical_align(Menu):
    bl_idname = "DILAPIDO_MT_vertical_align"
    bl_label = "Snap / Align"

    def draw(self, context):
        column = self.layout.column()
        for text, mode in (("Align Left", "LEFT"),
                           ("Align Center X", "CENTER_X"),
                           ("Align Right", "RIGHT")):
            column.operator("dilapido.vertical_ui_align", text=text).mode = mode
        column.separator()
        for text, mode in (("Align Top", "TOP"),
                           ("Align Center Y", "CENTER_Y"),
                           ("Align Bottom", "BOTTOM")):
            column.operator("dilapido.vertical_ui_align", text=text).mode = mode
        column.separator()
        column.operator("dilapido.vertical_ui_distribute",
                        text="Distribute Horizontally").axis = 'X'
        column.operator("dilapido.vertical_ui_distribute",
                        text="Distribute Vertically").axis = 'Y'


class DILAPIDO_OT_vertical_ui_modal(Operator):
    """Event handler of the vertical node window (internal)"""

    bl_idname = "dilapido.vertical_ui_modal"
    bl_label = "Vertical Node UI"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        area = context.area
        if area is None or not registry.is_vertical_area(area):
            return {'CANCELLED'}
        self.area_ptr = area.as_pointer()
        self.foreign_press = False
        self.last_click_time = 0.0
        self.last_click_node = None
        self.last_mouse = (0, 0)
        self.pending_add = None
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    # -- helpers -----------------------------------------------------------
    def _cancel(self, state):
        if state is not None:
            registry.remove(state.area_ptr)
        return {'CANCELLED'}

    def _tree(self, context):
        space = context.space_data
        if space is None:
            return None
        return getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)

    # -- modal -------------------------------------------------------------
    def modal(self, context, event):
        if registry.is_shutting_down():
            return {'CANCELLED'}
        state = registry.get_by_ptr(self.area_ptr)
        if state is None:
            return {'CANCELLED'}
        if registry.find_area(state) is None:
            registry.remove(self.area_ptr)
            return {'CANCELLED'}

        area = context.area
        region = context.region
        win_region = None
        if area is not None and area.as_pointer() == self.area_ptr:
            win_region = registry.window_region(area)
        # Modal operators keep the region they were invoked in, so decide by
        # where the mouse actually is. This keeps other regions (native
        # header, toolbar, asset shelf) and other editors clickable.
        in_canvas = bool(
            win_region is not None and
            win_region.x <= event.mouse_x < win_region.x + win_region.width and
            win_region.y <= event.mouse_y < win_region.y + win_region.height)
        if in_canvas and _in_overlay_region(area, event.mouse_x, event.mouse_y):
            # Over the sidebar: let the panel widgets receive the event.
            in_canvas = False

        mouse_buttons = {'LEFTMOUSE', 'RIGHTMOUSE', 'MIDDLEMOUSE'}
        if event.type in mouse_buttons and event.value == 'PRESS' and not in_canvas:
            self.foreign_press = True
        if self.foreign_press:
            if event.type in mouse_buttons and event.value == 'RELEASE':
                self.foreign_press = False
            return {'PASS_THROUGH'}

        if not in_canvas:
            if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} and state.hover is not None:
                state.hover = None
                if area is not None:
                    area.tag_redraw()
            return {'PASS_THROUGH'}

        try:
            return self._handle(context, event, state, win_region)
        except Exception:
            import traceback
            traceback.print_exc()
            state.drag = None
            state.box = None
            return {'RUNNING_MODAL'}

    # -- event handling ----------------------------------------------------
    def _handle(self, context, event, state, region):
        tree = self._tree(context)
        if tree is None:
            return {'PASS_THROUGH'}

        etype = event.type
        value = event.value
        mx = event.mouse_x - region.x
        my = event.mouse_y - region.y
        self.last_mouse = (mx, my)
        state.mouse = (mx, my)

        topbar_h = min(theme.TOPBAR_H, region.height * 0.5)
        in_topbar = my >= region.height - topbar_h
        canvas_w = _visible_canvas_width(context.area, region)

        if etype in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            self._on_move(context, state, region, mx, my,
                          shift=event.shift, ctrl=event.ctrl)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if etype == 'LEFTMOUSE':
            if value == 'PRESS' and in_topbar:
                if topbar_hit(region, mx, my, canvas_w) == "button":
                    bpy.ops.dilapido.close_vertical_ui()
                    return {'CANCELLED'}
                return {'RUNNING_MODAL'}
            if value == 'PRESS':
                self._on_left_press(context, state, tree, region, mx, my,
                                    shift=event.shift, ctrl=event.ctrl,
                                    alt=event.alt)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if value == 'RELEASE':
                self._on_left_release(context, state, tree, region)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            return {'RUNNING_MODAL'}

        if etype == 'MIDDLEMOUSE':
            if value == 'PRESS':
                state.drag = {"kind": "pan", "last": (mx, my)}
            elif value == 'RELEASE' and state.drag and state.drag.get("kind") == "pan":
                state.drag = None
            return {'RUNNING_MODAL'}

        if etype in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            factor = 1.15 if etype == 'WHEELUPMOUSE' else 1.0 / 1.15
            self._zoom_at(state, region, mx, my, factor)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if etype == 'RIGHTMOUSE':
            gx, gy = view.screen_to_graph(state, region.height, mx, my)
            if value == 'PRESS':
                if event.shift:
                    # Shift + drag: insert a reroute on every crossed link.
                    state.drag = {"kind": "reroute", "last": (gx, gy), "done": set()}
                elif event.ctrl:
                    # Ctrl + drag: cut every crossed link.
                    state.drag = {"kind": "cut", "last": (gx, gy), "done": set()}
                else:
                    try:
                        bpy.ops.wm.call_menu(name="NODE_MT_context_menu")
                    except Exception:
                        pass
            elif value == 'RELEASE':
                if state.drag and state.drag.get("kind") in {"reroute", "cut"}:
                    state.drag = None
            return {'RUNNING_MODAL'}

        if etype in {'TIMER', 'TIMEOUT'}:
            return {'PASS_THROUGH'}

        # Keyboard.
        if value in {'PRESS', 'RELEASE'}:
            combo = (etype, _mods(event))
            if combo in _PASS_KEYS:
                return {'PASS_THROUGH'}
            if value == 'PRESS':
                self._on_key(context, state, tree, region, etype, event)
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        return {'PASS_THROUGH'}

    def _on_key(self, context, state, tree, region, etype, event):
        if etype == 'HOME':
            registry.fit_state(state)
        elif etype == 'F':
            self._frame_selected(context, tree)
        elif etype == 'A' and event.shift:
            self._open_add_menu(context, state, tree, region)
        elif etype == 'A':
            select = not event.alt
            for node in tree.nodes:
                node.select = select
        elif etype == 'BACK_SPACE':
            if state.focus is not None:
                self._exit_island(context, state)
            else:
                self._exit_group(context)
        elif etype == 'E':
            self._toggle_chip(context, state, tree)
        elif etype == 'ESC':
            state.drag = None
            state.box = None
            state.guides = []
            for node in tree.nodes:
                node.select = False
            tree.nodes.active = None
        elif etype in {'X', 'DEL'}:
            self._node_op(context, bpy.ops.node.delete)
        elif etype == 'D' and event.shift:
            self._node_op(context, bpy.ops.node.duplicate)
        elif etype == 'C' and event.ctrl:
            self._node_op(context, bpy.ops.node.clipboard_copy)
        elif etype == 'V' and event.ctrl:
            self._node_op(context, bpy.ops.node.clipboard_paste)
        elif etype == 'M':
            self._node_op(context, bpy.ops.node.mute_toggle)
        elif etype == 'P' and event.alt:
            self._node_op(context, bpy.ops.node.detach)
        elif etype in {'RET', 'NUMPAD_ENTER'}:
            hover = state.hover
            if hover is not None and hover[0] == "chip":
                self._enter_island(context, state, hover[1].key)
                return
            active = tree.nodes.active
            if active is not None and theme.is_group(active):
                self._enter_group(context, active)
        elif etype == 'S' and event.shift:
            try:
                bpy.ops.wm.call_menu(name="DILAPIDO_MT_vertical_align")
            except Exception:
                pass
        elif etype == 'R' and event.shift:
            self._node_op(context, bpy.ops.dilapido.vertical_ui_respect_original)
        elif etype == 'L' and event.shift:
            self._node_op(context, bpy.ops.dilapido.vertical_ui_relayout)
        elif etype == 'TAB':
            self._open_add_menu(context, state, tree, region)

    # -- editing helpers ---------------------------------------------------
    @staticmethod
    def _node_op(context, func):
        try:
            with context.temp_override(window=context.window, area=context.area,
                                       region=context.region):
                func()
        except Exception:
            pass

    def _frame_selected(self, context, tree):
        frame_selected_nodes(context, tree)
        if context.area is not None:
            context.area.tag_redraw()

    def _open_add_menu(self, context, state, tree, region):
        """Tab / Shift+A: the native Add menu (it has a search field on top)."""
        mx, my = self.last_mouse
        gx, gy = view.screen_to_graph(state, region.height, mx, my)
        self.pending_add = (tree, gx, gy, {n.name for n in tree.nodes},
                            state.area_ptr)
        try:
            bpy.ops.wm.call_menu(name="NODE_MT_add")
        except Exception:
            self.pending_add = None
            return
        self._schedule_place_new()

    def _schedule_place_new(self):
        tries = {"count": 0}

        def _tick():
            pending = self.pending_add
            if pending is None:
                return None
            tree, gx, gy, before, area_ptr = pending
            try:
                new_nodes = [n for n in tree.nodes if n.name not in before]
            except Exception:
                self.pending_add = None
                return None
            if new_nodes:
                layout.place_new_nodes(tree, new_nodes, gx, gy)
                for node in new_nodes:
                    node.select = True
                for node in tree.nodes:
                    if node not in new_nodes:
                        node.select = False
                tree.nodes.active = new_nodes[-1]
                self.pending_add = None
                area = registry.find_area(registry.get_by_ptr(area_ptr))
                if area is not None:
                    area.tag_redraw()
                return None
            if registry.is_shutting_down():
                self.pending_add = None
                return None
            tries["count"] += 1
            if tries["count"] > 40:
                self.pending_add = None
                return None
            return 0.1

        bpy.app.timers.register(_tick, first_interval=0.1)

    def _rename_frame(self, context):
        try:
            with context.temp_override(window=context.window, area=context.area,
                                       region=context.region):
                bpy.ops.wm.call_panel(
                    name="DILAPIDO_PT_vertical_frame_rename", keep_open=False)
        except Exception:
            pass

    def _enter_group(self, context, node):
        tree = node.id_data
        for other in tree.nodes:
            other.select = False
        tree.nodes.active = node
        node.select = True
        try:
            bpy.ops.dilapido.vertical_ui_enter_group()
        except Exception:
            pass
        if context.area is not None:
            context.area.tag_redraw()

    def _exit_group(self, context):
        try:
            bpy.ops.dilapido.vertical_ui_exit_group()
        except Exception:
            pass
        if context.area is not None:
            context.area.tag_redraw()

    # -- field islands -----------------------------------------------------
    def _enter_island(self, context, state, key):
        state.focus = key
        state.hover = None
        state.last_focus = key
        state.needs_fit = True
        registry.fit_state(state)
        if context.area is not None:
            context.area.tag_redraw()

    def _exit_island(self, context, state):
        state.focus = None
        state.hover = None
        state.last_focus = None
        state.needs_fit = True
        registry.fit_state(state)
        if context.area is not None:
            context.area.tag_redraw()

    def _toggle_chip(self, context, state, tree):
        if state.focus is not None:
            self._exit_island(context, state)
            return
        hover = state.hover
        island = None
        if hover is not None and hover[0] == "chip":
            island = hover[1].island
        else:
            node = tree.nodes.active
            if node is not None:
                islands = layout.field_islands(tree)
                island = next((item for item in islands if node in item.nodes), None)
        if island is None:
            return
        try:
            with context.temp_override(window=context.window, area=context.area,
                                       region=context.region):
                bpy.ops.dilapido.vertical_ui_toggle_chip(island_key=island.key)
        except Exception:
            pass
        if context.area is not None:
            context.area.tag_redraw()

    # -- mouse -------------------------------------------------------------
    def _on_move(self, context, state, region, mx, my, shift=False, ctrl=False):
        state.mouse = (mx, my)
        topbar_h = min(theme.TOPBAR_H, region.height * 0.5)
        if my >= region.height - topbar_h:
            # Our own top bar: no node/socket hover there.
            state.hover = None
            return
        gx, gy = view.screen_to_graph(state, region.height, mx, my)
        drag = state.drag
        tree = self._tree(context)
        if drag is None:
            state.guides = []
            model = view.build_model(tree, state.focus, view.lod_for(state)) if tree is not None else None
            state.hover = view.hit_test(model, gx, gy) if model is not None else (None, None)
            return

        kind = drag.get("kind")
        if kind == "pan":
            lx, ly = drag["last"]
            dx = mx - lx
            dy = my - ly
            drag["last"] = (mx, my)
            state.pan_x -= dx / state.zoom
            state.pan_y += dy / state.zoom
        elif kind == "move":
            sx, sy = drag["start"]
            dx = gx - sx
            dy = gy - sy
            if abs(dx) * state.zoom > 3.0 or abs(dy) * state.zoom > 3.0:
                drag["moved"] = True
            snap_dx, snap_dy, guides = self._snap_move(state, tree, drag, dx, dy, ctrl)
            state.guides = guides if drag.get("moved") else []
            for name, (ox, oy) in drag["orig"].items():
                node = drag["nodes"].get(name)
                if node is not None:
                    layout.set_vpos(node, ox + snap_dx, oy + snap_dy)
        elif kind == "box":
            sx, sy = drag["start"]
            state.box = (min(sx, gx), min(sy, gy), max(sx, gx), max(sy, gy))
        elif kind == "link":
            drag["to"] = (gx, gy)
        elif kind in {"reroute", "cut"} and tree is not None:
            self._on_stroke(tree, drag, gx, gy, state.focus, view.lod_for(state))

    def _snap_move(self, state, tree, drag, dx, dy, ctrl):
        """Snap the dragged primary node to nearby edges/centers (Ctrl = grid)."""
        primary = drag.get("primary")
        base = drag["orig"].get(primary) if primary else None
        if base is None or tree is None:
            return dx, dy, []
        model = view.build_model(tree, state.focus, view.lod_for(state))
        pv = model.node_by_name.get(primary)
        if pv is None:
            return dx, dy, []
        width, height = pv.w, pv.h
        x = base[0] + dx
        y = base[1] + dy
        threshold = theme.SNAP_THRESHOLD / max(state.zoom, 0.05)
        best_dx = None
        best_dy = None
        guide_x = None
        guide_y = None
        my_x = (x, x + width * 0.5, x + width)
        my_y = (y, y + height * 0.5, y + height)
        dragged = set(drag["orig"])
        for other in model.nodes:
            if other.node.name in dragged:
                continue
            other_x = (other.x, other.x + other.w * 0.5, other.x + other.w)
            other_y = (other.y, other.y + other.h * 0.5, other.y + other.h)
            for value in my_x:
                for target in other_x:
                    delta = target - value
                    if abs(delta) <= threshold and (best_dx is None or abs(delta) < abs(best_dx)):
                        best_dx = delta
                        guide_x = target
            for value in my_y:
                for target in other_y:
                    delta = target - value
                    if abs(delta) <= threshold and (best_dy is None or abs(delta) < abs(best_dy)):
                        best_dy = delta
                        guide_y = target
        guides = []
        if best_dx is not None:
            dx += best_dx
            guides.append(("v", guide_x))
        if best_dy is not None:
            dy += best_dy
            guides.append(("h", guide_y))
        if ctrl:
            grid = theme.SNAP_GRID
            dx = round((base[0] + dx) / grid) * grid - base[0]
            dy = round((base[1] + dy) / grid) * grid - base[1]
            guides = [("v", base[0] + dx), ("h", base[1] + dy)]
        return dx, dy, guides

    def _on_stroke(self, tree, drag, gx, gy, focus=None, lod=False):
        """Shift / Ctrl + right drag across links (reroute / cut)."""
        last = drag.get("last")
        drag["last"] = (gx, gy)
        if last is None:
            return
        model = view.build_model(tree, focus, lod)
        changed = False
        for link_view in list(model.links):
            link = link_view.link
            key = (link.from_node.name, link.from_socket.identifier,
                   link.to_node.name, link.to_socket.identifier)
            if key in drag["done"]:
                continue
            point = _polyline_crosses(link_view.points, last, (gx, gy))
            if point is None:
                continue
            drag["done"].add(key)
            if drag["kind"] == "cut":
                try:
                    tree.links.remove(link)
                    changed = True
                except Exception:
                    pass
            elif self._insert_reroute(tree, link, point):
                changed = True
        if changed:
            tree.update_tag()

    @staticmethod
    def _insert_reroute(tree, link, point):
        from_socket = link.from_socket
        to_socket = link.to_socket
        try:
            tree.links.remove(link)
            reroute = tree.nodes.new("NodeReroute")
            layout.set_vpos(reroute, point[0], point[1])
            tree.links.new(from_socket, reroute.inputs[0])
            tree.links.new(reroute.outputs[0], to_socket)
            return True
        except Exception:
            return False

    def _on_left_press(self, context, state, tree, region, mx, my, shift, ctrl, alt=False):
        gx, gy = view.screen_to_graph(state, region.height, mx, my)
        model = view.build_model(tree, state.focus, view.lod_for(state))
        kind, hit = view.hit_test(model, gx, gy)

        if kind == "socket" and layout.is_reroute(hit.node.node):
            # Reroute dots are dragged, not linked from (dropping onto them
            # still works through the socket hit test in `_finish_link`).
            kind, hit = "node", hit.node

        if kind == "socket" and alt:
            # Alt = "safe move": never detach links, move the node instead.
            kind, hit = "node", hit.node

        if kind == "socket":
            node = hit.node.node
            if shift or ctrl:
                node.select = not node.select
                if node.select:
                    tree.nodes.active = node
            else:
                self._select_only(tree, node)

            source = hit
            if hit.is_input:
                links = list(hit.socket.links)
                if links:
                    # Detach and continue dragging from the connected output.
                    src_socket = links[0].from_socket
                    for link in links:
                        try:
                            tree.links.remove(link)
                        except Exception:
                            pass
                    source = None
                    for node_view in model.nodes:
                        for out in node_view.outputs:
                            if out.socket == src_socket:
                                source = out
                                break
                        if source is not None:
                            break
                    if source is None:
                        source = hit
            state.drag = {"kind": "link", "from": source, "to": (gx, gy)}
            return

        if kind == "chip":
            chip = hit
            now = time.monotonic()
            token = ("chip", chip.key)
            is_double = ((now - self.last_click_time) < 0.45 and
                         self.last_click_node == token)
            self.last_click_time = now
            self.last_click_node = token
            if is_double:
                self._enter_island(context, state, chip.key)
                state.drag = None
                return
            names = {node.name for node in chip.island.nodes}
            if shift or ctrl:
                for node in tree.nodes:
                    if node.name in names:
                        node.select = not node.select
            else:
                for node in tree.nodes:
                    node.select = node.name in names
            tree.nodes.active = chip.island.nodes[0]
            orig = {}
            nodes = {}
            for candidate in tree.nodes:
                if candidate.name not in names:
                    continue
                pos = layout.get_vpos(candidate)
                if pos is None:
                    continue
                orig[candidate.name] = pos
                nodes[candidate.name] = candidate
            state.drag = {"kind": "move", "start": (gx, gy), "orig": orig,
                          "nodes": nodes, "source": "chip",
                          "primary": chip.island.nodes[0].name}
            return

        if kind == "frame":
            frame_node = hit.node
            now = time.monotonic()
            is_double = (now - self.last_click_time) < 0.45 and self.last_click_node == frame_node.name
            self.last_click_time = now
            self.last_click_node = frame_node.name
            if is_double:
                for node in tree.nodes:
                    node.select = node == frame_node
                tree.nodes.active = frame_node
                self._rename_frame(context)
                state.drag = None
                return
            for node in tree.nodes:
                node.select = False
            frame_node.select = True
            tree.nodes.active = frame_node
            orig = {}
            nodes = {}
            for candidate in tree.nodes:
                if not view.is_descendant_of(candidate, frame_node):
                    continue
                pos = layout.get_vpos(candidate)
                if pos is None:
                    continue
                candidate.select = True
                orig[candidate.name] = pos
                nodes[candidate.name] = candidate
            state.drag = {"kind": "move", "start": (gx, gy), "orig": orig, "nodes": nodes,
                          "source": "frame"}
            return

        if kind == "node":
            node = hit.node
            now = time.monotonic()
            is_double = (now - self.last_click_time) < 0.45 and self.last_click_node == node.name
            self.last_click_time = now
            self.last_click_node = node.name
            if is_double and theme.is_group(node):
                self._enter_group(context, node)
                state.drag = None
                return

            if shift or ctrl:
                node.select = not node.select
                if node.select:
                    tree.nodes.active = node
            elif not node.select:
                self._select_only(tree, node)
            else:
                tree.nodes.active = node

            orig = {}
            nodes = {}
            for candidate in tree.nodes:
                if not candidate.select:
                    continue
                pos = layout.get_vpos(candidate)
                if pos is None:
                    continue
                orig[candidate.name] = pos
                nodes[candidate.name] = candidate
            state.drag = {"kind": "move", "start": (gx, gy), "orig": orig, "nodes": nodes,
                          "source": "node", "primary": node.name}
            return

        # Empty space: box select.
        if not (shift or ctrl):
            for node in tree.nodes:
                node.select = False
            tree.nodes.active = None
        state.drag = {"kind": "box", "start": (gx, gy), "add": shift or ctrl}
        state.box = (gx, gy, gx, gy)

    def _on_left_release(self, context, state, tree, region):
        drag = state.drag
        state.drag = None
        state.guides = []
        if drag is None:
            return
        kind = drag.get("kind")
        if kind == "link":
            self._finish_link(tree, state, region, drag)
        elif kind == "move" and drag.get("orig"):
            try:
                bpy.ops.ed.undo_push(message="Move Nodes (Vertical)")
            except Exception:
                pass
            if (drag.get("moved") and drag.get("source") == "node" and
                    len(drag["orig"]) == 1):
                if self._auto_insert_on_link(tree, next(iter(drag["orig"])),
                                             state.focus, view.lod_for(state)):
                    tree.update_tag()
        elif kind == "box":
            box = state.box
            state.box = None
            if box is None:
                return
            x0, y0, x1, y1 = box
            if (x1 - x0) < 3.0 and (y1 - y0) < 3.0:
                return
            model = view.build_model(tree, state.focus, view.lod_for(state))
            for node_view in model.nodes:
                if node_view.hidden:
                    continue
                nx0, ny0 = node_view.x, node_view.y
                nx1, ny1 = nx0 + node_view.w, ny0 + node_view.h
                if nx1 < x0 or nx0 > x1 or ny1 < y0 or ny0 > y1:
                    continue
                node_view.node.select = True
                tree.nodes.active = node_view.node

    def _finish_link(self, tree, state, region, drag):
        """Create (or re-create) a link when the drag ends on a socket."""
        source = drag.get("from")
        if source is None:
            return
        mx, my = self.last_mouse
        height = region.height if region is not None else state.last_region[1]
        gx, gy = view.screen_to_graph(state, height, mx, my)
        model = view.build_model(tree, state.focus, view.lod_for(state))
        target = view.hit_test_socket(model, gx, gy)
        if target is None:
            # Dropped in empty space: an input that was detached stays detached.
            return
        if target.is_input == source.is_input:
            return
        out = source if not source.is_input else target
        inp = target if not source.is_input else source
        connected = False
        if layout.is_extend_socket(inp.socket):
            created = create_extend_socket(tree, inp.node.node, out.socket)
            if created is None:
                return
            connected = connect_sockets(tree, out.socket, created)
            tree.update_tag()
        elif layout.is_extend_socket(out.socket):
            created = create_extend_socket(tree, out.node.node, inp.socket)
            if created is None:
                return
            connected = connect_sockets(tree, created, inp.socket)
            tree.update_tag()
        else:
            connected = connect_sockets(tree, out.socket, inp.socket)
        if connected:
            try:
                bpy.ops.ed.undo_push(message="Link Nodes (Vertical)")
            except Exception:
                pass

    def _auto_insert_on_link(self, tree, node_name, focus=None, lod=False):
        """Dropping a single unconnected node on a link inserts it into that link."""
        node = tree.nodes.get(node_name)
        if node is None or layout.is_frame(node) or theme.is_group(node):
            return False
        if node.bl_idname in {"NodeReroute", "NodeGroupInput", "NodeGroupOutput"}:
            return False
        pos = layout.get_vpos(node)
        if pos is None:
            return False
        width, height = layout.node_size(node)
        box = (pos[0], pos[1], pos[0] + width, pos[1] + height)
        model = view.build_model(tree, focus, lod)
        for link_view in model.links:
            link = link_view.link
            if link.from_node == node or link.to_node == node:
                continue
            if not _polyline_hits_box(link_view.points, box):
                continue
            in_socket = next((s for s in layout.visible_inputs(node)
                              if not s.is_linked), None)
            out_socket = next((s for s in layout.visible_outputs(node)
                               if not s.is_linked), None)
            if in_socket is None or out_socket is None:
                continue
            if not (_sockets_compatible(link.from_socket, in_socket) and
                    _sockets_compatible(out_socket, link.to_socket)):
                continue
            from_socket = link.from_socket
            to_socket = link.to_socket
            try:
                tree.links.remove(link)
                tree.links.new(from_socket, in_socket)
                tree.links.new(out_socket, to_socket)
            except Exception:
                continue
            return True
        return False

    # -- selection / view helpers -----------------------------------------
    @staticmethod
    def _select_only(tree, node):
        for other in tree.nodes:
            other.select = other == node
        tree.nodes.active = node

    @staticmethod
    def _zoom_at(state, region, mx, my, factor):
        gx, gy = view.screen_to_graph(state, region.height, mx, my)
        state.zoom = max(theme.MIN_ZOOM, min(theme.MAX_ZOOM, state.zoom * factor))
        state.pan_x = gx - mx / state.zoom
        state.pan_y = gy - (region.height - my) / state.zoom


classes = (
    DILAPIDO_OT_open_vertical_ui,
    DILAPIDO_OT_close_vertical_ui,
    DILAPIDO_OT_vertical_ui_relayout,
    DILAPIDO_OT_vertical_ui_fit,
    DILAPIDO_OT_vertical_ui_promote,
    DILAPIDO_OT_vertical_ui_enter_group,
    DILAPIDO_OT_vertical_ui_exit_group,
    DILAPIDO_OT_vertical_ui_enter_island,
    DILAPIDO_OT_vertical_ui_exit_island,
    DILAPIDO_OT_vertical_ui_toggle_chip,
    DILAPIDO_OT_vertical_ui_socket_add,
    DILAPIDO_OT_vertical_ui_socket_remove,
    DILAPIDO_OT_vertical_ui_modal,
    DILAPIDO_OT_vertical_ui_align,
    DILAPIDO_OT_vertical_ui_distribute,
    DILAPIDO_MT_vertical_align,
    DILAPIDO_OT_vertical_ui_respect_original,
)
