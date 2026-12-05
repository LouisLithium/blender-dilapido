"""Vertical node graph for Geometry Nodes.

Blender add-ons cannot register a new editor type, so the vertical graph is
drawn **in place** on top of the current node editor:

* `SpaceNodeEditor.draw_handler_add(..., 'WINDOW', 'POST_PIXEL')` paints an
  opaque background, the vertical node graph and the in-place top bar (the
  native header is hidden while the UI is active),
* a permanent modal operator (`ops.DILAPIDO_OT_vertical_ui_modal`) owns the
  mouse/keyboard events of that area, so the hidden native nodes never react,
* the node parameters are shown in the sidebar (`panels.py`): the node type
  properties (menus / toggles such as "Normalize"), every socket with its
  native widget, and the dynamic socket list of groups / zones / items nodes.

The graph is the *same* `bpy.types.NodeTree` as the native editor, only the
layout and the drawing are different.  Vertical positions are stored per node in
the `dilapido_vpos` id-property, so they are saved with the file and do not
touch the native layout.
"""

from __future__ import annotations

import bpy

from . import draw as _draw
from . import ops, panels, registry

__all__ = ["register", "unregister", "registry"]

_HANDLE = None
_UI_HANDLE = None
_HEADER_CALLBACK = None
_EXIT_HANDLER = None


def _on_exit_pre(*_args):
    # Kept for completeness; `bpy.ops.wm.quit_blender()` does not always run
    # this before add-on unregister, so `registry.clear()` is safe on its own.
    registry.mark_shutdown()


def _draw_header_button(self, context):
    """`Vertical UI` / `Back to Native` toggle in the node editor header."""
    space = context.space_data
    if space is None or getattr(space, "type", "") != 'NODE_EDITOR':
        return
    if getattr(space, "tree_type", "") != "GeometryNodeTree":
        return
    tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
    if tree is None:
        return
    if registry.get(context.area) is not None:
        self.layout.operator("dilapido.close_vertical_ui", text="Back to Native",
                             icon='BACK')
    else:
        self.layout.operator("dilapido.open_vertical_ui", text="Vertical UI",
                             icon='WINDOW')


def register():
    global _HANDLE, _UI_HANDLE, _HEADER_CALLBACK, _EXIT_HANDLER
    registry.reset_shutdown()
    for cls in panels.classes:
        bpy.utils.register_class(cls)
    for cls in ops.classes:
        bpy.utils.register_class(cls)
    if _HANDLE is None:
        _HANDLE = bpy.types.SpaceNodeEditor.draw_handler_add(
            _draw.draw, (), 'WINDOW', 'POST_PIXEL')
    if _UI_HANDLE is None:
        _UI_HANDLE = bpy.types.SpaceNodeEditor.draw_handler_add(
            _draw.draw_sidebar_seam, (), 'UI', 'POST_PIXEL')
    if _EXIT_HANDLER is None:
        try:
            bpy.app.handlers.exit_pre.append(_on_exit_pre)
            _EXIT_HANDLER = _on_exit_pre
        except Exception:
            _EXIT_HANDLER = None
    if _HEADER_CALLBACK is None and hasattr(bpy.types, "NODE_HT_header"):
        try:
            bpy.types.NODE_HT_header.append(_draw_header_button)
            _HEADER_CALLBACK = _draw_header_button
        except Exception:
            _HEADER_CALLBACK = None


def unregister():
    global _HANDLE, _UI_HANDLE, _HEADER_CALLBACK, _EXIT_HANDLER
    if _EXIT_HANDLER is not None:
        try:
            bpy.app.handlers.exit_pre.remove(_EXIT_HANDLER)
        except Exception:
            pass
        _EXIT_HANDLER = None
    if _HEADER_CALLBACK is not None:
        try:
            bpy.types.NODE_HT_header.remove(_HEADER_CALLBACK)
        except Exception:
            pass
        _HEADER_CALLBACK = None
    if _UI_HANDLE is not None:
        try:
            bpy.types.SpaceNodeEditor.draw_handler_remove(_UI_HANDLE, 'UI')
        except Exception:
            pass
        _UI_HANDLE = None
    if _HANDLE is not None:
        try:
            bpy.types.SpaceNodeEditor.draw_handler_remove(_HANDLE, 'WINDOW')
        except Exception:
            pass
        _HANDLE = None
    for cls in reversed(ops.classes):
        bpy.utils.unregister_class(cls)
    for cls in reversed(panels.classes):
        bpy.utils.unregister_class(cls)
    registry.clear()
