"""Registry of the node-editor areas that show the vertical UI.

Blender does not allow add-ons to register their own editor type, so the
vertical UI lives *inside* a regular node editor area.  The registry keeps the
per-area view state (pan/zoom/drag) and is also used by the draw handler and the
modal operator to know whether an area belongs to us.
"""

from __future__ import annotations

import bpy

from . import layout, theme


class ViewState:
    """Per-area state (session only)."""

    __slots__ = ("area_ptr", "window_ptr", "pan_x", "pan_y", "zoom", "hover", "drag",
                 "box", "dirty", "last_region", "needs_fit", "last_tree", "guides",
                 "focus", "last_focus", "prev_show_region_ui", "prev_show_region_header",
                 "prev_show_region_toolbar", "prev_show_region_asset_shelf", "mouse",
                 "chrome_applied", "chrome_fix_scheduled")

    def __init__(self, area_ptr: int, window_ptr: int):
        self.area_ptr = area_ptr
        self.window_ptr = window_ptr
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.zoom = 1.0
        self.hover = None            # (kind, view) under the mouse
        self.drag = None             # active gesture dict
        self.box = None              # (x0, y0, x1, y1) graph-space box select
        self.dirty = True
        self.last_region = (0, 0)
        self.needs_fit = True
        self.last_tree = None
        self.guides = []             # [("v"|"h", graph coordinate)] while dragging
        self.focus = None            # island key when inside a field island
        self.last_focus = None
        self.prev_show_region_ui = True
        self.prev_show_region_header = True
        self.prev_show_region_toolbar = False
        self.prev_show_region_asset_shelf = False
        self.mouse = None            # (x, y) in window-region coordinates
        self.chrome_applied = False
        self.chrome_fix_scheduled = False

    # -- view helpers ------------------------------------------------------
    def fit(self, region_w: int, region_h: int, bounds) -> None:
        if not bounds or region_w <= 0 or region_h <= 0:
            self.pan_x, self.pan_y, self.zoom = 0.0, 0.0, 1.0
            return
        x0, y0, x1, y1 = bounds
        w = max(x1 - x0, 1.0)
        h = max(y1 - y0, 1.0)
        zoom = min(region_w / w, region_h / h) * theme.FIT_PADDING
        zoom = min(zoom, theme.FIT_MAX_ZOOM)
        self.zoom = max(theme.MIN_ZOOM, min(theme.MAX_ZOOM, zoom))
        self.needs_fit = False
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        self.pan_x = cx - (region_w * 0.5) / self.zoom
        self.pan_y = cy - (region_h * 0.5) / self.zoom


_SHUTTING_DOWN = False


def mark_shutdown() -> None:
    global _SHUTTING_DOWN
    _SHUTTING_DOWN = True


def reset_shutdown() -> None:
    global _SHUTTING_DOWN
    _SHUTTING_DOWN = False


def is_shutting_down() -> bool:
    return _SHUTTING_DOWN


_STATES: dict[int, ViewState] = {}


def add(area, window) -> ViewState:
    ptr = area.as_pointer()
    state = _STATES.get(ptr)
    if state is None:
        state = ViewState(ptr, window.as_pointer())
        _STATES[ptr] = state
    else:
        state.window_ptr = window.as_pointer()
    return state


def remove(area_ptr: int) -> None:
    _STATES.pop(area_ptr, None)


def get_by_ptr(area_ptr: int):
    return _STATES.get(area_ptr)


def get(area):
    if area is None:
        return None
    return _STATES.get(area.as_pointer())


def all_states():
    return list(_STATES.values())


def states_in_window(window):
    if window is None:
        return list(_STATES.values())
    ptr = window.as_pointer()
    return [state for state in _STATES.values() if state.window_ptr == ptr]


def _space_flag(space, attr):
    if space is None or not hasattr(space, attr):
        return None
    try:
        return bool(getattr(space, attr))
    except Exception:
        return None


def _set_space_flag(space, attr, value):
    if space is None or value is None or not hasattr(space, attr):
        return
    try:
        setattr(space, attr, bool(value))
    except Exception:
        pass


def _asset_shelf_visible(space) -> bool:
    return bool(_space_flag(space, "show_region_asset_shelf"))


def _asset_shelf_region_visible(area) -> bool:
    if area is None:
        return False
    for region in area.regions:
        if region.type == 'ASSET_SHELF' and region.width >= 8 and region.height >= 8:
            return True
    return False


def _set_asset_shelf(state, visible: bool) -> None:
    """Show/hide the node editor asset shelf.

    `SpaceNodeEditor.show_region_asset_shelf` is often read-only in RNA (the
    setter is gated by the shelf being editable in the current context), so the
    fallback is toggling the region (`SCREEN_OT_region_toggle`). The shelf sits
    at the *bottom* of the editor and was the uncovered strip in existing
    layouts.
    """
    area = find_area(state)
    window = find_window(state)
    if area is None or window is None:
        return
    space = area.spaces.active
    # Prefer the direct RNA setter when it is editable in this context.
    try:
        if bool(space.show_region_asset_shelf) != bool(visible):
            space.show_region_asset_shelf = bool(visible)
        if bool(space.show_region_asset_shelf) == bool(visible):
            return
    except Exception:
        pass
    if _asset_shelf_visible(space) == bool(visible):
        return
    region = window_region(area)
    if region is None:
        return
    try:
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.screen.region_toggle(region_type='ASSET_SHELF')
    except Exception:
        pass


#: Blender draws a small "collapsed region" chevron after our POST_PIXEL
#: handler (see `region_draw_azones()`), so it cannot be painted over.  The
#: user preference below is the only switch for it; it is restored on exit.
_TOGGLE_DEPTH = 0
_TOGGLE_ORIGINAL = None


def _toggle_pref():
    prefs = getattr(bpy.context, "preferences", None)
    return getattr(prefs, "apps", None)


def _suppress_region_toggles():
    global _TOGGLE_DEPTH, _TOGGLE_ORIGINAL
    apps = _toggle_pref()
    if apps is None or not hasattr(apps, "show_regions_visibility_toggle"):
        return
    if _TOGGLE_DEPTH == 0:
        try:
            _TOGGLE_ORIGINAL = bool(apps.show_regions_visibility_toggle)
        except Exception:
            _TOGGLE_ORIGINAL = None
    _TOGGLE_DEPTH += 1
    try:
        apps.show_regions_visibility_toggle = False
    except Exception:
        pass


def _restore_region_toggles():
    global _TOGGLE_DEPTH, _TOGGLE_ORIGINAL
    if _TOGGLE_DEPTH <= 0:
        return
    _TOGGLE_DEPTH -= 1
    if _TOGGLE_DEPTH != 0:
        return
    apps = _toggle_pref()
    if apps is None or _TOGGLE_ORIGINAL is None:
        _TOGGLE_ORIGINAL = None
        return
    try:
        apps.show_regions_visibility_toggle = _TOGGLE_ORIGINAL
    except Exception:
        pass
    _TOGGLE_ORIGINAL = None


def set_vertical_chrome(state, space) -> None:
    """Remember the native chrome and hide what we cannot paint over."""
    state.prev_show_region_header = _space_flag(space, "show_region_header")
    state.prev_show_region_toolbar = _space_flag(space, "show_region_toolbar")
    state.prev_show_region_asset_shelf = _space_flag(space, "show_region_asset_shelf")
    _set_space_flag(space, "show_region_header", False)
    _set_space_flag(space, "show_region_toolbar", False)
    # `show_region_asset_shelf` is read-only; toggle the region instead.
    _set_asset_shelf(state, False)
    state.needs_fit = True
    if not state.chrome_applied:
        state.chrome_applied = True
        _suppress_region_toggles()


_CHROME_ATTRS = ("show_region_header", "show_region_toolbar",
                 "show_region_asset_shelf")


def chrome_visible(space) -> bool:
    """True when a native region we want hidden is still enabled."""
    return any(_space_flag(space, attr) for attr in _CHROME_ATTRS)


def request_chrome_fix(state) -> None:
    """Hide the native chrome again after Blender relaid out the regions.

    Hiding the header triggers a region layout, and Blender restores
    `show_region_toolbar` from its pre-VUI value during that update. With a
    toolbar that was open before, the strip would stay visible (a lighter,
    uncovered band on the left). Re-applying from the draw/timer loop keeps it
    hidden across window resizes without mutating state inside the draw pass.
    """
    if state.chrome_fix_scheduled or not state.chrome_applied:
        return
    state.chrome_fix_scheduled = True

    def _tick():
        state.chrome_fix_scheduled = False
        if is_shutting_down():
            return None
        area = find_area(state)
        if area is None:
            return None
        space = area.spaces.active
        was_visible = chrome_visible(space) or _asset_shelf_region_visible(area)
        _set_space_flag(space, "show_region_header", False)
        _set_space_flag(space, "show_region_toolbar", False)
        if _asset_shelf_visible(space) or _asset_shelf_region_visible(area):
            _set_asset_shelf(state, False)
            was_visible = True
        if was_visible:
            # The window region just grew (the toolbar/shelf disappeared): refit.
            state.needs_fit = True
        area.tag_redraw()
        return None

    bpy.app.timers.register(_tick, first_interval=0.02)


def restore_chrome(state, safe=False) -> None:
    """Bring the native node editor header back (idempotent)."""
    if not state.chrome_applied:
        return
    state.chrome_applied = False
    area = find_area(state)
    if area is not None:
        space = area.spaces.active
        _set_space_flag(space, "show_region_header", state.prev_show_region_header)
        _set_space_flag(space, "show_region_toolbar", state.prev_show_region_toolbar)
        if state.prev_show_region_asset_shelf and not safe:
            _set_asset_shelf(state, True)
    _restore_region_toggles()


def clear() -> None:
    # Blender calls add-on unregister on app exit too, from `bpy.utils._on_exit()`.
    # There the Python context still has a window but RNA property updates run
    # with a null window: setting `show_region_header` crashes in
    # `ED_area_init()` -> `WM_window_get_active_workspace()`. Do **not** touch
    # any space/region here; normal closing goes through `close_vertical_ui`,
    # which restores everything while the UI is still alive.
    mark_shutdown()
    for state in list(_STATES.values()):
        state.chrome_applied = False
    _restore_region_toggles()
    _STATES.clear()


def _existing_area_ptrs():
    ptrs = set()
    wm = bpy.context.window_manager
    if wm is None:
        return ptrs
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            ptrs.add(area.as_pointer())
    return ptrs


def prune() -> None:
    """Drop states whose area no longer exists (window closed, file reloaded)."""
    if not _STATES:
        return
    existing = _existing_area_ptrs()
    for ptr in [p for p in _STATES if p not in existing]:
        _STATES.pop(ptr, None)


def is_vertical_area(area) -> bool:
    return area is not None and area.as_pointer() in _STATES


def find_window(state):
    """Return the window that currently owns `state` (or None)."""
    wm = bpy.context.window_manager
    if wm is None:
        return None
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.as_pointer() == state.area_ptr:
                return window
    return None


def find_area(state):
    window = find_window(state)
    if window is None or window.screen is None:
        return None
    for area in window.screen.areas:
        if area.as_pointer() == state.area_ptr:
            return area
    return None


def window_region(area):
    if area is None:
        return None
    for region in area.regions:
        if region.type == "WINDOW":
            return region
    return None


def fit_state(state) -> None:
    """Fit the view of `state` to its tree."""
    area = find_area(state)
    if area is None:
        return
    region = window_region(area)
    if region is None:
        return
    space = area.spaces.active
    tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
    if tree is None:
        return
    layout.ensure_layout(tree)
    # The sidebar is an overlapping region: only the part left of it is visible.
    width = region.width
    for candidate in area.regions:
        if candidate.type == 'UI' and candidate.width > 0:
            width = max(160, candidate.x - region.x)
            break
    bounds = None
    if state.focus is not None:
        islands = layout.field_islands(tree)
        island = next((item for item in islands if item.key == state.focus), None)
        bounds = layout.island_bounds(island)
    if bounds is None:
        bounds = layout.model_bounds(tree)
    content_h = max(60.0, region.height - theme.TOPBAR_H)
    state.fit(width, content_h, bounds)
    # Center the graph in the area below our top bar.
    state.pan_y -= (theme.TOPBAR_H * 0.5) / max(state.zoom, 1e-6)
