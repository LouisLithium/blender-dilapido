"""Drawing of the vertical node graph (GPU batches + BLF text).

Node design (aligned with the native editor):

* body: theme node backdrop, rounded corners, thin outline,
* **name band in the middle** using the node class color ("color tag"); group
  nodes use the color tag of the group they reference and draw the "stacked
  cards" look below the box,
* top/bottom bands stay default gray and only show sockets (names appear on
  hover), the sockets themselves sit on the top/bottom edges,
* group nodes can be entered with a double click.
"""

from __future__ import annotations

import math
import traceback

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from . import layout, registry, socket_panels, theme, view

_ERR_REPORTED = {"done": False}


# --------------------------------------------------------------------------
# Small triangle/quad buffer
# --------------------------------------------------------------------------
class _Buffer:
    __slots__ = ("pos", "col")

    def __init__(self):
        self.pos = []
        self.col = []

    def tri(self, a, b, c, color):
        self.pos.extend((a[0], a[1], 0.0, b[0], b[1], 0.0, c[0], c[1], 0.0))
        self.col.extend(color * 3)

    def quad(self, p0, p1, p2, p3, color):
        self.tri(p0, p1, p2, color)
        self.tri(p0, p2, p3, color)

    def rect(self, x0, y0, x1, y1, color):
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        self.quad((x0, y0), (x1, y0), (x1, y1), (x0, y1), color)

    def circle(self, cx, cy, r, color, segments=10):
        if r <= 0.0:
            return
        prev = (cx + r, cy)
        for i in range(1, segments + 1):
            a = 2.0 * math.pi * i / segments
            cur = (cx + r * math.cos(a), cy + r * math.sin(a))
            self.tri((cx, cy), prev, cur, color)
            prev = cur

    def rrect(self, x0, y0, x1, y1, r, color,
              top_left=True, top_right=True, bottom_right=True, bottom_left=True,
              segments=4):
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        r = max(0.0, min(r, (x1 - x0) * 0.5, (y1 - y0) * 0.5))
        if r <= 0.5:
            self.rect(x0, y0, x1, y1, color)
            return
        self.rect(x0 + r, y0, x1 - r, y1, color)
        self.rect(x0, y0 + r, x0 + r, y1 - r, color)
        self.rect(x1 - r, y0 + r, x1, y1 - r, color)

        def corner(cx, cy, start_angle, enabled, square):
            if not enabled:
                # Fill the corner square: the rounded arc is skipped.
                self.rect(square[0], square[1], square[2], square[3], color)
                return
            prev = (cx + r * math.cos(start_angle), cy + r * math.sin(start_angle))
            for i in range(1, segments + 1):
                a = start_angle + (math.pi * 0.5) * i / segments
                cur = (cx + r * math.cos(a), cy + r * math.sin(a))
                self.tri((cx, cy), prev, cur, color)
                prev = cur

        corner(x0 + r, y0 + r, math.pi, bottom_left, (x0, y0, x0 + r, y0 + r))
        corner(x1 - r, y0 + r, math.pi * 1.5, bottom_right, (x1 - r, y0, x1, y0 + r))
        corner(x1 - r, y1 - r, 0.0, top_right, (x1 - r, y1 - r, x1, y1))
        corner(x0 + r, y1 - r, math.pi * 0.5, top_left, (x0, y1 - r, x0 + r, y1))

    def polygon(self, points, color):
        count = len(points)
        if count < 3:
            return
        cx = sum(p[0] for p in points) / count
        cy = sum(p[1] for p in points) / count
        for index in range(count):
            self.tri((cx, cy), points[index], points[(index + 1) % count], color)

    def line(self, a, b, width, color):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return
        nx = -dy / length * width * 0.5
        ny = dx / length * width * 0.5
        self.quad((a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                  (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny), color)

    # -- socket shapes (mirrors `display_shape` in the native editor) ------
    def _shape_fill(self, cx, cy, r, shape, color, horizontal=False):
        if shape == 'LINE':
            # "Single" values are drawn as a plain rectangle (sharp corners).
            # The long axis follows the socket stack: sockets on a horizontal
            # edge (vertical/trunk nodes) stack along X -> horizontal bar; on a
            # vertical edge (field nodes) they stack along Y -> vertical bar.
            if horizontal:
                self.rect(cx - r * 1.45, cy - r * 0.75, cx + r * 1.45, cy + r * 0.75, color)
            else:
                self.rect(cx - r * 0.75, cy - r * 1.45, cx + r * 0.75, cy + r * 1.45, color)
            return
        if shape == 'VOLUME_GRID':
            # 4 small squares in a 2x2 grid ("田").
            offset = r * 0.46
            side = r * 0.82
            for dx in (-offset, offset):
                for dy in (-offset, offset):
                    self.rrect(cx + dx - side * 0.5, cy + dy - side * 0.5,
                               cx + dx + side * 0.5, cy + dy + side * 0.5,
                               side * 0.22, color, segments=3)
            return
        if shape == 'LIST':
            for row in (-1, 0, 1):
                if horizontal:
                    self.rrect(cx + row * r * 0.5 - r * 0.16, cy - r * 0.8,
                               cx + row * r * 0.5 + r * 0.16, cy + r * 0.8,
                               r * 0.12, color)
                else:
                    self.rrect(cx - r * 0.8, cy + row * r * 0.5 - r * 0.16,
                               cx + r * 0.8, cy + row * r * 0.5 + r * 0.16,
                               r * 0.12, color)
            return
        if shape in {'DIAMOND', 'DIAMOND_DOT'}:
            size = r * 1.15
            self.polygon([(cx, cy - size), (cx + size, cy),
                          (cx, cy + size), (cx - size, cy)], color)
        elif shape in {'SQUARE', 'SQUARE_DOT'}:
            size = r * 0.92
            self.rrect(cx - size, cy - size, cx + size, cy + size, size * 0.25, color)
        else:
            self.circle(cx, cy, r, color, 12)
        if shape.endswith('_DOT'):
            self.circle(cx, cy, r * 0.34, (0.05, 0.05, 0.05, 1.0), 8)

    def socket_shape(self, cx, cy, r, shape, color, outline=None, outline_width=1.0,
                     horizontal=False):
        if outline is not None:
            self._shape_fill(cx, cy, r + outline_width, shape, outline, horizontal)
        self._shape_fill(cx, cy, r, shape, color, horizontal)

    def draw(self):
        if not self.pos:
            return
        pos = list(zip(self.pos[0::3], self.pos[1::3], self.pos[2::3]))
        col = list(zip(self.col[0::4], self.col[1::4], self.col[2::4], self.col[3::4]))
        shader = gpu.shader.from_builtin("FLAT_COLOR")
        batch = batch_for_shader(shader, "TRIS", {"pos": pos, "color": col})
        batch.draw(shader)


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
def _text(x, y, text, size, color, align="left"):
    if not text:
        return
    px = max(6, int(round(size)))
    blf.size(0, px)
    blf.color(0, color[0], color[1], color[2], color[3] if len(color) > 3 else 1.0)
    if align == "center":
        width = layout.estimate_text_width(text, px)
        x -= width * 0.5
    elif align == "right":
        width = layout.estimate_text_width(text, px)
        x -= width
    blf.position(0, x, y, 0)
    blf.draw(0, text)


def _truncate(text, max_width, size):
    if not text:
        return text
    if layout.estimate_text_width(text, size) <= max_width:
        return text
    per_char = max(size * 0.56, 0.1)
    count = max(1, int(max_width / per_char) - 1)
    return text[:count] + "\u2026"


def _socket_value_text(socket) -> str:
    """Compact text of an unconnected socket default (drawn inside the node)."""
    try:
        if "default_value" not in socket.bl_rna.properties:
            return ""
        value = socket.default_value
    except Exception:
        return ""
    try:
        if isinstance(value, bool):
            return "On" if value else "Off"
        if isinstance(value, int):
            return str(value)
        if isinstance(value, str):
            return f'"{_truncate(value, 90.0, 9.0)}"' if value else '""'
    except Exception:
        pass
    try:
        if hasattr(value, "__len__"):
            if len(value) == 4:
                return "({:.2f}, {:.2f}, {:.2f}, {:.2f})".format(*value)
            if len(value) == 3:
                return "({:.2f}, {:.2f}, {:.2f})".format(*value)
            if len(value) == 2:
                return "({:.2f}, {:.2f})".format(*value)
    except Exception:
        pass
    try:
        return f"{float(value):.3g}"
    except Exception:
        return ""


# --------------------------------------------------------------------------
# Theme helpers
# --------------------------------------------------------------------------
def _theme_node_editor():
    try:
        return bpy.context.preferences.themes[0].node_editor
    except Exception:
        return None


def _theme_color(theme_ed, name, fallback, alpha=None):
    try:
        value = getattr(theme_ed, name)
        a = value[3] if len(value) > 3 else 1.0
        if alpha is not None:
            a = alpha
        return (value[0], value[1], value[2], a)
    except Exception:
        return fallback


def _dim(color, factor):
    return (color[0] * factor, color[1] * factor, color[2] * factor,
            color[3] if len(color) > 3 else 1.0)


def _with_alpha(color, alpha):
    return (color[0], color[1], color[2], alpha)


# --------------------------------------------------------------------------
# Main draw callback
# --------------------------------------------------------------------------
def draw():
    ctx = bpy.context
    area = ctx.area
    region = ctx.region
    if area is None or region is None or region.type != "WINDOW":
        return
    if registry.is_shutting_down():
        return
    state = registry.get(area)
    if state is None:
        return
    try:
        _draw(ctx, area, region, state)
    except Exception:
        if not _ERR_REPORTED["done"]:
            _ERR_REPORTED["done"] = True
            traceback.print_exc()


def _seam_colors():
    """Colors the sidebar seam has to match (canvas / top bar)."""
    theme_ed = _theme_node_editor()
    bg = _theme_color(theme_ed, "space", theme.BACKGROUND)
    bar = (min(bg[0] + 0.028, 1.0), min(bg[1] + 0.028, 1.0),
           min(bg[2] + 0.030, 1.0), 1.0)
    return bar, (bg[0], bg[1], bg[2], 1.0)


def draw_sidebar_seam():
    """Paint the native sidebar's left border with the VUI colors.

    The sidebar is a separate, overlapping region; Blender draws a 1 px
    separator at its left edge on top of the window region. The vertical UI
    looks cut there (and the line moves when the sidebar is resized), so the
    UI region's POST_PIXEL pass repaints that edge with the same colors as the
    canvas and the in-place top bar.
    """
    ctx = bpy.context
    area = ctx.area
    region = ctx.region
    if area is None or region is None or region.type != "UI":
        return
    if registry.is_shutting_down():
        return
    if region.width < 32 or region.height < 8:
        return
    state = registry.get(area)
    if state is None:
        return
    try:
        bar_color, canvas_color = _seam_colors()
        region_w = max(region.width, 1)
        region_h = max(region.height, 1)
        topbar_h = min(theme.TOPBAR_H, region_h * 0.5)
        gpu.state.blend_set("ALPHA")
        gpu.matrix.push()
        gpu.matrix.load_identity()
        proj = Matrix.Identity(4)
        proj[0][0] = 2.0 / region_w
        proj[1][1] = 2.0 / region_h
        proj[0][3] = -1.0
        proj[1][3] = -1.0
        gpu.matrix.load_projection_matrix(proj)
        buf = _Buffer()
        buf.rect(0.0, 0.0, 2.0, region_h - topbar_h, canvas_color)
        buf.rect(0.0, region_h - topbar_h, 2.0, region_h, bar_color)
        buf.draw()
        gpu.matrix.pop()
        gpu.state.blend_set("NONE")
    except Exception:
        if not _ERR_REPORTED["done"]:
            _ERR_REPORTED["done"] = True
            traceback.print_exc()


def _draw(ctx, area, region, state):
    registry.prune()
    if registry.get_by_ptr(state.area_ptr) is None:
        return

    space = area.spaces.active
    tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
    if tree is None or space.tree_type != "GeometryNodeTree":
        return

    model = view.build_model(tree, state.focus, view.lod_for(state))
    if model is None and state.focus is not None:
        # The island disappeared (node deleted / un-collapsed): leave it.
        state.focus = None
        model = view.build_model(tree, None, view.lod_for(state))
    if model is None:
        return

    # A different tree (entered / left a group) or island: drop the stale hover.
    if state.last_tree != tree.name or state.last_focus != state.focus:
        state.last_tree = tree.name
        state.last_focus = state.focus
        state.hover = None

    region_w = region.width
    region_h = region.height
    state.last_region = (region_w, region_h)

    # A header/toolbar/asset-shelf can be re-enabled by Blender's region layout
    # (notably after hiding the header). Re-hide it from the timer loop; the
    # draw pass only schedules that, it never mutates the space.
    if registry.chrome_visible(space):
        registry.request_chrome_fix(state)

    # The sidebar is an overlapping region: the window region keeps its full
    # width, so fit into the part that is actually visible.
    ui_region = None
    for candidate in area.regions:
        if candidate.type == 'UI' and candidate.width > 0:
            ui_region = candidate
            break
    canvas_w = region_w
    if ui_region is not None:
        canvas_w = max(160, ui_region.x - region.x)

    if state.needs_fit:
        content_h = max(60.0, region_h - theme.TOPBAR_H)
        state.fit(canvas_w, content_h, layout.model_bounds(tree))
        state.pan_y -= (theme.TOPBAR_H * 0.5) / max(state.zoom, 1e-6)
    zoom = state.zoom

    theme_ed = _theme_node_editor()
    bg_color = _theme_color(theme_ed, "space", theme.BACKGROUND)
    bg_color = (bg_color[0], bg_color[1], bg_color[2], 1.0)
    body_color = _theme_color(theme_ed, "node_backdrop", theme.NODE_BODY)
    outline_color = _theme_color(theme_ed, "node_outline", theme.NODE_OUTLINE)
    selected_color = _theme_color(theme_ed, "node_selected", theme.NODE_SELECTED)

    gpu.state.blend_set("ALPHA")
    gpu.state.scissor_test_set(True)
    gpu.state.scissor_set(region.x, region.y, region.width, region.height)

    gpu.matrix.push()
    gpu.matrix.load_identity()
    proj = Matrix.Identity(4)
    proj[0][0] = 2.0 / max(region_w, 1)
    proj[1][1] = 2.0 / max(region_h, 1)
    proj[0][3] = -1.0
    proj[1][3] = -1.0
    gpu.matrix.load_projection_matrix(proj)

    buf = _Buffer()

    band = theme.SOCKET_BAND_H * zoom
    name_band = theme.NAME_BAND_H * zoom
    radius = theme.NODE_CORNER * zoom
    socket_r = theme.SOCKET_RADIUS * zoom

    def to_screen(gx, gy):
        return ((gx - state.pan_x) * zoom, region_h - (gy - state.pan_y) * zoom)

    def draw_socket(sx, sy, sock, radius_=None, color=None, halo=False):
        socket = sock.socket
        local_r = socket_r if radius_ is None else radius_
        color = color if color is not None else theme.socket_color(socket)
        if halo:
            buf.circle(sx, sy, local_r + 3.5, (1.0, 1.0, 1.0, 0.35), 14)
        if layout.is_extend_socket(socket):
            # Hollow "add socket" circle (like the native editor).
            buf.circle(sx, sy, local_r + 1.0, (0.05, 0.05, 0.05, 1.0), 12)
            buf.circle(sx, sy, local_r, color, 12)
            buf.circle(sx, sy, max(0.8, local_r - 1.8 * zoom), body_color, 12)
            return
        shape = getattr(socket, "display_shape", "CIRCLE") or "CIRCLE"
        # The bar lies along the socket stack: horizontal on trunk nodes
        # (top/bottom edges), vertical on field nodes (left/right edges).
        horizontal_bar = sock.node.orientation == layout.ORIENT_VERTICAL
        buf.socket_shape(sx, sy, local_r, shape, color,
                         outline=(0.05, 0.05, 0.05, 1.0), outline_width=1.0,
                         horizontal=horizontal_bar)

    # Background + grid.
    buf.rect(0, 0, region_w, region_h, bg_color)
    if zoom >= 0.35:
        step = 40.0 * zoom
        if step >= 12.0:
            gx = (state.pan_x * zoom) % step
            gy = (state.pan_y * zoom) % step
            dot = max(1.0, 1.6 * zoom)
            x = -gx
            while x < region_w:
                y = -gy
                while y < region_h:
                    buf.rect(x, y, x + dot, y + dot, theme.GRID_DOT)
                    y += step
                x += step

    # Zones (simulation / repeat / foreach / HW accelerate): a convex-hull
    # boundary around the zone body, drawn behind frames and nodes.
    for zone in model.zones:
        pts = [to_screen(px, py) for px, py in zone.polygon]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) < -60 or min(xs) > region_w + 60 or max(ys) < -60 or min(ys) > region_h + 60:
            continue
        zcolor = theme.zone_color(zone.node, theme_ed)
        border = (zcolor[0], zcolor[1], zcolor[2], 0.85)
        fill = (zcolor[0], zcolor[1], zcolor[2], theme.ZONE_FILL_ALPHA)
        buf.polygon(pts, fill)
        border_w = max(1.0, 1.6 * zoom)
        for index in range(len(pts)):
            buf.line(pts[index], pts[(index + 1) % len(pts)], border_w, border)

    # Frames (behind everything).
    frame_color = _theme_color(theme_ed, "frame_node", theme.FRAME_BODY)
    frame_title_color = _theme_color(theme_ed, "frame_node_title", theme.FRAME_TITLE)
    for frame in model.frames:
        fx0, fy_top = to_screen(frame.x, frame.y)
        fx1, fy_bottom = to_screen(frame.x + frame.w, frame.y + frame.h)
        title_h = theme.FRAME_TITLE_H * zoom
        outline = selected_color if frame.node.select else outline_color
        buf.rrect(fx0 - 1, fy_bottom - 1, fx1 + 1, fy_top + 1, radius + 1, outline)
        buf.rrect(fx0, fy_bottom, fx1, fy_top, radius, frame_color)
        # Title strip across the top of the frame.
        buf.rrect(fx0, fy_top - title_h, fx1, fy_top, radius, frame_title_color)
        buf.rect(fx0, fy_top - title_h, fx1, fy_top - title_h + radius, frame_title_color)

    # Group "stacked cards" (behind links so wires stay visible).
    for node_view in model.nodes:
        if node_view.stack <= 0.0:
            continue
        sx0, sy_top = to_screen(node_view.x, node_view.y)
        sx1, sy_bottom = to_screen(node_view.x + node_view.w, node_view.y + node_view.h)
        if sx1 < -60 or sx0 > region_w + 60 or sy_top < -60 or sy_bottom > region_h + 60:
            continue
        step = theme.GROUP_STACK_STEP * zoom
        card_h = theme.GROUP_STACK_CARD * zoom
        for layer in (3, 2, 1):
            offset = (layer - 1) * step
            inset = layer * theme.GROUP_STACK_INSET * zoom
            x0 = sx0 + inset
            x1 = sx1 - inset
            y_top = sy_bottom - offset + 2.0 * zoom
            y_bot = y_top - card_h
            buf.rrect(x0 - 1, y_bot - 1, x1 + 1, y_top + 1, radius, outline_color)
            buf.rrect(x0, y_bot, x1, y_top, radius, body_color)

    # Links, colored by the output socket (like "Wire Colors" in the native editor).
    for link_view in model.links:
        color = theme.socket_color(link_view.from_socket)
        color = _dim(color, 0.85)
        if link_view.link.is_valid is False:
            color = (0.55, 0.22, 0.22, 0.8)
        elif link_view.link.is_muted:
            color = (0.42, 0.42, 0.46, 0.55)
        width = max(1.0, 1.7 * zoom)
        points = [to_screen(p[0], p[1]) for p in link_view.points]
        for i in range(len(points) - 1):
            buf.line(points[i], points[i + 1], width, color)

    # Names of *connected* sockets are drawn outside the node (like Houdini).
    outside_labels = []
    inner_labels = []

    # Collapsed field islands: one box covers the whole value network.
    for chip in model.chips:
        cx0, cy_top = to_screen(chip.x, chip.y)
        cx1, cy_bottom = to_screen(chip.x + chip.w, chip.y + chip.h)
        if cx1 < -60 or cx0 > region_w + 60 or cy_top < -60 or cy_bottom > region_h + 60:
            continue
        hovered = (state.hover is not None and state.hover[0] == "chip" and
                   state.hover[1] is chip)
        ring = (1.0, 0.45, 0.05, 1.0) if hovered else outline_color
        buf.rrect(cx0 - 1, cy_bottom - 1, cx1 + 1, cy_top + 1, radius + 1, ring)
        buf.rrect(cx0, cy_bottom, cx1, cy_top, radius, body_color)
        title_h = theme.CHIP_TITLE_H * zoom
        buf.rrect(cx0, cy_top - title_h, cx1, cy_top, radius, chip.color,
                  top_left=True, top_right=True, bottom_left=False, bottom_right=False)
        chip_size = min(theme.CHIP_TITLE_SIZE * zoom, title_h * 0.78)
        inner_labels.append((cx0 + 10.0 * zoom,
                             cy_top - title_h + max(2.0, (title_h - chip_size) * 0.45),
                             chip.title, chip_size, "left", theme.TEXT_NAME))
        if zoom >= theme.ZOOM_HIDE_LABELS:
            text = _truncate(chip.summary, (cx1 - cx0) - 20.0 * zoom,
                             theme.CHIP_SUMMARY_SIZE * zoom)
            inner_labels.append((cx0 + 10.0 * zoom, cy_bottom + 7.0 * zoom,
                                 text, theme.CHIP_SUMMARY_SIZE * zoom, "left",
                                 theme.TEXT_LABEL))

    # Nodes.
    for node_view in model.nodes:
        if node_view.hidden:
            continue
        sx0, sy_top = to_screen(node_view.x, node_view.y)
        sx1, sy_bottom = to_screen(node_view.x + node_view.w, node_view.y + node_view.h)
        if sx1 < -60 or sx0 > region_w + 60 or sy_top < -60 or sy_bottom > region_h + 60:
            continue
        muted = node_view.node.mute
        selected = node_view.node.select
        active = tree.nodes.active == node_view.node

        if layout.is_reroute(node_view.node):
            cx = (sx0 + sx1) * 0.5
            cy = (sy_bottom + sy_top) * 0.5
            r = max(5.0, 7.0 * zoom)
            buf.circle(cx, cy, r + 1.0, outline_color, 12)
            buf.circle(cx, cy, r, body_color, 12)
            buf.circle(cx, cy, max(2.0, 2.5 * zoom),
                       theme.socket_color(node_view.outputs[0].socket)
                       if node_view.outputs else body_color, 8)
            continue

        if selected:
            ring = selected_color if not active else (1.0, 0.45, 0.05, 1.0)
            buf.rrect(sx0 - 2, sy_bottom - 2, sx1 + 2, sy_top + 2, radius + 2, ring)
        buf.rrect(sx0 - 1, sy_bottom - 1, sx1 + 1, sy_top + 1, radius + 1, outline_color)
        buf.rrect(sx0, sy_bottom, sx1, sy_top, radius, body_color)

        horizontal = node_view.orientation == layout.ORIENT_HORIZONTAL
        if horizontal:
            # Title band on top (like a VOP node).
            band_top = sy_top
            band_bottom = sy_top - theme.H_TITLE_H * zoom
        else:
            # Name band in the middle, colored by the node class ("color tag").
            band_top = sy_top - band
            band_bottom = band_top - name_band

        name_color = theme.name_band_color(node_view.node, theme_ed)
        if muted:
            name_color = _dim(name_color, 0.45)
        if horizontal:
            buf.rrect(sx0, band_bottom, sx1, band_top, radius, name_color,
                      top_left=True, top_right=True, bottom_left=False, bottom_right=False)
        else:
            buf.rect(sx0 + 1, band_bottom, sx1 - 1, band_top, name_color)

        # Sockets: top/bottom edges (vertical) or left/right edges (horizontal).
        for sock in node_view.inputs:
            sx, sy = to_screen(sock.x, sock.y)
            draw_socket(sx, sy, sock)
        for sock in node_view.outputs:
            sx, sy = to_screen(sock.x, sock.y)
            draw_socket(sx, sy, sock)

        if horizontal:
            # Names (and default values) live inside the node, like VOP sockets.
            if zoom >= theme.ZOOM_HIDE_LABELS:
                label_size = theme.LABEL_SIZE * zoom
                value_size = theme.VALUE_SIZE * zoom
                half = (sx1 - sx0) * 0.5
                for sock in node_view.inputs:
                    sx, sy = to_screen(sock.x, sock.y)
                    text = _truncate(sock.socket.name, half - 12.0 * zoom, label_size)
                    inner_labels.append((sx + 8.0 * zoom, sy - label_size * 0.35,
                                         text, label_size, "left", theme.TEXT_LABEL))
                    if not sock.socket.is_linked:
                        value = _socket_value_text(sock.socket)
                        if value:
                            label_w = layout.estimate_text_width(text, label_size)
                            start = 8.0 * zoom + label_w + 8.0 * zoom
                            room = (half - 5.0 * zoom) - start
                            if room >= 14.0 * zoom:
                                inner_labels.append((sx0 + half - 5.0 * zoom,
                                                     sy - value_size * 0.35,
                                                     _truncate(value, room, value_size),
                                                     value_size, "right",
                                                     theme.TEXT_DIM))
                for sock in node_view.outputs:
                    sx, sy = to_screen(sock.x, sock.y)
                    text = _truncate(sock.socket.name, half * 0.9, label_size)
                    inner_labels.append((sx - 8.0 * zoom, sy - label_size * 0.35,
                                         text, label_size, "right", theme.TEXT_DIM))
        elif zoom >= theme.ZOOM_HIDE_LABELS:
            label_size = theme.LABEL_SIZE * zoom
            for group, above in ((node_view.inputs, True), (node_view.outputs, False)):
                for sock in group:
                    if not sock.socket.is_linked:
                        continue
                    sx, sy = to_screen(sock.x, sock.y)
                    text = _truncate(sock.socket.name, 220.0 * zoom, label_size)
                    if above:
                        pos_y = sy + 5.0 * zoom
                    else:
                        # Outputs: keep the label beside the socket, so the
                        # "stacked cards" of group nodes stay readable.
                        pos_y = sy - label_size * 0.35
                    outside_labels.append((sx + 7.0 * zoom, pos_y, text, label_size))

    # Background pills for the outside labels (drawn above the nodes).
    for x, y, text, size in outside_labels:
        width = layout.estimate_text_width(text, size) + 8.0
        buf.rrect(x - 4.0, y - 3.0, x + width, y + size + 2.0, 3.0,
                  _with_alpha(bg_color, 0.62))

    # Link being dragged: rubber band from the socket to the mouse.
    drag = state.drag
    if drag is not None and drag.get("kind") == "link":
        source = drag.get("from")
        if source is not None:
            x0, y0 = to_screen(source.x, source.y)
            gx, gy = drag.get("to", (source.x, source.y))
            x1, y1 = to_screen(gx, gy)
            color = _dim(theme.socket_color(source.socket), 0.95)
            width = max(1.2, 1.8 * zoom)
            pts = view.curve_points(x0, y0, x1, y1)
            for i in range(len(pts) - 1):
                buf.line(pts[i], pts[i + 1], width, color)

    # Hover: highlight the socket and show its name next to it.
    hover = state.hover
    hover_label = None
    if hover is not None and hover[0] == "socket":
        sock = hover[1]
        sx, sy = to_screen(sock.x, sock.y)
        draw_socket(sx, sy, sock, radius_=socket_r + 1.5, halo=True)
        if layout.is_extend_socket(sock.socket):
            text = "New socket"
        else:
            text = socket_panels.socket_label(tree, sock.node.node, sock.socket)
        size = 11.0
        width = layout.estimate_text_width(text, size) + 12.0
        bx = sx + 9.0
        by = sy + 7.0
        buf.rrect(bx, by, bx + width, by + 17.0, 3.0, (0.07, 0.07, 0.08, 0.94))
        buf.rrect(bx, by, bx + width, by + 17.0, 3.0, (1.0, 1.0, 1.0, 0.12))
        hover_label = (bx + 6.0, by + 4.5, text, size)

    # Box select.
    if state.box is not None:
        bx0, by0 = to_screen(state.box[0], state.box[1])
        bx1, by1 = to_screen(state.box[2], state.box[3])
        lo_x, hi_x = min(bx0, bx1), max(bx0, bx1)
        lo_y, hi_y = min(by0, by1), max(by0, by1)
        buf.rect(lo_x, lo_y, hi_x, hi_y, theme.BOX_SELECT)
        w = 1.0
        buf.rect(lo_x, lo_y, hi_x, lo_y + w, theme.BOX_SELECT_BORDER)
        buf.rect(lo_x, hi_y - w, hi_x, hi_y, theme.BOX_SELECT_BORDER)
        buf.rect(lo_x, lo_y, lo_x + w, hi_y, theme.BOX_SELECT_BORDER)
        buf.rect(hi_x - w, lo_y, hi_x, hi_y, theme.BOX_SELECT_BORDER)

    # Alignment guides (only while dragging).
    for axis, value in state.guides:
        if axis == "v":
            sx, _sy = to_screen(value, 0.0)
            buf.rect(sx - 0.5, 0.0, sx + 0.5, region_h, theme.GUIDE_COLOR)
        else:
            _sx, sy = to_screen(0.0, value)
            buf.rect(0.0, sy - 0.5, region_w, sy + 0.5, theme.GUIDE_COLOR)

    # In-place top bar: replaces the native node editor header, which is a
    # separate region we cannot paint over (and whose buttons would sit behind
    # the modal). It carries the only way back to the native graph.
    topbar_h = min(theme.TOPBAR_H, region_h * 0.5)
    if topbar_h > 4.0:
        bar_bg = (min(bg_color[0] + 0.028, 1.0),
                  min(bg_color[1] + 0.028, 1.0),
                  min(bg_color[2] + 0.030, 1.0), 1.0)
        buf.rect(0.0, region_h - topbar_h, canvas_w, region_h, bar_bg)
        buf.rect(0.0, region_h - topbar_h, canvas_w,
                 region_h - topbar_h + 1.0, (1.0, 1.0, 1.0, 0.10))
        bx0, by0, bx1, by1 = theme.topbar_button_rect(canvas_w, region_h)
        mouse = state.mouse
        hover_button = (mouse is not None and
                        bx0 <= mouse[0] <= bx1 and by0 <= mouse[1] <= by1)
        buf.rrect(bx0 - 1.0, by0 - 1.0, bx1 + 1.0, by1 + 1.0, 4.0,
                  (1.0, 1.0, 1.0, 0.18))
        buf.rrect(bx0, by0, bx1, by1, 3.0,
                  (0.22, 0.22, 0.24, 1.0) if hover_button else
                  (0.145, 0.145, 0.16, 1.0))

    buf.draw()

    gpu.matrix.pop()
    gpu.state.scissor_test_set(False)
    gpu.state.blend_set("NONE")

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------
    if zoom >= theme.ZOOM_HIDE_TEXT:
        for node_view in model.nodes:
            if node_view.hidden or layout.is_reroute(node_view.node):
                continue
            sx0, sy_top = to_screen(node_view.x, node_view.y)
            sx1, sy_bottom = to_screen(node_view.x + node_view.w, node_view.y + node_view.h)
            if sx1 < -40 or sx0 > region_w + 40 or sy_top < -40 or sy_bottom > region_h + 40:
                continue
            size = theme.NAME_SIZE * zoom
            if node_view.orientation == layout.ORIENT_HORIZONTAL:
                band_top = sy_top
                band_bottom = sy_top - theme.H_TITLE_H * zoom
                size = min(theme.H_NAME_SIZE * zoom,
                           theme.H_TITLE_H * zoom * 0.8)
            else:
                band_top = sy_top - band
                band_bottom = band_top - name_band
                size = min(theme.NAME_SIZE * zoom,
                           theme.NAME_BAND_H * zoom * 0.8)
            text = _truncate(node_view.title, (sx1 - sx0) - 14 * zoom, size)
            name_y = (band_top + band_bottom) * 0.5 - size * 0.35
            _text((sx0 + sx1) * 0.5, name_y, text, size,
                  theme.TEXT_DIM if node_view.node.mute else theme.TEXT_NAME,
                  align="center")

        for frame in model.frames:
            fx0, fy_top = to_screen(frame.x, frame.y)
            fx1, _fy_bottom = to_screen(frame.x + frame.w, frame.y + frame.h)
            if fx1 < -40 or fx0 > region_w + 40:
                continue
            size = min(theme.FRAME_TEXT_SIZE * zoom,
                       theme.FRAME_TITLE_H * zoom * 0.75)
            label = frame.node.label or "Frame"
            _text(fx0 + 8.0 * zoom,
                  fy_top - theme.FRAME_TITLE_H * zoom + 6.0 * zoom,
                  label, size, theme.TEXT_LABEL)

        for x, y, text, size, align, color in inner_labels:
            _text(x, y, text, size, color, align=align)

        if hover_label is not None:
            x, y, text, size = hover_label
            _text(x, y, text, size, (0.95, 0.95, 0.95, 1.0))

        for x, y, text, size in outside_labels:
            _text(x, y, text, size, theme.TEXT_LABEL)

    # Top bar text: context + the `Back to Native` button.
    topbar_h = min(theme.TOPBAR_H, region_h * 0.5)
    if topbar_h > 4.0:
        size = theme.TOPBAR_TEXT_SIZE
        root_tree = getattr(space, "node_tree", None)
        if state.focus is not None:
            titles = [layout.node_title(view.node) for view in model.nodes[:3]]
            summary = " \u2192 ".join(titles)
            hud = (f"Vertical UI  \u25b8  Field: {summary}   |   {len(model.nodes)} nodes"
                   f"   |   Backspace: back")
        elif root_tree is not None and root_tree != tree:
            hud = (f"Vertical UI  \u25b8  {root_tree.name} \u25b8 {tree.name}"
                   f"   |   {len(model.nodes)} nodes   |   Backspace: leave group")
        else:
            hud = (f"Vertical UI   |   {tree.name}   |   {len(model.nodes)} nodes"
                   f"   |   zoom {zoom * 100:.0f}%")
        bx0, _by0, _bx1, _by1 = theme.topbar_button_rect(canvas_w, region_h)
        hud = _truncate(hud, max(40.0, bx0 - 24.0), size)
        _text(12, region_h - topbar_h * 0.5 - size * 0.35, hud, size,
              (0.74, 0.76, 0.80, 0.95))
        bx0, by0, bx1, by1 = theme.topbar_button_rect(canvas_w, region_h)
        _text((bx0 + bx1) * 0.5, (by0 + by1) * 0.5 - size * 0.35,
              "Back to Native", size, (0.92, 0.93, 0.95, 1.0), align="center")
