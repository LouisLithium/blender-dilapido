"""View model (node boxes, sockets, link polylines) and hit testing."""

from __future__ import annotations

import math

from . import layout, theme


# --------------------------------------------------------------------------
# Coordinate transforms
# --------------------------------------------------------------------------
def graph_to_screen(state, region_h, gx, gy):
    """Graph space (x right, y down) -> region pixels (y up)."""
    return ((gx - state.pan_x) * state.zoom,
            region_h - (gy - state.pan_y) * state.zoom)


def screen_to_graph(state, region_h, sx, sy):
    return (state.pan_x + sx / state.zoom,
            state.pan_y + (region_h - sy) / state.zoom)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class SocketView:
    __slots__ = ("socket", "node", "is_input", "x", "y", "index")

    def __init__(self, socket, node, is_input, x, y, index):
        self.socket = socket
        self.node = node
        self.is_input = is_input
        self.x = x
        self.y = y
        self.index = index


class NodeView:
    __slots__ = ("node", "x", "y", "w", "h", "inputs", "outputs", "title", "stack",
                 "orientation", "hidden")

    def __init__(self, node, x, y, w, h, stack=0.0,
                 orientation=layout.ORIENT_VERTICAL, hidden=False):
        self.node = node
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.stack = stack
        self.orientation = orientation
        self.hidden = hidden
        self.inputs = []
        self.outputs = []
        self.title = layout.node_title(node)

    @property
    def cx(self):
        return self.x + self.w * 0.5

    @property
    def cy(self):
        return self.y + self.h * 0.5

    def contains(self, gx, gy):
        return self.x <= gx <= self.x + self.w and self.y <= gy <= self.y + self.h


class ChipView:
    """A collapsed field island: one box covering its nodes."""

    __slots__ = ("key", "island", "x", "y", "w", "h", "title", "summary", "color")

    def __init__(self, island, x, y, w, h):
        self.key = island.key
        self.island = island
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.title = f"\u2699 {island.size} ops"
        self.summary = layout.island_summary(island)
        self.color = theme.name_band_color(island.nodes[0])

    def contains(self, gx, gy):
        return self.x <= gx <= self.x + self.w and self.y <= gy <= self.y + self.h


class LinkView:
    __slots__ = ("link", "points", "from_socket", "to_socket", "axis")

    def __init__(self, link, points, axis="v"):
        self.link = link
        self.points = points
        self.from_socket = link.from_socket
        self.to_socket = link.to_socket
        self.axis = axis


class FrameView:
    __slots__ = ("node", "x", "y", "w", "h")

    def __init__(self, node, x, y, w, h):
        self.node = node
        self.x = x
        self.y = y
        self.w = w
        self.h = h

    def contains(self, gx, gy):
        return self.x <= gx <= self.x + self.w and self.y <= gy <= self.y + self.h

    def title_contains(self, gx, gy):
        return (self.x <= gx <= self.x + self.w and
                self.y <= gy <= self.y + theme.FRAME_TITLE_H)


class ZoneView:
    __slots__ = ("node", "output", "polygon", "x", "y", "w", "h", "label_x", "label_y",
                 "label", "color")

    def __init__(self, node, output, polygon, label, label_x, label_y):
        self.node = node
        self.output = output
        self.polygon = polygon
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        self.x = min(xs)
        self.y = min(ys)
        self.w = max(xs) - self.x
        self.h = max(ys) - self.y
        self.label = label
        self.label_x = label_x
        self.label_y = label_y
        self.color = theme.zone_color(node)

    def contains(self, gx, gy):
        return self.x <= gx <= self.x + self.w and self.y <= gy <= self.y + self.h


class Model:
    __slots__ = ("tree", "nodes", "links", "node_by_name", "frames", "zones", "chips")

    def __init__(self, tree):
        self.tree = tree
        self.nodes = []
        self.links = []
        self.node_by_name = {}
        self.frames = []
        self.zones = []
        self.chips = []


def is_descendant_of(node, frame) -> bool:
    """True when `node` is inside `frame` at any depth (nested frames)."""
    parent = getattr(node, "parent", None)
    while parent is not None:
        if parent == frame:
            return True
        parent = getattr(parent, "parent", None)
    return False


_CACHE = {"key": None, "model": None, "focus": "unset", "lod": None}


def lod_for(state) -> bool:
    """Zoomed-out LOD: every island becomes a chip."""
    return state is not None and getattr(state, "zoom", 1.0) < theme.CHIP_LOD_ZOOM


def model_signature(tree):
    """Cheap signature of everything that affects the view model."""
    parts = [tree.as_pointer(), tree.name, len(tree.nodes), len(tree.links),
             layout.field_islands_enabled(tree), layout.chip_threshold(tree)]
    for node in tree.nodes:
        parent = getattr(node, "parent", None)
        group = getattr(node, "node_tree", None)
        chip = None
        try:
            if layout.CHIP_NODE_FLAG in node.keys():
                chip = bool(node[layout.CHIP_NODE_FLAG])
        except Exception:
            chip = None
        parts.append((
            node.name,
            node.bl_idname,
            getattr(node, "label", ""),
            node.mute,
            layout.get_vpos(node),
            len(node.inputs),
            len(node.outputs),
            parent.name if parent is not None else "",
            getattr(group, "name", ""),
            getattr(group, "color_tag", ""),
            tuple(k for k in node.keys() if k.startswith(layout.PROMOTE_PREFIX)),
            chip,
        ))
    return tuple(parts)


def build_model(tree, focus=None, lod=False) -> Model | None:
    if tree is None:
        return None
    layout.ensure_layout(tree)
    key = model_signature(tree)
    if (_CACHE["key"] == key and _CACHE["focus"] == focus and
            _CACHE["lod"] == lod and _CACHE["model"] is not None):
        return _CACHE["model"]
    model = _build_model(tree, focus, lod)
    _CACHE["key"] = model_signature(tree)
    _CACHE["focus"] = focus
    _CACHE["lod"] = lod
    _CACHE["model"] = model
    return model


def _build_model(tree, focus=None, lod=False) -> Model | None:
    if tree is None:
        return None
    layout.ensure_layout(tree)
    model = Model(tree)

    islands = layout.field_islands(tree)
    island_of = {}
    for island in islands:
        for node in island.nodes:
            island_of[node] = island

    focus_island = None
    if focus is not None:
        focus_island = next((island for island in islands if island.key == focus), None)
        if focus_island is None:
            return None

    collapsed = set()
    if focus_island is None:
        threshold = layout.chip_threshold(tree)
        for island in islands:
            if lod and island.size > 1:
                collapsed.add(island.key)
                continue
            flag = None
            try:
                if layout.CHIP_NODE_FLAG in island.nodes[0].keys():
                    flag = bool(island.nodes[0][layout.CHIP_NODE_FLAG])
            except Exception:
                flag = None
            if flag is True:
                collapsed.add(island.key)
            elif flag is False:
                continue
            elif island.size > threshold:
                collapsed.add(island.key)

    allowed = set(focus_island.nodes) if focus_island is not None else None

    for node in tree.nodes:
        if layout.is_frame(node):
            continue
        if allowed is not None and node not in allowed:
            continue
        pos = layout.get_vpos(node)
        if pos is None:
            continue
        orientation = layout.node_orientation(node)
        island = island_of.get(node)
        hidden = island is not None and island.key in collapsed
        w, h = layout.node_size(node)
        stack = theme.GROUP_STACK_H if theme.is_group(node) else 0.0
        view = NodeView(node, pos[0], pos[1], w, h - stack, stack, orientation, hidden)

        if orientation == layout.ORIENT_HORIZONTAL:
            inputs = layout.visible_inputs(node)
            outputs = layout.visible_outputs(node)
            top = view.y + theme.H_TITLE_H + theme.H_SOCKET_PAD + theme.SOCKET_RADIUS
            step = theme.H_SOCKET_SPACING
            for index, socket in enumerate(inputs):
                view.inputs.append(SocketView(socket, view, True, view.x,
                                              top + index * step, index))
            for index, socket in enumerate(outputs):
                view.outputs.append(SocketView(socket, view, False, view.x + view.w,
                                               top + index * step, index))
        else:
            inputs = layout.visible_inputs(node)
            count = len(inputs)
            for index, socket in enumerate(inputs):
                # Right -> left: geometry sits at the right edge so the trunk
                # wire stays on the right, field sockets end up on the left.
                x = view.x + view.w * (count - index) / (count + 1)
                view.inputs.append(SocketView(socket, view, True, x, view.y, index))

            outputs = layout.visible_outputs(node)
            count = len(outputs)
            for index, socket in enumerate(outputs):
                x = view.x + view.w * (count - index) / (count + 1)
                view.outputs.append(SocketView(socket, view, False, x, view.y + view.h,
                                               index))

        if layout.is_reroute(node):
            # The reroute is drawn as a single dot; both ends of the wire meet
            # in its center (otherwise the wires stop at the box edges).
            center_x = view.x + view.w * 0.5
            center_y = view.y + view.h * 0.5
            for socket in view.inputs:
                socket.x, socket.y = center_x, center_y
            for socket in view.outputs:
                socket.x, socket.y = center_x, center_y

        model.nodes.append(view)
        model.node_by_name[node.name] = view

    # Links (only between nodes that have a position).
    for link in tree.links:
        a = model.node_by_name.get(link.from_node.name)
        b = model.node_by_name.get(link.to_node.name)
        if a is None or b is None:
            continue
        if a.hidden and b.hidden:
            continue  # internal to a collapsed island
        out = next((s for s in a.outputs if s.socket == link.from_socket), None)
        inp = next((s for s in b.inputs if s.socket == link.to_socket), None)
        if out is None or inp is None:
            continue
        axis = "v"
        if a.orientation == layout.ORIENT_HORIZONTAL and b.orientation == layout.ORIENT_HORIZONTAL:
            axis = "h"
        elif a.orientation != b.orientation:
            axis = "elbow"
        model.links.append(LinkView(link, _link_points(out, inp, axis), axis))

    # Draw lower nodes on top of upper ones.
    model.nodes.sort(key=lambda n: (n.y, n.x))

    # Collapsed islands become a single chip box.
    for island in islands:
        if island.key not in collapsed:
            continue
        views = [model.node_by_name[node.name] for node in island.nodes
                 if node.name in model.node_by_name]
        if not views:
            continue
        x0 = min(view.x for view in views) - theme.CHIP_PAD
        y0 = min(view.y for view in views) - theme.CHIP_PAD
        x1 = max(view.x + view.w for view in views) + theme.CHIP_PAD
        y1 = max(view.y + view.h for view in views) + theme.CHIP_PAD
        model.chips.append(ChipView(island, x0, y0, x1 - x0, y1 - y0))
    model.chips.sort(key=lambda chip: (chip.y, chip.x))

    # Frames: a box around their children (computed, not stored). Nested frames
    # are included, so an outer frame always wraps everything inside it.
    if focus_island is None:
        for node in tree.nodes:
            if not layout.is_frame(node):
                continue
            children = [v for v in model.nodes if is_descendant_of(v.node, node)]
            if not children:
                continue
            x0 = min(v.x for v in children) - theme.FRAME_PAD
            y0 = min(v.y for v in children) - theme.FRAME_TITLE_H - 4.0
            x1 = max(v.x + v.w for v in children) + theme.FRAME_PAD
            y1 = max(v.y + v.h for v in children) + theme.FRAME_PAD
            model.frames.append(FrameView(node, x0, y0, x1 - x0, y1 - y0))
        # Draw the outer frames first so nested ones end up on top.
        model.frames.sort(key=lambda f: f.w * f.h, reverse=True)
        model.zones = _build_zones(tree, model)
    return model


def _convex_hull(points):
    """2D convex hull (monotone chain), returns points in order."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return ((a[0] - o[0]) * (b[1] - o[1]) -
                (a[1] - o[1]) * (b[0] - o[0]))

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _fillet(points, radius, segments=5):
    """Round the corners of a polygon with quadratic bezier segments."""
    count = len(points)
    if count < 3 or radius <= 0.0:
        return list(points)
    result = []
    for index in range(count):
        prev_p = points[(index - 1) % count]
        point = points[index]
        next_p = points[(index + 1) % count]
        v1 = (point[0] - prev_p[0], point[1] - prev_p[1])
        v2 = (next_p[0] - point[0], next_p[1] - point[1])
        len1 = math.hypot(*v1)
        len2 = math.hypot(*v2)
        if len1 < 1e-6 or len2 < 1e-6:
            result.append(point)
            continue
        v1 = (v1[0] / len1, v1[1] / len1)
        v2 = (v2[0] / len2, v2[1] / len2)
        dot = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1]))
        if dot > 0.9999:
            result.append(point)
            continue
        dist = min(radius, len1 * 0.5, len2 * 0.5)
        start = (point[0] - v1[0] * dist, point[1] - v1[1] * dist)
        end = (point[0] + v2[0] * dist, point[1] + v2[1] * dist)
        for step in range(segments + 1):
            t = step / segments
            mt = 1.0 - t
            result.append((mt * mt * start[0] + 2 * mt * t * point[0] + t * t * end[0],
                           mt * mt * start[1] + 2 * mt * t * point[1] + t * t * end[1]))
    return result


def _build_zones(tree, model):
    """Convex-hull boundaries for simulation / repeat / foreach / HW zones.

    Mirrors `find_bounds_by_zone_recursive()` in the native editor: the hull is
    built from padded corners of the body nodes, the *inner* 75% of the input
    node and the *inner* 75% of the output node, so both zone nodes stick out of
    the boundary. Nested zones contribute their own (padded) hull.
    """
    infos = layout.zone_members(tree)
    infos.sort(key=lambda zone: len(zone[2]))
    built = {}
    views = []
    node_pad = theme.ZONE_NODE_PAD
    zone_pad = theme.ZONE_ZONE_PAD

    for input_node, output_node, members in infos:
        points = []
        nested = []
        nested_nodes = set()
        for other in infos:
            if other is None or other[0] is input_node:
                continue
            if other[0] in members:
                nested.append(other)
                nested_nodes |= set(other[2])

        def add_rect(x0, y0, x1, y1):
            points.append((x0, y0))
            points.append((x0, y1))
            points.append((x1, y0))
            points.append((x1, y1))

        for node in members:
            if node is input_node or node is output_node:
                continue
            if node in nested_nodes:
                continue
            view = model.node_by_name.get(node.name)
            if view is None:
                continue
            add_rect(view.x - node_pad, view.y - node_pad,
                     view.x + view.w + node_pad, view.y + view.h + node_pad)

        for other in nested:
            zone = built.get(id(other[0]))
            if zone is None:
                continue
            for px, py in zone.polygon:
                add_rect(px - zone_pad, py - zone_pad, px + zone_pad, py + zone_pad)

        input_view = model.node_by_name.get(input_node.name)
        if input_view is not None:
            # Only the lower 75% of the input node is inside the zone.
            inner = input_view.y + input_view.h * 0.25
            add_rect(input_view.x - node_pad, inner,
                     input_view.x + input_view.w + node_pad, input_view.y + input_view.h + node_pad)
        output_view = model.node_by_name.get(output_node.name)
        if output_view is not None:
            # Only the upper 75% of the output node is inside the zone.
            inner = output_view.y + output_view.h * 0.75
            add_rect(output_view.x - node_pad, output_view.y - node_pad,
                     output_view.x + output_view.w + node_pad, inner)

        if len(points) < 3:
            continue
        hull = _convex_hull(points)
        if len(hull) < 3:
            continue
        polygon = _fillet(hull, theme.ZONE_FILLET_RAD)
        top = min(p[1] for p in polygon)
        left = min(p[0] for p in polygon)
        zone = ZoneView(input_node, output_node, polygon,
                        theme.zone_label(input_node),
                        left + 14.0, top + 8.0)
        built[id(input_node)] = zone
        views.append(zone)

    views.sort(key=lambda z: z.w * z.h, reverse=True)
    return views

def _bezier_points(x0, y0, p1, p2, x1, y1, segments: int = 14):
    points = []
    for index in range(segments + 1):
        t = index / segments
        mt = 1.0 - t
        x = ((mt ** 3) * x0 + 3 * (mt ** 2) * t * p1[0] +
             3 * mt * (t ** 2) * p2[0] + (t ** 3) * x1)
        y = ((mt ** 3) * y0 + 3 * (mt ** 2) * t * p1[1] +
             3 * mt * (t ** 2) * p2[1] + (t ** 3) * y1)
        points.append((x, y))
    return points


def _round_polyline(points, radius: float, segments: int = 5):
    """Round the interior corners of an orthogonal polyline."""
    if len(points) < 3 or radius <= 0.0:
        return list(points)
    result = [points[0]]
    for index in range(1, len(points) - 1):
        prev_p = points[index - 1]
        point = points[index]
        next_p = points[index + 1]
        v1 = (point[0] - prev_p[0], point[1] - prev_p[1])
        v2 = (next_p[0] - point[0], next_p[1] - point[1])
        len1 = math.hypot(*v1)
        len2 = math.hypot(*v2)
        if len1 < 1e-6 or len2 < 1e-6:
            result.append(point)
            continue
        dist = min(radius, len1 * 0.5, len2 * 0.5)
        start = (point[0] - v1[0] / len1 * dist, point[1] - v1[1] / len1 * dist)
        end = (point[0] + v2[0] / len2 * dist, point[1] + v2[1] / len2 * dist)
        result.append(start)
        for step in range(1, segments + 1):
            t = step / segments
            mt = 1.0 - t
            result.append((mt * mt * start[0] + 2 * mt * t * point[0] + t * t * end[0],
                           mt * mt * start[1] + 2 * mt * t * point[1] + t * t * end[1]))
    result.append(points[-1])
    cleaned = [result[0]]
    for item in result[1:]:
        if abs(item[0] - cleaned[-1][0]) > 1e-6 or abs(item[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append(item)
    return cleaned


def _elbow_points(out: SocketView, inp: SocketView):
    """Orthogonal route between a horizontal socket and a vertical one."""
    lead = theme.H_ELBOW_LEAD
    ox, oy = out.x, out.y
    ix, iy = inp.x, inp.y
    out_h = out.node.orientation == layout.ORIENT_HORIZONTAL
    in_h = inp.node.orientation == layout.ORIENT_HORIZONTAL
    if out_h and not in_h:
        # Horizontal output (right edge) -> vertical input (top edge).
        raw = [(ox, oy), (ox + lead, oy), (ox + lead, iy - lead),
               (ix, iy - lead), (ix, iy)]
    elif not out_h and in_h:
        # Vertical output (bottom edge) -> horizontal input (left edge).
        raw = [(ox, oy), (ox, oy + lead), (ix - lead, oy + lead),
               (ix - lead, iy), (ix, iy)]
    else:
        return _bezier_points(ox, oy, (ox + lead, oy), (ix - lead, iy), ix, iy)
    return _round_polyline(raw, theme.H_ELBOW_RADIUS)


def _link_points(out: SocketView, inp: SocketView, axis: str = "v", segments: int = 14):
    if axis == "h":
        dx = max(abs(inp.x - out.x), 1.0)
        handle = min(max(dx * 0.45, 18.0), 120.0)
        return _bezier_points(out.x, out.y, (out.x + handle, out.y),
                              (inp.x - handle, inp.y), inp.x, inp.y, segments)
    if axis == "elbow":
        return _elbow_points(out, inp)
    return layout.link_curve_points(out.x, out.y, inp.x, inp.y, segments)


def curve_points(x0, y0, x1, y1, segments: int = 14):
    return layout.link_curve_points(x0, y0, x1, y1, segments)


# --------------------------------------------------------------------------
# Hit testing
# --------------------------------------------------------------------------
def hit_test_socket(model, gx, gy, radius_extra=0.0):
    best = None
    best_d2 = math.inf
    limit = (theme.SOCKET_RADIUS + theme.SOCKET_HIT_PADDING + radius_extra) ** 2
    for view in reversed(model.nodes):
        if view.hidden:
            continue
        for sock in view.inputs:
            d2 = (sock.x - gx) ** 2 + (sock.y - gy) ** 2
            if d2 <= limit and d2 < best_d2:
                best = sock
                best_d2 = d2
        for sock in view.outputs:
            d2 = (sock.x - gx) ** 2 + (sock.y - gy) ** 2
            if d2 <= limit and d2 < best_d2:
                best = sock
                best_d2 = d2
    return best


def hit_test_chip(model, gx, gy):
    for chip in reversed(model.chips):
        if chip.contains(gx, gy):
            return chip
    return None


def hit_test_node(model, gx, gy):
    for view in reversed(model.nodes):
        if view.hidden:
            continue
        if view.contains(gx, gy):
            return view
    return None


def hit_test(model, gx, gy):
    """Return ('chip'|'socket'|'node'|'frame', view) or (None, None)."""
    chip = hit_test_chip(model, gx, gy)
    if chip is not None:
        return "chip", chip
    sock = hit_test_socket(model, gx, gy)
    if sock is not None:
        return "socket", sock
    node = hit_test_node(model, gx, gy)
    if node is not None:
        return "node", node
    for frame in reversed(model.frames):
        if frame.title_contains(gx, gy):
            return "frame", frame
    return None, None
