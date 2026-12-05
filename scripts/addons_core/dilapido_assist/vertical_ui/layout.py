"""Vertical layout: node sizes, stored positions and the automatic layout.

The vertical graph flows **top to bottom**: the layout depth of a node becomes
its row (``y``), siblings in a row are spread along ``x``.  Positions are stored
on the node itself as an id-property so they survive saving, renaming and do not
interfere with the native (horizontal) node editor layout.
"""

from __future__ import annotations

import math

from . import theme

VPOS_KEY = "dilapido_vpos"


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def is_frame(node) -> bool:
    return node.bl_idname == "NodeFrame"


def is_reroute(node) -> bool:
    return node.bl_idname == "NodeReroute"


def is_extend_socket(socket) -> bool:
    """The hollow "add socket" placeholder at the end of dynamic socket lists."""
    try:
        if socket.type == 'CUSTOM':
            return True
        return socket.identifier.startswith("__extend__")
    except Exception:
        return False


def node_title(node) -> str:
    label = getattr(node, "label", "")
    if not label and theme.is_group(node):
        # Native group nodes show the name of the group they reference.
        group_tree = getattr(node, "node_tree", None)
        if group_tree is not None:
            label = group_tree.name
    label = label if label else node.bl_label
    subtitle = node_subtitle(node)
    return f"{label} ({subtitle})" if subtitle else label


#: Enum properties that describe what an operator node does ("Multiply", ...).
_TITLE_ENUM_PROPS = ("operation", "blend_type", "data_type", "input_type",
                     "clamp_type", "interpolation_type")


def node_subtitle(node) -> str:
    """Short "what does this node do" suffix, e.g. ``Multiply`` for Math."""
    parts = []
    for name in _TITLE_ENUM_PROPS:
        prop = node.bl_rna.properties.get(name)
        if prop is None or prop.type != 'ENUM':
            continue
        try:
            value = getattr(node, name)
            item = prop.enum_items.get(value)
            label = item.name if item is not None else str(value)
        except Exception:
            continue
        if label and label not in parts:
            parts.append(label)
    return " \u00b7 ".join(parts)


def estimate_text_width(text: str, size: float) -> float:
    """Cheap text width estimate (no `blf` needed, works headless)."""
    if not text:
        return 0.0
    # Average glyph width of the default font is close to 0.55 * size.
    return len(text) * size * 0.56


PROMOTE_PREFIX = "dilapido_promote_"


def is_promoted(node, socket) -> bool:
    try:
        return bool(node[PROMOTE_PREFIX + socket.identifier])
    except (KeyError, TypeError):
        return False


def set_promoted(node, socket, value: bool) -> None:
    key = PROMOTE_PREFIX + socket.identifier
    if value:
        node[key] = True
    elif key in node.keys():
        del node[key]


def node_has_geometry(node) -> bool:
    for socket in list(node.inputs) + list(node.outputs):
        if socket.hide or socket.is_unavailable:
            continue
        if socket.type == 'GEOMETRY':
            return True
    return False


def socket_visible(node, socket, has_geometry=None) -> bool:
    """Which sockets are drawn on the node.

    Geometry sockets are always drawn (they are the data flow).  Nodes without
    any geometry socket draw all their sockets.  Everything else is hidden until
    it is promoted from the parameter panel.  Group input/output nodes always
    show their interface.
    """
    if socket.hide or socket.is_unavailable:
        return False
    if is_extend_socket(socket):
        # The hollow "new socket" target of group / zone / item nodes.
        return True
    if socket_is_structural(socket):
        # Geometry, grid, bundle, list and closure data always stays visible.
        return True
    if socket.type == 'GEOMETRY':
        return True
    if socket.is_linked:
        # A link needs both endpoints, otherwise the wire would end nowhere.
        return True
    if node.bl_idname in {"NodeGroupInput", "NodeGroupOutput"}:
        return True
    if has_geometry is None:
        has_geometry = node_has_geometry(node)
    if not has_geometry:
        return True
    return is_promoted(node, socket)


def visible_inputs(node):
    has_geometry = node_has_geometry(node)
    return [s for s in node.inputs if socket_visible(node, s, has_geometry)]


def visible_outputs(node):
    has_geometry = node_has_geometry(node)
    return [s for s in node.outputs if socket_visible(node, s, has_geometry)]


def node_size(node) -> tuple[float, float]:
    """Width/height of the node box in graph units (including the group stack)."""
    if is_reroute(node):
        return 18.0, 18.0
    if node_orientation(node) == ORIENT_HORIZONTAL:
        return horizontal_node_size(node)
    n_in = len(visible_inputs(node))
    n_out = len(visible_outputs(node))
    name_w = estimate_text_width(node_title(node), theme.NAME_SIZE) + 24.0
    socket_w = (max(n_in, n_out) + 1) * theme.SOCKET_SPACING
    width = max(theme.NODE_MIN_WIDTH, name_w, socket_w)
    width = min(width, theme.NODE_MAX_WIDTH)
    height = theme.SOCKET_BAND_H * 2.0 + theme.NAME_BAND_H
    if theme.is_group(node):
        height += theme.GROUP_STACK_H
    return width, height


def get_vpos(node):
    try:
        value = node[VPOS_KEY]
    except (KeyError, TypeError):
        return None
    try:
        x, y = value[0], value[1]
    except (TypeError, IndexError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return float(x), float(y)


def set_vpos(node, x: float, y: float) -> None:
    node[VPOS_KEY] = (float(x), float(y))


# --------------------------------------------------------------------------
# Graph traversal
# --------------------------------------------------------------------------
def _adjacency(tree):
    nodes = [n for n in tree.nodes if not is_frame(n)]
    parents = {node: [] for node in nodes}
    children = {node: [] for node in nodes}
    for link in tree.links:
        a = link.from_node
        b = link.to_node
        if a in parents and b in parents:
            parents[b].append(a)
            children[a].append(b)
    return nodes, parents, children


def _depths(nodes, parents, children):
    """Longest-path depth per node; cycles are broken by ignoring back edges."""
    depth = {}
    indegree = {n: len(parents[n]) for n in nodes}
    queue = [n for n in nodes if indegree[n] == 0]
    head = 0
    while head < len(queue):
        node = queue[head]
        head += 1
        depth[node] = 0 if not parents[node] else max(
            (depth.get(p, 0) + 1 for p in parents[node]), default=0)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    # Nodes inside a cycle never reached indegree 0; give them a best effort.
    for node in nodes:
        if node not in depth:
            depth[node] = 0 if not parents[node] else max(
                (depth.get(p, 0) + 1 for p in parents[node]), default=0)
    return depth


# --------------------------------------------------------------------------
# Zones
# --------------------------------------------------------------------------
def zone_pairs(tree):
    """(input node, output node) for every paired zone in the tree."""
    pairs = []
    for node in tree.nodes:
        if node.bl_idname not in theme.ZONE_TYPES:
            continue
        output = getattr(node, "paired_output", None)
        if output is None:
            continue
        pairs.append((node, output))
    return pairs


def zone_members(tree):
    """(input, output, members) for every zone.

    Membership is derived from the links (zones are not exposed to RNA): a node
    is inside a zone when it is reachable from the zone input and can reach the
    zone output. The input/output nodes themselves are always members.
    """
    down = {}
    up = {}
    for link in tree.links:
        down.setdefault(link.from_node, []).append(link.to_node)
        up.setdefault(link.to_node, []).append(link.from_node)

    def reachable(start, graph):
        seen = set()
        stack = list(graph.get(start, ()))
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(graph.get(node, ()))
        return seen

    result = []
    for input_node, output_node in zone_pairs(tree):
        forward = reachable(input_node, down)
        backward = reachable(output_node, up)
        members = (forward & backward) | {input_node, output_node}
        result.append((input_node, output_node, frozenset(members)))
    return result


# --------------------------------------------------------------------------
# Link classification (structural skeleton vs field nodes)
# --------------------------------------------------------------------------
#: Structure types that form the "backbone" of the graph.
STRUCTURAL_STRUCTURES = {"GEOMETRY", "GRID", "BUNDLE", "CLOSURE", "LIST"}


def socket_structure(socket) -> str:
    """Structure type of a socket, with a fallback before the tree is evaluated.

    `inferred_structure_type` is only filled in after the tree has been
    evaluated (a Grid socket reports "SINGLE" on a fresh tree), so fall back to
    the socket type / a node-name heuristic when it is not available.
    """
    try:
        structure = socket.inferred_structure_type
    except Exception:
        structure = ""
    if structure in STRUCTURAL_STRUCTURES:
        return structure
    if structure == "FIELD":
        return "FIELD"
    shape = getattr(socket, "display_shape", "")
    if shape == "VOLUME_GRID":
        return "GRID"
    if shape == "LIST":
        return "LIST"
    if socket.type == "GEOMETRY":
        return "GEOMETRY"
    node = getattr(socket, "node", None)
    if node is not None and "Grid" in node.bl_idname and socket.name == "Grid":
        return "GRID"
    return "FIELD"


def is_structural_link(link) -> bool:
    return (socket_structure(link.from_socket) in STRUCTURAL_STRUCTURES or
            socket_structure(link.to_socket) in STRUCTURAL_STRUCTURES)


# --------------------------------------------------------------------------
# Node orientation: vertical trunk vs horizontal field islands
# --------------------------------------------------------------------------
ORIENT_VERTICAL = "v"
ORIENT_HORIZONTAL = "h"

#: Tree settings (id-properties, so they are saved with the .blend).
TREE_FIELD_LAYOUT = "dilapido_field_islands"
TREE_CHIP_THRESHOLD = "dilapido_chip_threshold"
#: Per-node override: True collapses the island, False expands it, absent = auto.
CHIP_NODE_FLAG = "dilapido_chip"


def ensure_tree_settings(tree) -> None:
    """Create the vertical-UI settings on a tree (id-props, no data change)."""
    if tree is None:
        return
    try:
        if TREE_FIELD_LAYOUT not in tree.keys():
            tree[TREE_FIELD_LAYOUT] = True
        if TREE_CHIP_THRESHOLD not in tree.keys():
            tree[TREE_CHIP_THRESHOLD] = int(theme.CHIP_MIN_NODES)
    except Exception:
        pass


def field_islands_enabled(tree) -> bool:
    try:
        return bool(tree.get(TREE_FIELD_LAYOUT, True))
    except Exception:
        return True


def chip_threshold(tree) -> int:
    try:
        return max(1, int(tree.get(TREE_CHIP_THRESHOLD, theme.CHIP_MIN_NODES)))
    except Exception:
        return int(theme.CHIP_MIN_NODES)


def socket_is_structural(socket) -> bool:
    return socket_structure(socket) in STRUCTURAL_STRUCTURES


def node_orientation(node) -> str:
    """`h` for pure value/field nodes, `v` for everything that carries data.

    Deriving this from the node's own sockets (instead of a type whitelist)
    means new nodes, assets and group nodes are classified automatically.
    """
    if is_frame(node):
        return ORIENT_VERTICAL
    if is_reroute(node):
        tree = getattr(node, "id_data", None)
        if tree is not None:
            for link in tree.links:
                if link.from_node == node or link.to_node == node:
                    if is_structural_link(link):
                        return ORIENT_VERTICAL
        return ORIENT_HORIZONTAL
    if node.bl_idname in {"NodeGroupInput", "NodeGroupOutput"}:
        return ORIENT_VERTICAL
    for socket in list(node.inputs) + list(node.outputs):
        if socket.hide or socket.is_unavailable:
            continue
        if socket_is_structural(socket):
            return ORIENT_VERTICAL
    return ORIENT_HORIZONTAL


def horizontal_node_size(node) -> tuple[float, float]:
    """Width/height of a left -> right node (inputs left, outputs right)."""
    inputs = visible_inputs(node)
    outputs = visible_outputs(node)
    rows = max(len(inputs), len(outputs), 1)
    name_w = estimate_text_width(node_title(node), theme.H_NAME_SIZE) + 26.0
    label_w = 0.0
    for socket in inputs:
        label_w = max(label_w, estimate_text_width(socket.name, theme.LABEL_SIZE))
    for socket in outputs:
        label_w = max(label_w, estimate_text_width(socket.name, theme.LABEL_SIZE))
    width = max(theme.H_NODE_MIN_WIDTH, name_w, label_w * 2.0 + 26.0)
    width = min(width, theme.H_NODE_MAX_WIDTH)
    height = (theme.H_TITLE_H + theme.H_SOCKET_PAD * 2.0 +
              (rows - 1) * theme.H_SOCKET_SPACING + theme.SOCKET_RADIUS * 2.0)
    height = max(height, theme.H_NODE_MIN_HEIGHT)
    return width, height


def _field_anchor(node, down, up, struct_nodes):
    """Nearest structural node downstream (consumer), else upstream (producer)."""
    for graph in (down, up):
        seen = {node}
        queue = list(graph.get(node, ()))
        while queue:
            nxt = queue.pop(0)
            if nxt in seen:
                continue
            seen.add(nxt)
            if nxt in struct_nodes:
                return nxt
            queue.extend(graph.get(nxt, ()))
    return None


def _field_depth(node, down, up, struct_nodes, depth):
    """(anchor, depth): field nodes sit above the node they feed.

    A field chain `Math -> Vector Math -> Set Position` is stacked above the
    Set Position (one row per hop), so the wires still run downwards.
    """
    for graph in (down, up):
        seen = {node}
        queue = [(nxt, 1) for nxt in graph.get(node, ())]
        while queue:
            nxt, hops = queue.pop(0)
            if nxt in seen:
                continue
            seen.add(nxt)
            if nxt in struct_nodes:
                return nxt, depth.get(nxt, 0) - hops
            queue.extend((child, hops + 1) for child in graph.get(nxt, ()))
    return None, 0


def _barycenter(node, struct_parents, parents, order):
    sources = struct_parents.get(node) or parents.get(node)
    if not sources:
        return order.get(node, 0)
    return sum(order.get(parent, 0) for parent in sources) / len(sources)


def link_curve_points(x0, y0, x1, y1, segments: int = 14):
    """Cubic bezier used for links (identical to the drawn wire)."""
    dist = max(y1 - y0, 1.0)
    handle = min(max(dist * 0.45, 18.0), 140.0)
    p1 = (x0, y0 + handle)
    p2 = (x1, y1 - handle)
    points = []
    for i in range(segments + 1):
        t = i / segments
        mt = 1.0 - t
        x = ((mt ** 3) * x0 + 3 * (mt ** 2) * t * p1[0] +
             3 * mt * (t ** 2) * p2[0] + (t ** 3) * x1)
        y = ((mt ** 3) * y0 + 3 * (mt ** 2) * t * p1[1] +
             3 * mt * (t ** 2) * p2[1] + (t ** 3) * y1)
        points.append((x, y))
    return points


def _polyline_x_at_y(points, y):
    for index in range(len(points) - 1):
        y0 = points[index][1]
        y1 = points[index + 1][1]
        if (y0 <= y <= y1) or (y1 <= y <= y0):
            if abs(y1 - y0) < 1e-9:
                return (points[index][0] + points[index + 1][0]) * 0.5
            t = (y - y0) / (y1 - y0)
            return points[index][0] + t * (points[index + 1][0] - points[index][0])
    return None


def _deoverlap(nodes, iterations: int = 8) -> None:
    """Safety net: push overlapping boxes apart along X."""
    ordered = sorted(nodes, key=lambda node: node.name)
    for _ in range(iterations):
        changed = False
        for index, first in enumerate(ordered):
            first_rect = _node_rect(first)
            if first_rect is None:
                continue
            for second in ordered[index + 1:]:
                second_rect = _node_rect(second)
                if second_rect is None:
                    continue
                if (first_rect[2] <= second_rect[0] or second_rect[2] <= first_rect[0] or
                        first_rect[3] <= second_rect[1] or second_rect[3] <= first_rect[1]):
                    continue
                overlap = (min(first_rect[2], second_rect[2]) -
                           max(first_rect[0], second_rect[0]))
                shift = overlap + 1.0
                if first_rect[0] <= second_rect[0]:
                    set_vpos(second, second_rect[0] + shift, second_rect[1])
                else:
                    set_vpos(second, second_rect[0] - shift, second_rect[1])
                second_rect = _node_rect(second)
                changed = True
        if not changed:
            break


def _corridor_adjust(tree, local, depth, row_y, row_h, lane_origin, margin=14.0) -> bool:
    """Open horizontal gaps where a skip-row link would pass through a node."""
    rows = {}
    for node in local:
        rows.setdefault(depth[node], []).append(node)
    boxes = {}
    for node, (cluster, lane, local_x) in local.items():
        width, height = node_size(node)
        x = lane_origin.get((cluster, lane), 0.0) + local_x
        y = row_y[depth[node]] + (row_h[depth[node]] - height) * 0.5
        boxes[node] = (x, y, x + width, y + height)

    forbidden = {}
    for link in tree.links:
        if not is_structural_link(link):
            continue
        first = link.from_node
        second = link.to_node
        if first not in boxes or second not in boxes:
            continue
        if first not in depth or second not in depth:
            continue
        first_depth = depth[first]
        second_depth = depth[second]
        if second_depth - first_depth <= 1:
            continue
        fx0, _fy0, fx1, fy1 = boxes[first]
        sx0, sy0, sx1, _sy1 = boxes[second]
        points = link_curve_points((fx0 + fx1) * 0.5, fy1,
                                   (sx0 + sx1) * 0.5, sy0)
        for level in range(first_depth + 1, second_depth):
            y = row_y[level] + row_h[level] * 0.5
            x = _polyline_x_at_y(points, y)
            if x is None:
                continue
            for node in rows.get(level, ()):
                if node is first or node is second:
                    continue
                nx0, _ny0, nx1, _ny1 = boxes[node]
                if nx0 - margin <= x <= nx1 + margin:
                    forbidden.setdefault(level, []).append((nx0 - margin, nx1 + margin))

    changed = False
    for level, intervals in forbidden.items():
        intervals.sort()
        cursors = {}
        for node in sorted(rows.get(level, ()), key=lambda item: local[item][2]):
            cluster, lane, local_x = local[node]
            width, _height = node_size(node)
            key = (cluster, lane)
            local_x = max(local_x, cursors.get(key, -1e9))
            for start, end in intervals:
                if local_x < end and local_x + width > start:
                    local_x = end + theme.COL_GAP
                    changed = True
            cursors[key] = local_x + width + theme.COL_GAP
            local[node] = (cluster, lane, local_x)
    return changed


# --------------------------------------------------------------------------
# Field islands
# --------------------------------------------------------------------------
class FieldIsland:
    """A connected value-only sub-graph, laid out left -> right like a VOP net."""

    __slots__ = ("key", "nodes", "consumers", "producers")

    def __init__(self, key, nodes):
        self.key = key
        self.nodes = nodes
        self.consumers = []
        self.producers = []

    @property
    def size(self):
        return len(self.nodes)


def field_islands(tree, nodes=None):
    """Connected components of value-only (horizontal) nodes."""
    if tree is None:
        return []
    if nodes is None:
        nodes = [n for n in tree.nodes if not is_frame(n)]
    horizontal = [n for n in nodes if node_orientation(n) == ORIENT_HORIZONTAL]
    if not horizontal:
        return []
    horizontal_set = set(horizontal)
    parent = {node: node for node in horizontal}

    def find(node):
        root = node
        while parent[root] is not root:
            root = parent[root]
        while parent[node] is not root:
            parent[node], node = root, parent[node]
        return root

    for link in tree.links:
        a = link.from_node
        b = link.to_node
        if a in horizontal_set and b in horizontal_set and not is_structural_link(link):
            ra, rb = find(a), find(b)
            if ra is not rb:
                parent[rb] = ra

    groups = {}
    for node in horizontal:
        groups.setdefault(find(node), []).append(node)

    islands = []
    for members in groups.values():
        members.sort(key=lambda item: item.name)
        islands.append(FieldIsland(members[0].name, members))
    islands.sort(key=lambda island: island.key)

    island_of = {}
    for island in islands:
        for node in island.nodes:
            island_of[node] = island

    for link in tree.links:
        a = link.from_node
        b = link.to_node
        island_a = island_of.get(a)
        island_b = island_of.get(b)
        if island_a is not None and island_b is None:
            if node_orientation(b) == ORIENT_VERTICAL:
                island_a.consumers.append(b)
        elif island_b is not None and island_a is None:
            if node_orientation(a) == ORIENT_VERTICAL:
                island_b.producers.append(a)
    return islands


def island_summary(island, limit: int = 3) -> str:
    """Short "what does this island compute" text for chips and the HUD."""
    titles = [node_title(node) for node in island.nodes]
    if len(titles) > limit:
        head = " \u2192 ".join(titles[:limit])
        return f"{head} \u2026 (+{len(titles) - limit})"
    return " \u2192 ".join(titles)


def island_layout(tree, island):
    """Local (x, y) offsets of an island, laid out left -> right.

    Columns are the value-graph depth, rows stack branches inside a column.
    Returns ``(offsets, width, height)`` with the island origin at (0, 0).
    """
    members = set(island.nodes)
    parents = {node: [] for node in members}
    children = {node: [] for node in members}
    for link in tree.links:
        a = link.from_node
        b = link.to_node
        if a in members and b in members and not is_structural_link(link):
            parents[b].append(a)
            children[a].append(b)
    depth = _depths(island.nodes, parents, children)

    columns = {}
    for node in island.nodes:
        columns.setdefault(depth[node], []).append(node)

    def parent_rank(node):
        sources = parents[node]
        if not sources:
            return depth[node]
        return sum(depth[source] for source in sources) / len(sources)

    offsets = {}
    x = 0.0
    for level in sorted(columns):
        column = columns[level]
        column.sort(key=lambda item: (parent_rank(item), item.name))
        column_width = max(node_size(node)[0] for node in column)
        y = 0.0
        for node in column:
            width, height = node_size(node)
            offsets[node] = (x + (column_width - width) * 0.5, y)
            y += height + theme.H_ROW_GAP
        x += column_width + theme.H_COL_GAP

    width = max((offsets[node][0] + node_size(node)[0] for node in island.nodes),
                default=0.0)
    height = max((offsets[node][1] + node_size(node)[1] for node in island.nodes),
                 default=0.0)
    return offsets, width, height


def _place_islands(tree, vertical, depth, islands, lane_origin) -> None:
    if not islands:
        return
    boxes = {}
    for node in vertical:
        pos = get_vpos(node)
        if pos is None:
            continue
        width, height = node_size(node)
        boxes[node] = (pos[0], pos[1], pos[0] + width, pos[1] + height)

    def register(node):
        pos = get_vpos(node)
        if pos is None:
            return
        width, height = node_size(node)
        boxes[node] = (pos[0], pos[1], pos[0] + width, pos[1] + height)

    def clashes(x, y, width, height):
        return [(node, box) for node, box in boxes.items()
                if x < box[2] and x + width > box[0] and
                y < box[3] and y + height > box[1]]

    def anchor_for(island):
        best = None
        for role, group in ((0, island.consumers), (1, island.producers)):
            for node in group:
                if get_vpos(node) is None:
                    continue
                node_depth = depth.get(node, 0)
                score = (role, -node_depth if role == 0 else node_depth, node.name)
                if best is None or score < best[0]:
                    best = (score, node)
        return best[1] if best is not None else None

    fallback_y = max((box[3] for box in boxes.values()), default=0.0) + theme.ROW_GAP
    ordered = []
    for island in islands:
        anchor = anchor_for(island)
        if anchor is not None:
            pos = get_vpos(anchor)
            key = (0, pos[1], pos[0], island.key)
        else:
            key = (1, 0.0, 0.0, island.key)
        ordered.append((key, island, anchor))
    ordered.sort(key=lambda item: item[0])

    for _key, island, anchor in ordered:
        offsets, width, height = island_layout(tree, island)
        placed_at = None
        if anchor is not None:
            ax, ay = get_vpos(anchor)
            anchor_w, anchor_h = node_size(anchor)
            candidates = [
                # Left of the trunk, so the geometry wire stays on the right.
                (ax - width - theme.H_ISLAND_GAP, ay + (anchor_h - height) * 0.5),
                (ax, ay - height - theme.ROW_GAP * 0.5),
                (ax + anchor_w + theme.H_ISLAND_GAP, ay + (anchor_h - height) * 0.5),
                (ax, ay + anchor_h + theme.ROW_GAP * 0.5),
            ]
        else:
            candidates = [(0.0, fallback_y)]
        start = candidates[0]
        for candidate_x, candidate_y in candidates:
            if not clashes(candidate_x, candidate_y, width, height):
                placed_at = (candidate_x, candidate_y)
                break
        if placed_at is None:
            x, y = start
            for _attempt in range(64):
                hit = clashes(x, y, width, height)
                if not hit:
                    break
                x = max(box[2] for _node, box in hit) + theme.COL_GAP
            placed_at = (x, y)
        x, y = placed_at
        for node in island.nodes:
            ox, oy = offsets[node]
            set_vpos(node, x + ox, y + oy)
            register(node)


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
def _layout_all(tree) -> None:
    """Vertical trunk for structure, horizontal islands for value/field nets."""
    ensure_tree_settings(tree)
    if not field_islands_enabled(tree):
        _layout_all_legacy(tree)
        return

    nodes, parents, _children = _adjacency(tree)
    if not nodes:
        return

    islands = field_islands(tree, nodes)
    vertical = [node for node in nodes if node_orientation(node) == ORIENT_VERTICAL]
    if not vertical:
        _place_islands(tree, [], {}, islands, {})
        return

    struct_parents = {node: [] for node in nodes}
    struct_children = {node: [] for node in nodes}
    for link in tree.links:
        if is_structural_link(link):
            struct_parents[link.to_node].append(link.from_node)
            struct_children[link.from_node].append(link.to_node)
    vertical_set = set(vertical)
    for node in vertical:
        struct_parents[node] = [item for item in struct_parents[node]
                                if item in vertical_set]
        struct_children[node] = [item for item in struct_children[node]
                                 if item in vertical_set]
    depth = _depths(vertical, struct_parents, struct_children)

    rows = {}
    for node in vertical:
        rows.setdefault(depth[node], []).append(node)

    order = {node: index for index, node in enumerate(vertical)}
    for _ in range(3):
        for level in sorted(rows):
            row = rows[level]
            row.sort(key=lambda item: (_barycenter(item, struct_parents, parents, order),
                                       item.name))
            for index, node in enumerate(row):
                order[node] = index

    zones = zone_members(tree)
    zones.sort(key=lambda zone: len(zone[2]))
    cluster_of = {}
    for zone in zones:
        for node in zone[2]:
            cluster_of.setdefault(node, zone)

    clusters = [None] + [zone for zone in zones if zone[2]]
    clusters = list(dict.fromkeys(clusters))

    def cluster_key(cluster):
        if cluster is None:
            return (0, "")
        members = [node for node in cluster[2] if node in depth]
        return (min(depth[node] for node in members) if members else 0,
                cluster[0].name)

    clusters.sort(key=cluster_key)

    local = {}
    for level in sorted(rows):
        for cluster in clusters:
            members = [node for node in rows[level]
                       if cluster_of.get(node) is cluster]
            if not members:
                continue
            members.sort(key=lambda item: order[item])
            cursor = 0.0
            for node in members:
                local[node] = (cluster, "skeleton", cursor)
                cursor += node_size(node)[0] + theme.COL_GAP

    def lane_widths():
        widths = {}
        for node, (cluster, lane, local_x) in local.items():
            width, _height = node_size(node)
            widths[(cluster, lane)] = max(widths.get((cluster, lane), 0.0),
                                          local_x + width)
        return widths

    def lane_origins(widths):
        cluster_width = {}
        for cluster in clusters:
            total = 0.0
            for lane in ("skeleton", "field"):
                lane_width = widths.get((cluster, lane), 0.0)
                if lane_width > 0.0:
                    total += lane_width + (theme.COL_GAP if total > 0.0 else 0.0)
            cluster_width[cluster] = total
        total_width = (sum(cluster_width[c] for c in clusters) +
                       theme.CLUSTER_GAP * max(0, len(clusters) - 1))
        origins = {}
        x = -total_width * 0.5
        for cluster in clusters:
            cursor = x
            for lane in ("skeleton", "field"):
                lane_width = widths.get((cluster, lane), 0.0)
                if lane_width > 0.0:
                    origins[(cluster, lane)] = cursor
                    cursor += lane_width + theme.COL_GAP
            x += cluster_width[cluster] + theme.CLUSTER_GAP
        return origins

    row_y = {}
    row_h = {}
    y = 0.0
    for level in sorted(rows):
        height = max(node_size(node)[1] for node in rows[level])
        row_y[level] = y
        row_h[level] = height
        y += height + theme.ROW_GAP

    def apply():
        for node, (cluster, lane, local_x) in local.items():
            width, height = node_size(node)
            origin = lane_origin.get((cluster, lane), 0.0)
            set_vpos(node, origin + local_x,
                     row_y[depth[node]] + (row_h[depth[node]] - height) * 0.5)

    lane_origin = lane_origins(lane_widths())
    apply()

    # Skip-row links open a gap in the rows they pass through.
    for _ in range(2):
        if not _corridor_adjust(tree, local, depth, row_y, row_h, lane_origin):
            break
        lane_origin = lane_origins(lane_widths())
        apply()

    _place_islands(tree, vertical, depth, islands, lane_origin)
    _deoverlap(nodes)


def _layout_all_legacy(tree) -> None:
    """Old layout: field nodes stacked above the node they feed (one row per hop)."""
    nodes, parents, children = _adjacency(tree)
    if not nodes:
        return

    down = {}
    up = {}
    struct_parents = {node: [] for node in nodes}
    struct_children = {node: [] for node in nodes}
    struct_nodes = set()
    for link in tree.links:
        first = link.from_node
        second = link.to_node
        down.setdefault(first, []).append(second)
        up.setdefault(second, []).append(first)
        if is_structural_link(link):
            struct_nodes.add(first)
            struct_nodes.add(second)
            struct_parents[second].append(first)
            struct_children[first].append(second)

    structural = [node for node in nodes if node in struct_nodes]
    depth = _depths(structural, struct_parents, struct_children)
    field_anchor = {}
    for node in nodes:
        if node in struct_nodes:
            continue
        anchor, node_depth = _field_depth(node, down, up, struct_nodes, depth)
        field_anchor[node] = anchor
        depth[node] = node_depth

    # Field chains above the topmost structural row produce negative depths.
    lowest = min(depth.values())
    if lowest < 0:
        for node in nodes:
            depth[node] -= lowest

    rows = {}
    for node in nodes:
        rows.setdefault(depth[node], []).append(node)

    order = {node: index for index, node in enumerate(nodes)}
    for _ in range(3):
        for level in sorted(rows):
            row = rows[level]
            row.sort(key=lambda item: (_barycenter(item, struct_parents, parents, order),
                                       item.name))
            for index, node in enumerate(row):
                order[node] = index

    # Zones get their own horizontal band; field nodes follow their anchor.
    zones = zone_members(tree)
    zones.sort(key=lambda zone: len(zone[2]))
    cluster_of = {}
    for zone in zones:
        for node in zone[2]:
            cluster_of.setdefault(node, zone)
    for node, anchor in field_anchor.items():
        if anchor is not None and anchor in cluster_of:
            cluster_of[node] = cluster_of[anchor]

    clusters = [None] + [zone for zone in zones if zone[2]]
    clusters = list(dict.fromkeys(clusters))

    def cluster_key(cluster):
        if cluster is None:
            return (0, "")
        members = [node for node in cluster[2] if node in depth]
        return (min(depth[node] for node in members) if members else 0,
                cluster[0].name)

    clusters.sort(key=cluster_key)

    local = {}
    for level in sorted(rows):
        for cluster in clusters:
            members = [node for node in rows[level]
                       if node in struct_nodes and cluster_of.get(node) is cluster]
            if not members:
                continue
            members.sort(key=lambda item: order[item])
            cursor = 0.0
            for node in members:
                local[node] = (cluster, "skeleton", cursor)
                cursor += node_size(node)[0] + theme.COL_GAP

    def lane_widths():
        widths = {}
        for node, (cluster, lane, local_x) in local.items():
            width, _height = node_size(node)
            widths[(cluster, lane)] = max(widths.get((cluster, lane), 0.0),
                                          local_x + width)
        return widths

    def lane_origins(widths):
        cluster_width = {}
        for cluster in clusters:
            total = 0.0
            for lane in ("skeleton", "field"):
                lane_width = widths.get((cluster, lane), 0.0)
                if lane_width > 0.0:
                    total += lane_width + (theme.COL_GAP if total > 0.0 else 0.0)
            cluster_width[cluster] = total
        total_width = (sum(cluster_width[c] for c in clusters) +
                       theme.CLUSTER_GAP * max(0, len(clusters) - 1))
        origins = {}
        x = -total_width * 0.5
        for cluster in clusters:
            cursor = x
            for lane in ("skeleton", "field"):
                lane_width = widths.get((cluster, lane), 0.0)
                if lane_width > 0.0:
                    origins[(cluster, lane)] = cursor
                    cursor += lane_width + theme.COL_GAP
            x += cluster_width[cluster] + theme.CLUSTER_GAP
        return origins

    row_y = {}
    row_h = {}
    y = 0.0
    for level in sorted(rows):
        height = max(node_size(node)[1] for node in rows[level])
        row_y[level] = y
        row_h[level] = height
        y += height + theme.ROW_GAP

    def apply():
        for node, (cluster, lane, local_x) in local.items():
            width, height = node_size(node)
            origin = lane_origin.get((cluster, lane), 0.0)
            set_vpos(node, origin + local_x,
                     row_y[depth[node]] + (row_h[depth[node]] - height) * 0.5)

    def place_field_nodes():
        """Field nodes go right next to the node they feed, one row above."""
        boxes = {}
        for node in nodes:
            pos = get_vpos(node)
            if pos is None:
                continue
            width, height = node_size(node)
            boxes[node] = (pos[0], pos[1], pos[0] + width, pos[1] + height)

        def clashes(x, y, width, height):
            return [box for box in boxes.values()
                    if x < box[2] and x + width > box[0] and
                    y < box[3] and y + height > box[1]]

        ordered = sorted((node for node in nodes if node not in struct_nodes),
                         key=lambda item: (depth[item],
                                           order.get(field_anchor.get(item), 0),
                                           item.name))
        for node in ordered:
            width, height = node_size(node)
            y = row_y[depth[node]] + (row_h[depth[node]] - height) * 0.5
            anchor = field_anchor.get(node)
            candidates = []
            if anchor is not None and anchor in boxes:
                ax0, ay0, ax1, _ay1 = boxes[anchor]
                candidates.append((ax1 + theme.COL_GAP, y))
                candidates.append((ax0 - width - theme.COL_GAP, y))
                # Fallback: beside the anchor in its own row.
                candidates.append((ax1 + theme.COL_GAP, ay0))
                candidates.append((ax0 - width - theme.COL_GAP, ay0))
            candidates.append((0.0, y))
            x = None
            for candidate_x, candidate_y in candidates:
                if not clashes(candidate_x, candidate_y, width, height):
                    x = candidate_x
                    y = candidate_y
                    break
            if x is None:
                x = candidates[0][0]
                y = candidates[0][1]
                for _ in range(16):
                    hit = clashes(x, y, width, height)
                    if not hit:
                        break
                    x = max(box[2] for box in hit) + theme.COL_GAP
            set_vpos(node, x, y)
            boxes[node] = (x, y, x + width, y + height)

    lane_origin = lane_origins(lane_widths())
    apply()

    # Skip-row links open a gap in the rows they pass through.
    for _ in range(2):
        if not _corridor_adjust(tree, local, depth, row_y, row_h, lane_origin):
            break
        lane_origin = lane_origins(lane_widths())
        apply()

    place_field_nodes()
    _deoverlap(nodes)


# --------------------------------------------------------------------------
# Respect the original (native) node arrangement
# --------------------------------------------------------------------------
def _absolute_native_location(node):
    x = 0.0
    y = 0.0
    current = node
    for _ in range(32):
        location = getattr(current, "location", None)
        if location is not None:
            x += location[0]
            y += location[1]
        current = getattr(current, "parent", None)
        if current is None:
            break
    return x, y


def _overlap_count(raw, factor) -> int:
    """Kept for tests / diagnostics: number of overlapping pairs at `factor`."""
    boxes = []
    for node, (x, y) in raw.items():
        width, height = node_size(node)
        boxes.append((x * factor, y * factor,
                      x * factor + width, y * factor + height))
    count = 0
    for index in range(len(boxes)):
        ax0, ay0, ax1, ay1 = boxes[index]
        for other in range(index + 1, len(boxes)):
            bx0, by0, bx1, by1 = boxes[other]
            if ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0:
                count += 1
    return count


def respect_original_positions(tree, scale: float = 1.0, avoid_overlaps: bool = True,
                              snap_grid: bool = False) -> float:
    """Rotate the native (horizontal) arrangement 90 degrees into the vertical UI.

    Native +X (data flow) becomes vertical "down", native +Y (up) becomes "left".
    `scale` is the spacing multiplier of the original distances (1.0 keeps them
    as authored); overlapping boxes are separated locally afterwards, so a small
    spacing does not blow up the whole layout.
    """
    nodes = [node for node in tree.nodes if not is_frame(node)]
    if not nodes:
        return scale
    raw = {}
    for node in nodes:
        native_x, native_y = _absolute_native_location(node)
        raw[node] = (-native_y, native_x)

    xs = [value[0] for value in raw.values()]
    ys = [value[1] for value in raw.values()]
    center_x = (min(xs) + max(xs)) * 0.5
    center_y = (min(ys) + max(ys)) * 0.5

    for node, (x, y) in raw.items():
        vx = (x - center_x) * scale
        vy = (y - center_y) * scale
        if snap_grid:
            vx = round(vx / theme.SNAP_GRID) * theme.SNAP_GRID
            vy = round(vy / theme.SNAP_GRID) * theme.SNAP_GRID
        set_vpos(node, vx, vy)

    if avoid_overlaps:
        _deoverlap(nodes)
    return scale


def _place_missing(tree) -> None:
    """Place only the nodes that have no stored position yet."""
    nodes, parents, _children = _adjacency(tree)
    missing = [n for n in nodes if get_vpos(n) is None]
    if not missing:
        return
    depth = _depths(nodes, parents, _children)
    missing.sort(key=lambda n: (depth[n], n.name))

    placed = [n for n in nodes if get_vpos(n) is not None]
    for node in missing:
        w, h = node_size(node)
        sources = [p for p in parents[node] if get_vpos(p) is not None]
        if (node_orientation(node) == ORIENT_HORIZONTAL and sources and
                all(node_orientation(p) == ORIENT_HORIZONTAL for p in sources)):
            # A new value node goes to the right of its (horizontal) producer.
            x = max(get_vpos(p)[0] + node_size(p)[0] for p in sources) + theme.H_COL_GAP
            y = min(get_vpos(p)[1] for p in sources)
            set_vpos(node, x, y)
            placed.append(node)
            continue
        if sources:
            px = [get_vpos(p)[0] + node_size(p)[0] * 0.5 for p in sources]
            py = [get_vpos(p)[1] + node_size(p)[1] for p in sources]
            x = sum(px) / len(px) - w * 0.5
            y = max(py) + theme.ROW_GAP
        else:
            x, y = 0.0, 0.0

        # Push right until it does not overlap an already placed node.
        for _ in range(64):
            hit = None
            for other in placed:
                ox, oy = get_vpos(other)
                ow, oh = node_size(other)
                if (x < ox + ow + theme.COL_GAP and x + w + theme.COL_GAP > ox and
                        y < oy + oh + 12.0 and y + h + 12.0 > oy):
                    hit = other
                    break
            if hit is None:
                break
            ox, _oy = get_vpos(hit)
            ow, _oh = node_size(hit)
            x = ox + ow + theme.COL_GAP

        set_vpos(node, x, y)
        placed.append(node)


def place_new_nodes(tree, nodes, x: float, y: float) -> None:
    """Place freshly added nodes (zone input above its output, values to the right)."""
    nodes = [n for n in nodes if not is_frame(n)]
    if not nodes:
        return
    if all(node_orientation(n) == ORIENT_HORIZONTAL for n in nodes):
        node_set = set(nodes)
        depth = {node: 0 for node in nodes}
        for _ in range(len(nodes)):
            changed = False
            for link in tree.links:
                a = link.from_node
                b = link.to_node
                if a in node_set and b in node_set and depth[b] < depth[a] + 1:
                    depth[b] = depth[a] + 1
                    changed = True
            if not changed:
                break
        rows = {}
        for node in nodes:
            rows.setdefault(depth[node], []).append(node)
        cursor_x = x
        for level in sorted(rows):
            row = rows[level]
            row_h = max(node_size(node)[1] for node in row)
            cursor_y = y
            for node in row:
                width, height = node_size(node)
                set_vpos(node, cursor_x, cursor_y + (row_h - height) * 0.5)
                cursor_y += height + theme.H_ROW_GAP
            cursor_x += max(node_size(node)[0] for node in row) + theme.H_COL_GAP
        return
    node_set = set(nodes)
    depth = {node: 0 for node in nodes}
    for _ in range(len(nodes)):
        changed = False
        for link in tree.links:
            a = link.from_node
            b = link.to_node
            if a in node_set and b in node_set:
                if depth[b] < depth[a] + 1:
                    depth[b] = depth[a] + 1
                    changed = True
        if not changed:
            break
    rows = {}
    for node in nodes:
        rows.setdefault(depth[node], []).append(node)
    cursor_y = y
    for level in sorted(rows):
        row = rows[level]
        row_h = max(node_size(node)[1] for node in row)
        cursor_x = x
        for node in row:
            width, height = node_size(node)
            set_vpos(node, cursor_x, cursor_y + (row_h - height) * 0.5)
            cursor_x += width + theme.COL_GAP
        cursor_y += row_h + theme.ROW_GAP


def ensure_layout(tree) -> None:
    """Make sure every node has a vertical position."""
    if tree is None:
        return
    ensure_tree_settings(tree)
    nodes = [n for n in tree.nodes if not is_frame(n)]
    if not nodes:
        return
    if all(get_vpos(n) is None for n in nodes):
        _layout_all(tree)
    else:
        _place_missing(tree)


def relayout(tree) -> None:
    """Recompute the whole layout (drops manual positions)."""
    if tree is None:
        return
    ensure_tree_settings(tree)
    for node in tree.nodes:
        if VPOS_KEY in node.keys():
            del node[VPOS_KEY]
    _layout_all(tree)


# --------------------------------------------------------------------------
# Snapping / alignment
# --------------------------------------------------------------------------
def _node_rect(node):
    pos = get_vpos(node)
    if pos is None:
        return None
    width, height = node_size(node)
    return (pos[0], pos[1], pos[0] + width, pos[1] + height)


def align_nodes(nodes, mode: str) -> bool:
    """Align the selected nodes (LEFT / CENTER_X / RIGHT / TOP / CENTER_Y / BOTTOM)."""
    rects = [(node, rect) for node in nodes if (rect := _node_rect(node)) is not None]
    if len(rects) < 2:
        return False
    x0 = min(rect[0] for _node, rect in rects)
    y0 = min(rect[1] for _node, rect in rects)
    x1 = max(rect[2] for _node, rect in rects)
    y1 = max(rect[3] for _node, rect in rects)
    for node, (nx0, ny0, nx1, ny1) in rects:
        if mode == "LEFT":
            set_vpos(node, x0, ny0)
        elif mode == "CENTER_X":
            set_vpos(node, (x0 + x1) * 0.5 - (nx1 - nx0) * 0.5, ny0)
        elif mode == "RIGHT":
            set_vpos(node, x1 - (nx1 - nx0), ny0)
        elif mode == "TOP":
            set_vpos(node, nx0, y0)
        elif mode == "CENTER_Y":
            set_vpos(node, nx0, (y0 + y1) * 0.5 - (ny1 - ny0) * 0.5)
        elif mode == "BOTTOM":
            set_vpos(node, nx0, y1 - (ny1 - ny0))
    return True


def distribute_nodes(nodes, axis: str) -> bool:
    """Distribute the nodes evenly between the outermost two (axis 'X' or 'Y')."""
    rects = [(node, rect) for node in nodes if (rect := _node_rect(node)) is not None]
    if len(rects) < 3:
        return False
    horizontal = axis == "X"
    rects.sort(key=lambda item: item[1][0] if horizontal else item[1][1])
    first = rects[0][1]
    last = rects[-1][1]
    if horizontal:
        start = first[0]
        end = last[2]
        sizes = [(rect[2] - rect[0]) for _node, rect in rects]
    else:
        start = first[1]
        end = last[3]
        sizes = [(rect[3] - rect[1]) for _node, rect in rects]
    total = sum(sizes)
    gap = (end - start - total) / (len(rects) - 1)
    cursor = start
    for (node, rect), size in zip(rects, sizes):
        if horizontal:
            set_vpos(node, cursor, rect[1])
        else:
            set_vpos(node, rect[0], cursor)
        cursor += size + gap
    return True


def island_bounds(island):
    """Bounding box of one island's nodes in graph space, or None."""
    if island is None or not island.nodes:
        return None
    x0 = y0 = math.inf
    x1 = y1 = -math.inf
    for node in island.nodes:
        pos = get_vpos(node)
        if pos is None:
            continue
        width, height = node_size(node)
        x0 = min(x0, pos[0])
        y0 = min(y0, pos[1])
        x1 = max(x1, pos[0] + width)
        y1 = max(y1, pos[1] + height)
    if not math.isfinite(x0):
        return None
    return x0, y0, x1, y1


def model_bounds(tree):
    """Bounding box of all node boxes in graph space, or None."""
    if tree is None or not tree.nodes:
        return None
    x0 = y0 = math.inf
    x1 = y1 = -math.inf
    for node in tree.nodes:
        if is_frame(node):
            continue
        pos = get_vpos(node)
        if pos is None:
            continue
        w, h = node_size(node)
        x0 = min(x0, pos[0])
        y0 = min(y0, pos[1])
        x1 = max(x1, pos[0] + w)
        y1 = max(y1, pos[1] + h)
    if not math.isfinite(x0):
        return None
    # Frame titles are drawn above the topmost child, keep them inside the fit.
    if any(is_frame(node) for node in tree.nodes):
        y0 -= theme.FRAME_TITLE_H + 4.0
    return x0, y0, x1, y1
