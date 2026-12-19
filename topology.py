# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent vertex identity, explicit T-joints and transactional photo edits."""

from math import dist

from . import picking


def line(s):
    return (s.x1, s.y1), (s.x2, s.y2), s.axis


def lines(p):
    return tuple(line(s) for s in p.segments)


def _new_node(p):
    node = p.next_node
    p.next_node += 1
    return node


def _attach(p, node, support):
    if support is not None:
        link = p.attachments.add()
        link.node = node
        link.segment, link.factor = support


def ensure(p):
    """Rebind old drawings once. Never merge unrelated interior crossings."""
    if not any(0 in s.nodes for s in p.segments):
        return
    strokes = lines(p)
    by_pixel = {strokes[i][end]: node for i, s in enumerate(p.segments)
                for end, node in enumerate(s.nodes) if node}
    for i, s in enumerate(p.segments):
        for end, pixel in enumerate(strokes[i][:2]):
            if s.nodes[end]:
                continue
            if pixel not in by_pixel:
                node = by_pixel[pixel] = _new_node(p)
                # Old files did not record snap IDs. Only recover an unambiguous
                # T at image-coordinate float precision, not a nearby edge.
                matches = []
                for j, other in enumerate(strokes):
                    if s.axis != other[2]:
                        t, d = picking.project(pixel, other)
                        if 0 < t < 1 and d < 0.001 and min(dist(pixel, q) for q in other[:2]) > 0.001:
                            matches.append((j, t))
                if len(matches) == 1:
                    _attach(p, node, matches[0])
            s.nodes[end] = by_pixel[pixel]


def _target(p, pixel, hit):
    if hit is None or hit.index < 0:
        return None, None
    # A crossing is only a 2D snap; don't bind it to two unrelated edges.
    for i in (hit.index, hit.other):
        if i >= 0:
            edge = p.segments[i]
            for end, point in enumerate(line(edge)[:2]):
                if dist(point, pixel) < 0.001:
                    return edge.nodes[end], None
    if hit.other < 0:
        t, d = picking.project(pixel, line(p.segments[hit.index]))
        if 0 < t < 1 and d < 0.001:
            return None, (hit.index, t)
    return None, None


def bind_new(p, hits):
    if hits is None:
        ensure(p)
        return
    s = p.segments[-1]
    for end, hit in enumerate(hits):
        node, support = _target(p, line(s)[end], hit)
        if node is None:
            node = _new_node(p)
            _attach(p, node, support)
        s.nodes[end] = node


def _enabled(p, s, visible_only):
    return not s.disabled and (not visible_only or (not s.hidden and (not p.isolate or s.isolated)))


def junctions(p, *, visible_only=False):
    """A star per vertex, never a clique of duplicate constraints."""
    roots = {}
    contacts = []
    for i, s in enumerate(p.segments):
        if not _enabled(p, s, visible_only):
            continue
        for end, node in enumerate(s.nodes):
            if not node:
                return None  # legacy read-only file, before the first edit or solve
            if node in roots:
                j, other = roots[node]
                contacts.append((i, j, end, other))
            else:
                roots[node] = (i, end)
    for link in p.attachments:
        if link.node in roots and _enabled(p, p.segments[link.segment], visible_only):
            i, end = roots[link.node]
            contacts.append((i, link.segment, end, link.factor))
    return tuple(contacts)


def junction_points(p, *, visible_only=False):
    """Confirmed points only. No legacy migration or search for incidental crossings."""
    points = {}

    def include(pixel):
        # Origins and T factors are stored as single-precision RNA floats.
        points.setdefault((round(pixel[0], 3), round(pixel[1], 3)), pixel)

    for i, _, end, _ in junctions(p, visible_only=visible_only) or ():
        include(line(p.segments[i])[end])

    def crossing(a, b):
        if a > b:
            a, b = b, a
        if not (_enabled(p, p.segments[a], visible_only) and _enabled(p, p.segments[b], visible_only)):
            return
        first, second = line(p.segments[a]), line(p.segments[b])
        params = picking.intersection(first, second)
        if params is not None:
            pixel = picking.at(first, params[0])
            if 0 <= pixel[0] <= p.image_width and 0 <= pixel[1] <= p.image_height:
                for endpoint in (*first[:2], *second[:2]):
                    if dist(endpoint, pixel) < 0.001:
                        pixel = endpoint
                        break
                include(pixel)

    for r in p.relations:
        if r.kind == 'INTERSECTION':
            crossing(r.a, r.b)
    if p.origin_set and p.origin_seg_a >= 0 and p.origin_seg_b >= 0:
        crossing(p.origin_seg_a, p.origin_seg_b)
    return tuple(points.values())


def linked(p, a, b):
    """Is a virtual intersection redundant with an existing vertex or T?"""
    first, second = p.segments[a].nodes, p.segments[b].nodes
    if any(node and node in second for node in first):
        return True
    return any((link.segment == a and link.node in second) or
               (link.segment == b and link.node in first) for link in p.attachments)


def connect(p, hit):
    """Persist a validated crossing without moving marks or discarding another support."""
    ensure(p)
    a, b = hit.index, hit.other
    if linked(p, a, b):
        return False
    relation = next((i for i, r in enumerate(p.relations)
                     if r.kind == 'INTERSECTION' and {r.a, r.b} == {a, b}), None)
    node, on_a = _target(p, hit.pixel, picking.Hit(hit.pixel, a))
    merge, support = _target(p, hit.pixel, picking.Hit(hit.pixel, b))
    if node is None:
        node, merge, support = merge, None, on_a
    if node is None or (merge is None and support is None):
        if relation is not None:
            return False
        r = p.relations.add()
        r.kind, r.a, r.b = 'INTERSECTION', a, b
        return True

    # A vertex may have many incident edges but only one controlling support.
    # Keep that vertex as the target of a merge, never silently detach it.
    supports = {link.node: link.segment for link in p.attachments}
    if node in supports:
        if merge is None or (merge in supports and supports[node] != supports[merge]):
            raise ValueError('This vertex already follows another line. Move it off that line first.')
        node, merge = merge, node
    # Check for a circular T dependency before changing any binding. Marks
    # already coincide, so only the topology changes, never their coordinates.
    if supports:
        plan(p, {}, {}, detach=node, merge=merge, support=support)
    _bind(p, node, merge, support)
    if relation is not None:
        p.relations.remove(relation)
    return True


def _check_edit(p, i, stroke):
    a, b, axis = stroke
    if dist(a, b) < 1:
        raise ValueError(f'This would collapse line #{i+1}.')
    if any(not (0 <= x <= p.image_width and 0 <= y <= p.image_height) for x, y in (a, b)):
        raise ValueError(f'Line #{i+1} would leave the photo.')
    if p.camera_locked and p.segments[i].calibration:
        raise ValueError(f'Unlock the camera to edit linked line #{i+1}.')
    if p.scale_locked and i in (p.origin_seg_a, p.origin_seg_b):
        raise ValueError('Unlock scale before changing the origin.')


def plan(p, vertices, axes, *, detach=None, merge=None, support=None):
    """Resolve dependent T-junctions before changing ANY endpoints or bindings."""
    links = {link.node: (link.segment, link.factor) for link in p.attachments if link.node != detach}
    if support:
        links[detach] = support
    visiting = set()

    def resolve(node, original):
        if node == detach and merge:
            node = merge
        if node in visiting:
            raise ValueError('This snap would create a circular attachment.')
        if node not in links:
            return vertices.get(node, original)
        visiting.add(node)
        i, t = links.pop(node)
        s = p.segments[i]
        pair = line(s)
        a, b = s.nodes
        point = picking.at((resolve(a, pair[0]), resolve(b, pair[1]), s.axis), t)
        visiting.remove(node)
        vertices[node] = point
        return point

    changes = {}
    for i, s in enumerate(p.segments):
        old = line(s)
        a, b = (resolve(n, old[end]) for end, n in enumerate(s.nodes))
        axis = axes.get(i, s.axis)
        if axis != s.axis or dist(a, old[0]) > 0.0005 or dist(b, old[1]) > 0.0005:
            changes[i] = a, b, axis
            _check_edit(p, i, changes[i])
    return changes


def commit(p, changes, *, save=False):
    """Carry bound snap points by their original image-space parameter."""
    for snap in p.snaps:
        if snap.segment in changes:
            t, _ = picking.project((snap.x, snap.y), line(p.segments[snap.segment]))
            snap.x, snap.y = picking.at(changes[snap.segment], t)
    for i, (a, b, axis) in changes.items():
        s = p.segments[i]
        if save and not s.has_original:
            s.original = (s.x1, s.y1, s.x2, s.y2)
            s.original_axis, s.has_original = s.axis, True
        s.x1, s.y1 = a
        s.x2, s.y2 = b
        s.axis = axis


def _bind(p, node, merge, support):
    for i in reversed(range(len(p.attachments))):
        if p.attachments[i].node == node:
            p.attachments.remove(i)
    if merge:
        for s in p.segments:
            for k, value in enumerate(s.nodes):
                if value == node:
                    s.nodes[k] = merge
    _attach(p, node, support)


def move(p, index, end, pixel, hit):
    ensure(p)
    node = p.segments[index].nodes[end]
    merge, support = _target(p, pixel, hit)
    if node == merge:
        return ()
    changes = plan(p, {merge or node: pixel}, {}, detach=node, merge=merge, support=support)
    if not changes and not merge and support is None:
        return ()
    _bind(p, node, merge, support)
    commit(p, changes)
    return changes


def remove(p, index):
    used = {node for i, s in enumerate(p.segments) if i != index for node in s.nodes}
    for i in reversed(range(len(p.attachments))):
        link = p.attachments[i]
        if link.segment == index or link.node not in used:
            p.attachments.remove(i)
        elif link.segment > index:
            link.segment -= 1
    for i in reversed(range(len(p.relations))):
        r = p.relations[i]
        if index in (r.a, r.b):
            p.relations.remove(i)
        else:
            r.a -= int(r.a > index)
            r.b -= int(r.b > index)
