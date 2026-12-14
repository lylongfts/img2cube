# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline image evidence for picking. No detected edge implies a 3D constraint.

All public coordinates use the image's upper left *boundary* as (0, 0).
OpenCV locates pixel centres at integer coordinates, hence the half-pixel shifts.
"""

from math import ceil, hypot

import numpy as np


_MAX_SIDE = 1920
_cache = None


def _key(image):
    return (image.as_pointer(), image.name, tuple(image.size), image.filepath,
            image.colorspace_settings.name, image.is_dirty)


def clear():
    global _cache
    _cache = None


def get(image):
    if _cache is not None and image is not None and _cache[0] == _key(image):
        return _cache[1]
    return None


def _grayscale(image):
    """Read Blender's current buffer, including packed and unsaved images."""
    import cv2

    w, h = image.size
    if not w or not h or not len(image.pixels):
        raise ValueError('The source image has no readable pixels.')
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    rows = pixels.reshape(h, w, -1)
    gray = np.empty((h, w), np.uint8)
    # Blender gives scene-linear RGB, bottom row first. Compress highlights
    # and lift shadow detail. Process strips to avoid a second large float image.
    for y in range(0, h, 256):
        strip = rows[y:y + 256]
        luma = (cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
                if strip.shape[2] >= 3 else strip[:, :, 0])
        np.maximum(luma, 0, out=luma)
        np.sqrt(luma, out=luma)
        gray[h - y - len(strip):h - y] = cv2.convertScaleAbs(luma, alpha=255)[::-1]
    return gray


def analyze(image, sensitivity):
    """Explicit reanalysis also refreshes edits to an already-dirty image."""
    global _cache
    analysis = detect(_grayscale(image), sensitivity)
    _cache = _key(image), analysis
    return analysis


def _point(p):
    return float(p[0]), float(p[1])


def _fit(gray, segment, width, contrast, *, magnetic=False):
    """Measure signed gradient peaks in perpendicular profiles, in source pixels.

    Fit only normal displacement vs distance along the seed. This preserves
    extent and direction even for a vertical or reversed segment. A hand-drawn
    seed needs a wider search and robust consensus before the subpixel fit.
    """
    import cv2

    a, b = segment
    dx, dy = np.float32(b - a)
    length = hypot(dx, dy)
    normal = np.float32((-dy / length, dx / length))
    count = min(320 if magnetic else 96, max(16, int(length / 2)))
    t = np.linspace(0.025, 0.975, count, dtype=np.float32)
    reach = ceil(width)
    offset = np.arange(-reach - 2, reach + 3, dtype=np.float32)
    x = (np.float32(a[0] - 0.5) + t * dx)[:, None] + offset * normal[0]
    y = (np.float32(a[1] - 0.5) + t * dy)[:, None] + offset * normal[1]
    samples = cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gradient = np.subtract(samples[:, 2:], samples[:, :-2], dtype=np.float32)
    # Stick to one side of a narrow rail, even if the other edge is stronger
    # on scattered scanlines. Prefer nearer edges of comparable contrast.
    peaks = gradient[:, 1:-1] / (1 + (offset[2:-2] / width) ** 2)
    if -peaks.min(axis=1).sum() > peaks.max(axis=1).sum():
        gradient *= -1
        peaks *= -1
    # Rank only true maxima: the proximity weight alone shifts the maximum
    # of a broad response towards the stroke and biases a parallel drag.
    centre = gradient[:, 1:-1]
    peaks[(centre < gradient[:, :-2]) | (centre < gradient[:, 2:])] = 0
    row = np.arange(count)
    i = peaks.argmax(axis=1) + 1
    left, mid, right = gradient[row, i - 1], gradient[row, i], gradient[row, i + 1]
    # Parabolic interpolation of the local maximum, not of its proximity weight.
    shift = (right - left) / np.maximum(2 * (2 * mid - left - right), 1e-6)
    d = i - reach - 1 + np.clip(shift, -0.5, 0.5)
    valid = peaks[row, i - 1] > 0
    valid &= mid >= contrast
    if valid.sum() < count * 0.45:
        return None
    if magnetic:
        # Deterministic pairs spanning the stroke; short occlusions and pixels
        # on other crossing edges should not tilt an otherwise clean long edge.
        ids = np.flatnonzero(valid)
        pick = ids[np.linspace(0, len(ids) - 1, min(len(ids), 24), dtype=int)]
        p, q = np.triu_indices(len(pick), 1)
        p, q = pick[p], pick[q]
        span = t[q] - t[p]
        slope = (d[q] - d[p]) / span
        error = d - d[p, None] - slope[:, None] * (t - t[p, None])
        support = (np.maximum(0, 1 - (error / 1.5) ** 2) * valid).sum(axis=1)
        support[span < 0.3] = 0
        valid &= np.abs(error[support.argmax()]) < 1.5
    # Iteratively downweight outlying samples, including isolated trim or texture.
    weights = valid * np.minimum(mid, 96)
    for _ in range(3):
        mass = weights.sum()
        if mass < 1:
            return None
        centre = weights @ t / mass
        u = t - centre
        spread = weights @ (u * u)
        if spread < mass * 0.012:
            return None
        slope = (weights * u) @ d / spread
        intercept = weights @ d / mass - centre * slope
        residual = d - (intercept + slope * t)
        weights = valid * np.minimum(mid, 96) / (1 + (residual / 0.7) ** 2)
    ends = np.array([intercept, intercept + slope])
    if (np.count_nonzero(valid & (np.abs(residual) < 1.25)) < count * 0.45
            or abs(slope) > 0.2 * length or np.max(np.abs(ends)) > width + 0.5):
        return None
    return segment + ends[:, None] * normal


def _segments(work, edges, gray, step, sensitivity, contrast):
    import cv2

    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw = detector.detect(work)[0]
    if raw is None:
        return np.empty((0, 2, 2))
    seeds = raw.reshape(-1, 2, 2)
    delta = seeds[:, 1] - seeds[:, 0]
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    minimum = max(10, max(work.shape) * (0.032 - 0.024 * sensitivity))
    ids = np.flatnonzero(lengths >= minimum)
    seeds = seeds[ids[np.argsort(-lengths[ids])[:1800]]]
    # LSD can follow faint texture: require Canny support along the actual span.
    band = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    samples = seeds[:, :1] + (seeds[:, 1:] - seeds[:, :1]) * np.linspace(0.05, 0.95, 24)[:, None]
    x, y = np.rint(samples).astype(int).transpose(2, 0, 1)
    support = band[y.clip(0, len(work) - 1), x.clip(0, work.shape[1] - 1)]
    seeds = seeds[np.count_nonzero(support, axis=1) >= 12]
    limit = int(300 + 600 * sensitivity)
    result = []
    for segment in (seeds[:limit] + 0.5) * step:
        fitted = _fit(gray, segment, max(2.5, 1.8 * max(step)), contrast)
        if fitted is not None:
            result.append(fitted)
    return np.asarray(result).reshape(-1, 2, 2)


def _directions(segments, size):
    """Suggest up to three dominant vanishing directions, including infinity.

    Vote by angular error at each segment's midpoint. A shared visible corner
    is not a useful VP hypothesis. Group numbers are not world axis labels.
    """
    groups = np.full(len(segments), -1, int)
    normalized = (segments - size * 0.5) / max(size)
    midpoint = normalized.mean(axis=1)
    delta = normalized[:, 1] - normalized[:, 0]
    length = np.hypot(delta[:, 0], delta[:, 1])
    normal = np.column_stack((-delta[:, 1], delta[:, 0])) / length[:, None]
    lines = np.column_stack((normal, -(midpoint * normal).sum(axis=1)))
    for group in range(3):
        ids = np.flatnonzero(groups < 0)
        if len(ids) < 2:
            break
        # Longest segments first. The pair budget keeps dense façades bounded.
        p, q = np.triu_indices(min(40, len(ids)), 1)
        vp = np.cross(lines[ids[p]], lines[ids[q]])
        x, y, z = vp.T[:, :, None]
        dx = x - z * midpoint[ids, 0]
        dy = y - z * midpoint[ids, 1]
        distance = np.hypot(dx, dy)
        miss = np.abs(dx * normal[ids, 0] + dy * normal[ids, 1])
        # Exclude near-contact intersections; allow real VPs within the image.
        active = (distance > np.abs(z) * length[ids] * 0.6 + 1e-8)
        loss = miss / np.maximum(distance, 1e-8)
        votes = active * np.maximum(0, 1 - (loss / 0.025) ** 2) * length[ids]
        scores = votes.sum(axis=1)
        rows = np.arange(len(p))
        scores[~(active[rows, p] & active[rows, q])] = 0
        best = scores.argmax()
        if scores[best] == 0:
            break
        groups[ids[votes[best] > 0]] = group
    return groups.tolist()


def _corners(work, gray, step, sensitivity, edges):
    import cv2

    # Relative corner quality alone promotes noise in nearly uniform images.
    mask = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    features = cv2.goodFeaturesToTrack(work, int(500 + 2000 * sensitivity),
                                      0.045 - 0.042 * sensitivity, 5, mask=mask, blockSize=5)
    if features is None:
        return np.empty((0, 2))
    seeds = (features.reshape(-1, 2) + 0.5) * step
    window = min(10, max(3, ceil(2 * max(step))))
    points = (seeds - 0.5).astype(np.float32)
    cv2.cornerSubPix(gray, points, (window, window), (-1, -1),
                     (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, 0.01))
    points += 0.5
    return points[np.max(np.abs(points - seeds), axis=1) <= window]


def _junctions(segments, size, tolerance):
    """Intersect only finite extents, allowing for LSD's tiny endpoint gaps."""
    start = segments[:, 0]
    delta = segments[:, 1] - start
    length = np.hypot(delta[:, 0], delta[:, 1])
    u = delta / length[:, None]
    low, high = segments.min(axis=1) - tolerance, segments.max(axis=1) + tolerance
    # Reject disjoint boxes before computing pair coordinates.
    overlap = (low[:, None, 0] <= high[:, 0]) & (low[:, None, 1] <= high[:, 1])
    i, j = np.nonzero(np.triu(overlap & overlap.T, 1))
    det = u[i, 0] * u[j, 1] - u[i, 1] * u[j, 0]
    good = np.abs(det) > 0.23
    i, j, det = i[good], j[good], det[good]
    x, y = (start[j] - start[i]).T
    s = (x * u[j, 1] - y * u[j, 0]) / det
    t = (x * u[i, 1] - y * u[i, 0]) / det
    points = start[i] + s[:, None] * u[i]
    visible = ((s >= -tolerance) & (s <= length[i] + tolerance)
               & (t >= -tolerance) & (t <= length[j] + tolerance)
               & (points >= 0).all(axis=1) & (points <= size).all(axis=1))
    # Close small endpoint gaps for click-to-select and build a sparse graph
    # of adjacent edges. Faraway guide crossings never enter it.
    ends = np.full((len(segments), 2), tolerance)
    graph = [{} for _ in segments]
    for k in np.flatnonzero(visible):
        for a, b, along in ((i[k], j[k], s[k]), (j[k], i[k], t[k])):
            graph[a][b] = points[k]
            side = int(along > length[a] / 2)
            gap = abs(along - side * length[a])
            if gap < ends[a, side]:
                ends[a, side] = gap
                segments[a, side] = points[k]
    return points[visible], i[visible], graph


def _quads(graph, segments, step):
    """Closed convex four-edge cycles, not guesses from infinite extensions."""
    import cv2

    # Bound branching for grids: prefer junctions close to the segment ends.
    adjacent = []
    for segment, neighbors in zip(segments, graph):
        def gap(j):
            return ((segment - neighbors[j]) ** 2).sum(axis=1).min()
        adjacent.append(sorted(neighbors, key=gap)[:6] if len(neighbors) > 6 else list(neighbors))
    result = []
    for a, neighbors in enumerate(adjacent):
        for b in neighbors:
            if b <= a:
                continue
            for c in adjacent[b]:
                if c <= a:
                    continue
                for d in adjacent[c]:
                    if d <= b or a not in graph[d]:
                        continue
                    quad = np.float32([graph[a][b], graph[b][c], graph[c][d], graph[d][a]])
                    if not cv2.isContourConvex(quad):
                        continue
                    area = cv2.contourArea(quad)
                    if area < (16 * step) ** 2:
                        continue
                    edges = np.roll(quad, -1, axis=0) - quad
                    length = np.hypot(edges[:, 0], edges[:, 1])
                    if length.min() < 10 * step or area < 7 * step * length.max():
                        continue
                    unit = edges / length[:, None]
                    if np.max((unit[:2] * unit[2:]).sum(axis=1)) > -0.5:
                        continue
                    result.append((area, tuple(map(_point, quad))))
    result.sort(key=lambda item: -item[0])
    return tuple(quad for _, quad in result[:128])


def detect(gray, sensitivity):
    """Detect architecture on a bounded pyramid level, then fit at full size."""
    import cv2

    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError('Expected a nonempty uint8 grayscale image.')
    sensitivity = min(1.0, max(0.0, sensitivity))
    size = np.array(gray.shape[::-1])
    if min(size) < 12:
        raise ValueError('Image is too small for edge analysis.')
    work = gray
    if max(size) > _MAX_SIDE:
        dims = np.maximum(12, np.rint(size * (_MAX_SIDE / max(size))).astype(int))
        work = cv2.resize(gray, tuple(dims), interpolation=cv2.INTER_AREA)
    step = size / work.shape[::-1]
    threshold = 115 - 95 * sensitivity
    contrast = threshold * 0.15
    edges = cv2.Canny(cv2.GaussianBlur(work, (5, 5), 0.8), threshold * 0.4, threshold,
                      L2gradient=True)
    segments = _segments(work, edges, gray, step, sensitivity, contrast)
    corners = _corners(work, gray, step, sensitivity, edges)
    np.clip(segments, 0, size, out=segments)
    junctions, indices, graph = _junctions(segments, size, 4 * max(step))
    groups = _directions(segments, size)
    quads = _quads(graph, segments, max(step))
    return Analysis(gray, edges, segments, groups, corners, junctions, indices, quads, threshold)


class Analysis:
    """Cached image features. All picking distances and radii are screen pixels."""

    def __init__(self, gray, edges, segments, groups, corners, junctions, indices, quads, threshold):
        self._gray = gray
        self._edges = edges
        self._step = np.asarray(gray.shape[::-1]) / edges.shape[::-1]
        self._threshold = threshold
        self._starts = segments[:, 0]
        self._delta = segments[:, 1] - self._starts
        self._corners = corners
        self._junctions = junctions
        self._indices = indices
        self.lines = tuple((_point(a), _point(b), group) for (a, b), group in zip(segments, groups))
        self.corners = tuple(map(_point, corners))
        self.quads = quads

    def _near(self, pixel, scale, radius):
        vec = self._delta * scale
        rel = (pixel - self._starts) * scale
        t = ((rel * vec).sum(axis=1) / (vec * vec).sum(axis=1)).clip(0, 1)
        distance = np.hypot(*(rel - vec * t[:, None]).T)
        ids = np.flatnonzero(distance <= radius)
        return ids[distance[ids].argsort()], t, distance

    def near_lines(self, pixel, scale, radius):
        return self._near(pixel, scale, radius)[0].tolist()

    def _edge(self, pixel, scale, radius):
        """Find local detail absent from LSD (curves, short edges or trim)."""
        import cv2

        centre = np.asarray(pixel) - 0.5
        extent = np.ceil(radius / np.asarray(scale)) + 3
        seed = centre
        if max(extent) > 96:
            # At wide zooms search the cached pyramid first, then refine the
            # nearest response without running source-size Canny on every move.
            x, y = np.maximum(0, np.floor((centre - extent) / self._step)).astype(int)
            u, v = np.ceil((centre + extent + 1) / self._step).astype(int)
            rows, cols = np.nonzero(self._edges[y:v, x:u])
            if len(cols):
                xs = (cols + x + 0.5) * self._step[0]
                ys = (rows + y + 0.5) * self._step[1]
                best = np.hypot((xs - pixel[0]) * scale[0], (ys - pixel[1]) * scale[1]).argmin()
                seed = np.array([xs[best], ys[best]]) - 0.5
            extent = np.minimum(extent, 96)
        x, y = np.maximum(0, np.floor(seed - extent)).astype(int)
        u, v = np.ceil(seed + extent + 1).astype(int)
        patch = self._gray[y:v, x:u]
        if min(patch.shape) < 5:
            return None
        smooth = cv2.GaussianBlur(patch, (5, 5), 0.8)
        edges = cv2.Canny(smooth, self._threshold * 0.4, self._threshold, L2gradient=True)
        ys, xs = np.nonzero(edges[2:-2, 2:-2])
        if not len(xs):
            return None
        xs += 2
        ys += 2
        dist = np.hypot((xs + x - centre[0]) * scale[0], (ys + y - centre[1]) * scale[1])
        best = dist.argmin()
        i, j = xs[best], ys[best]
        # Interpolate across the normal to centre the Canny response.
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        mag = cv2.magnitude(gx, gy)
        normal = np.array([gx[j, i], gy[j, i]]) / mag[j, i]
        left, right = (cv2.getRectSubPix(mag, (1, 1), _point((i, j) + sign * normal))[0, 0]
                       for sign in (-1, 1))
        shift = (right - left) / max(2 * (2 * mag[j, i] - left - right), 1e-6)
        result = np.array([i + x + 0.5, j + y + 0.5]) + np.clip(shift, -0.5, 0.5) * normal
        # Avoid quantizing motion parallel to the local edge at high zoom.
        tangent = np.array([-normal[1], normal[0]])
        direction = tangent * scale
        along = ((pixel - result) * scale) @ direction / (direction @ direction)
        result += np.clip(along, -0.75, 0.75) * tangent
        distance = hypot(*((result - pixel) * scale))
        if distance <= radius:
            return distance, _point(result)
        return None

    def candidates(self, pixel, scale, radius):
        ranked = []
        # Prefer two long fitted edges over a slightly different estimate
        # of the same corner from a small local window, even when zoomed in.
        for kind, points, bias in (('INTERSECTION', self._junctions, 0.0),
                                   ('CORNER', self._corners, 0.2)):
            distances = np.hypot(*((points - pixel) * scale).T)
            for i in np.flatnonzero(distances <= radius):
                index = int(self._indices[i]) if kind == 'INTERSECTION' else -1
                ranked.append((distances[i] + bias * radius, kind, _point(points[i]), index))
        ids, t, distance = self._near(pixel, scale, radius)
        for i in ids:
            point = self._starts[i] + self._delta[i] * t[i]
            ranked.append((distance[i] + 0.6 * radius, 'EDGE', _point(point), int(i)))
        edge = self._edge(pixel, scale, radius)
        if edge is not None and (not len(ids) or edge[0] + 1 < distance[ids[0]]):
            ranked.append((edge[0] + 0.6 * radius, 'EDGE', edge[1], -1))
        ranked.sort(key=lambda item: item[0])
        return [(kind, point, index) for _, kind, point, index in ranked]

    def magnetic(self, a, b, scale, radius):
        """Fit a whole stroke without moving either end beyond the pick radius."""
        segment = np.asarray([a, b], dtype=float)
        dx, dy = segment[1] - segment[0]
        length = hypot(dx, dy)
        if length < 6 or radius <= 0:
            return a, b
        width = radius * hypot(dy / scale[0], dx / scale[1]) / length
        fitted = _fit(self._gray, segment, min(max(self._gray.shape), max(1.5, width)),
                      self._threshold * 0.15, magnetic=True)
        if fitted is None:
            return a, b
        # Project in screen space, including for non-square image pixels.
        line = (fitted[1] - fitted[0]) * scale
        rel = (segment - fitted[0]) * scale
        t = (rel @ line) / (line @ line)
        corrected = fitted[0] + t[:, None] * (fitted[1] - fitted[0])
        corrected = np.clip(corrected, 0, self._gray.shape[::-1])
        if np.max(np.hypot(*((corrected - segment) * scale).T)) > radius:
            return a, b
        return _point(corrected[0]), _point(corrected[1])
