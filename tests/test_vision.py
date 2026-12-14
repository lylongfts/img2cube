# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic images with known pixel boundaries, independent of the solver."""

from math import dist

import numpy as np


def check_rectangle(vision):
    gray = np.full((360, 600), 20, np.uint8)
    gray[60:300, 100:500] = 224
    photo = vision.detect(gray, 0.5)
    expected = ((100, 60), (500, 60), (500, 300), (100, 300))
    for p in expected:
        assert min(dist(p, c) for c in photo.corners) < 0.35
        kind, q, index = photo.candidates(p, (1, 1), 8)[0]
        assert kind == 'INTERSECTION' and index >= 0 and dist(q, p) < 0.1
    assert any(all(min(dist(p, q) for q in quad) < 0.1 for p in expected)
               for quad in photo.quads)
    for sx, sy in ((0.125, 0.125), (1.0, 1.0), (8.0, 8.0), (2.0, 0.5)):
        near = (300, 60 + 7 / sy)
        far = (300, 60 + 9 / sy)
        index = photo.near_lines(near, (sx, sy), 8)[0]
        kind, q, line = photo.candidates(near, (sx, sy), 8)[0]
        assert kind == 'EDGE' and index == line and dist(q, (300, 60)) < 0.1
        assert not photo.near_lines(far, (sx, sy), 8)
        assert not photo.candidates(far, (sx, sy), 8)
        first = photo.candidates((100 + 2 / sx, 60 + 2 / sy), (sx, sy), 8)[0]
        assert first[0] == 'INTERSECTION' and dist(first[1], (100, 60)) < 0.1
    # The closest response sample is not always a local gradient maximum.
    a, b = photo.magnetic((120, 65.6), (480, 65.6), (1, 1), 8)
    np.testing.assert_allclose((a, b), ((120, 60), (480, 60)), atol=0.06)
    outside = ((120, 70), (480, 70))
    assert photo.magnetic(*outside, (1, 1), 8) == outside


def check_perspective(vision):
    import cv2

    gray = np.zeros((360, 600), np.uint8)
    points = np.int32([[100, 60], [500, 120], [490, 290], [80, 310]])
    cv2.fillConvexPoly(gray, points, 220, lineType=cv2.LINE_AA)
    photo = vision.detect(gray, 0.5)
    directions = []
    for p, q in zip(points, np.roll(points, -1, axis=0)):
        i = photo.near_lines((p + q) / 2, (1, 1), 3)[0]
        directions.append(photo.lines[i][2])
    assert -1 not in directions and directions[0] != directions[1]
    assert directions[:2] == directions[2:]
    # A cyclic quad follows the four walls; no diagonal may close the loop.
    quad = photo.quads[0]
    for p, q in zip(quad, quad[1:] + quad[:1]):
        assert photo.near_lines(np.mean((p, q), axis=0), (1, 1), 1)

    # Angular clustering alone would split this fan. All rays share one VP.
    gray.fill(0)
    for y in (30, 110, 190, 270, 350):
        cv2.line(gray, (20, y), (570, round(180 + (y - 180) * 0.4)), 220, 3, cv2.LINE_AA)
    fan = vision.detect(gray, 0.5)
    groups = {group for a, b, group in fan.lines if dist(a, b) > 500}
    assert len(groups) == 1 and -1 not in groups


def check_visibility(vision):
    gray = np.zeros((320, 520), np.uint8)
    gray[80:85, 20:270] = 200
    gray[165:300, 380:385] = 200
    separated = vision.detect(gray, 0.5)
    assert separated.near_lines((180, 80), (1, 1), 3)
    assert separated.near_lines((380, 200), (1, 1), 3)
    assert not separated.candidates((380, 80), (1, 1), 15)
    assert not separated.quads
    # Extend the actual pixels, not the guides, to produce a visible junction.
    gray[80:85, 270:490] = 200
    gray[20:165, 380:385] = 200
    crossed = vision.detect(gray, 0.5)
    hit = crossed.candidates((380, 80), (1, 1), 8)[0]
    assert hit[0] == 'INTERSECTION' and dist(hit[1], (380, 80)) < 0.15


def check_full_resolution(vision):
    # Exercise the 8K reduction ratio with a narrow strip. A textured occluder
    # splits the long edge, so no individual detected segment spans the drag.
    gray = np.full((256, 8192), 30, np.uint8)
    gray[73:201, 165:7970] = 180
    gray[:, 2400:3800] = np.random.default_rng(511).integers(0, 255, (256, 1400), np.uint8)
    photo = vision.detect(gray, 0.6)
    edge = photo.candidates((1710, 73), (8, 8), 6)[0]
    assert edge[0] == 'EDGE' and abs(edge[1][1] - 73) < 0.1
    a, b = photo.magnetic((7800, 69), (180, 79), (0.25, 0.125), 8)
    assert a[0] > b[0] and abs(a[1] - 73) < 0.18 and abs(b[1] - 73) < 0.18
    # Detail much too short to be a global line must still be pickable.
    gray[130:146, 5040:5060] = 30
    detail = vision.detect(gray, 0.6)
    kind, p, idx = detail.candidates((5050, 131), (2, 2), 6)[0]
    assert kind == 'EDGE' and idx == -1 and abs(p[1] - 130) < 0.25
    assert dist(p, (5050, 130)) < 0.25
    # A small detail should also be reachable from outside a fine crop.
    hits = detail.candidates((5170, 138), (0.05, 0.2), 7)
    assert any(kind == 'EDGE' and dist(p, (5060, 138)) < 1 for kind, p, _ in hits)


def check_blank(vision):
    photo = vision.detect(np.full((180, 320), 127, np.uint8), 1.0)
    assert not photo.lines and not photo.corners and not photo.quads
    assert not photo.candidates((160, 90), (1, 1), 10)
    segment = ((10, 40), (290, 120))
    assert photo.magnetic(*segment, (1, 1), 10) == segment
    noise = np.random.default_rng(51).integers(124, 130, (160, 240), np.uint8)
    low_contrast = vision.detect(noise, 0.4)
    assert not low_contrast.corners


def check_image(vision):
    import bpy

    image = bpy.data.images.new('Analysis fixture', width=240, height=160, float_buffer=True)
    try:
        pixels = np.ones((160, 240, 4), np.float32)
        pixels[:35, :, :3] = 0
        image.pixels.foreach_set(pixels.ravel())
        photo = vision.analyze(image, 0.5)
        assert vision.get(image) is photo
        assert photo.near_lines((130, 125), (1, 1), 1)
        assert not photo.near_lines((130, 35), (1, 1), 1)
        after = np.empty(pixels.size, np.float32)
        image.pixels.foreach_get(after)
        np.testing.assert_array_equal(pixels.ravel(), after)
        image.scale(120, 80)
        assert vision.get(image) is None
    finally:
        vision.clear()
        bpy.data.images.remove(image)


def run(addon):
    for check in (check_rectangle, check_perspective, check_visibility, check_full_resolution,
                  check_blank, check_image):
        check(addon.vision)
    print('PASS image geometry, perspective groups, local edges, magnetic fit and Blender pixels')
