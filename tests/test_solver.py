# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent perspective fixtures; no Blender state is mutated."""

import numpy as np


_SIZE = (2400, 1600)
_CENTRE = (1200, 800)
_FOCAL = 1640.0
_O, _X, _Y, _Z = (0, 0, 0), (4, 0, 0), (0, 2, 0), (0, 0, 3)


def _photo(pp=_CENTRE, focal=_FOCAL):
    forward = np.array((0.48, 0.8, -0.36))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    s, c = np.sin(0.08), np.cos(0.08)
    roll = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
    rotation = roll @ np.array([right, np.cross(forward, right), forward])
    translation = (0.15, 0.9, 12.0)

    def project(point):
        x, y, z = rotation @ point + translation
        return pp[0] + focal * x / z, pp[1] + focal * y / z

    return project, rotation, -rotation.T @ translation


def _guides(project, noise=0):
    rng = np.random.default_rng(123)
    lines = []
    for axis in range(3):
        for i in range(10):
            start = rng.uniform((-3, -3, -0.8), (3, 3, 3.0))
            start[axis] = (-3, -2.5, -0.8)[axis]
            end = start.copy()
            end[axis] += (5.8, 5, 3.8)[axis] * (0.3 if i % 3 == 0 else 1)
            a, b = np.array([project(start), project(end)]) + rng.normal(0, noise, (2, 2))
            if i % 2:
                a, b = b, a
            lines.append((tuple(a), tuple(b), axis))
    return tuple(lines)


def _calibration(solver):
    pp = (1260, 755)
    project, rotation, _ = _photo(pp)
    lines = list(_guides(project, 0.4))
    bad = {3: ((167, 305), (1542, 1378), 0), 14: ((280, 290), (1832, 10), 1),
           27: ((320, 630), (1980, 539), 2)}
    for index, line in bad.items():
        lines[index] = line
    cam = solver.calibrate(lines, _SIZE)
    assert cam.outliers == tuple(i in bad for i in range(len(lines)))
    assert cam.residual < 0.5 and min(cam.errors[i] for i in bad) > 50
    assert abs(cam.f / _FOCAL - 1) < 0.02
    np.testing.assert_allclose(cam.pp, pp, atol=30)
    np.testing.assert_allclose(cam.R, rotation, atol=0.015)
    np.testing.assert_allclose(cam.R.T @ cam.R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(cam.R), 1, atol=1e-12)

    project, _, _ = _photo()
    noisy = _guides(project, 0.55)
    initial = solver.calibrate(noisy, _SIZE, centered=True, optimize=False)
    fitted = solver.calibrate(noisy, _SIZE, centered=True)
    np.testing.assert_array_equal(fitted.pp, _CENTRE)
    assert np.linalg.norm(fitted.errors) < np.linalg.norm(initial.errors)
    fixed = solver.calibrate(noisy, _SIZE, focal_px=_FOCAL, centered=True)
    assert fixed.f == _FOCAL and fixed.residual < 0.6
    np.testing.assert_array_equal(fixed.pp, _CENTRE)

    parallel = (((100, 100), (1000, 100), 0), ((100, 600), (1000, 600), 0),
                ((900, 100), (900, 700), 2), ((500, 100), (500, 700), 2))
    with np.testing.assert_raises_regex(ValueError, 'converging'):
        solver.calibrate(parallel, _SIZE)
    manual = solver.calibrate(parallel, _SIZE, focal_px=_FOCAL)
    np.testing.assert_allclose(manual.R[:, 2], (0, -1, 0), atol=1e-12)
    with np.testing.assert_raises_regex(ValueError, 'separated'):
        solver.calibrate((parallel[0], parallel[0], *parallel[2:]), _SIZE, focal_px=_FOCAL)
    with np.testing.assert_raises_regex(ValueError, 'zero length'):
        solver.calibrate(noisy + (((20, 50), (20, 50), 0),), _SIZE)


def _network(solver, Hit):
    project, _, centre = _photo()
    cam = solver.calibrate(_guides(project), _SIZE)
    o, x, y, z, xy = map(project, (_O, _X, _Y, _Z, (4, 2, 0)))
    t, top = project((2, 0, 0)), project((2, 0, 1.5))
    lines = ((o, x, 0), (o, y, 1), (o, z, 2), (x, xy, 1), (y, xy, 0), (t, top, 2),
             (project((1, 1, 2.3)), project((2.4, 1, 2.3)), 0))
    origin = Hit(o, 0, 1)
    known = (8, 2, 0, 0, 0, 0, 0)
    # The conflicting 8 and 2 imply a common least-squares scale of 1.8.
    fit = solver.reconstruct(lines, known, cam, origin)
    np.testing.assert_allclose(fit.lengths[:3], (7.2, 3.6, 5.4), atol=1e-9)
    master = solver.reconstruct(lines, known, cam, origin, master=0)
    np.testing.assert_allclose(master.lengths[:6], (8, 4, 6, 4, 8, 3), atol=1e-9)
    locked = solver.reconstruct(lines, known, cam, origin, master=0, origin_depth=12.0)
    np.testing.assert_allclose(locked.centre, centre, atol=1e-9)
    np.testing.assert_allclose(locked.lengths[:6], (4, 2, 3, 2, 4, 1.5), atol=1e-9)
    np.testing.assert_allclose(locked.world_point(5, top), (2, 0, 1.5), atol=1e-9)
    assert not locked.metric[-1] and locked.world_point(6, lines[-1][0]) is None
    box = solver.reconstruct(lines, (0,) * len(lines), cam, origin, origin_depth=12)
    np.testing.assert_allclose(box.lengths, locked.lengths, atol=1e-9)
    loose = solver.reconstruct(lines, (0,) * len(lines), cam, origin)
    assert not loose.metric.any() and loose.world_point(6, lines[-1][0]) is None
    np.testing.assert_allclose(loose.point(0, o)[2], 10)

    # A noisy closing corner must not leave a 3D crack hidden in camera view.
    corner = (xy[0] + 2, xy[1] - 1.5)
    noisy = (*lines[:3], (x, corner, 1), (y, corner, 0), *lines[5:])
    model = solver.reconstruct(noisy, known, cam, origin, master=0)
    for i, j, pixel in ((0, 1, o), (0, 3, x), (1, 4, y), (3, 4, corner), (0, 5, t)):
        point = model.world_point(i, pixel)
        np.testing.assert_allclose(point, model.world_point(j, pixel), atol=1e-10)
        ray = cam.R @ (point - model.centre)
        np.testing.assert_allclose(cam.pp + cam.f * ray[:2] / ray[2], pixel, atol=1e-9)
    np.testing.assert_allclose(model.lengths[0], 8, atol=1e-10)


def _dimension_refinement(solver, Hit):
    project, _, _ = _photo()
    shifted, _, _ = _photo(focal=_FOCAL * 1.03)
    # The calibration subset suggests a slightly wrong lens. The measured
    # construction guides are held out of the optical residual.
    guides = _guides(shifted)[1::4]
    camera = solver.calibrate(guides, _SIZE, centered=True)
    dims = tuple((project(_O), project(p), i) for i, p in enumerate((_X, _Y, _Z)))
    lines = dims + guides
    known = (4, 2, 3) + (0,) * len(guides)
    origin = Hit(project(_O), 0, 1)
    indices = range(len(dims), len(lines))
    refined = solver.refine(camera, lines, known, origin, indices, focal_locked=False, centered=True)
    np.testing.assert_array_equal(refined.pp, _CENTRE)
    assert len(refined.errors) == len(guides) and not any(refined.outliers)

    def error(cam):
        lengths = solver.reconstruct(lines, known, cam, origin).lengths[:3]
        return np.linalg.norm(lengths / known[:3] - 1)

    assert error(refined) < error(camera)
    locked = solver.refine(camera, lines, known, origin, indices, focal_locked=True, centered=True)
    assert locked.f == camera.f
    detached = (project((1, 1, 2.3)), project((2.4, 1, 2.3)), 0)
    unrelated = (dims[0], detached)
    assert solver.refine(camera, unrelated, (4, 1.4), None, (),
                         focal_locked=False, centered=True) is camera


def run(addon):
    _calibration(addon.solver)
    _network(addon.solver, addon.picking.Hit)
    _dimension_refinement(addon.solver, addon.picking.Hit)
    print('PASS robust camera, fixed intrinsics, closed depth graph, hard scale and measured refinement')
