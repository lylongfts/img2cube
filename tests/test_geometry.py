# SPDX-License-Identifier: GPL-3.0-or-later
"""Graph reconstruction from independently projected edges, without Blender state."""

import numpy as np


_PP = (900., 600.)
_F = 1270.
_C = np.array((-4., -7., 3.6))
_FORWARD = np.array((.48, .8, -.36))
_RIGHT = np.cross(_FORWARD, (0., 0., 1.))
_RIGHT /= np.linalg.norm(_RIGHT)
_R = np.array((_RIGHT, np.cross(_FORWARD, _RIGHT), _FORWARD))
_O = (0, 0, 0)
_XY = (0., 0., 1.)
_XZ = (0., 1., 0.)


def _pixel(point, focal=_F):
    x, y, z = _R @ (point - _C)
    return _PP[0] + focal * x / z, _PP[1] + focal * y / z


def _project(edges, focal=_F):
    return tuple((_pixel(a, focal), _pixel(b, focal), axis) for a, b, axis in edges)


def _world(model, edges):
    np.testing.assert_allclose(model.centre, _C, atol=1e-8)
    for i, (a, b, _) in enumerate(edges):
        assert model.metric[i], (i, model.issues)
        np.testing.assert_allclose(model.world_point(i, _pixel(a)), a, atol=1e-8)
        np.testing.assert_allclose(model.world_point(i, _pixel(b)), b, atol=1e-8)
        np.testing.assert_allclose(model.lengths[i], np.linalg.norm(np.subtract(a, b)), atol=1e-8)


def _planes(solver, camera, origin):
    # Neither face is closed. The second wall edge is on a different elevation;
    # the floor cannot be used as its plane, only their common edge can link it.
    edges = ((_O, (3, 0, 0), 0), ((4, 2, 0), (1, 2, 0), 0),
             ((2, 0, 1), (2, 0, 3), 2), ((5, 3, 3), (5, 3, 1.5), 2),
             ((5, 4, 1), (5, 2, 1), 1), ((1, 2, 1), (1.75, 2, 1), 0))
    lines = _project(edges)
    relations = (('PLANE', (0, 1), _XY), ('PLANE', (2, 0), _XZ),
                 ('DISTANCE', (0, 1), 2.), ('LEVEL', (2, 3), (1, 0)),
                 ('EQUAL', (2, 4), 0.), ('HEIGHT', (4, 5), 0.),
                 ('PARALLEL', (0, 1), 0.), ('PERPENDICULAR', (0, 2), 0.))
    model = solver.reconstruct(lines, (0,) * 6, camera, origin, constraints=relations, junctions=())
    assert not model.issues, model.issues
    _world(model, edges)
    # No implicit plane from a pair of parallel lines, even with a metric gap.
    gap = (('DISTANCE', (0, 1), 2.),)
    free = solver.reconstruct(lines[:2], (3., 0.), camera, origin, constraints=gap, junctions=())
    assert not free.metric[1] and free.point(1, lines[1][0]) is None and 1 in free.issues
    independent = solver.reconstruct(lines[:2], (3., 3.), camera, origin, constraints=gap, junctions=())
    assert not independent.issues
    _world(independent, edges[:2])
    disconnected = solver.reconstruct(lines, (0,) * 6, camera, None, constraints=relations[:2], junctions=())
    assert not disconnected.metric.any() and {0, 1, 2} <= disconnected.issues.keys()
    # A same-level endpoint on the camera horizon cannot transfer depth.
    on_horizon = _project(((_O, (0, 0, _C[2]), 2), ((1, 2, _C[2]), (1, 2, 0), 2)))
    ambiguous = solver.reconstruct(on_horizon, (_C[2], 0), camera, origin, junctions=(),
                                   constraints=(('LEVEL', (0, 1), (1, 0)),))
    assert 1 in ambiguous.issues and not ambiguous.metric[1]
    stored = solver.Camera(camera.pp, camera.f, _R.astype(np.float32).astype(float), 3, 0.)
    rounded = solver.reconstruct(lines, (0,) * 6, stored, origin, constraints=relations, junctions=())
    assert not rounded.issues and rounded.metric.all()
    np.testing.assert_allclose(rounded.world_point(5, lines[5][1]), edges[5][1], atol=1e-5)


def _occlusion(solver, camera, origin):
    edges = ((_O, (1, 0, 0), 0), ((4, 0, 0), (2, 0, 0), 0),
             ((5, 1, 0), (5, 4, 0), 1), ((5, 2, 0), (5, 2, 1.5), 2),
             ((5, 2, 1.5), (2, 2, 1.5), 0))
    lines = _project(edges)
    constraints = (('COLLINEAR', (0, 1), 0.), ('INTERSECTION', (1, 2), 0.))
    # T junction parameter is measured in the photo, not on the 3D edge.
    a, b = np.asarray(lines[2][:2])
    t = (_pixel(edges[3][0])[0] - a[0]) / (b[0] - a[0])
    joints = ((2, 3, t, 0.),)
    model = solver.reconstruct(lines, (1, 0, 0, 0, 0), camera, origin,
                               junctions=joints, constraints=constraints)
    _world(model, edges[:4])
    # Coincident pixels alone never imply a joint when explicit links are in use.
    assert not model.metric[4] and model.point(4, lines[4][0]) is None
    disabled = solver.reconstruct(lines, (1, 99, 0, 0, 0), camera, origin, master=1,
                                  constraints=constraints, junctions=joints, disabled=(1,))
    np.testing.assert_array_equal(disabled.metric, (True, False, False, False, False))
    assert not disabled.inverse_z[1:].any() and 1 not in disabled.issues
    bad = solver.reconstruct(lines, (1, 0, 0, 0, 0), camera, origin, junctions=(),
                             constraints=(('COLLINEAR', (0, 4), 0.), ('INTERSECTION', (0, 1), 0.)))
    assert {0, 1, 4} <= bad.issues.keys() and not bad.metric[1:].any()
    separated = solver.reconstruct(lines, (1, 0, 0, 0, 0), camera, origin,
                                   junctions=((0, 1, 1., 1.),))
    assert 1 in separated.issues and not separated.metric[1]


def _local(solver, camera, origin):
    edges = ((_O, (2, 0, 0), 0), ((1, 2, 0), (3, 3, 0), 1),
             ((2, 2.5, 1), (4, 3.5, 1), 0), ((3, 1, 2), (2, 2, 1), 2))
    lines = _project(edges)

    class Wall:
        def resolve(self, base):
            point = base.world_point(1, lines[1][0])
            assert point is not None
            return (1., -2., 0.), point

    class Slope:
        def resolve(self, base):
            point = base.world_point(2, lines[2][0])
            assert point is not None
            return (1., 0., -1.), point

    relations = (('PLANE', (0, 1), lambda cam: _XY),
                 ('PLANE', (1, 2), Wall()), ('PLANE', (3,), Slope()))
    model = solver.reconstruct(lines, (2., 0., 0., 0.), camera, origin,
                               constraints=relations, junctions=())
    assert not model.issues, model.issues
    _world(model, edges)

    def edge_on(cam):
        raise ValueError('Edge-on plane')

    bad = solver.reconstruct(lines, (2., 0., 0., 0.), camera, origin, junctions=(),
                             constraints=(('PLANE', (1, 2), edge_on),))
    assert 'Edge-on' in bad.issues[1] and not bad.metric[1:].any()


def _locks(solver, camera, origin):
    edges = ((_O, (3, 0, 0), 0), (_O, (0, 2, 0), 1))
    lines = _project(edges)
    links = ((0, 1, 0., 0.),)
    bad = solver.reconstruct(lines, (3., 6.), camera, origin, master=0, junctions=links,
                             constraints=(('EQUAL', (0, 1), 0.),))
    _world(bad, edges)
    assert {0, 1} <= bad.issues.keys()
    locked = solver.reconstruct(lines, (6., 0.), camera, origin, master=0, junctions=links,
                                origin_depth=-_FORWARD @ _C)
    _world(locked, edges)
    assert 0 in locked.issues


def _refinement(solver, origin):
    # The optical guides alone prefer a biased focal length. Two joined edges
    # (excluded from optical fitting) have equal 3D lengths but no dimensions.
    guides = _project((((-1, 0, 1), (4, 0, 1), 0), ((0, 3, 0), (4, 3, 0), 0),
                       ((0, -2, 1), (0, 3, 1), 1), ((4, -2, 0), (4, 3, 0), 1),
                       ((3, 0, 0), (3, 0, 3), 2), ((0, 4, 0), (0, 4, 3), 2)), _F * 1.025)
    camera = solver.calibrate(guides, (1800, 1200), centered=True)
    lines = _project(((_O, (3, 0, 0), 0), (_O, (0, 0, 3), 2))) + guides
    indices = range(2, len(lines))
    known = (0,) * len(lines)
    kwargs = dict(centered=True, junctions=((0, 1, 0., 0.),), constraints=(('EQUAL', (0, 1), 0.),))

    def error(cam):
        model = solver.reconstruct(lines, known, cam, origin, junctions=kwargs['junctions'])
        a, b = [np.linalg.norm(model.world_point(i, lines[i][1])) for i in (0, 1)]
        return abs(np.log(a / b))

    refined = solver.refine(camera, lines, known, origin, indices, focal_locked=False, **kwargs)
    assert error(refined) < error(camera)
    np.testing.assert_array_equal(refined.pp, _PP)
    fixed = solver.refine(camera, lines, known, origin, indices, focal_locked=True, **kwargs)
    assert fixed.f == camera.f
    off = solver.refine(camera, lines, known, origin, indices, focal_locked=False, disabled=(1,), **kwargs)
    assert off is camera


def run(addon):
    solver = addon.solver
    camera = solver.Camera(np.asarray(_PP), _F, _R, 3, 0.)
    origin = addon.picking.Hit(_pixel(_O), 0)
    _planes(solver, camera, origin)
    _occlusion(solver, camera, origin)
    _local(solver, camera, origin)
    _locks(solver, camera, origin)
    _refinement(solver, origin)
    print('PASS shared planes, local normals, hidden edges, explicit joints, scale and constraint refinement')
