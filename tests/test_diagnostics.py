# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent VP fixtures: each pair has centred dot product -1000**2."""

from importlib import import_module

import numpy as np


_SIZE = (1200, 800)
_VP = ((2600, 400), (100, -600), (100, 1650))


def _line(axis, mid, target=None):
    d = np.subtract(_VP[axis] if target is None else target, mid)
    d = 120 * d / np.linalg.norm(d)
    return tuple(mid - d), tuple(mid + d), axis


def _guides(axis):
    return tuple(_line(axis, p) for p in ((300, 200), (810, 310), (440, 560), (985, 630)))


def _failure(d, solver):
    # Both VP families are internally exact, but their dot product has the
    # wrong sign. Nothing distinguishes one bad member in a minimal set.
    lines = _guides(0)[:2] + tuple(_line(1, p, (1500, 1250)) for p in ((370, 250), (930, 400)))
    report = d.analyze(lines, _SIZE)
    assert report.camera is None and set(report.findings) == set(range(4))
    assert all(f.axis == -1 and f.error == -1 for f in report.findings.values())

    # Each of the three possible X pairs with Y makes a valid centred camera.
    lines = (_line(0, (350, 180)), _line(0, (350, 660)), ((120, 270), (580, 270), 0),
             *_guides(1)[:2])
    report = d.analyze(lines, _SIZE)
    assert report.camera is None and set(report.findings) == {0, 1, 2}
    assert all(f.error == -1 for f in report.findings.values())
    tied = d.analyze(lines, _SIZE, auto_exclude=True)
    assert not tied.excluded and set(tied.findings) == {0, 1, 2}
    previous = solver.calibrate(lines[:2] + lines[3:], _SIZE)
    supported = d.analyze(lines, _SIZE, previous=previous, auto_exclude=True)
    assert not supported.findings and set(supported.excluded) == {2}
    np.testing.assert_allclose(supported.camera.R, previous.R, atol=1e-8)

    xy = _guides(0) + _guides(1)
    lens = d.analyze(xy, _SIZE, focal_px=400.)
    assert lens.camera is None and 'lens' in lens.message.lower()
    assert all(f.axis == -1 for f in lens.findings.values())
    locked = d.analyze(xy, _SIZE, focal_px=400., auto_exclude=True)
    assert not locked.excluded and locked.findings and 'lens' in locked.message.lower()

    # A spurious third family produces an obtuse VP triangle. No prior pose
    # exists: recover using the independent axes and score both bad strokes.
    bad = tuple(_line(2, p, (1350, 200)) for p in ((250, 210), (700, 620)))
    with np.testing.assert_raises(ValueError):
        solver.calibrate(xy + bad, _SIZE)
    report = d.analyze(xy + bad, _SIZE)
    assert set(report.findings) == {8, 9}
    assert report.camera.outliers == (False,) * 8 + (True, True)
    np.testing.assert_allclose(report.camera.f, 1000., atol=1e-6)


def _directions(d, solver):
    # Relabelling Y as X removes the second solvable family altogether.
    x, y = _guides(0)[:3], _guides(1)[:2]
    short = x + (y[0], (*y[1][:2], 0))
    wrong = d.analyze(short, _SIZE, focal_px=1000.)
    assert set(wrong.findings) == {4} and wrong.findings[4].axis == 1
    assert wrong.camera.outliers == (False,) * 4 + (True,)

    good = _guides(0) + _guides(1) + _guides(2)
    z = _line(2, (790, 340))
    lines = good + ((z[0], z[1], 1), ((900, 170), (900, 630), 0), ((90, 750), (660, 750), 2))
    report = d.analyze(lines, _SIZE)
    assert set(report.findings) == {12, 13, 14}
    assert report.findings[12].axis == 2 and report.findings[13].axis == -1
    assert all(f.error > 30 for f in report.findings.values())
    assert report.camera.outliers == (False,) * 12 + (True,) * 3
    np.testing.assert_allclose(report.camera.f, 1000., atol=1e-6)

    # A second Z unlocks image shift and can fit exactly despite being wrong.
    old = good[:9]
    previous = solver.calibrate(old, _SIZE)
    lines = old + (_line(2, (860, 570), (-50, 2737.5)),)
    overfit = solver.calibrate(lines, _SIZE)
    assert max(overfit.errors) < 1e-6 and np.linalg.norm(overfit.pp - previous.pp) > 50
    result = d.analyze(lines, _SIZE, previous=previous)
    assert set(result.findings) == {9} and result.findings[9].error > 15
    assert result.camera.outliers == (False,) * 9 + (True,)
    np.testing.assert_allclose(result.camera.R, previous.R)
    assert previous.outliers == (False,) * 9
    assert not d.analyze(good, _SIZE, previous=previous).findings

    # The bad edit itself removes one of the two witnesses to its axis.
    small = x[:2] + y
    prior = solver.calibrate(small, _SIZE)
    changed = small[:3] + (((90, 750), (660, 750), 1),)
    edited = d.analyze(changed, _SIZE, previous=prior)
    assert set(edited.findings) == {3}
    np.testing.assert_allclose(edited.camera.R, prior.R)
    edited = d.analyze(changed, _SIZE, previous=prior, auto_exclude=True)
    assert not edited.excluded and set(edited.findings) == {3}
    protected = d.analyze(lines, _SIZE, previous=previous, auto_exclude=True)
    assert not protected.excluded and set(protected.findings) == {9}
    np.testing.assert_allclose(protected.camera.R, previous.R)


def _automatic(d, solver):
    x, y, z = map(_guides, range(3))
    bad = ((900, 170), (900, 630), 0)
    other = ((100, 170), (100, 630), 0)
    lines = (bad, *x[:3], *y[:2])
    report = d.analyze(lines, _SIZE, auto_exclude=True)
    assert not report.message and not report.findings and set(report.excluded) == {0}
    assert len(report.camera.errors) == 5 and max(report.camera.errors) < 1e-6
    np.testing.assert_allclose(report.excluded[0].error, 230., atol=1e-6)
    np.testing.assert_allclose(report.camera.f, 1000., atol=1e-6)
    strict = d.analyze(lines, _SIZE, auto_exclude=False)
    assert not strict.excluded and set(strict.findings) == {0}

    # Two competing pairs do not constitute a majority even with an old pose.
    split = (bad, other, *x[:2], *y)
    tied = d.analyze(split, _SIZE, previous=report.camera, auto_exclude=True)
    assert not tied.excluded and set(tied.findings) == {0, 1}
    # A third vote can be corroborated by its independent Y direction.
    mislabeled = (*_line(1, (700, 370))[:2], 0)
    supported = d.analyze((*x[:2], mislabeled, *y), _SIZE, auto_exclude=True)
    assert set(supported.excluded) == {2} and supported.excluded[2].axis == 1

    # Reject several gross directions at once, without coupling their scales.
    wrong_y = (*_line(2, (790, 340))[:2], 1)
    lines = (*x, bad, *y, wrong_y, other, *z)
    report = d.analyze(lines, _SIZE, auto_exclude=True)
    assert not report.findings and set(report.excluded) == {4, 9, 10}
    assert report.excluded[9].axis == 2
    np.testing.assert_allclose(report.camera.pp, (600, 400), atol=1e-6)
    np.testing.assert_allclose(report.camera.f, 1000., atol=1e-6)

    # A VP at infinity uses the same endpoint-pixel error, not VP distance.
    parallel = tuple(((120, h), (550, h), 0) for h in (100, 240, 470))
    vertical = tuple(((w, 100), (w, 700), 2) for w in (180, 810))
    lines = (*parallel, ((300, 150), (510, 330), 0), *vertical)
    locked = d.analyze(lines, _SIZE, auto_exclude=True, focal_px=1000., centered=True)
    assert not locked.findings and set(locked.excluded) == {3}
    assert locked.camera.f == 1000.
    np.testing.assert_array_equal(locked.camera.pp, (600, 400))
    np.testing.assert_allclose(locked.excluded[3].error, 90., atol=1e-7)
    impossible = d.analyze(lines, _SIZE, auto_exclude=True)
    assert impossible.findings and not impossible.excluded

    # Exercise bounded pair sampling beyond the exhaustive small-set path.
    rng = np.random.default_rng(18)
    noisy = []
    for mid in rng.uniform((150, 140), (1050, 660), (22, 2)):
        a, b = np.asarray(_line(0, mid)[:2]) + rng.normal(0, .35, (2, 2))
        noisy.append((tuple(a), tuple(b), 0))
    noisy[2], noisy[17] = bad, other
    lines = (*noisy, *y)
    first = d.analyze(lines, _SIZE, auto_exclude=True)
    second = d.analyze(lines, _SIZE, auto_exclude=True)
    assert set(first.excluded) == {2, 17} and first.excluded == second.excluded
    assert first.camera.residual < .5 and abs(first.camera.f / 1000. - 1) < .03
    np.testing.assert_allclose(first.camera.R, second.camera.R)


def _corrections(d, solver):
    camera = solver.calibrate(_guides(0) + _guides(1), _SIZE)
    stroke = ((120, 210), (480, 310), 0)
    a, b, _ = d.corrections(camera, (stroke,), (0,))[0]
    np.testing.assert_allclose(np.add(a, b), np.add(*stroke[:2]))
    np.testing.assert_allclose(np.linalg.norm(np.subtract(a, b)), np.linalg.norm(np.subtract(*stroke[:2])))
    np.testing.assert_allclose(np.linalg.det(np.subtract((a, b), _VP[0])), 0., atol=1e-7)

    parallel = (((120, 100), (550, 100), 0), ((120, 450), (550, 450), 0),
                ((800, 120), (800, 560), 2), ((190, 120), (190, 560), 2))
    camera = solver.calibrate(parallel, _SIZE, focal_px=1000.)
    corner = (359, 216)
    lines = (((110, 200), corner, 0), (corner, (340, 510), 2), (corner, (378, 232), 1))
    fix = d.corrections(camera, lines, (0, 1))
    assert fix[0][1] == fix[1][0] == fix[2][0]
    np.testing.assert_allclose(fix[1][0], (340, 200))
    assert (fix[0][0], fix[1][1], fix[2][1]) == (lines[0][0], lines[1][1], lines[2][1])

    # The pin overlaps the joint in the photo but belongs to another depth.
    independent = d.corrections(camera, lines, (0, 1), pinned=(2,), nodes=((5, 6), (6, 7), (8, 9)))
    assert set(independent) == {0, 1} and independent[0][1] == independent[1][0]
    np.testing.assert_allclose(independent[0][1], (340, 200))
    assert independent[0][0] == lines[0][0] and independent[1][1] == lines[1][1]

    anchored = d.corrections(camera, lines, (0, 1), pinned=(1,))
    assert set(anchored) == {0} and anchored[0][1] == corner
    np.testing.assert_allclose(anchored[0][0][1], corner[1])
    np.testing.assert_allclose(np.linalg.norm(np.subtract(*anchored[0][:2])),
                               np.linalg.norm(np.subtract(*lines[0][:2])))
    closed = lines + ((lines[0][0], (110, 120), 2),)
    assert not d.corrections(camera, closed, (0,), pinned=(1, 3))


def run(addon):
    diagnostics = import_module(addon.__name__ + '.diagnostics')
    _failure(diagnostics, addon.solver)
    _directions(diagnostics, addon.solver)
    _automatic(diagnostics, addon.solver)
    _corrections(diagnostics, addon.solver)
    print('PASS ambiguous guides, failed camera recovery, axis labels, prior pose and joint correction')
