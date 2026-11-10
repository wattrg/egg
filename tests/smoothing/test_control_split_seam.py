# Required Notice: Copyright (c) Shahzeb Imran and Egg contributors
#
# PolyForm Noncommercial License 2.0.0-pre.2
# https://github.com/bezmi/egg/blob/main/LICENSE.md
# Free to use and redistribute for personal and noncommercial purposes.
# See the license for details.
# For commercial licensing, contact s.imran@tuta.io

"""Control-point nets across a fluid/solid interface (split seams).

A seam between blocks of different domains stays C0 (watertight, shared
controls) but carries no C1 coupling, and when it rides a geometry entity it
is a sliding wall for both sides — the interface stays on its CAD and each
side clusters independently.
"""

import numpy as np
import pytest

from egg.geometry import Arc, Vector3
from egg.smoothing.control_topology import build_control_topology
from egg.topology.builder import TopologyBuilder

cpp = pytest.importorskip("egg._cpp.cpp_core")

FLUID_BL = dict(first_height=0.01, growth=1.2, n_layers=4, n_fixed=1)
SOLID_BL = dict(first_height=0.04, growth=1.1, n_layers=4, n_fixed=1)


def two_domain(solid=True, associate=True, res=(12, 10)):
    """Blocks L (x in [0,1]) and R (x in [1,2]) sharing a curved interface
    (an arc bulging to x ~ 1.06), R optionally a solid."""
    b = TopologyBuilder(d=2)
    for n, p in [
        ("sw", (0, 0)),
        ("s", (1, 0)),
        ("se", (2, 0)),
        ("nw", (0, 1)),
        ("n", (1, 1)),
        ("ne", (2, 1)),
    ]:
        b.add_corner(n, p)
    b.add_block("L", ("sw", "nw", "s", "n"), res)
    b.add_block("R", ("s", "n", "se", "ne"), res, domain="solid" if solid else "fluid")
    wall = Arc(p0=Vector3(1, 0), p1=Vector3(1, 1), centre=Vector3(-1, 0.5))
    if associate:
        b.associate("L", "east", wall)
        b.associate("R", "west", wall)
        b.set_boundary_layer(wall, blocks=("L",), **FLUID_BL)
        b.set_boundary_layer(wall, blocks=("R",), **SOLID_BL)
    topo = b.build()
    return topo, topo.initialize_grid(), wall


def test_cross_domain_seam_is_split_c0_wall():
    _topo, grid, wall = two_domain()
    ct = build_control_topology(grid, walls=True)
    (seam,) = ct.seams
    assert seam.split
    assert not seam.elim.any() and not seam.fan.any()
    faces = {(seam.a, seam.axis_a, seam.side_a), (seam.b, seam.axis_b, seam.side_b)}
    assert ct.wall_seam_faces == faces
    assert all(ct.wall_faces[f] is wall for f in faces)
    # Interior interface controls slide on the arc (shared roots, one entity).
    assert any(ent is wall for ent in ct.root_entity.values())


def test_same_domain_seam_keeps_c1():
    _topo, grid, _wall = two_domain(solid=False)
    ct = build_control_topology(grid, walls=True)
    (seam,) = ct.seams
    assert not seam.split and seam.elim.all()
    assert ct.wall_seam_faces == set()


def test_unassociated_cross_domain_seam_is_split_but_not_wall():
    _topo, grid, _wall = two_domain(associate=False)
    ct = build_control_topology(grid, walls=True)
    (seam,) = ct.seams
    assert seam.split and not seam.elim.any()
    assert ct.wall_seam_faces == set()


def test_control_smoother_keeps_interface_on_cad_and_clusters_per_side():
    from egg.enums import TmopMetric
    from egg.pipeline import (
        ControlPointSmoother,
        JacobiSmoother,
        Presmooth,
        generate_steps,
    )
    from egg.smoothing.respace import _wall_columns

    topo, grid, wall = two_domain()
    stages = [
        Presmooth(
            smoother=JacobiSmoother(
                sweeps=50,
                chunk=50,
                metric=TmopMetric.SHAPE_SIZE,
                cluster_boundary_layers=False,
            )
        ),
        ControlPointSmoother(max_outer=30, chunk=30, cluster_boundary_layers=True),
    ]
    steps = list(generate_steps(grid, stages=stages, device="cpu"))
    # The control solve itself must deliver a valid grid: no nodal recovery
    # fallback (a C1 seam across the interface used to need one).
    assert "recover" not in {phase for phase, _info in steps}
    assert steps[-1][1]["min_det"] > 0

    names = list(topo.block_specs)
    heights = {}
    for assoc, spec, flat in _wall_columns(grid, topo):
        on_wall = grid.global_nodes[flat[0]]
        np.testing.assert_allclose(
            on_wall, np.asarray(wall.project_many(on_wall)), rtol=0, atol=1e-12
        )
        pts = grid.global_nodes[flat[1]]
        h = np.linalg.norm(pts - np.asarray(wall.project_many(pts)), axis=1)
        heights[assoc.face.block_name] = np.median(h[1:-1]) / spec["first_height"]
    assert set(heights) == set(names)
    # Each side near its OWN first height (independent clustering); the end
    # columns lie on unassociated outer faces, which the net keeps fixed.
    for name, r in heights.items():
        assert 0.5 < r < 2.0, (name, r)


def test_wall_seam_projection_carries_thin_layers_inside_the_bend():
    """Projecting the interface controls onto a curved wall must not fold a
    thin layer on the inside of the bend: the rows behind them move with it."""
    from egg.smoothing import respace_first_layers

    b = TopologyBuilder(d=2)
    for n, p in [
        ("sw", (0, 0)),
        ("s", (1, 0)),
        ("se", (2, 0)),
        ("nw", (0, 1)),
        ("n", (1, 1)),
        ("ne", (2, 1)),
    ]:
        b.add_corner(n, p)
    b.add_block("L", ("sw", "nw", "s", "n"), (20, 10))
    b.add_block("R", ("s", "n", "se", "ne"), (20, 10), domain="solid")
    # Tight bend (radius ~0.71) curving around L, the inside of the bend.
    wall = Arc(p0=Vector3(1, 0), p1=Vector3(1, 1), centre=Vector3(0.5, 0.5))
    b.associate("L", "east", wall)
    b.associate("R", "west", wall)
    b.set_boundary_layer(
        wall, blocks=("L",), first_height=1e-4, growth=1.2, n_layers=6, n_fixed=6
    )
    topo = b.build()
    grid = topo.initialize_grid()
    respace_first_layers(grid, pin=False)  # 1e-4 first layer in L

    def min_corner_det(X):
        out = np.inf
        for dm in grid.block_dof_maps:
            G = X[dm]
            e0, e1 = G[1:, :-1] - G[:-1, :-1], G[:-1, 1:] - G[:-1, :-1]
            f0, f1 = G[1:, 1:] - G[:-1, 1:], G[1:, 1:] - G[1:, :-1]
            det = np.minimum(
                e0[..., 0] * e1[..., 1] - e0[..., 1] * e1[..., 0],
                f0[..., 0] * f1[..., 1] - f0[..., 1] * f1[..., 0],
            )
            out = min(out, float(det.min()))
        return out

    ct = build_control_topology(grid, walls=True, fit_spacing="chord")
    # Sliding interface controls sit on the arc...
    on_wall = np.array([ct.q[c] for c, e in ct.root_entity.items() if e is wall])
    np.testing.assert_allclose(on_wall, wall.project_many(on_wall), atol=1e-12)
    # ...and the fitted net keeps the input's thin layer valid (without the
    # carry this folds to about -2e-3).
    md_in = min_corner_det(np.asarray(grid.global_nodes))
    md_fit = min_corner_det(ct.prolong_global())
    assert md_fit > 0.5 * md_in > 0
