# Required Notice: Copyright (c) Shahzeb Imran and Egg contributors
#
# PolyForm Noncommercial License 2.0.0-pre.2
# https://github.com/bezmi/egg/blob/main/LICENSE.md
# Free to use and redistribute for personal and noncommercial purposes.
# See the license for details.
# For commercial licensing, contact s.imran@tuta.io

"""Per-side boundary-layer specs on one entity (e.g. a conjugate wall).

Block-restricted ``set_boundary_layer`` calls on the same entity accumulate,
so each side of an internal interface carries its own clustering; every spec
consumer resolves a face's spec through ``boundary_layer_spec_for``.
"""

import numpy as np
import pytest

from egg.geometry import Line, Vector3
from egg.topology.block_topology import (
    boundary_layer_spec_for,
    iter_boundary_layer_specs,
)
from egg.topology.builder import TopologyBuilder

FLUID = dict(first_height=0.01, growth=1.2, n_layers=3, n_fixed=2)
SOLID = dict(first_height=0.05, growth=1.1, n_layers=3, n_fixed=2)


def two_sided(res=(8, 6), specs=((FLUID, ("F",)), (SOLID, ("S",)))):
    """Fluid block F (x in [0,1]) and solid block S (x in [1,2]) sharing a wall
    entity at x=1 that both sides are associated with."""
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
    b.add_block("F", ("sw", "nw", "s", "n"), res)
    b.add_block("S", ("s", "n", "se", "ne"), res, domain="solid")
    wall = Line(p0=Vector3(1, 0), p1=Vector3(1, 1))
    b.associate("F", "east", wall)
    b.associate("S", "west", wall)
    for kw, blocks in specs:
        b.set_boundary_layer(wall, blocks=blocks, **kw)
    return b, wall


def test_each_side_resolves_its_own_spec():
    b, wall = two_sided()
    topo = b.build()
    stored = topo.boundary_layer_specs[id(wall)]
    assert isinstance(stored, list) and len(stored) == 2
    specs = topo.boundary_layer_specs
    assert boundary_layer_spec_for(specs, wall, "F")["first_height"] == 0.01
    assert boundary_layer_spec_for(specs, wall, "S")["first_height"] == 0.05


def test_single_spec_stays_a_dict():
    b, wall = two_sided(specs=((FLUID, None),))
    stored = b.build().boundary_layer_specs[id(wall)]
    assert isinstance(stored, dict) and stored["blocks"] is None
    assert iter_boundary_layer_specs(stored) == [stored]


def test_later_restricted_spec_takes_blocks_over():
    b, wall = two_sided(specs=((FLUID, ("F", "S")), (SOLID, ("S",))))
    specs = b.build().boundary_layer_specs
    f = boundary_layer_spec_for(specs, wall, "F")
    assert f["first_height"] == 0.01 and f["blocks"] == ("F",)
    assert boundary_layer_spec_for(specs, wall, "S")["first_height"] == 0.05


def test_unrestricted_spec_is_fallback_or_override():
    # Declared first: the fallback for faces no restricted spec names.
    b, wall = two_sided(specs=((FLUID, None), (SOLID, ("S",))))
    specs = b.build().boundary_layer_specs
    assert boundary_layer_spec_for(specs, wall, "F")["first_height"] == 0.01
    assert boundary_layer_spec_for(specs, wall, "S")["first_height"] == 0.05
    # Declared last: replaces everything (the historical override).
    b, wall = two_sided(specs=((SOLID, ("S",)), (FLUID, None)))
    stored = b.build().boundary_layer_specs[id(wall)]
    assert isinstance(stored, dict) and stored["first_height"] == 0.01


def test_unknown_block_rejected_at_build():
    b, _wall = two_sided(specs=((FLUID, ("F",)), (SOLID, ("nope",))))
    with pytest.raises(ValueError, match="unknown block"):
        b.build()


def test_targets_and_respace_use_per_side_specs():
    from egg.smoothing import first_layer_heights, respace_first_layers
    from egg.smoothing.targets import build_topology_target

    b, _wall = two_sided()
    topo = b.build()
    grid = topo.initialize_grid()

    target = build_topology_target(topo, blend_neighbours=False)
    names = list(topo.block_specs)
    assert target.per_block[names.index("F")].first_height == 0.01
    assert target.per_block[names.index("S")].first_height == 0.05

    respace_first_layers(grid)
    np.testing.assert_allclose(first_layer_heights(grid, relative=True), 1.0)
    f_dm = grid.block_dof_maps[names.index("F")]
    s_dm = grid.block_dof_maps[names.index("S")]
    # Row 1 off the wall on each side, and row 2 (second pinned layer).
    np.testing.assert_allclose(grid.global_nodes[f_dm[-2, :], 0], 1 - 0.01)
    np.testing.assert_allclose(grid.global_nodes[s_dm[1, :], 0], 1 + 0.05)
    np.testing.assert_allclose(grid.global_nodes[s_dm[2, :], 0], 1 + 0.05 * (1 + 1.1))


def test_pipeline_pins_each_side_to_its_own_height():
    from egg.enums import TmopMetric
    from egg.pipeline import JacobiSmoother, Pin, drain_steps, generate_steps
    from egg.smoothing import first_layer_heights

    b, _wall = two_sided(res=(10, 6))
    topo = b.build()
    grid = topo.initialize_grid()
    stages = [
        JacobiSmoother(
            sweeps=200,
            chunk=200,
            metric=TmopMetric.SHAPE_SIZE,
            cluster_boundary_layers=True,
        ),
        Pin(),
    ]
    mindet: list = []
    drain_steps(
        generate_steps(grid, stages=stages, device="cpu"),
        mindet_history=mindet,
        verbose=False,
    )
    assert mindet[-1] > 0
    np.testing.assert_allclose(first_layer_heights(grid, relative=True), 1.0, rtol=1e-6)
