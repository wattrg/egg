# Required Notice: Copyright (c) Shahzeb Imran and Egg contributors
#
# PolyForm Noncommercial License 2.0.0-pre.2
# https://github.com/bezmi/egg/blob/main/LICENSE.md
# Free to use and redistribute for personal and noncommercial purposes.
# See the license for details.
# For commercial licensing, contact s.imran@tuta.io

"""DeclusterSingularities target wrapper: passthrough + size-preserving blend."""

import numpy as np
import pytest

from egg.geometry import Circle, Vector3
from egg.pipeline import MeshState, _establish_objective
from egg.smoothing.targets import AnisotropicTarget, DeclusterSingularities
from egg.topology.builder import TopologyBuilder


def _lr_grid(res=(5, 5)):
    b = TopologyBuilder(d=2)
    for name, pos in [
        ("A", (0.0, 0.0)),
        ("D", (0.0, 2.0)),
        ("B", (2.0, 0.0)),
        ("C", (2.0, 2.0)),
        ("E", (4.0, 0.0)),
        ("F", (4.0, 2.0)),
    ]:
        b.add_corner(name, pos, fixed=True)
    b.add_block("L", ("A", "D", "B", "C"), res)
    b.add_block("R", ("B", "C", "E", "F"), res)
    b.connect("L", 0, 1, "R", 0, 0)
    return b.build().initialize_grid()


def test_passthrough_without_singularities():
    """With no singular nodes the wrapper returns the base W untouched."""
    grid = _lr_grid()
    assert not grid.topology.singularities
    base = AnisotropicTarget((0.2, 1.0))  # strongly anisotropic
    dec = DeclusterSingularities(base, grid, radius=3)
    W = dec(0, grid.blocks[0], (0, 0), (0, 0))
    assert np.allclose(W, base(0, grid.blocks[0], (0, 0), (0, 0)))


def test_blend_is_size_preserving_and_positive():
    """Anisotropy falls without changing size or polar rotation."""
    grid = _lr_grid()
    angle = np.deg2rad(170.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    W_base = rotation @ np.diag([0.25, 1.0])
    base = lambda *_: W_base
    dec = DeclusterSingularities(base, grid, radius=1)
    dec._cell_lam[(0, (0, 0))] = 0.5
    W = dec(0, grid.blocks[0], (0, 0), (0, 0))

    assert np.linalg.det(W) > 0.0
    assert np.linalg.det(W) == pytest.approx(np.linalg.det(W_base))
    assert np.allclose(W @ W.T, rotation @ np.diag([0.125, 0.5]) @ rotation.T)


def test_pipeline_declusters_boundary_layer_targets_at_singularities():
    """Automatically built BL targets remove anisotropy around a fan vertex."""
    rim = Circle((0.0, 0.0), 1.5)
    center = Vector3(0.0, 0.0)
    rim_nodes = [
        Vector3(np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5))
        for k in range(5)
    ]
    outer_nodes = [
        Vector3(
            1.5 * np.cos(2 * np.pi * (k + 0.5) / 5),
            1.5 * np.sin(2 * np.pi * (k + 0.5) / 5),
        )
        for k in range(5)
    ]
    builder = TopologyBuilder(d=2)
    for k in range(5):
        builder.add_block(
            f"b{k}",
            corners=(center, rim_nodes[(k + 1) % 5], rim_nodes[k], outer_nodes[k]),
            resolutions=(5, 5),
        )
        builder.associate(f"b{k}", 0, 1, rim)
        builder.associate(f"b{k}", 1, 1, rim)
    topo = builder.build()
    grid = topo.initialize_grid()
    topo.boundary_layer_specs = {
        id(rim): dict(
            first_height=0.001,
            growth=1.0,
            n_layers=4,
            max_height=None,
            tangential_spacing=None,
        )
    }

    target, _ctx = _establish_objective(
        MeshState(grid),
        metric="shape",
        cluster=True,
        blend=True,
        interior=0.2,
        io=None,
        ic2=None,
        directional=False,
    )

    assert isinstance(target, DeclusterSingularities)
    singularity = topo.singularities[0]
    bi = list(topo.block_specs).index(singularity.block_name)
    cell_base = tuple(
        min(i, grid.blocks[bi].logical_shape[a] - 2)
        for a, i in enumerate(singularity.logical_idx)
    )
    W_base = target.base(bi, grid.blocks[bi], cell_base, (0, 0))
    W = target(bi, grid.blocks[bi], cell_base, (0, 0))
    assert np.linalg.det(W) > 0.0
    assert np.linalg.det(W) == pytest.approx(np.linalg.det(W_base))
    assert np.allclose(W @ W.T, np.eye(2) * np.linalg.det(W))
