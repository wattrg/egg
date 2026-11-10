# Required Notice: Copyright (c) Shahzeb Imran and Egg contributors
#
# PolyForm Noncommercial License 2.0.0-pre.2
# https://github.com/bezmi/egg/blob/main/LICENSE.md
# Free to use and redistribute for personal and noncommercial purposes.
# See the license for details.
# For commercial licensing, contact s.imran@tuta.io

"""Conjugate (fluid + solid) grids: per-block domains and per-domain export.

One topology holds both regions, so the fluid/solid interface is an ordinary
node-conforming shared face; the exporters split the grid per domain.
"""

import numpy as np
import pytest

from egg.io.lmr import export_lmr
from egg.io.su2 import export_su2
from egg.topology.builder import TopologyBuilder

from .test_su2_export import parse_su2, two_block_2d


def conjugate_2d():
    """Fluid block F (x in [0,1]) beside solid block S (x in [1,2]) sharing x=1,
    plus a second fluid block F2 above F so the fluid zone is multiblock."""
    b = TopologyBuilder(d=2)
    for n, p in [
        ("sw", (0, 0)),
        ("s", (1, 0)),
        ("se", (2, 0)),
        ("w", (0, 1)),
        ("m", (1, 1)),
        ("e", (2, 1)),
        ("nw", (0, 2)),
        ("n", (1, 2)),
    ]:
        b.add_corner(n, p)
    b.add_block("F", ("sw", "w", "s", "m"), (4, 3))
    b.add_block("F2", ("w", "nw", "m", "n"), (4, 2))
    b.block("S", ("s", "m", "se", "e"), (5, 3), domain="solid")
    b.tag_boundary("inlet", "F", 0, 0)
    b.tag_boundary("inlet", "F2", 0, 0)
    b.tag_boundary("outlet", "F2", 1, 1)
    b.tag_boundary("hot", "S", 0, 1)
    topo = b.build()
    return topo, topo.initialize_grid()


def parse_su2_multizone(path):
    """Split an NZONE file into per-zone temp texts and parse each."""
    with open(path) as fh:
        text = fh.read().splitlines()
    assert text[0].startswith("NZONE=")
    nzone = int(text[0].split("=")[1])
    zones, cur = [], None
    for ln in text[1:]:
        if ln.startswith("IZONE="):
            assert int(ln.split("=")[1]) == len(zones) + 1
            cur = []
            zones.append(cur)
        else:
            cur.append(ln)
    assert len(zones) == nzone
    return zones


def _parse_lines(tmp_path, lines, name):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return parse_su2(p)


def test_block_domains_and_interfaces():
    topo, _ = conjugate_2d()
    assert topo.block_domains == {"F": "fluid", "F2": "fluid", "S": "solid"}
    assert topo.domains == ("fluid", "solid")
    iface = {(fs.block_name, fs.axis, fs.side, o) for fs, o in topo.domain_interfaces()}
    assert iface == {("F", 0, 1, "solid"), ("S", 0, 0, "fluid")}


def test_invalid_domain_rejected():
    b = TopologyBuilder(d=2)
    for n, p in [("a", (0, 0)), ("b", (0, 1)), ("c", (1, 0)), ("d", (1, 1))]:
        b.add_corner(n, p)
    with pytest.raises(ValueError, match="domain"):
        b.add_block("X", ("a", "b", "c", "d"), (1, 1), domain="plasma")
    b.add_block("X", ("a", "b", "c", "d"), (1, 1))
    with pytest.raises(ValueError, match="domain"):
        b.set_domain("plasma", "X")


def test_set_domain_forms():
    b = TopologyBuilder(d=2)
    for n, p in [("a", (0, 0)), ("b", (0, 1)), ("c", (1, 0)), ("d", (1, 1))]:
        b.add_corner(n, p)
    h = b.block("X", ("a", "b", "c", "d"), (1, 1))
    assert h.domain == "fluid"
    h.set_domain("solid")
    assert h.domain == "solid"
    b.set_domain("fluid", [h])
    assert b.build().block_domains == {"X": "fluid"}


@pytest.mark.parametrize("domain", ["fluid", "solid"])
def test_su2_single_domain_export(tmp_path, domain):
    topo, grid = conjugate_2d()
    out = tmp_path / f"{domain}.su2"
    export_su2(grid, out, domain=domain)
    _nd, pts, elems, markers = parse_su2(out)

    names = [n for n, dom in topo.block_domains.items() if dom == domain]
    bis = [list(topo.block_specs).index(n) for n in names]
    used = np.unique(np.concatenate([grid.block_dof_maps[i].ravel() for i in bis]))
    assert len(pts) == len(used)
    np.testing.assert_allclose(pts, grid.global_nodes[used], rtol=0, atol=1e-14)
    n_cells = sum(int(np.prod(topo.block_specs[n].resolutions)) for n in names)
    assert len(elems) == n_cells
    assert all(max(c) < len(pts) for _t, c in elems)

    iface = f"{domain}_interface"
    assert iface in markers
    assert len(markers[iface]) == 3  # 3 cells along the shared x=1 edge
    iface_pts = pts[np.unique([i for _t, c in markers[iface] for i in c])]
    np.testing.assert_allclose(iface_pts[:, 0], 1.0)
    if domain == "fluid":
        assert set(markers) == {"inlet", "outlet", iface}
    else:
        assert set(markers) == {"hot", iface}


def test_su2_fluid_and_solid_interfaces_coincide(tmp_path):
    _topo, grid = conjugate_2d()
    sides = {}
    for dom in ("fluid", "solid"):
        out = tmp_path / f"{dom}.su2"
        export_su2(grid, out, domain=dom)
        _nd, pts, _el, markers = parse_su2(out)
        ids = np.unique([i for _t, c in markers[f"{dom}_interface"] for i in c])
        sides[dom] = pts[ids][np.lexsort(pts[ids].T[::-1])]
    np.testing.assert_array_equal(sides["fluid"], sides["solid"])


def test_su2_multizone_default(tmp_path):
    _topo, grid = conjugate_2d()
    out = tmp_path / "cht.su2"
    export_su2(grid, out, interface_markers={"solid": "wall_solid"})
    zones = parse_su2_multizone(out)
    assert len(zones) == 2

    export_su2(grid, tmp_path / "f.su2", domain="fluid")
    fluid = _parse_lines(tmp_path, zones[0], "z1.su2")
    ref = parse_su2(tmp_path / "f.su2")
    np.testing.assert_array_equal(fluid[1], ref[1])
    assert fluid[3] == ref[3]

    solid = _parse_lines(tmp_path, zones[1], "z2.su2")
    assert set(solid[3]) == {"hot", "wall_solid"}


def test_su2_single_domain_grid_unchanged(tmp_path):
    """An all-fluid grid still writes a plain single-zone file."""
    _topo, grid = two_block_2d()
    out = tmp_path / "g.su2"
    export_su2(grid, out)
    assert not out.read_text().startswith("NZONE")
    _nd, pts, _el, markers = parse_su2(out)
    assert len(pts) == len(grid.global_nodes)
    assert not any(k.endswith("_interface") for k in markers)
    with pytest.raises(ValueError, match="no 'solid' blocks"):
        export_su2(grid, out, domain="solid")


def test_lmr_registers_solid_grids(tmp_path):
    _topo, grid = conjugate_2d()
    export_lmr(grid, tmp_path)
    lua = (tmp_path / "grid.lua").read_text()
    body = lua.split("config.dimensions")[1]
    assert body.count("registerFluidGrid{") == 2
    assert body.count("registerSolidGrid{") == 1
    solid = body.split("grid2 = ")[1]
    assert solid.startswith("registerSolidGrid{")
    assert 'ssTag="initial"' in solid and 'modelTag="solid"' in solid
    assert 'east="hot"' in solid
    assert "west=" not in solid  # the fluid/solid interface is a connection
    assert "makeSolidBlocks" in lua  # instructions mention the solid setup
    assert "identifyGridConnections()" in lua
