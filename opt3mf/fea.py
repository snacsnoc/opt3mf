"""Voxel-based linear elasticity as a geometric proxy for structural analysis."""

from __future__ import annotations

import math
import operator
from array import array
from functools import cache

_HEX_OFFSETS = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
    (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
)
_NEIGHBORS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_MUL = operator.mul


class VoxelGrid:
    """Occupancy grid + node index map for an 8-node hex FEA mesh."""

    def __init__(self, nx: int, ny: int, nz: int, voxel_mm: float,
                 origin: tuple[float, float, float], solid: bytearray):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.voxel_mm, self.origin, self.solid = voxel_mm, origin, solid
        self.unavailable_reason = None
        nx1, ny1 = nx + 1, ny + 1
        active = bytearray(nx1 * ny1 * (nz + 1))
        for iz in range(nz):
            for iy in range(ny):
                row = nx * (iy + ny * iz)
                for ix in range(nx):
                    if solid[ix + row]:
                        for dx, dy, dz in _HEX_OFFSETS:
                            active[ix + dx + nx1 * (iy + dy + ny1 * (iz + dz))] = 1
        self.node_index = array("i", [-1] * len(active))
        n = 0
        for i, flag in enumerate(active):
            if flag:
                self.node_index[i] = n
                n += 1
        self.n_nodes = n

    def voxel(self, ix: int, iy: int, iz: int) -> int:
        if 0 <= ix < self.nx and 0 <= iy < self.ny and 0 <= iz < self.nz:
            return self.solid[ix + self.nx * (iy + self.ny * iz)]
        return 0

    def node(self, ix: int, iy: int, iz: int) -> int:
        if 0 <= ix <= self.nx and 0 <= iy <= self.ny and 0 <= iz <= self.nz:
            return self.node_index[ix + (self.nx + 1) * (iy + (self.ny + 1) * iz)]
        return -1


def _ray_z_hit(v0, v1, v2, cx: float, cy: float) -> float | None:
    """Z height where an upward ray at (cx, cy) crosses the triangle."""
    e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
    a = e1y * e2x - e1x * e2y
    if -1e-12 < a < 1e-12:
        return None
    f = 1.0 / a
    sx, sy = cx - v0[0], cy - v0[1]
    u = f * (sy * e2x - sx * e2y)
    if not 0.0 <= u <= 1.0:
        return None
    v = f * (sx * e1y - sy * e1x)
    if v < 0.0 or u + v > 1.0:
        return None
    return v0[2] + u * e1z + v * e2z


def voxelize(triangles: list, voxel_mm: float, max_voxels: int = 4096) -> VoxelGrid:
    """Convert a triangle mesh to a voxel grid via Z-column ray parity."""
    if not triangles:
        return VoxelGrid(1, 1, 1, voxel_mm, (0.0, 0.0, 0.0), bytearray(1))

    verts = [v for t in triangles for v in t]
    min_x, min_y, min_z = (min(v[i] for v in verts) for i in range(3))
    sizes = [max(max(v[i] for v in verts) - lo, 1e-6) for i, lo in enumerate((min_x, min_y, min_z))]

    voxel_mm = max(voxel_mm, max(sizes) / max_voxels)
    while True:
        nx, ny, nz = (max(1, math.ceil(s / voxel_mm)) for s in sizes)
        if nx * ny * nz <= max_voxels:
            break
        voxel_mm *= 1.5

    origin = (min_x, min_y, min_z)
    solid = bytearray(nx * ny * nz)
    if min(sizes) + 1e-9 < voxel_mm:
        grid = VoxelGrid(nx, ny, nz, voxel_mm, origin, solid)
        grid.unavailable_reason = "mesh extent is smaller than the effective voxel size"
        return grid

    for ix in range(nx):
        for iy in range(ny):
            eps = 1e-7 * (ix + 1) * (iy + 1)
            cx = min_x + (ix + 0.5) * voxel_mm + eps
            cy = min_y + (iy + 0.5) * voxel_mm + eps
            hits = sorted(
                z for v0, v1, v2 in triangles
                if min(v0[0], v1[0], v2[0]) <= cx <= max(v0[0], v1[0], v2[0])
                and min(v0[1], v1[1], v2[1]) <= cy <= max(v0[1], v1[1], v2[1])
                and (z := _ray_z_hit(v0, v1, v2, cx, cy)) is not None
            )
            # Merge coplanar shared-edge crossings that would otherwise flip parity.
            deduped: list[float] = []
            for z in hits:
                if not deduped or abs(z - deduped[-1]) > 1e-6:
                    deduped.append(z)
            for z0, z1 in zip(deduped[0::2], deduped[1::2]):
                if z1 <= z0:
                    continue
                ia = max(0, math.floor((z0 - min_z) / voxel_mm))
                ib = min(nz - 1, math.ceil((z1 - min_z) / voxel_mm) - 1)
                if ib < ia:
                    ia = ib = min(nz - 1, max(0, int((0.5 * (z0 + z1) - min_z) / voxel_mm)))
                for iz in range(ia, ib + 1):
                    solid[ix + nx * (iy + ny * iz)] = 1

    return VoxelGrid(nx, ny, nz, voxel_mm, origin, solid)


def _d_matrix(nu: float) -> list[list[float]]:
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 0.5 / (1 + nu)
    return [
        [lam + (2 * mu if i == j else 0.0) if i < 3 and j < 3 else (mu if i == j else 0.0)
         for j in range(6)]
        for i in range(6)
    ]


def _b_at(xi: float, eta: float, zeta: float) -> list[list[float]]:
    B = [[0.0] * 24 for _ in range(6)]
    for node in range(8):
        sx, sy, sz = (1.0 if node & b else -1.0 for b in (1, 2, 4))
        dNx = 0.25 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
        dNy = 0.25 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta)
        dNz = 0.25 * sz * (1.0 + sx * xi) * (1.0 + sy * eta)
        c = node * 3
        B[0][c], B[1][c + 1], B[2][c + 2] = dNx, dNy, dNz
        B[3][c], B[3][c + 1] = dNy, dNx
        B[4][c + 1], B[4][c + 2] = dNz, dNy
        B[5][c], B[5][c + 2] = dNz, dNx
    return B


@cache
def _unit_stiffness(nu: float) -> tuple[tuple[float, ...], ...]:
    """24x24 element stiffness at E=1 (2x2x2 Gauss quadrature)."""
    D, gp = _d_matrix(nu), 1.0 / math.sqrt(3.0)
    K = [[0.0] * 24 for _ in range(24)]
    for xi in (-gp, gp):
        for eta in (-gp, gp):
            for zeta in (-gp, gp):
                B = _b_at(xi, eta, zeta)
                DB = [[sum(D[i][k] * B[k][j] for k in range(6)) for j in range(24)] for i in range(6)]
                for i in range(24):
                    for j in range(24):
                        K[i][j] += sum(B[k][i] * DB[k][j] for k in range(6)) * 0.125
    return tuple(map(tuple, K))


def _cg_solve(f: list[float], rows, edofs: list[tuple[int, ...]], scale,
              fixed: list[bool], tol: float, maxit: int) -> tuple[list[float], int, bool, float]:
    """Matrix-free Jacobi-preconditioned conjugate gradient solver.

    ``scale`` is either one factor shared by every element or a per-element
    sequence aligned with ``edofs``, used to give each element the stiffness
    implied by the material actually deposited in its voxel.
    """
    ndof = len(f)
    scales = [float(scale)] * len(edofs) if isinstance(scale, (int, float)) else list(scale)
    diag = [0.0] * ndof
    for e, e_dofs in enumerate(edofs):
        factor = scales[e]
        for a, dof in enumerate(e_dofs):
            if not fixed[dof]:
                diag[dof] += rows[a][a] * factor
    inv_diag = [0.0 if fixed[i] or diag[i] == 0.0 else 1.0 / diag[i] for i in range(ndof)]

    u = [0.0] * ndof
    r = [0.0 if fixed[i] else fi for i, fi in enumerate(f)]
    z = [ri * di for ri, di in zip(r, inv_diag)]
    p = z[:]
    rz = sum(map(_MUL, r, z))
    f_norm = sum(map(_MUL, f, f)) ** 0.5 or 1.0
    mul = _MUL

    for it in range(maxit):
        Ap = [0.0] * ndof
        for e, e_dofs in enumerate(edofs):
            factor = scales[e]
            ue = [0.0 if fixed[d] else p[d] for d in e_dofs]
            for a, dof in enumerate(e_dofs):
                if not fixed[dof]:
                    Ap[dof] += sum(map(mul, rows[a], ue)) * factor
        pAp = sum(map(mul, p, Ap))
        if abs(pAp) < 1e-300:
            break
        alpha = rz / pAp
        for i in range(ndof):
            u[i] += alpha * p[i]
            r[i] -= alpha * Ap[i]
        residual = sum(map(mul, r, r)) ** 0.5 / f_norm
        if residual < tol:
            return u, it + 1, True, residual
        z = [ri * di for ri, di in zip(r, inv_diag)]
        rz_new = sum(map(mul, r, z))
        if abs(rz) < 1e-300:
            break
        beta = rz_new / rz
        rz = rz_new
        p = [zi + beta * pi for zi, pi in zip(z, p)]

    return u, maxit, False, sum(map(mul, r, r)) ** 0.5 / f_norm


def solve(grid: VoxelGrid, props: dict, tol: float = 1e-6, maxit: int = 2000, *,
          section_case, element_scale=None) -> dict:
    """Solve linear elasticity for a load case.

    ``element_scale`` multiplies Young's modulus per voxel to model partial fill.
    """
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    nxy, h = nx * ny, grid.voxel_mm
    E, nu = props["E"], props["nu"]
    elements = [i for i, v in enumerate(grid.solid) if v]

    axis = "xyz".index(section_case["axis"])
    fixed_plane = section_case["fixture_planes_mm"][0]
    fixed_nodes, node_points = set(), {}
    ox, oy, oz = grid.origin
    for iz in range(nz + 1):
        for iy in range(ny + 1):
            for ix in range(nx + 1):
                if (n := grid.node(ix, iy, iz)) >= 0:
                    pt = (ox + h * ix, oy + h * iy, oz + h * iz)
                    if pt[axis] <= fixed_plane + 1e-7:
                        fixed_nodes.add(n)
                    node_points[n] = pt

    # Face-connected components: disconnected islands cannot share one load path.
    unseen = set(elements)
    components: list[list[int]] = []
    while unseen:
        stack, comp = [unseen.pop()], []
        while stack:
            v = stack.pop()
            comp.append(v)
            ix, iy, iz = v % nx, (v // nx) % ny, v // nxy
            for dx, dy, dz in _NEIGHBORS:
                ax, ay, az = ix + dx, iy + dy, iz + dz
                if 0 <= ax < nx and 0 <= ay < ny and 0 <= az < nz:
                    w = ax + nx * (ay + ny * az)
                    if w in unseen:
                        unseen.remove(w)
                        stack.append(w)
        components.append(comp)
    components.sort(key=lambda c: (-len(c), min(c)))

    attached = [c for c in components if any(
        grid.origin[axis] + (v % nx, (v // nx) % ny, v // nxy)[axis] * h <= fixed_plane + 1e-7
        for v in c
    )]
    main = attached[0] if attached else (components[0] if components else [])
    n_islands = len(components) - bool(main)
    if n_islands:
        return {
            "unavailable_reason": "load case would exclude disconnected voxel components",
            "n_nodes": 0, "n_islands": n_islands,
            "excluded_volume_mm3": (len(elements) - len(main)) * h ** 3,
            "converged": False, "max_disp": None, "max_stress": None, "compliance": None,
        }

    valid = [
        (v, nodes) for v in main
        if min(nodes := [
            grid.node(v % nx + dx, (v // nx) % ny + dy, v // nxy + dz) for dx, dy, dz in _HEX_OFFSETS
        ]) >= 0
    ]
    ne = len(valid)
    node_map: dict[int, int] = {}
    for _, nodes in valid:
        for n in nodes:
            node_map.setdefault(n, len(node_map))
    ndof = len(node_map) * 3
    edofs = [tuple(node_map[n] * 3 + d for n in nodes for d in range(3)) for _, nodes in valid]
    fixed = [False] * ndof
    for n, c in node_map.items():
        if n in fixed_nodes:
            fixed[c * 3:c * 3 + 3] = (True, True, True)
    scale = E * h
    if element_scale is not None:
        scale = [E * h * element_scale[v] for v, _ in valid]

    f = [0.0] * ndof
    end = section_case["fixture_planes_mm"][1]
    plane = min((p[axis] for n, p in node_points.items() if n in node_map and p[axis] >= end),
                default=math.inf)
    loaded = [n for n in node_map if node_points[n][axis] == plane and n not in fixed_nodes]
    if not loaded:
        return {"unavailable_reason": "far fixture does not reach connected voxel component",
                    "compliance": None}
    centroid = [sum(node_points[n][k] for n in loaded) / len(loaded) for k in range(3)]
    inv_n, kind = 1.0 / len(loaded), section_case["kind"]
    u_ax, v_ax = (axis + 1) % 3, (axis + 2) % 3
    load_d = axis if kind == "tension" else ("xyz".index(section_case["depth"]) if kind != "torsion" else -1)
    for n in loaded:
        base = 3 * node_map[n]
        if kind == "torsion":
            f[base + u_ax] += (centroid[v_ax] - node_points[n][v_ax]) * inv_n
            f[base + v_ax] += (node_points[n][u_ax] - centroid[u_ax]) * inv_n
        else:
            f[base + load_d] += inv_n

    u, iters, converged, residual = _cg_solve(f, _unit_stiffness(nu), edofs, scale, fixed, tol, maxit)
    max_disp = max((abs(u[i]) for i in range(ndof) if not fixed[i]), default=0.0)
    compliance = sum(fi * ui for fi, ui in zip(f, u))

    D = [[E * c for c in row] for row in _d_matrix(nu)]
    B = _b_at(0.0, 0.0, 0.0)
    max_stress = 0.0
    stress_field = []
    for (v, _), e_dofs in zip(valid, edofs):
        ue = [0.0 if fixed[d] else u[d] for d in e_dofs]
        eps = [sum(map(_MUL, row, ue)) / h for row in B]
        sig = [sum(map(_MUL, row, eps)) for row in D]
        if element_scale is not None:
            sig = [s * element_scale[v] for s in sig]
        sx, sy, sz, txy, tyz, tzx = sig
        svm = math.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                        + 3.0 * (txy * txy + tyz * tyz + tzx * tzx))
        center = [o + h * (k + 0.5) for o, k in zip(grid.origin, (v % nx, (v // nx) % ny, v // nxy))]
        if fixed_plane < center[axis] < end:
            stress_field.append((center, svm, sig))
        max_stress = max(max_stress, svm)

    reason = grid.unavailable_reason or ("no occupied elements" if not ne else "solver did not converge" if not converged else None)
    return {
        **({"field": stress_field} if not reason else {}),
        "unavailable_reason": reason,
        "voxel_mm": round(grid.voxel_mm, 3), "grid": (nx, ny, nz),
        "n_elements": ne, "n_nodes": len(node_map), "n_islands": n_islands, "n_dof": ndof,
        "iters": iters, "converged": converged, "residual": round(residual, 6),
        "max_disp": None if reason else round(max_disp, 6),
        "max_stress": None if reason else round(max_stress, 6),
        "compliance": None if reason else compliance,
    }


def _clip_halfplane(poly, nx, ny, d):
    """Clip a convex polygon by the half-plane nx*x + ny*y <= d."""
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        da, db = nx * a[0] + ny * a[1] - d, nx * b[0] + ny * b[1] - d
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _polygon_area(poly):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))) / 2


def deposition_density(grid, roads):
    """Deposited volume fraction per voxel.

    ``roads`` are ``(x, y, u, v, low_z, high_z, width, volume)`` tuples in the
    grid frame. Split each road's volume across the voxels it overlaps.
    """
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    h = grid.voxel_mm
    ox, oy, oz = grid.origin
    filled = array("d", [0.0]) * (nx * ny * nz)
    for x, y, u, v, low_z, high_z, width, amount in roads:
        length = math.hypot(u - x, v - y)
        depth = high_z - low_z
        if length <= 0 or width <= 0 or depth <= 0 or amount <= 0:
            continue
        left, right = min(x, u) - width / 2, max(x, u) + width / 2
        front, back = min(y, v) - width / 2, max(y, v) + width / 2
        bottom, top = max(low_z, oz), min(high_z, oz + nz * h)
        if top <= bottom:
            continue
        ux, uy = (u - x) / length, (v - y) / length
        nx_, ny_ = -uy, ux
        straight = ux == 0 or uy == 0
        if ux == 0:
            front, back = sorted((y, v))
        elif uy == 0:
            left, right = sorted((x, u))
        for iz in range(max(0, math.floor((bottom - oz) / h)), min(nz - 1, math.floor((top - oz) / h)) + 1):
            vz0, vz1 = oz + iz * h, oz + (iz + 1) * h
            share_z = (min(top, vz1) - max(bottom, vz0)) / depth
            if share_z <= 0:
                continue
            for iy in range(max(0, math.floor((front - oy) / h)), min(ny - 1, math.floor((back - oy) / h)) + 1):
                vy0, vy1 = oy + iy * h, oy + (iy + 1) * h
                for ix in range(max(0, math.floor((left - ox) / h)), min(nx - 1, math.floor((right - ox) / h)) + 1):
                    vx0, vx1 = ox + ix * h, ox + (ix + 1) * h
                    if straight:
                        area = ((min(right, vx1) - max(left, vx0))
                                * (min(back, vy1) - max(front, vy0)))
                    else:
                        poly = [(vx0, vy0), (vx1, vy0), (vx1, vy1), (vx0, vy1)]
                        for nxx, nyy, d in ((nx_, ny_, nx_ * x + ny_ * y + width / 2),
                                            (-nx_, -ny_, -nx_ * x - ny_ * y + width / 2),
                                            (ux, uy, ux * u + uy * v),
                                            (-ux, -uy, -ux * x - uy * y)):
                            poly = _clip_halfplane(poly, nxx, nyy, d)
                            if not poly:
                                break
                        area = _polygon_area(poly) if poly else 0.0
                    if area > 0:
                        filled[ix + nx * (iy + ny * iz)] += amount * area / (length * width) * share_z
    return [min(1.0, value / h ** 3) for value in filled]
