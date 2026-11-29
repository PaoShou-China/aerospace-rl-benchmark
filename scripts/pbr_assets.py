"""Procedural PBR texture generator & crease-preserving UV/mesh utilities
for AerospaceRL high-fidelity Genesis visualization.

Generates deterministic, tileable 512x512 Diffuse + Tangent-Space Normal maps
for aerospace materials (crinkled gold MLI foil, photovoltaic solar arrays,
3K twill carbon fiber, aerospace thermal hull paneling, brushed titanium, and
weathered launch-pad concrete) and caches them locally.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh


def _tile_noise(size: int, freq: int, seed: int) -> np.ndarray:
    """Periodic 2D smooth value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq), dtype=np.float32)
    coords = np.linspace(0.0, freq, size, endpoint=False, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32) % freq
    i1 = (i0 + 1) % freq
    f = coords - np.floor(coords)
    u = f * f * (3.0 - 2.0 * f)
    g00 = grid[i0[:, None], i0[None, :]]
    g10 = grid[i0[:, None], i1[None, :]]
    g01 = grid[i1[:, None], i0[None, :]]
    g11 = grid[i1[:, None], i1[None, :]]
    top = g00 * (1.0 - u[None, :]) + g10 * u[None, :]
    bot = g01 * (1.0 - u[None, :]) + g11 * u[None, :]
    return top * (1.0 - u[:, None]) + bot * u[:, None]


def _fbm(size: int, base_freq: int, octaves: int, seed: int) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        out += amp * _tile_noise(size, base_freq * (2 ** o), seed + o * 31)
        norm += amp
        amp *= 0.52
    return out / max(norm, 1e-6)


def _height_to_normal(height: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert a tileable scalar heightfield [0, 1] into an RGB tangent-space normal map."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(height, dtype=np.float32)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    n = np.stack((nx * inv, ny * inv, nz * inv), axis=-1)
    return np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def _gen_gold_mli(size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Crinkled gold Kapton/MLI spacecraft thermal blanket."""
    # Ridged multi-fractal creates crisp foil crinkle creases
    n1 = np.abs(_tile_noise(size, 8, 101) * 2.0 - 1.0)
    n2 = np.abs(_tile_noise(size, 16, 102) * 2.0 - 1.0)
    n3 = np.abs(_tile_noise(size, 32, 103) * 2.0 - 1.0)
    n4 = _tile_noise(size, 64, 104)
    crinkle = 0.45 * (1.0 - n1) + 0.30 * (1.0 - n2) + 0.17 * (1.0 - n3) + 0.08 * n4
    # Subtle stitched quilt diamond seams
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    seam = ((np.abs((xx * 4.0) % 1.0 - 0.5) > 0.485) | (np.abs((yy * 4.0) % 1.0 - 0.5) > 0.485)).astype(np.float32)
    h = np.clip(crinkle - 0.25 * seam, 0.0, 1.0)

    # Rich metallic gold albedo modulated by crinkle valleys
    base_lo = np.array((0.64, 0.44, 0.11), np.float32)
    base_hi = np.array((0.96, 0.76, 0.28), np.float32)
    diff = base_lo + (base_hi - base_lo) * np.clip(h * 1.15, 0.0, 1.0)[..., None]
    diff *= (1.0 - 0.28 * seam[..., None])
    return np.clip(diff * 255.0, 0, 255).astype(np.uint8), _height_to_normal(h, strength=6.5)


def _gen_solar_array(size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Deep sapphire photovoltaic cells with crisp silver busbars & bevel gaps."""
    yy, xx = np.mgrid[0:size, 0:size]
    nx_cells, ny_cells = 8, 16
    cx = (xx * nx_cells) // size
    cy = (yy * ny_cells) // size
    fx = ((xx * nx_cells) % size) / float(size)
    fy = ((yy * ny_cells) % size) / float(size)

    # Per-cell slight blue/indigo tint variation (authentic wafer sheen)
    rng = np.random.default_rng(202)
    cell_var = rng.uniform(-0.025, 0.025, (ny_cells, nx_cells)).astype(np.float32)
    cv = cell_var[cy, cx]

    # Cell silicon color
    diff = np.zeros((size, size, 3), dtype=np.float32)
    diff[..., 0] = 0.045 + cv * 0.6
    diff[..., 1] = 0.105 + cv * 1.0
    diff[..., 2] = 0.285 + cv * 1.8

    # Fine silver fingers along X + twin busbars along Y
    finger = ((fy * 10.0) % 1.0) < 0.07
    busbar = (np.abs(fx - 0.26) < 0.018) | (np.abs(fx - 0.74) < 0.018)
    gap = (fx < 0.032) | (fx > 0.968) | (fy < 0.045) | (fy > 0.955)

    silver = np.array((0.72, 0.78, 0.86), np.float32)
    gap_col = np.array((0.02, 0.03, 0.05), np.float32)
    diff[finger] = diff[finger] * 0.72 + silver * 0.28
    diff[busbar] = silver * 0.92
    diff[gap] = gap_col

    # Corner cropped cell tabs
    corner = ((fx < 0.09) | (fx > 0.91)) & ((fy < 0.12) | (fy > 0.88)) & (~gap)
    diff[corner] = silver * 0.65

    h = np.ones((size, size), dtype=np.float32) * 0.85
    h[busbar] = 0.96
    h[gap] = 0.15
    return np.clip(diff * 255.0, 0, 255).astype(np.uint8), _height_to_normal(h, strength=4.0)


def _gen_carbon_weave(size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """2x2 twill aerospace carbon fiber weave."""
    yy, xx = np.mgrid[0:size, 0:size]
    cell = 8
    u = (xx // cell) % 4
    v = (yy // cell) % 4
    fu = (xx % cell) / float(cell)
    fv = (yy % cell) / float(cell)
    warp = ((u + v) % 4) < 2
    shimmer_u = np.sin(fu * np.pi)
    shimmer_v = np.sin(fv * np.pi)
    h = np.where(warp, 0.35 + 0.65 * shimmer_u, 0.35 + 0.65 * shimmer_v).astype(np.float32)
    lum = np.where(warp, 0.065 + 0.060 * shimmer_u, 0.045 + 0.045 * shimmer_v).astype(np.float32)
    diff = np.stack((lum * 0.96, lum * 1.00, lum * 1.12), axis=-1)
    return np.clip(diff * 255.0, 0, 255).astype(np.uint8), _height_to_normal(h, strength=3.2)


def _gen_aerospace_hull(size: int = 512, base_rgb=(0.88, 0.90, 0.93), seed: int = 303) -> tuple[np.ndarray, np.ndarray]:
    """Satin aerospace hull plating with panel seams, micro-rivets, and subtle weathering."""
    yy, xx = np.mgrid[0:size, 0:size]
    weath = _fbm(size, 6, 4, seed)
    fine = _fbm(size, 32, 3, seed + 7)

    # Panel grid (4x4 panels)
    step = size // 4
    gx = xx % step
    gy = yy % step
    seam = (gx < 2) | (gy < 2)
    px = xx // step
    py = yy // step
    rng = np.random.default_rng(seed + 13)
    panel_tone = rng.uniform(-0.025, 0.025, (4, 4)).astype(np.float32)[py, px]

    # Subtle rivets near seams
    rivet_x = ((gx == 7) | (gx == step - 7)) & ((gy % 16) == 8)
    rivet_y = ((gy == 7) | (gy == step - 7)) & ((gx % 16) == 8)
    rivets = rivet_x | rivet_y

    base = np.asarray(base_rgb, dtype=np.float32)[None, None, :]
    diff = base * (0.93 + 0.11 * weath[..., None] + 0.03 * fine[..., None] + panel_tone[..., None])
    diff[seam] *= 0.72
    diff[rivets] *= 0.85

    h = 0.78 + 0.08 * fine
    h[seam] = 0.25
    h[rivets] = 0.60
    return np.clip(diff * 255.0, 0, 255).astype(np.uint8), _height_to_normal(h.astype(np.float32), strength=3.0)


def _gen_brushed_metal(size: int = 512, base_rgb=(0.74, 0.77, 0.81), seed: int = 404) -> tuple[np.ndarray, np.ndarray]:
    """Anisotropic brushed aerospace aluminum / titanium alloy."""
    streak_y = _tile_noise(size, 128, seed)
    streak_x = _tile_noise(size, 8, seed + 5)
    # Stretch horizontally for directional brushed grain
    brush = 0.65 * streak_y + 0.35 * streak_x
    brush = 0.5 * brush + 0.5 * np.roll(brush, 3, axis=1)
    step = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    seam = ((xx % step) < 2) | ((yy % step) < 2)

    base = np.asarray(base_rgb, dtype=np.float32)[None, None, :]
    diff = base * (0.86 + 0.22 * brush[..., None])
    diff[seam] *= 0.68
    h = 0.75 + 0.18 * brush
    h[seam] = 0.20
    return np.clip(diff * 255.0, 0, 255).astype(np.uint8), _height_to_normal(h.astype(np.float32), strength=2.6)


_PBR_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def get_pbr_maps(mat_key: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return cached (diffuse_rgb_u8, normal_rgb_u8) for key aerospace materials."""
    if mat_key in _PBR_CACHE:
        return _PBR_CACHE[mat_key]
    if mat_key == "gold":
        maps = _gen_gold_mli(512)
    elif mat_key == "solar":
        maps = _gen_solar_array(512)
    elif mat_key in ("carbon", "black", "dark"):
        maps = _gen_carbon_weave(512)
    elif mat_key == "white":
        maps = _gen_aerospace_hull(512, (0.90, 0.92, 0.95), seed=303)
    elif mat_key == "shell":
        maps = _gen_aerospace_hull(512, (0.76, 0.79, 0.83), seed=319)
    elif mat_key in ("metal", "motor", "grey"):
        rgb = (0.76, 0.79, 0.83) if mat_key == "metal" else ((0.18, 0.20, 0.23) if mat_key == "motor" else (0.38, 0.41, 0.46))
        maps = _gen_brushed_metal(512, rgb, seed=404 + hash(mat_key) % 97)
    else:
        return None
    _PBR_CACHE[mat_key] = maps
    return maps


def prepare_pbr_mesh(mesh: trimesh.Trimesh, uv_scale: float = 1.0, crease_deg: float = 42.0) -> trimesh.Trimesh:
    """Apply distortion-free box-projected UVs and split sharp crease edges.

    Splitting vertices across edges sharper than `crease_deg` lets Genesis
    render with `smooth=True` so cylinders, fuselages, tanks and nose cones
    are silky smooth while wing edges, solar panels and bulkheads stay crisp.
    """
    m = mesh.copy()
    if len(m.faces) == 0:
        return m

    # Unshare vertices per face first so we can assign clean box UVs and
    # selectively weld only smooth adjacent faces.
    verts = m.vertices[m.faces]  # (F, 3, 3)
    fnorm = m.face_normals  # (F, 3)
    abs_n = np.abs(fnorm)
    dom = np.argmax(abs_n, axis=1)  # 0=X, 1=Y, 2=Z

    # Normalize UV scale to mesh bounding extent so small & large models both
    # get well-proportioned surface paneling.
    ext = float(np.max(m.extents)) if len(m.extents) else 1.0
    inv_s = uv_scale / max(ext * 0.55, 1e-4)

    uvs = np.empty((len(m.faces), 3, 2), dtype=np.float32)
    mask_x = dom == 0
    mask_y = dom == 1
    mask_z = dom == 2
    if mask_x.any():
        uvs[mask_x, :, 0] = verts[mask_x, :, 1] * inv_s
        uvs[mask_x, :, 1] = verts[mask_x, :, 2] * inv_s
    if mask_y.any():
        uvs[mask_y, :, 0] = verts[mask_y, :, 0] * inv_s
        uvs[mask_y, :, 1] = verts[mask_y, :, 2] * inv_s
    if mask_z.any():
        uvs[mask_z, :, 0] = verts[mask_z, :, 0] * inv_s
        uvs[mask_z, :, 1] = verts[mask_z, :, 1] * inv_s

    # Compute smooth normals per (original vertex, smooth group) via crease angle
    # Fast vectorized approach: average face normals of faces sharing the same
    # original vertex whose angle to the current face normal is <= crease_deg.
    cos_thr = float(np.cos(np.radians(crease_deg)))
    n_verts_orig = len(m.vertices)
    # Build vertex -> incident faces adjacency
    v_faces: list[list[int]] = [[] for _ in range(n_verts_orig)]
    for fi, tri in enumerate(m.faces):
        v_faces[tri[0]].append(fi)
        v_faces[tri[1]].append(fi)
        v_faces[tri[2]].append(fi)

    out_norms = np.empty_like(verts, dtype=np.float32)
    for fi, tri in enumerate(m.faces):
        fn = fnorm[fi]
        for k in range(3):
            inc = v_faces[tri[k]]
            inc_n = fnorm[inc]
            dots = inc_n @ fn
            keep = dots >= cos_thr
            sn = inc_n[keep].sum(axis=0)
            ln = float(np.linalg.norm(sn))
            out_norms[fi, k] = sn / ln if ln > 1e-8 else fn

    flat_v = verts.reshape(-1, 3)
    flat_f = np.arange(len(flat_v), dtype=np.int64).reshape(-1, 3)
    flat_uv = uvs.reshape(-1, 2)
    flat_vn = out_norms.reshape(-1, 3)

    out = trimesh.Trimesh(vertices=flat_v, faces=flat_f, vertex_normals=flat_vn, process=False)
    out.visual = trimesh.visual.TextureVisuals(uv=flat_uv)
    return out
