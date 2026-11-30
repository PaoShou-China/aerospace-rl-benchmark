"""High-fidelity atmospheric vehicle models & 3D environments for visualize.py.

Replaces blocky primitive airframes and flat green-noise ground planes with:
  - Sculpted NACA-airfoil wings, 3-blade scimitar props, open-lattice titanium
    grid fins, parabolic De Laval rocket bells, and a real 3D stealth fighter
    target with twin afterburners.
  - Bespoke 3D environments: ETH-style indoor MoCap studio (quadx), minimalist
    urban plaza with architectural towers & UGV rover (quadx_track), sculpted
    3D alpine mountain valley & paved airfield (fixedwing / quadplane),
    SpaceX-style ocean drone ship ASDS (rocket), and above-the-clouds sky
    engagement (missile).
"""

from __future__ import annotations

import math
import numpy as np
import trimesh


def _rot(axis, deg: float):
    return trimesh.transformations.rotation_matrix(math.radians(deg), axis)


def _xf(mesh: trimesh.Trimesh, pos=(0.0, 0.0, 0.0), rot=None) -> trimesh.Trimesh:
    if rot is not None:
        mesh.apply_transform(rot)
    mesh.apply_translation(pos)
    return mesh


def _box(size, pos=(0.0, 0.0, 0.0), rot=None) -> trimesh.Trimesh:
    return _xf(trimesh.creation.box(extents=size), pos, rot)


def _cyl(radius: float, height: float, pos=(0.0, 0.0, 0.0), rot=None, n: int = 28) -> trimesh.Trimesh:
    return _xf(trimesh.creation.cylinder(radius=radius, height=height, sections=n), pos, rot)


def _cone(radius: float, height: float, pos=(0.0, 0.0, 0.0), rot=None, n: int = 28) -> trimesh.Trimesh:
    return _xf(trimesh.creation.cone(radius=radius, height=height, sections=n), pos, rot)


def _sph(radius: float, pos=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), sub: int = 2) -> trimesh.Trimesh:
    m = trimesh.creation.icosphere(subdivisions=sub, radius=radius)
    m.apply_scale(scale)
    m.apply_translation(pos)
    return m


def _rod(p0, p1, radius: float, n: int = 12) -> trimesh.Trimesh:
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return _sph(radius, p0, sub=1)
    mid = 0.5 * (p0 + p1)
    u = d / L
    ax = np.cross((0.0, 0.0, 1.0), u)
    s = float(np.linalg.norm(ax))
    if s < 1e-9:
        rot = _rot((1, 0, 0), 180.0) if u[2] < 0 else None
    else:
        rot = trimesh.transformations.rotation_matrix(math.acos(np.clip(u[2], -1.0, 1.0)), ax / s)
    return _cyl(radius, L, mid, rot, n=n)


def _loft_x(sections, n: int = 32) -> trimesh.Trimesh:
    """Smooth elliptical body loft along X: sections = [(x, ry, rz, zc), ...]."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    verts = []
    for x, ry, rz, zc in sections:
        ring = np.stack((np.full(n, x), ry * ca, zc + rz * sa), axis=-1)
        verts.append(ring)
    verts = np.vstack(verts)
    faces = []
    ns = len(sections)
    for s in range(ns - 1):
        b0, b1 = s * n, (s + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    # Cap front & back
    c0 = len(verts)
    c1 = c0 + 1
    verts = np.vstack((
        verts,
        [[sections[0][0], 0.0, sections[0][3]], [sections[-1][0], 0.0, sections[-1][3]]],
    ))
    for i in range(n):
        j = (i + 1) % n
        faces.append((c0, j, i))
        faces.append((c1, (ns - 1) * n + i, (ns - 1) * n + j))
    m = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    m.fix_normals()
    return m


def _loft_z(sections, n: int = 36) -> trimesh.Trimesh:
    """Smooth circular revolution body along Z: sections = [(z, r), ...]."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    verts = []
    for z, r in sections:
        verts.append(np.stack((r * ca, r * sa, np.full(n, z)), axis=-1))
    verts = np.vstack(verts)
    faces = []
    ns = len(sections)
    for s in range(ns - 1):
        b0, b1 = s * n, (s + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    c0, c1 = len(verts), len(verts) + 1
    verts = np.vstack((verts, [[0.0, 0.0, sections[0][0]], [0.0, 0.0, sections[-1][0]]]))
    for i in range(n):
        j = (i + 1) % n
        faces.append((c0, j, i))
        faces.append((c1, (ns - 1) * n + i, (ns - 1) * n + j))
    m = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    m.fix_normals()
    return m


def _airfoil_coords(n_pts: int = 18, thickness: float = 0.13, camber: float = 0.025) -> np.ndarray:
    """Closed 2D NACA-like cambered airfoil loop in (u in [0,1] from LE->TE, w thickness)."""
    beta = np.linspace(0.0, np.pi, n_pts)
    x = 0.5 * (1.0 - np.cos(beta))  # cosine spacing clusters points at LE & TE
    yt = 5.0 * thickness * (
        0.2969 * np.sqrt(np.maximum(x, 1e-9))
        - 0.1260 * x
        - 0.3516 * x ** 2
        + 0.2843 * x ** 3
        - 0.1036 * x ** 4
    )
    yc = camber * 4.0 * x * (1.0 - x)
    # Upper surface LE->TE, then lower surface TE->LE
    ux = x
    uz = yc + yt
    lx = x[-2:0:-1]
    lz = (yc - yt)[-2:0:-1]
    return np.stack((np.concatenate((ux, lx)), np.concatenate((uz, lz))), axis=-1)


def m_airfoil_wing(stations, thickness: float = 0.13, camber: float = 0.025) -> trimesh.Trimesh:
    """Loft a smooth 3D airfoil wing across spanwise stations:
    stations = [(y, x_le, chord, z_offset), ...] sorted monotonically in y.
    """
    prof = _airfoil_coords(n_pts=14, thickness=thickness, camber=camber)
    m = len(prof)
    rings = []
    for y, x_le, chord, z_off in stations:
        xs = x_le - prof[:, 0] * chord
        ys = np.full(m, y)
        zs = z_off + prof[:, 1] * chord
        rings.append(np.stack((xs, ys, zs), axis=-1))
    verts = np.vstack(rings)
    faces = []
    ns = len(stations)
    for s in range(ns - 1):
        b0, b1 = s * m, (s + 1) * m
        for i in range(m):
            j = (i + 1) % m
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    # Cap root & tip
    c0, c1 = len(verts), len(verts) + 1
    verts = np.vstack((verts, [rings[0].mean(0), rings[-1].mean(0)]))
    for i in range(m):
        j = (i + 1) % m
        faces.append((c0, j, i))
        faces.append((c1, (ns - 1) * m + i, (ns - 1) * m + j))
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    return mesh


def m_vfin_airfoil(stations, thickness: float = 0.10) -> trimesh.Trimesh:
    """Loft a symmetric airfoil vertical fin across z stations:
    stations = [(z, x_le, chord, y_offset), ...]
    """
    prof = _airfoil_coords(n_pts=12, thickness=thickness, camber=0.0)
    m = len(prof)
    rings = []
    for z, x_le, chord, y_off in stations:
        xs = x_le - prof[:, 0] * chord
        ys = y_off + prof[:, 1] * chord
        zs = np.full(m, z)
        rings.append(np.stack((xs, ys, zs), axis=-1))
    verts = np.vstack(rings)
    faces = []
    ns = len(stations)
    for s in range(ns - 1):
        b0, b1 = s * m, (s + 1) * m
        for i in range(m):
            j = (i + 1) % m
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    c0, c1 = len(verts), len(verts) + 1
    verts = np.vstack((verts, [rings[0].mean(0), rings[-1].mean(0)]))
    for i in range(m):
        j = (i + 1) % m
        faces.append((c0, j, i))
        faces.append((c1, (ns - 1) * m + i, (ns - 1) * m + j))
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    return mesh


def _loft_prop_blade(radius: float, pitch_deg: float, width_ratio: float, thick_ratio: float,
                     s_stations: list[float]) -> trimesh.Trimesh:
    """Continuously lofted 3D twisted scimitar airfoil propeller blade along +X.

    Produces an organic DJI / Skydio / T-Motor low-noise curved blade with
    smooth root-to-tip chord flare, aerodynamic washout twist, curved scimitar
    sweep, and tapered airfoil cross-section (zero stair-step boxes!).
    """
    prof = _airfoil_coords(n_pts=8, thickness=1.0, camber=0.025)
    # Center profile around quarter-chord (u=0.30) so pitch twists about aero center
    u_c = prof[:, 0] - 0.30
    w_c = prof[:, 1]
    m = len(prof)
    rings = []
    w_max = radius * width_ratio

    for s in s_stations:
        r = radius * s
        # Smooth organic chord envelope: narrow oval root shank -> wide mid-blade -> rounded tip
        if s < 0.24:
            t_in = (s - 0.12) / 0.12
            t_in = max(0.0, min(1.0, t_in))
            c_env = 0.30 + 0.56 * (t_in * t_in * (3.0 - 2.0 * t_in))
        else:
            t_out = (s - 0.24) / 0.76
            c_env = (0.86 + 0.24 * math.sin(math.pi * min(t_out * 1.15, 1.0))) * (
                max(0.06, 1.0 - max(0.0, (t_out - 0.48) / 0.52) ** 2.2)
            )
        chord = max(radius * 0.022, w_max * c_env)
        # Tapered airfoil thickness: thicker structural shank -> razor-thin aero tip
        th_local = chord * (0.15 * (1.0 - s) + 0.045 * s)
        th_local = max(th_local, thick_ratio * 0.55)
        # Aerodynamic washout twist (steeper near hub, flatter at high-speed tip)
        twist = math.radians(pitch_deg * (1.42 - 0.80 * s))
        ct, st = math.cos(twist), math.sin(twist)
        # Graceful scimitar sweep curving smoothly aft toward the tip
        sweep_y = radius * (0.042 * math.sin(math.pi * s) - 0.088 * (s ** 2.1))
        # Local blade cross-section: chord along Y, thickness along Z, twisted about X
        ly = -u_c * chord
        lz = w_c * th_local
        ry = ly * ct - lz * st + sweep_y
        rz = ly * st + lz * ct
        xs = np.full(m, r, dtype=np.float64)
        rings.append(np.stack((xs, ry, rz), axis=-1))

    verts = np.vstack(rings)
    faces = []
    ns = len(s_stations)
    for k in range(ns - 1):
        b0, b1 = k * m, (k + 1) * m
        for i in range(m):
            j = (i + 1) % m
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    # Cap inner root & outer tip
    c0, c1 = len(verts), len(verts) + 1
    verts = np.vstack((verts, [rings[0].mean(0), rings[-1].mean(0)]))
    for i in range(m):
        j = (i + 1) % m
        faces.append((c0, j, i))
        faces.append((c1, (ns - 1) * m + i, (ns - 1) * m + j))
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    return mesh


def m_scimitar_prop(radius: float, blades: int = 3, pitch: float = 18.0, width: float = 0.145, thick: float = 0.0012):
    """Continuously lofted 3-blade twisted airfoil scimitar propeller + machined bullet spinner."""
    blade_parts = []
    tip_parts = []
    s_main = [0.12, 0.18, 0.26, 0.38, 0.52, 0.66, 0.78, 0.89]
    s_tip = [0.89, 0.94, 0.98, 1.00]
    base_main = _loft_prop_blade(radius, pitch, width, thick, s_main)
    base_tip = _loft_prop_blade(radius, pitch, width, thick, s_tip)
    for b in range(blades):
        rot = _rot((0, 0, 1), 360.0 * b / blades)
        bm = base_main.copy()
        bm.apply_transform(rot)
        blade_parts.append(bm)
        tm = base_tip.copy()
        tm.apply_transform(rot)
        tip_parts.append(tm)
    hub_r = max(radius * 0.145, 0.0032)
    hub_h = max(radius * 0.12, thick * 2.8)
    hub = _loft_z([
        (-hub_h * 0.35, hub_r * 0.95),
        (0.0, hub_r * 1.04),
        (hub_h * 0.45, hub_r * 0.86),
        (hub_h * 0.88, hub_r * 0.45),
        (hub_h * 1.15, hub_r * 0.12),
    ], n=24)
    return trimesh.util.concatenate(blade_parts), trimesh.util.concatenate(tip_parts), hub


# ===========================================================================
# 1. HIGH-DETAIL ATMOSPHERIC VEHICLE MODELS
# ===========================================================================

def build_quadrotor_hq() -> dict:
    """Sleek DJI/Skydio-inspired autonomous carbon-fiber quadrotor with spline-smooth shell."""
    g: dict[str, list] = {}
    add = lambda k, m: g.setdefault(k, []).append(m)

    # Chamfered carbon lower chassis plate & rear electronics spine
    add("carbon", _loft_x([
        (0.032, 0.012, 0.0022, -0.0032),
        (0.022, 0.022, 0.0026, -0.0032),
        (0.000, 0.024, 0.0028, -0.0032),
        (-0.022, 0.022, 0.0026, -0.0032),
        (-0.033, 0.012, 0.0022, -0.0032),
    ], n=24))
    # 12-station x 36-segment spline-smooth molded satin-white aerodynamic fuselage canopy
    add("white", _loft_x([
        (0.035, 0.0035, 0.0022, 0.0010),
        (0.031, 0.0095, 0.0052, 0.0024),
        (0.025, 0.0155, 0.0080, 0.0038),
        (0.017, 0.0198, 0.0098, 0.0048),
        (0.008, 0.0218, 0.0108, 0.0054),
        (-0.002, 0.0220, 0.0108, 0.0054),
        (-0.012, 0.0210, 0.0100, 0.0050),
        (-0.021, 0.0185, 0.0086, 0.0044),
        (-0.028, 0.0145, 0.0066, 0.0034),
        (-0.033, 0.0092, 0.0044, 0.0024),
        (-0.036, 0.0040, 0.0022, 0.0016),
    ], n=36))
    # Flush sleek dark-carbon recessed dorsal vent & low-profile RTK/GPS dome (NO blocky blue bar!)
    add("dark", _loft_x([
        (0.018, 0.0040, 0.0012, 0.0148),
        (0.004, 0.0068, 0.0015, 0.0156),
        (-0.012, 0.0062, 0.0014, 0.0152),
        (-0.024, 0.0036, 0.0010, 0.0132),
    ], n=16))
    add("blue", _cyl(0.0046, 0.0014, (-0.006, 0.0, 0.0164), n=20))
    # Front smoked-glass stereo obstacle-avoidance visor + gimbal optical camera lens
    add("glass", _sph(1.0, (0.031, 0.0, 0.0018), (0.0065, 0.0122, 0.0054), sub=3))
    add("metal", _cyl(0.0034, 0.0042, (0.0345, 0.0, 0.0012), _rot((0, 1, 0), 90), n=20))
    add("glass", _sph(0.0028, (0.0365, 0.0, 0.0012), sub=2))
    # Underslung compact LiPo smart battery pack with subtle gold contact latch
    add("battery", _loft_x([
        (0.018, 0.014, 0.0045, -0.0075),
        (0.012, 0.016, 0.0050, -0.0078),
        (-0.016, 0.016, 0.0050, -0.0078),
        (-0.022, 0.013, 0.0042, -0.0074),
    ], n=16))
    add("gold", _box((0.003, 0.0165, 0.0055), (-0.004, 0.0, -0.0078)))
    # Four sculpted aero carbon arms + sleek wide-pancake brushless outrunner motors
    for sx, sy in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
        tx, ty = sx * 0.0315, sy * 0.0315
        arm_ang = math.degrees(math.atan2(ty, tx))
        # Tapered flattened aerodynamic carbon boom
        arm_len = math.hypot(tx - sx * 0.010, ty - sy * 0.010)
        arm = _box((arm_len, 0.0048, 0.0028), (0.5 * (tx + sx * 0.010), 0.5 * (ty + sy * 0.010), 0.0005),
                   _rot((0, 0, 1), arm_ang))
        add("carbon", arm)
        # Wide low-profile brushless pancake motor housing + recessed copper stator + brushed top bell
        add("carbon", _cyl(0.0068, 0.0032, (tx, ty, 0.0020), n=24))
        add("gold", _cyl(0.0054, 0.0022, (tx, ty, 0.0046), n=24))
        add("motor", _cyl(0.0066, 0.0044, (tx, ty, 0.0076), n=28))
        add("metal", _cyl(0.0058, 0.0010, (tx, ty, 0.0101), n=24))
        add("metal", _cyl(0.0014, 0.0032, (tx, ty, 0.0118), n=16))
        # Subtle under-pod navigation LED beacon (cyan front, red rear)
        add("ledb" if sx > 0 else "led", _cyl(0.0034, 0.0016, (tx, ty, -0.0002), n=16))
    # Sleek dual-arch composite landing skids (clean DJI-style skis instead of 4 pin sticks)
    for sy in (-1.0, 1.0):
        add("carbon", _rod((0.012, sy * 0.014, -0.004), (0.018, sy * 0.022, -0.0185), 0.0014, n=12))
        add("carbon", _rod((-0.014, sy * 0.014, -0.004), (-0.018, sy * 0.022, -0.0185), 0.0014, n=12))
        add("carbon", _rod((0.026, sy * 0.022, -0.0185), (-0.026, sy * 0.022, -0.0185), 0.0015, n=12))
        add("metal", _sph(0.0017, (0.026, sy * 0.022, -0.0185), sub=1))
        add("metal", _sph(0.0017, (-0.026, sy * 0.022, -0.0185), sub=1))
    # Dual rear micro telemetry antennas
    for sy in (-1.0, 1.0):
        add("dark", _rod((-0.026, sy * 0.007, 0.005), (-0.036, sy * 0.013, 0.016), 0.0006, n=8))
    return g


def build_fixedwing_hq() -> dict:
    """Sleek modern composite UAV trainer (DA40 / aero-research inspired) with NACA airfoil wings."""
    g: dict[str, list] = {}
    add = lambda k, m: g.setdefault(k, []).append(m)

    # Sculpted 32-seg smooth composite fuselage
    add("white", _loft_x([
        (0.760, 0.014, 0.014, 0.004),
        (0.720, 0.052, 0.056, 0.006),
        (0.610, 0.082, 0.092, 0.012),
        (0.420, 0.102, 0.114, 0.022),
        (0.180, 0.104, 0.118, 0.024),
        (-0.120, 0.090, 0.104, 0.026),
        (-0.420, 0.062, 0.076, 0.034),
        (-0.660, 0.034, 0.048, 0.046),
        (-0.785, 0.014, 0.022, 0.054),
    ], n=32))
    # Metallic spinner nosecone + dark cooling intake lip
    add("metal", _loft_x([
        (0.835, 0.004, 0.004, 0.004),
        (0.795, 0.028, 0.028, 0.004),
        (0.750, 0.044, 0.044, 0.004),
    ], n=24))
    add("dark", _box((0.025, 0.078, 0.032), (0.725, 0.0, -0.024)))
    # Sculpted panoramic tinted canopy
    add("glass", _loft_x([
        (0.510, 0.028, 0.018, 0.088),
        (0.380, 0.082, 0.058, 0.098),
        (0.200, 0.088, 0.064, 0.102),
        (0.020, 0.070, 0.048, 0.096),
        (-0.140, 0.025, 0.016, 0.086),
    ], n=24))
    # Sleek navy + vermilion fuselage livery stripes
    for sy in (-1.0, 1.0):
        add("blue", _box((0.880, 0.005, 0.022), (0.060, sy * 0.102, 0.010)))
        add("orange", _box((0.800, 0.006, 0.009), (0.040, sy * 0.103, 0.025)))
    # Cambered NACA airfoil high wings (root -> mid -> tip) + upswept winglets
    for s in (-1.0, 1.0):
        st_in = [
            (0.03 * s, 0.16, 0.34, 0.142),
            (0.55 * s, 0.11, 0.29, 0.168),
        ]
        st_out = [
            (0.55 * s, 0.11, 0.21, 0.168),
            (0.92 * s, 0.04, 0.14, 0.188),
        ]
        if s < 0:
            st_in.reverse()
            st_out.reverse()
        add("white", m_airfoil_wing(st_in, thickness=0.13, camber=0.028))
        add("white", m_airfoil_wing(st_out, thickness=0.12, camber=0.025))
        # Swept aero winglets
        wl = m_vfin_airfoil([
            (0.184, 0.035, 0.135, 0.92 * s),
            (0.285, -0.020, 0.075, 0.945 * s),
        ], thickness=0.09)
        add("blue", wl)
        # Wingtip nav strobe LEDs
        add("led" if s < 0 else "ledg", _sph(0.015, (0.02, 0.925 * s, 0.190), sub=2))
        # Aero strut & streamlined wheel pants
        add("metal", _rod((0.05, 0.095 * s, -0.065), (0.02, 0.46 * s, 0.155), 0.008, n=10))
        add("metal", _rod((0.04, 0.095 * s, -0.055), (0.02, 0.22 * s, -0.172), 0.010, n=12))
        add("white", _sph(1.0, (0.02, 0.22 * s, -0.185), (0.088, 0.026, 0.034), sub=2))
        add("carbon", _cyl(0.026, 0.016, (0.02, 0.22 * s, -0.200), _rot((1, 0, 0), 90), n=16))
    # Nose gear + fairing
    add("metal", _rod((0.56, 0.0, -0.058), (0.56, 0.0, -0.168), 0.010, n=12))
    add("white", _sph(1.0, (0.56, 0.0, -0.180), (0.075, 0.022, 0.030), sub=2))
    # Swept airfoil vertical fin (straight vertical hinge line at x_te = -0.720) + horizontal stabilizer
    add("blue", m_vfin_airfoil([
        (0.055, -0.520, 0.200, 0.0),
        (0.320, -0.610, 0.110, 0.0),
    ], thickness=0.10))
    add("led", _sph(0.012, (-0.70, 0.0, 0.328), sub=2))
    add("white", m_airfoil_wing([
        (-0.33, -0.61, 0.11, 0.068),
        (0.00, -0.57, 0.15, 0.068),
        (0.33, -0.61, 0.11, 0.068),
    ], thickness=0.10, camber=0.0))
    return g


def build_quadplane_hq() -> dict:
    """Sleek composite hybrid VTOL (Quantum-Systems / Wingtra aesthetic) with NACA airfoil wings."""
    g: dict[str, list] = {}
    add = lambda k, m: g.setdefault(k, []).append(m)

    # Sculpted teardrop aero fuselage pod
    add("white", _loft_x([
        (0.670, 0.012, 0.012, 0.000),
        (0.620, 0.048, 0.048, 0.002),
        (0.500, 0.078, 0.082, 0.006),
        (0.260, 0.092, 0.096, 0.010),
        (-0.080, 0.090, 0.094, 0.012),
        (-0.380, 0.074, 0.080, 0.014),
        (-0.580, 0.046, 0.052, 0.016),
        (-0.680, 0.026, 0.028, 0.016),
    ], n=32))
    # Dark smoked nose sensor canopy + under-nose EO/IR stabilized gimbal ball
    add("glass", _loft_x([
        (0.520, 0.032, 0.016, 0.072),
        (0.340, 0.068, 0.044, 0.084),
        (0.140, 0.060, 0.036, 0.082),
        (0.000, 0.022, 0.012, 0.074),
    ], n=24))
    add("carbon", _cyl(0.024, 0.028, (0.490, 0.0, -0.082), n=16))
    add("glass", _sph(0.030, (0.490, 0.0, -0.105), sub=2))
    add("metal", _cyl(0.012, 0.014, (0.516, 0.0, -0.105), _rot((0, 1, 0), 90), n=16))
    # Pusher motor nacelle & metallic spinner at aft pod
    add("carbon", _cyl(0.038, 0.055, (-0.675, 0.0, 0.016), _rot((0, 1, 0), 90), n=24))
    add("metal", _cone(0.036, 0.060, (-0.725, 0.0, 0.016), _rot((0, 1, 0), -90), n=24))

    for s in (-1.0, 1.0):
        # Tapered cambered NACA airfoil wing + swept winglet
        st_in = [
            (0.04 * s, -0.16, 0.34, 0.095),
            (0.55 * s, -0.22, 0.28, 0.114),
        ]
        st_out = [
            (0.55 * s, -0.22, 0.21, 0.114),
            (0.92 * s, -0.28, 0.14, 0.128),
        ]
        if s < 0:
            st_in.reverse()
            st_out.reverse()
        add("white", m_airfoil_wing(st_in, thickness=0.13, camber=0.028))
        add("white", m_airfoil_wing(st_out, thickness=0.12, camber=0.025))
        add("blue", m_vfin_airfoil([
            (0.125, -0.285, 0.135, 0.92 * s),
            (0.245, -0.355, 0.075, 0.955 * s),
        ], thickness=0.09))
        add("led" if s < 0 else "ledg", _sph(0.015, (-0.30, 0.925 * s, 0.132), sub=2))
        # Tapered carbon twin lift booms + streamlined aero motor nacelles
        add("carbon", _rod((0.26, 0.50 * s, 0.112), (-1.08, 0.50 * s, 0.112), 0.017, n=16))
        for mx in (0.050, -0.950):
            add("white", _sph(1.0, (mx, 0.50 * s, 0.145), (0.075, 0.034, 0.040), sub=2))
            add("motor", _cyl(0.024, 0.028, (mx, 0.50 * s, 0.180), n=20))
            add("gold", _cyl(0.021, 0.010, (mx, 0.50 * s, 0.172), n=20))
            add("metal", _cyl(0.005, 0.026, (mx, 0.50 * s, 0.204), n=12))
        # Swept twin airfoil vertical tail fins (vertical hinge line at x_te = -1.12)
        add("blue", m_vfin_airfoil([
            (0.085, -0.96, 0.16, 0.50 * s),
            (0.320, -1.02, 0.10, 0.50 * s),
        ], thickness=0.10))
        # Sleek twin-strut composite landing skids (front + rear struts cleanly connected!)
        add("carbon", _rod((0.24, 0.08 * s, -0.068), (0.28, 0.15 * s, -0.150), 0.0085, n=10))
        add("carbon", _rod((-0.08, 0.08 * s, -0.068), (-0.12, 0.15 * s, -0.150), 0.0085, n=10))
        add("carbon", _rod((0.36, 0.15 * s, -0.150), (-0.24, 0.15 * s, -0.150), 0.0095, n=10))
    # Airfoil H-tail horizontal stabilizer (straight hinge line at x_te = -1.12)
    add("white", m_airfoil_wing([
        (-0.50, -1.01, 0.11, 0.262),
        (0.00, -1.01, 0.11, 0.262),
        (0.50, -1.01, 0.11, 0.262),
    ], thickness=0.10, camber=0.0))
    return g


def build_rocket_hq() -> dict:
    """Falcon-9 Block 5 inspired reusable booster with sculpted leg fairings & octaweb."""
    g: dict[str, list] = {}
    add = lambda k, m: g.setdefault(k, []).append(m)

    # Ultra-smooth 48-seg main LOX/RP-1 tank (subtle lower soot transition, zero flat black boxes!)
    add("white", _loft_z([
        (-0.85, 0.190),
        (1.30, 0.190),
        (2.04, 0.190),
    ], n=48))
    add("shell", _loft_z([
        (-1.45, 0.190),
        (-0.85, 0.190),
    ], n=48))
    add("grey", _loft_z([
        (-2.34, 0.206),
        (-2.12, 0.204),
        (-1.95, 0.192),
        (-1.45, 0.190),
    ], n=48))
    # Carbon-fiber Block 5 interstage with titanium separation flange
    add("carbon", _loft_z([
        (2.04, 0.196),
        (2.38, 0.196),
    ], n=48))
    add("metal", _cyl(0.199, 0.026, (0.0, 0.0, 2.045), n=48))
    add("white", _cyl(0.200, 0.022, (0.0, 0.0, 2.390), n=48))
    add("carbon", _cyl(0.194, 0.032, (0.0, 0.0, 1.280), n=48))
    # Aerodynamic LOX/telemetry raceway fairing along -X
    add("shell", _box((0.032, 0.036, 3.25), (-0.196, 0.0, 0.50)))
    add("metal", _cone(0.022, 0.075, (-0.196, 0.0, 2.16), None, n=12))
    # Cold-gas N2 thruster pods + grid-fin actuator housings
    for k in range(4):
        ang = 45.0 + 90.0 * k
        pod = _sph(1.0, (0.215, 0.0, 1.78), (0.045, 0.038, 0.075), sub=2)
        pod.apply_transform(_rot((0, 0, 1), ang))
        add("carbon", pod)
        act = _cyl(0.034, 0.085, (0.205, 0.0, 2.01), n=16)
        act.apply_transform(_rot((0, 0, 1), ang))
        add("metal", act)
    # Four sculpted tapered carbon-fiber aero landing legs + chrome hydraulic pistons + foot pads
    for k in range(4):
        ang = math.radians(45.0 + 90.0 * k)
        c, s = math.cos(ang), math.sin(ang)
        # Main tapered aero leg beam
        add("carbon", _rod((0.205 * c, 0.205 * s, -2.06), (0.585 * c, 0.585 * s, -2.615), 0.038, n=14))
        # Upper A-frame chrome telescoping hydraulic piston
        add("metal", _rod((0.200 * c, 0.200 * s, -1.15), (0.480 * c, 0.480 * s, -2.44), 0.013, n=12))
        add("carbon", _rod((0.202 * c, 0.202 * s, -1.15), (0.310 * c, 0.310 * s, -1.68), 0.022, n=12))
        # Lower hinge & flat articulated landing footpad
        add("metal", _cyl(0.044, 0.050, (0.210 * c, 0.210 * s, -2.07), n=14))
        add("carbon", _cyl(0.072, 0.024, (0.595 * c, 0.595 * s, -2.632), n=16))
    # Metallic thermal baseplate ring
    add("metal", _cyl(0.210, 0.048, (0.0, 0.0, -2.335), n=48))
    return g


def build_gridfin_lattice() -> list[trimesh.Trimesh]:
    """True deployed Falcon 9 open-lattice titanium waffle grid fin in local hinge coords.

    Hinge origin (0, 0, 0) sits on the booster interstage actuator; the fin extends
    radially outward along +X so descending airflow along Z passes through open
    waffle cells, and pivots cleanly about its radial shaft (local +X).
    """
    parts = []
    # Root actuator shaft along +X
    parts.append(_cyl(0.017, 0.082, (0.041, 0.0, 0.0), _rot((0, 1, 0), 90), n=12))
    # Hollow outer titanium perimeter box extending radially from x=0.072 to x=0.332
    xc = 0.202
    len_x, w_y, h_z, t = 0.260, 0.230, 0.056, 0.011
    parts.append(_box((t, w_y, h_z), (xc - len_x * 0.5, 0.0, 0.0)))
    parts.append(_box((t, w_y, h_z), (xc + len_x * 0.5, 0.0, 0.0)))
    parts.append(_box((len_x, t, h_z), (xc, w_y * 0.5, 0.0)))
    parts.append(_box((len_x, t, h_z), (xc, -w_y * 0.5, 0.0)))
    # Open criss-cross internal titanium waffle vanes (sky visible through cells!)
    for dx in (-0.078, -0.026, 0.026, 0.078):
        parts.append(_box((0.008, w_y - t, h_z * 0.92), (xc + dx, 0.0, 0.0)))
    for dy in (-0.070, 0.0, 0.070):
        parts.append(_box((len_x - t, 0.008, h_z * 0.92), (xc, dy, 0.0)))
    return parts


def build_engine_bells() -> list[trimesh.Trimesh]:
    """9 sculpted parabolic De Laval Merlin-style engine bells in Octaweb cluster."""
    def _bell(cx, cy, z_top, r_throat, r_exit, h):
        m = _loft_z([
            (z_top - h, r_exit),
            (z_top - h * 0.62, r_exit * 0.84),
            (z_top - h * 0.28, r_exit * 0.56),
            (z_top, r_throat),
        ], n=20)
        m.apply_translation((cx, cy, 0.0))
        return m

    bells = [_bell(0.0, 0.0, -2.26, 0.042, 0.088, 0.24)]
    for k in range(8):
        a = math.radians(22.5 + 45.0 * k)
        bells.append(_bell(0.138 * math.cos(a), 0.138 * math.sin(a), -2.28, 0.028, 0.056, 0.19))
    return bells


def build_missile_hq() -> dict:
    """AIM-120D supersonic interceptor: von Karman ogive nose, clipped-delta diamond wings."""
    g: dict[str, list] = {}
    add = lambda k, m: g.setdefault(k, []).append(m)

    # Smooth ghost-grey missile body + tapered boat-tail
    add("shell", _loft_x([
        (-1.42, 0.072, 0.072, 0.0),
        (-1.26, 0.100, 0.100, 0.0),
        (1.12, 0.100, 0.100, 0.0),
    ], n=36))
    # Ceramic white von Karman tangent-ogive radome nose
    add("white", _loft_x([
        (1.12, 0.100, 0.100, 0.0),
        (1.28, 0.090, 0.090, 0.0),
        (1.44, 0.066, 0.066, 0.0),
        (1.56, 0.032, 0.032, 0.0),
        (1.63, 0.008, 0.008, 0.0),
    ], n=36))
    # Metallic exhaust nozzle + dark throat
    add("metal", _cyl(0.068, 0.060, (-1.44, 0.0, 0.0), _rot((0, 1, 0), 90), n=24))
    add("dark", _cyl(0.052, 0.040, (-1.46, 0.0, 0.0), _rot((0, 1, 0), 90), n=20))
    # Yellow live-warhead & brown rocket-motor tactical bands
    add("band", _cyl(0.102, 0.038, (0.68, 0.0, 0.0), _rot((0, 1, 0), 90), n=36))
    add("orange", _cyl(0.102, 0.038, (-0.38, 0.0, 0.0), _rot((0, 1, 0), 90), n=36))
    # Supersonic clipped-delta mid-body wings (cruciform X)
    for deg in (45.0, 135.0, 225.0, 315.0):
        wing = m_vfin_airfoil([
            (0.096, 0.56, 0.62, 0.0),
            (0.320, 0.08, 0.16, 0.0),
        ], thickness=0.07)
        wing.apply_transform(_rot((1, 0, 0), deg))
        add("white", wing)
    # Dorsal guidance cable raceway
    add("grey", _box((1.75, 0.032, 0.022), (-0.05, 0.0, 0.104)))
    return g


def build_fighter_target_hq() -> dict:
    """Sculpted 3D twin-tail stealth fighter jet (10x display scale) replacing the 4 red boxes."""
    g: dict[str, list] = {}
    add = lambda k, m: g.setdefault(k, []).append(m)

    # Chined stealth fuselage loft (~125 m length at 10x scale)
    add("red", _loft_x([
        (68.0, 1.2, 1.0, 0.0),
        (54.0, 4.8, 3.8, 0.2),
        (36.0, 9.2, 6.2, 0.5),
        (10.0, 13.5, 7.6, 0.6),
        (-22.0, 14.0, 7.2, 0.4),
        (-50.0, 11.5, 5.8, 0.2),
        (-62.0, 9.0, 4.6, 0.0),
    ], n=28))
    # Dark radome tip + golden-tinted bubble canopy
    add("dark", _cone(4.6, 16.0, (62.0, 0.0, 0.2), _rot((0, 1, 0), 90), n=24))
    add("gold", _loft_x([
        (46.0, 2.2, 1.4, 5.2),
        (32.0, 5.2, 4.4, 6.4),
        (14.0, 4.8, 3.8, 6.2),
        (0.0, 2.2, 1.4, 5.2),
    ], n=20))
    # Swept clipped-delta main wings + horizontal stabilators + canted twin vertical tails
    for s in (-1.0, 1.0):
        st_w = [(10.0 * s, 26.0, 56.0, 0.0), (76.0 * s, -8.0, 18.0, 0.0)]
        if s < 0:
            st_w.reverse()
        add("red", m_airfoil_wing(st_w, thickness=0.07, camber=0.0))
        st_h = [(10.0 * s, -36.0, 24.0, 0.5), (42.0 * s, -52.0, 10.0, 0.5)]
        if s < 0:
            st_h.reverse()
        add("grey", m_airfoil_wing(st_h, thickness=0.07, camber=0.0))
        # Canted twin vertical tail
        vtail = m_vfin_airfoil([
            (3.0, -34.0, 24.0, 9.5 * s),
            (28.0, -50.0, 11.0, 17.5 * s),
        ], thickness=0.08)
        add("red", vtail)
        # Side intake fairing + twin afterburner nozzle & bright glowing flame core
        add("dark", _box((24.0, 5.5, 6.0), (22.0, 11.8 * s, -1.0)))
        add("metal", _cyl(3.8, 12.0, (-64.0, 4.8 * s, 0.0), _rot((0, 1, 0), 90), n=18))
        add("orange", _cone(3.2, 18.0, (-76.0, 4.8 * s, 0.0), _rot((0, 1, 0), -90), n=16))
    return g


def build_ugv_target_hq() -> dict:
    """Modern 4-wheel unmanned ground rover (Clearpath Husky aesthetic) for quadx_track."""
    g: dict[str, list] = {}
    add = lambda k, m: g.setdefault(k, []).append(m)

    # Sculpted chamfered lower chassis + crimson-red payload deck + matte dark bumper
    add("white", _loft_x([
        (0.74, 0.36, 0.14, 0.38),
        (0.58, 0.44, 0.20, 0.42),
        (-0.56, 0.44, 0.20, 0.42),
        (-0.72, 0.38, 0.16, 0.40),
    ], n=16))
    add("red", _box((1.06, 0.76, 0.12), (-0.02, 0.0, 0.64)))
    add("dark", _box((0.16, 0.86, 0.16), (0.72, 0.0, 0.32)))
    add("glass", _box((0.20, 0.52, 0.16), (0.56, 0.0, 0.52)))
    # Dual front LED headlights + top LiDAR mast & glowing tracking beacon
    for sy in (-0.28, 0.28):
        add("ledb", _sph(0.065, (0.78, sy, 0.36), sub=1))
    add("metal", _cyl(0.055, 0.22, (-0.08, 0.0, 0.78), n=16))
    add("dark", _cyl(0.14, 0.12, (-0.08, 0.0, 0.92), n=20))
    add("led", _sph(0.14, (-0.08, 0.0, 1.08), sub=2))
    # Four rugged rubber tires + alloy rims
    for sx in (-0.46, 0.46):
        for sy in (-0.52, 0.52):
            add("dark", _cyl(0.25, 0.19, (sx, sy, 0.25), _rot((1, 0, 0), 90), n=20))
            add("metal", _cyl(0.12, 0.21, (sx, sy, 0.25), _rot((1, 0, 0), 90), n=14))
    return g


# ===========================================================================
# 2. BESPOKE 3D ATMOSPHERIC ENVIRONMENTS (NO MORE MOLDY GREEN CARPET!)
# ===========================================================================

def build_mocap_arena(scene, gs, model_fn):
    """ETH / UZH autonomous drone flight arena: enclosed architectural MoCap studio & truss."""
    # Matte architectural dark-slate studio floor
    scene.add_entity(
        gs.morphs.Box(pos=(0.0, 0.0, -0.05), size=(32.0, 32.0, 0.10), fixed=True, collision=False),
        surface=gs.surfaces.Plastic(color=(0.075, 0.088, 0.108, 1.0), roughness=0.45, metallic=0.12),
    )
    # Enclosed matte architectural studio walls (eliminates floating floor seam!)
    wall_r = 13.5
    wall_h = 8.5
    wall_surf = gs.surfaces.Plastic(color=(0.062, 0.076, 0.098, 1.0), roughness=0.68, metallic=0.06)
    for sx in (-wall_r, wall_r):
        scene.add_entity(
            gs.morphs.Box(pos=(sx, 0.0, wall_h * 0.5), size=(0.25, wall_r * 2.0, wall_h), fixed=True, collision=False),
            surface=wall_surf,
        )
        scene.add_entity(
            gs.morphs.Box(pos=(0.0, sx, wall_h * 0.5), size=(wall_r * 2.0, 0.25, wall_h), fixed=True, collision=False),
            surface=wall_surf,
        )
        # Subtle recessed architectural accent light rail along upper studio walls
        scene.add_entity(
            gs.morphs.Box(pos=(sx * 0.985, 0.0, 5.8), size=(0.06, wall_r * 1.9, 0.055), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=(0.20, 0.62, 0.85, 1.0), emissive=(0.10, 0.34, 0.48)),
        )
        scene.add_entity(
            gs.morphs.Box(pos=(0.0, sx * 0.985, 5.8), size=(wall_r * 1.9, 0.06, 0.055), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=(0.20, 0.62, 0.85, 1.0), emissive=(0.10, 0.34, 0.48)),
        )
    # Recessed bright center test-zone border & clean crosshairs (11 m x 11 m arena)
    arena_r = 5.5
    for sx in (-arena_r, arena_r):
        scene.add_entity(
            gs.morphs.Box(pos=(sx, 0.0, 0.006), size=(0.06, arena_r * 2.0, 0.012), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=(0.24, 0.68, 0.88, 1.0), emissive=(0.12, 0.36, 0.48)),
        )
        scene.add_entity(
            gs.morphs.Box(pos=(0.0, sx, 0.006), size=(arena_r * 2.0, 0.06, 0.012), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=(0.24, 0.68, 0.88, 1.0), emissive=(0.12, 0.36, 0.48)),
        )
    # Subtle studio measurement grid inside the 11 m arena
    for v in range(-5, 6):
        if v == 0:
            col = (0.20, 0.26, 0.34, 1.0)
            w = 0.028
        else:
            col = (0.12, 0.15, 0.20, 1.0)
            w = 0.014
        scene.add_entity(
            gs.morphs.Box(pos=(float(v), 0.0, 0.003), size=(w, 11.0, 0.006), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=col),
        )
        scene.add_entity(
            gs.morphs.Box(pos=(0.0, float(v), 0.003), size=(11.0, w, 0.006), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=col),
        )
    # Four perimeter brushed-aluminum truss columns + overhead MoCap camera gantry beams
    truss_parts: dict[str, list] = {"metal": [], "dark": [], "ledb": []}
    for sx in (-arena_r, arena_r):
        for sy in (-arena_r, arena_r):
            truss_parts["metal"].append(_cyl(0.11, 6.2, (sx, sy, 3.1), n=16))
            truss_parts["dark"].append(_box((0.42, 0.42, 0.18), (sx, sy, 0.09)))
            truss_parts["ledb"].append(_sph(0.075, (sx * 0.96, sy * 0.96, 5.4), sub=1))
    for s in (-arena_r, arena_r):
        truss_parts["metal"].append(_box((arena_r * 2.0, 0.14, 0.18), (0.0, s, 6.1)))
        truss_parts["metal"].append(_box((0.14, arena_r * 2.0, 0.18), (s, 0.0, 6.1)))
    model_fn(scene, "mocap_truss", truss_parts, fixed=True)


def _add_uv_plane(scene, gs, name: str, extent: float, z: float, uv_tiles: float,
                  diff_u8: np.ndarray, norm_u8: np.ndarray,
                  roughness: float = 0.82, metallic: float = 0.05):
    """Add a rock-solid, hardware-interpolated 3D UV-mapped ground/ocean plane mesh."""
    import tempfile
    from pathlib import Path

    verts = np.array([
        (-extent, -extent, z),
        (extent, -extent, z),
        (extent, extent, z),
        (-extent, extent, z),
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    uvs = np.array([
        (0.0, uv_tiles),
        (uv_tiles, uv_tiles),
        (uv_tiles, 0.0),
        (0.0, 0.0),
    ], dtype=np.float32)
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=uvs)
    m.fix_normals()
    tdir = Path(tempfile.gettempdir()) / "pyflyt_vis_models"
    tdir.mkdir(parents=True, exist_ok=True)
    fp = tdir / f"plane_{name}.obj"
    m.export(fp)
    scene.add_entity(
        gs.morphs.Mesh(file=str(fp), collision=False, fixed=True),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.ImageTexture(image_array=diff_u8),
            normal_texture=gs.textures.ImageTexture(image_array=norm_u8),
            roughness=roughness,
            metallic=metallic,
            smooth=True,
        ),
    )


_PLAZA_TEX_CACHE = None
_OCEAN_TEX_CACHE = None
_CLOUD_TEX_CACHE = None


def _gen_plaza_maps(size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Tileable 4x4 architectural concrete plaza slabs with crisp expansion joints."""
    from scripts.pbr_assets import _fbm, _height_to_normal

    yy, xx = np.mgrid[0:size, 0:size]
    broad = _fbm(size, 6, 4, seed=811)
    fine = _fbm(size, 32, 3, seed=827)
    step = size // 4
    gx, gy = xx % step, yy % step
    joint = (gx < 3) | (gy < 3)
    px, py = xx // step, yy // step
    rng = np.random.default_rng(839)
    slab_var = rng.uniform(-0.025, 0.025, (4, 4)).astype(np.float32)[py, px]
    base = np.array((0.22, 0.24, 0.27), np.float32)[None, None, :]
    diff = base * (0.90 + 0.14 * broad[..., None] + 0.06 * fine[..., None] + slab_var[..., None])
    diff[joint] *= 0.62
    h = 0.78 + 0.08 * fine + 0.05 * broad
    h[joint] = 0.18
    return np.clip(diff * 255.0, 0, 255).astype(np.uint8), _height_to_normal(h.astype(np.float32), strength=2.2)


def _gen_ocean_maps(size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Tileable directional deep-Atlantic ocean swells with rich anisotropic normal relief."""
    from scripts.pbr_assets import _fbm, _height_to_normal

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    w1 = _fbm(size, 8, 4, seed=907)
    w2 = 0.5 + 0.5 * np.sin((xx * 18.0 + yy * 6.0 + w1 * 2.2) * 2.0 * np.pi)
    w3 = _fbm(size, 32, 3, seed=919)
    h = np.clip(0.45 * w1 + 0.35 * w2 + 0.20 * w3, 0.0, 1.0)
    deep = np.array((0.012, 0.058, 0.155), np.float32)
    crest = np.array((0.052, 0.155, 0.295), np.float32)
    diff = deep + (crest - deep) * (h ** 1.25)[..., None]
    return np.clip(diff * 255.0, 0, 255).astype(np.uint8), _height_to_normal(h.astype(np.float32), strength=5.0)


def build_sunset_ocean(scene, gs):
    """Real 3D UV-mapped ocean surface mesh (zero screen-space jitter!) for rocket."""
    global _OCEAN_TEX_CACHE
    if _OCEAN_TEX_CACHE is None:
        _OCEAN_TEX_CACHE = _gen_ocean_maps(1024)
    diff_u8, norm_u8 = _OCEAN_TEX_CACHE
    _add_uv_plane(
        scene, gs, "sunset_ocean", extent=6000.0, z=0.0, uv_tiles=48.0,
        diff_u8=diff_u8, norm_u8=norm_u8, roughness=0.14, metallic=0.32,
    )


def build_cloud_deck(scene, gs):
    """Real 3D sculpted undulating cumulus cloud-sea mesh at z=1200..1950 m for missile.

    Replaces the flat z=0 screen-space cloud plane that caused horizon seams and
    camera-pan jitter with true perspective-locked 3D volumetric cloud tops!
    """
    global _CLOUD_TEX_CACHE
    import tempfile
    from pathlib import Path
    from scripts.pbr_assets import _fbm, _height_to_normal

    extent = 22000.0
    nx, ny = 88, 88
    xs = np.linspace(-extent, extent, nx, dtype=np.float32)
    ys = np.linspace(-extent, extent, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    # Billowy multi-scale cumulus cloud-top heightfield (z = 1150..1950 m, well below 4 km dogfight)
    c1 = np.sin(xx * 0.00055 + 0.4) * np.cos(yy * 0.00048 - 0.7)
    c2 = np.abs(np.cos(xx * 0.0012 - yy * 0.0010 + 1.1))
    c3 = np.sin(xx * 0.0024 + yy * 0.0021 - 0.5) * 0.45
    billow = np.clip(0.50 + 0.42 * c1 + 0.38 * c2 + 0.20 * c3, 0.0, 1.6)
    zz = 1150.0 + 480.0 * (billow ** 1.25)

    verts = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=-1)
    u = (xx.ravel() + extent) / (2.0 * extent)
    v = 1.0 - (yy.ravel() + extent) / (2.0 * extent)
    uvs = np.stack((u, v), axis=-1).astype(np.float32)

    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    v00 = (jj * nx + ii).ravel()
    faces = np.vstack((
        np.stack((v00, v00 + 1, v00 + nx + 1), axis=-1),
        np.stack((v00, v00 + nx + 1, v00 + nx), axis=-1),
    ))
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=uvs)
    m.fix_normals()
    tdir = Path(tempfile.gettempdir()) / "pyflyt_vis_models"
    tdir.mkdir(parents=True, exist_ok=True)
    fp = tdir / "cloud_deck_3d.obj"
    m.export(fp)

    if _CLOUD_TEX_CACHE is None:
        sz = 1024
        coords = np.linspace(-extent, extent, sz, dtype=np.float32)
        gx, gy = np.meshgrid(coords, coords)
        gc1 = np.sin(gx * 0.00055 + 0.4) * np.cos(gy * 0.00048 - 0.7)
        gc2 = np.abs(np.cos(gx * 0.0012 - gy * 0.0010 + 1.1))
        gc3 = np.sin(gx * 0.0024 + gy * 0.0021 - 0.5) * 0.45
        gb = np.clip(0.50 + 0.42 * gc1 + 0.38 * gc2 + 0.20 * gc3, 0.0, 1.6) / 1.6
        n_soft = _fbm(sz, 8, 4, seed=941)
        n_puff = _fbm(sz, 24, 3, seed=953)
        c_val = np.clip(0.52 * gb + 0.32 * n_soft + 0.16 * n_puff, 0.0, 1.0)
        shadow_c = np.array((0.46, 0.54, 0.64), np.float32)
        mid_c = np.array((0.76, 0.81, 0.87), np.float32)
        sun_c = np.array((0.96, 0.97, 0.98), np.float32)
        t1 = np.clip(c_val * 1.45, 0.0, 1.0)[..., None]
        t2 = np.clip((c_val - 0.52) / 0.48, 0.0, 1.0)[..., None] ** 1.3
        diff = shadow_c + (mid_c - shadow_c) * t1
        diff = diff * (1.0 - 0.70 * t2) + sun_c * (0.70 * t2)
        diff_u8 = np.clip(diff * 255.0, 0, 255).astype(np.uint8)
        norm_u8 = _height_to_normal((0.60 * n_soft + 0.40 * n_puff).astype(np.float32), strength=1.8)
        _CLOUD_TEX_CACHE = (diff_u8, norm_u8)

    diff_u8, norm_u8 = _CLOUD_TEX_CACHE
    scene.add_entity(
        gs.morphs.Mesh(file=str(fp), collision=False, fixed=True),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.ImageTexture(image_array=diff_u8),
            normal_texture=gs.textures.ImageTexture(image_array=norm_u8),
            roughness=0.96,
            metallic=0.0,
            smooth=True,
        ),
    )


def build_urban_plaza(scene, gs, model_fn, occluders):
    """Minimalist modern urban courtyard for quadx_track: real 3D UV-textured concrete plaza & glass towers."""
    global _PLAZA_TEX_CACHE
    if _PLAZA_TEX_CACHE is None:
        _PLAZA_TEX_CACHE = _gen_plaza_maps(1024)
    diff_u8, norm_u8 = _PLAZA_TEX_CACHE
    # Real 3D perspective-locked UV-mapped architectural concrete plaza (zero jitter, zero seam!)
    _add_uv_plane(
        scene, gs, "urban_plaza", extent=320.0, z=0.0, uv_tiles=40.0,
        diff_u8=diff_u8, norm_u8=norm_u8, roughness=0.78, metallic=0.04,
    )
    # Clean raised perimeter courtyard curbs (14 cm high so zero Z-fighting with ground plane!)
    for s in (-16.0, 16.0):
        scene.add_entity(
            gs.morphs.Box(pos=(s, 0.0, 0.07), size=(0.42, 32.4, 0.14), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=(0.44, 0.47, 0.51, 1.0), roughness=0.75),
        )
        scene.add_entity(
            gs.morphs.Box(pos=(0.0, s, 0.07), size=(32.4, 0.42, 0.14), fixed=True, collision=False),
            surface=gs.surfaces.Plastic(color=(0.44, 0.47, 0.51, 1.0), roughness=0.75),
        )
    # Convert each geometric LOS cylinder occluder into a sleek modern glass-curtain-wall tower
    # (preserves exact (x, y, radius, height) occlusion geometry; zero zebra stripes or carbon weave!)
    tower_groups: dict[str, list] = {"concrete": [], "curtain": [], "slate": [], "metal": []}
    for x, y, r, h in occluders:
        # Matte concrete base plinth
        tower_groups["concrete"].append(_cyl(r * 1.03, 0.42, (x, y, 0.21), n=36))
        # Continuous sleek blue-tinted glass curtain-wall core (exact radius r, height h)
        tower_groups["curtain"].append(_cyl(r * 0.99, h - 0.18, (x, y, h * 0.5), n=36))
        # Thin architectural concrete floor spandrel rings
        n_floors = max(2, int(h // 1.45))
        for k in range(1, n_floors + 1):
            zf = k * (h - 0.25) / max(n_floors, 1)
            if zf < h - 0.25:
                tower_groups["concrete"].append(_cyl(r * 1.022, 0.14, (x, y, zf), n=36))
        # Crisp brushed-aluminum roof parapet & recessed mechanical deck
        tower_groups["metal"].append(_cyl(r * 1.035, 0.16, (x, y, h - 0.06), n=36))
        tower_groups["slate"].append(_cyl(r * 0.62, 0.32, (x, y, h + 0.16), n=24))
    # Distant modernist urban skyline silhouettes (matte slate + architectural curtain-wall glass!)
    rng = np.random.default_rng(42)
    for ang_deg in range(0, 360, 22):
        ang = math.radians(ang_deg + float(rng.uniform(-4, 4)))
        dist = float(rng.uniform(38.0, 58.0))
        bx, by = dist * math.cos(ang), dist * math.sin(ang)
        bw, bd, bh = float(rng.uniform(6.0, 11.0)), float(rng.uniform(6.0, 11.0)), float(rng.uniform(9.0, 21.0))
        tower_groups["slate"].append(_box((bw, bd, bh), (bx, by, bh * 0.5)))
        tower_groups["curtain"].append(_box((bw * 1.015, bd * 1.015, bh * 0.72), (bx, by, bh * 0.52)))
        tower_groups["concrete"].append(_box((bw * 1.04, bd * 1.04, 0.45), (bx, by, bh + 0.20)))
    model_fn(scene, "urban_towers", tower_groups, fixed=True)


def _alpine_height(x: np.ndarray, y: np.ndarray, extent: float) -> np.ndarray:
    """Deterministic multi-ridge alpine valley elevation function [m]."""
    rr = np.sqrt(x * x + y * y)
    h1 = np.sin(x * 0.0052 + 0.7) * np.cos(y * 0.0046 - 0.4)
    h2 = np.abs(np.sin(x * 0.0105 - y * 0.0088 + 1.2))
    h3 = np.cos(x * 0.022 + y * 0.018 - 0.8) * 0.32
    h4 = np.sin(x * 0.041 - y * 0.036 + 0.5) * 0.14
    ridge = np.clip(0.55 + 0.48 * h1 + 0.46 * (1.0 - h2) + 0.22 * h3 + h4, 0.0, 2.3)
    # Strictly flat valley floor inside r < 108 m for airfield & low-altitude passes
    t_rise = np.clip((rr - 108.0) / 400.0, 0.0, 1.0)
    t_rise = t_rise * t_rise * (3.0 - 2.0 * t_rise)
    return (t_rise * (185.0 * ridge + 48.0 * (rr / extent)) - 0.25).astype(np.float32)


def _gen_alpine_terrain_maps(extent: float, size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Generate a crisp 1024x1024 aerial satellite diffuse + normal map for the alpine valley."""
    from scripts.pbr_assets import _fbm, _height_to_normal

    coords = np.linspace(-extent, extent, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    zz = _alpine_height(xx, yy, extent)
    rr = np.sqrt(xx * xx + yy * yy)

    # Exact terrain slope magnitude for exposed granite cliffs vs snowy ledges
    cell = (2.0 * extent) / max(size - 1, 1)
    dzdx = (np.roll(zz, -1, axis=1) - np.roll(zz, 1, axis=1)) / (2.0 * cell)
    dzdy = (np.roll(zz, -1, axis=0) - np.roll(zz, 1, axis=0)) / (2.0 * cell)
    slope = np.sqrt(dzdx * dzdx + dzdy * dzdy)

    # Organic multi-octave noise for meadow fields, pine canopy, rock strata & snow drift
    n_broad = _fbm(size, 8, 4, seed=701)
    n_fine = _fbm(size, 32, 3, seed=719)
    n_micro = _fbm(size, 128, 2, seed=733)

    # Biome base colors (rich, realistic European Alps / Pacific Northwest palette)
    meadow_lo = np.array((0.15, 0.25, 0.11), np.float32)
    meadow_hi = np.array((0.26, 0.36, 0.16), np.float32)
    dry_patch = np.array((0.34, 0.32, 0.19), np.float32)
    pine_lo = np.array((0.06, 0.13, 0.07), np.float32)
    pine_hi = np.array((0.13, 0.21, 0.11), np.float32)
    rock_lo = np.array((0.20, 0.22, 0.25), np.float32)
    rock_hi = np.array((0.36, 0.37, 0.40), np.float32)
    snow_col = np.array((0.86, 0.90, 0.95), np.float32)

    # 1. Sunlit alpine valley meadow around the airfield
    meadow = meadow_lo + (meadow_hi - meadow_lo) * np.clip(0.6 * n_broad + 0.4 * n_fine, 0.0, 1.0)[..., None]
    dry_w = np.clip((n_broad - 0.56) * 2.2, 0.0, 0.45)[..., None]
    meadow = meadow * (1.0 - dry_w) + dry_patch * dry_w

    # 2. Dark speckled pine forests covering foothills (z = 4..78 m)
    pine = pine_lo + (pine_hi - pine_lo) * np.clip(0.35 * n_broad + 0.65 * n_micro, 0.0, 1.0)[..., None]
    w_forest = np.clip((zz - 3.0 + (n_broad - 0.5) * 14.0) / 18.0, 0.0, 1.0)
    w_forest *= np.clip((rr - 102.0) / 36.0, 0.0, 1.0)
    col = meadow * (1.0 - w_forest[..., None]) + pine * w_forest[..., None]

    # 3. Exposed alpine granite cliffs on steep slopes & upper elevations (z > 65 m)
    strata = 0.5 + 0.5 * np.sin(zz * 0.28 + n_broad * 6.0)
    rock = rock_lo + (rock_hi - rock_lo) * np.clip(0.55 * strata + 0.45 * n_fine, 0.0, 1.0)[..., None]
    w_rock_z = np.clip((zz - 62.0 + (n_broad - 0.5) * 26.0) / 34.0, 0.0, 1.0)
    w_rock_s = np.clip((slope - 0.30) / 0.22, 0.0, 1.0) * np.clip((zz - 10.0) / 16.0, 0.0, 1.0)
    w_rock = np.maximum(w_rock_z, w_rock_s)
    col = col * (1.0 - w_rock[..., None]) + rock * w_rock[..., None]

    # 4. Crisp snow-dusted alpine peaks & gullies (z > 108 m, clearing off sheer cliffs)
    snow_line = 106.0 + (n_broad - 0.5) * 34.0 + slope * 48.0
    w_snow = np.clip((zz - snow_line) / 28.0, 0.0, 1.0)
    col = col * (1.0 - w_snow[..., None]) + snow_col * w_snow[..., None]

    # 5. Subtle mowed lighter grass apron right beside the runway & hangar
    apron_d = np.maximum(np.abs(xx) / 96.0, np.abs(yy - 6.0) / 48.0)
    w_apron = np.clip((1.05 - apron_d) * 4.0, 0.0, 1.0)
    mow_stripe = 0.94 + 0.08 * np.sin(xx * 0.45)
    apron_col = np.array((0.20, 0.31, 0.14), np.float32) * mow_stripe[..., None]
    col = col * (1.0 - 0.65 * w_apron[..., None]) + apron_col * (0.65 * w_apron[..., None])

    # 6. Subtle directional alpine sun-shading & fine canopy/rock detail
    sun = np.array((0.55, 0.62, 0.56), np.float32)
    sun /= np.linalg.norm(sun)
    nx_t, ny_t, nz_t = -dzdx, -dzdy, np.ones_like(zz)
    nlen = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t)
    ndotl = np.clip((nx_t * sun[0] + ny_t * sun[1] + nz_t * sun[2]) / np.maximum(nlen, 1e-6), 0.15, 1.0)
    col *= (0.68 + 0.44 * ndotl)[..., None] * (0.93 + 0.14 * n_micro[..., None])

    # Normal map from micro-relief + fine canopy/rock texture
    h_detail = np.clip(0.55 * n_fine + 0.45 * n_micro + 0.20 * strata * w_rock, 0.0, 1.0)
    diff_u8 = np.clip(col * 255.0, 0, 255).astype(np.uint8)
    norm_u8 = _height_to_normal(h_detail.astype(np.float32), strength=2.6)
    return diff_u8, norm_u8


_ALPINE_TEX_CACHE: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def build_alpine_airfield(scene, gs, model_fn, vtol: bool = False):
    """High-res smooth 3D sculpted alpine mountain valley with 1024x1024 satellite texture
    + smooth asphalt airfield, barrel-vault Quonset hangar, ATC cab & optional VTOL H-pad.
    """
    import tempfile
    from pathlib import Path

    nx, ny = 108, 108
    extent = 1150.0
    xs = np.linspace(-extent, extent, nx, dtype=np.float32)
    ys = np.linspace(-extent, extent, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = _alpine_height(xx, yy, extent)

    verts = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=-1)
    # Planar UVs matching _gen_alpine_terrain_maps (ImageTexture flips V vertically)
    u = (xx.ravel() + extent) / (2.0 * extent)
    v = 1.0 - (yy.ravel() + extent) / (2.0 * extent)
    uvs = np.stack((u, v), axis=-1).astype(np.float32)

    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    v00 = (jj * nx + ii).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1
    faces = np.vstack((
        np.stack((v00, v10, v11), axis=-1),
        np.stack((v00, v11, v01), axis=-1),
    ))

    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=uvs)
    m.fix_normals()

    tdir = Path(tempfile.gettempdir()) / "pyflyt_vis_models"
    tdir.mkdir(parents=True, exist_ok=True)
    fp = tdir / "terrain_alpine_hq.obj"
    m.export(fp)

    if extent not in _ALPINE_TEX_CACHE:
        _ALPINE_TEX_CACHE[extent] = _gen_alpine_terrain_maps(extent, size=1024)
    diff_u8, norm_u8 = _ALPINE_TEX_CACHE[extent]

    scene.add_entity(
        gs.morphs.Mesh(file=str(fp), collision=False, fixed=True),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.ImageTexture(image_array=diff_u8),
            normal_texture=gs.textures.ImageTexture(image_array=norm_u8),
            roughness=0.88,
            metallic=0.0,
            smooth=True,
        ),
    )

    # Smooth matte asphalt runway + taxiway apron + crisp white markings (ZERO carbon weave!)
    tag = "vtol" if vtol else "fw"
    airfield: dict[str, list] = {
        "asphalt": [], "concrete": [], "white": [], "orange": [],
        "metal": [], "slate": [], "curtain": [], "led": [],
    }
    # Main 168 m x 22 m runway + taxiway connecting to hangar apron
    airfield["asphalt"].append(_box((168.0, 22.0, 0.22), (0.0, 0.0, -0.05)))
    airfield["concrete"].append(_box((38.0, 24.0, 0.18), (-32.0, 22.0, -0.04)))
    airfield["asphalt"].append(_box((10.0, 14.0, 0.20), (-32.0, 13.0, -0.04)))
    # Crisp runway edge stripes, centerline dashes, and threshold piano keys
    for sy in (-10.2, 10.2):
        airfield["white"].append(_box((164.0, 0.45, 0.04), (0.0, sy, 0.07)))
    for x in range(-66, 70, 16):
        airfield["white"].append(_box((8.0, 0.65, 0.04), (float(x), 0.0, 0.07)))
    for sx in (-76.0, 76.0):
        for sy in (-7.2, -4.4, -1.6, 1.6, 4.4, 7.2):
            airfield["white"].append(_box((5.6, 1.15, 0.04), (sx, sy, 0.07)))

    # Sculpted barrel-vaulted Quonset aerospace hangar (brushed aluminum arch roof + recessed dark bay)
    hx, hy = -32.0, 31.0
    airfield["concrete"].append(_box((22.0, 14.0, 4.2), (hx, hy, 2.1)))
    # Half-cylinder curved corrugated-metal roof vault
    airfield["metal"].append(_cyl(7.25, 22.6, (hx, hy, 4.2), _rot((0, 1, 0), 90), n=28))
    # Recessed dark hangar doors facing the runway (-Y face) + frame ribs
    airfield["slate"].append(_box((13.5, 0.40, 3.6), (hx, hy - 7.05, 1.85)))
    for dx in (-7.2, 0.0, 7.2):
        airfield["metal"].append(_box((0.45, 0.55, 4.1), (hx + dx, hy - 7.08, 2.05)))
    # Modern airfield ATC control tower cab beside the hangar
    tx, ty = -14.5, 29.0
    airfield["concrete"].append(_box((4.6, 4.6, 8.8), (tx, ty, 4.4)))
    airfield["curtain"].append(_cyl(3.2, 2.6, (tx, ty, 10.1), n=16))
    airfield["white"].append(_cyl(3.6, 0.45, (tx, ty, 11.55), n=16))
    airfield["metal"].append(_cyl(0.22, 2.2, (tx, ty, 12.8), n=12))
    airfield["white"].append(_sph(0.95, (tx, ty, 13.9), sub=2))
    airfield["led"].append(_sph(0.28, (tx, ty, 15.0), sub=1))
    # Orange windsock pole on airfield edge
    airfield["metal"].append(_cyl(0.14, 6.2, (42.0, 18.0, 3.1), n=10))
    airfield["orange"].append(_cone(0.55, 2.6, (43.3, 18.0, 5.9), _rot((0, 1, 0), 90), n=14))

    if vtol:
        # Dedicated VTOL H-pad apron next to runway
        airfield["asphalt"].append(_cyl(11.5, 0.22, (16.0, 22.0, -0.04), n=40))
        airfield["white"].append(_cyl(10.0, 0.04, (16.0, 22.0, 0.075), n=40))
        airfield["asphalt"].append(_cyl(9.2, 0.05, (16.0, 22.0, 0.080), n=40))
        airfield["orange"].append(_box((1.2, 7.0, 0.05), (13.2, 22.0, 0.09)))
        airfield["orange"].append(_box((1.2, 7.0, 0.05), (18.8, 22.0, 0.09)))
        airfield["orange"].append(_box((5.6, 1.2, 0.05), (16.0, 22.0, 0.09)))
    model_fn(scene, f"airfield_{tag}", airfield, fixed=True)


def build_asds_droneship(scene, gs, model_fn):
    """SpaceX Autonomous Spaceport Drone Ship (ASDS) floating on sunset ocean for rocket."""
    ship: dict[str, list] = {"asphalt": [], "slate": [], "grey": [], "white": [], "orange": [], "metal": [], "led": []}
    # Main steel barge hull (88 m x 54 m so the 16x booster lands proudly on deck)
    ship["slate"].append(_box((88.0, 54.0, 3.2), (0.0, 0.0, -1.55)))
    # Top non-skid deck plate
    ship["grey"].append(_box((84.0, 50.0, 0.16), (0.0, 0.0, 0.08)))
    # Central scorched steel landing target & crisp SpaceX 'X' markings
    ship["asphalt"].append(_cyl(16.0, 0.06, (0.0, 0.0, 0.165), n=48))
    ship["white"].append(_box((28.0, 1.8, 0.05), (0.0, 0.0, 0.19), _rot((0, 0, 1), 45)))
    ship["white"].append(_box((28.0, 1.8, 0.05), (0.0, 0.0, 0.19), _rot((0, 0, 1), -45)))
    # Yellow/amber perimeter safety stripe
    for sx in (-41.5, 41.5):
        ship["orange"].append(_box((0.9, 49.0, 0.06), (sx, 0.0, 0.18)))
    for sy in (-24.5, 24.5):
        ship["orange"].append(_box((83.0, 0.9, 0.06), (0.0, sy, 0.18)))
    # Aft/forward blast walls, generator containers & corner azimuth thruster pods
    for sx in (-38.5, 38.5):
        ship["white"].append(_box((4.2, 22.0, 3.4), (sx, 0.0, 1.85)))
        ship["grey"].append(_box((3.2, 9.0, 3.6), (sx * 0.96, 16.5, 1.95)))
        ship["grey"].append(_box((3.2, 9.0, 3.6), (sx * 0.96, -16.5, 1.95)))
    for sx in (-42.0, 42.0):
        for sy in (-25.0, 25.0):
            ship["metal"].append(_cyl(1.6, 4.2, (sx, sy, 1.4), n=16))
            ship["led"].append(_sph(0.65, (sx, sy, 3.8), sub=1))
    model_fn(scene, "asds_droneship", ship, fixed=True)
