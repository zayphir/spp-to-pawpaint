"""Substance's brush stamp model, measured with the calibration project
(hand-painted brush tests in Substance 3D Painter 12.2, 2026-11-23).

Measured facts (Substance 3D Painter 12.2, round 'shape' alpha):

* Falloff of one stamp at distance d from its centre, radius R and alpha
  hardness h:  f = 1 - smoothstep(h, 1, d / R).  (Hardness 0 and 0.5 dabs
  match to 0.01 over the whole profile.)
* Stamps are laid along the stroke every  spacing x 2R  (spacing is a
  fraction of the brush DIAMETER) and stack like layers: within one stroke
  alpha = 1 - prod(1 - flow * f_i).  A flow 0.1 / spacing 0.2 / hardness 0.5
  stroke reaches 0.326 on its centre line; this model gives 0.325, and its
  cross-sections match to 0.004 RMS in both the 3D and the UV view.
* Stroke opacity multiplies the stroke's alpha; separate strokes composite
  'over' each other (two 50 % strokes overlap to 0.745).
* Every stamp is a sphere around a point on the surface, also in the 2D UV
  view (which only picks the surface point under the cursor): on a region
  whose UV is stretched 2:1 a UV-view dab comes out as a 1:2 ellipse in UV
  and round in 3D. Brush size spaces (brushSizeSpace) set the sphere's radius:
    - 1 Object:   R = size / 2 in normalised scene units (both views).
    - 2 Texture:  R = size / 2 / rho, rho = sqrt(UV area / scene area) of the
      triangle under the stamp, so the dab covers the UV area of a circle of
      radius size / 2 (43 x 86 texels on the 2:1 region, 61.5 x 61.5 on the
      square one; predicted 43 x 87 and 61.4).
    - 0 Viewport: R = size in NDC units in the 3D view (the viewport is 2
      high); in the UV view it behaved like Texture.
* Around the stamp's centre the brush is a disc along the surface, not a ball
  (measured 2026-12-22 with 31 single dabs on shapes whose every texel has a
  known place, tools/make_dab_project.py; largest error on
  curved and flat shapes 0.01 on the graphics card, 0.03 on the CPU). Which one
  depends on the brush's alignment (`stamp_rule`). With n = the mesh's smooth
  normal under the cursor, z = height above / below the plane through the
  centre and d = distance along that plane, both in units of R:
    - 3 Tangent | Wrap (the default, nearly every stroke): f(d / (1 - 0.9 z^2)),
      nothing beyond |z| = 1.
    - 1 Tangent | Planar: f(d) (1 - |z|).   4 Camera: the same with n = towards
      the camera.
    - 2 UV: a circle in the texture, radius R x UV density; the surface plays no
      part, so it also paints the neighbouring islands.
  Backface culling (3, 1, 4) fades with the angle between n and the texel's own
  smooth normal: smoothstep of the cosine over cos(culling angle) -+ 0.25. The
  mesh's real (flat) faces, the camera and parts in between don't matter.

So that long strokes stay fast, the stamps of a straight segment are
integrated instead of summed one by one: -ln(transmittance) of a texel is
the sum over segments of  (G(p, t) - G(p, t - L)) / (2 spacing)  in units of
R, where G is a precomputed cumulative integral of the stamp's
-ln(1 - flow f). Single clicks are one exact stamp, and each stroke end adds
half a stamp, so the stamp count matches Substance's on average.
"""

import numpy as np

G_CAP = 16.0            # -ln(1 - a) of one stamp is capped (a = 1 - 1e-7)
_NP, _NX, _FINE = 129, 257, 8
_tables = {}

SPACE_VIEWPORT, SPACE_OBJECT, SPACE_TEXTURE = 0, 1, 2


def falloff(q, h):
    """Stamp alpha at normalised distance q = d / R for hardness h."""
    q = np.asarray(q, np.float64)
    if h >= 1.0:
        return (q <= 1.0).astype(np.float64)
    t = np.clip((q - h) / (1.0 - h), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def stamp_logt(q, flow, h):
    """-ln(1 - flow * falloff): one stamp's contribution to a stroke."""
    a = np.clip(flow, 0.0, 1.0) * falloff(q, h)
    return np.minimum(-np.log(np.maximum(1.0 - a, 1e-12)), G_CAP)


def edge_hardness(h, r_px):
    """Hardness with at least about one texel of anti-aliased edge."""
    if r_px <= 0:
        return min(h, 0.999)
    return float(min(h, max(0.0, 1.0 - 1.0 / r_px), 0.999))


def _integrals(h, flows):
    """G (flows, NP, NX) and g (flows, NX) of the stamps with these flows. The falloff is worked out once, and
    only for x <= 0: a stamp is the same on both sides."""
    x = np.linspace(-1.0, 0.0, (_NX - 1) // 2 * _FINE + 1)
    f = falloff(np.hypot(np.linspace(0.0, 1.0, _NP)[:, None], x[None, :]), h)
    f1 = falloff(np.linspace(0, 1, _NX), h)
    G, g1 = np.empty((len(flows), _NP, _NX), np.float32), np.empty((len(flows), _NX), np.float32)
    for i, w in enumerate(flows):
        w = min(max(float(w), 0.0), 1.0)
        g = np.minimum(-np.log(np.maximum(1.0 - w * f, 1e-12)), G_CAP)
        cum = np.zeros(g.shape)
        np.cumsum((g[:, 1:] + g[:, :-1]) * (0.5 * (x[1] - x[0])), axis=1, out=cum[:, 1:])
        half = cum[:, ::_FINE]
        G[i] = np.concatenate([half, 2.0 * half[:, -1:] - half[:, -2::-1]], 1)
        g1[i] = np.minimum(-np.log(np.maximum(1.0 - w * f1, 1e-12)), G_CAP)
    return G, g1


class Table:
    """Cumulative stamp integral G(p, x) for p in [0, 1], x in [-1, 1]."""

    def __init__(self, flow, h):
        self.flow, self.h = flow, h
        self.G, self.g = (x[0] for x in _integrals(h, [flow]))

    def G_at(self, p, x):
        fp = np.clip(np.asarray(p, np.float32), 0.0, 1.0) * (_NP - 1)
        fx = (np.clip(np.asarray(x, np.float32), -1.0, 1.0) + 1.0) * 0.5 * (_NX - 1)
        i0 = np.minimum(fp.astype(np.int32), _NP - 2)
        j0 = np.minimum(fx.astype(np.int32), _NX - 2)
        a, b = fp - i0, fx - j0
        G = self.G
        return ((G[i0, j0] * (1 - b) + G[i0, j0 + 1] * b) * (1 - a)
                + (G[i0 + 1, j0] * (1 - b) + G[i0 + 1, j0 + 1] * b) * a)

    def stamp(self, q):
        fq = np.clip(np.asarray(q, np.float32), 0.0, 1.0) * (_NX - 1)
        i0 = np.minimum(fq.astype(np.int32), _NX - 2)
        b = fq - i0
        v = self.g[i0] * (1 - b) + self.g[i0 + 1] * b
        return np.where(np.asarray(q) >= 1.0, 0.0, v)


def table(flow, h):
    key = (round(float(flow), 3), round(float(h), 3))
    t = _tables.get(key)
    if t is None:
        if len(_tables) > 64:
            _tables.clear()
        t = _tables[key] = Table(*key)
    return t


def segment_logt(tab, p, t, L, r, spacing):
    """-ln(transmittance) from the stamps of a straight segment of length L.
    p: distance to the segment's line, t: position along it from its start,
    r: brush radius (all the same unit)."""
    r = np.maximum(r, 1e-12)
    inv = 1.0 / (2.0 * max(float(spacing), 1e-3))
    pr = p / r
    return (tab.G_at(pr, t / r) - tab.G_at(pr, (t - L) / r)) * inv


ALIGN_PLANAR, ALIGN_UV, ALIGN_WRAP, ALIGN_CAMERA = 1, 2, 3, 4
WRAP_SQUEEZE = 0.9
CULL_SOFT = 0.25


def stamp_rule(brush):
    """(alignment, cosine of the culling angle or None when culling is off)."""
    a = int((brush or {}).get("alignment", ALIGN_WRAP) or ALIGN_WRAP)
    if a not in (ALIGN_PLANAR, ALIGN_UV, ALIGN_WRAP, ALIGN_CAMERA):
        a = ALIGN_WRAP
    if not (brush or {}).get("cullingEnabled", True):
        return a, None
    return a, float(np.cos(np.clip(float((brush or {}).get("cullingAngle", 0.5)), 0.0, 1.0) * np.pi))


def facing(cos, cos_cull):
    """How much of a stamp a surface gets that is turned away from it (cos: between the two normals)."""
    if cos_cull is None:
        return np.ones_like(cos)
    x = np.clip((cos - cos_cull) / (2 * CULL_SOFT) + 0.5, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def disc(d, z, align):
    """(distance to look the falloff up at, factor on the stamp) at distance d
    along the stamp's plane and height z, both in units of the radius."""
    z = np.abs(z)
    if align == ALIGN_WRAP:
        return np.where(z < 1.0, d / np.maximum(1.0 - WRAP_SQUEEZE * z * z, 1.0 - WRAP_SQUEEZE), 2.0), np.ones_like(z)
    return d, np.maximum(1.0 - z, 0.0)


# A stamp of strength w (partly turned away) counts as one of flow x w. The
# integrals are kept for these strengths and mixed in between; they lie close
# together near 1, where -ln(1 - w) runs away.
STRENGTHS = np.array([0.0, 0.15, 0.3, 0.42, 0.54, 0.64, 0.72, 0.79, 0.85, 0.89, 0.92, 0.945, 0.965, 0.98, 0.99, 1.0], np.float32)


class Levels:
    """The stamp integrals (Table) for each of STRENGTHS: G (levels, p, x), g (levels, q)."""

    def __init__(self, flow, h):
        self.flow, self.h = flow, h
        self.G, self.g = _integrals(h, [flow * float(w) for w in STRENGTHS])

    def _mix(self, w, look):
        w = np.asarray(w, np.float32)
        i = np.clip(np.searchsorted(STRENGTHS, w, "right") - 1, 0, len(STRENGTHS) - 2)
        k = np.clip((w - STRENGTHS[i]) / (STRENGTHS[i + 1] - STRENGTHS[i]), 0.0, 1.0)
        return look(i) * (1 - k) + look(i + 1) * k

    def G_at(self, w, p, x):
        fp = np.clip(np.asarray(p, np.float32), 0.0, 1.0) * (_NP - 1)
        fx = (np.clip(np.asarray(x, np.float32), -1.0, 1.0) + 1.0) * 0.5 * (_NX - 1)
        i0, j0 = np.minimum(fp.astype(np.int32), _NP - 2), np.minimum(fx.astype(np.int32), _NX - 2)
        a, b = fp - i0, fx - j0
        flat = self.G.reshape(len(STRENGTHS), -1)
        at = i0 * _NX + j0

        def look(level):
            q = flat[level, at] * (1 - b) + flat[level, at + 1] * b
            return q * (1 - a) + (flat[level, at + _NX] * (1 - b) + flat[level, at + _NX + 1] * b) * a
        return self._mix(w, look)

    def stamp(self, w, q):
        fq = np.clip(np.asarray(q, np.float32), 0.0, 1.0) * (_NX - 1)
        i0 = np.minimum(fq.astype(np.int32), _NX - 2)
        b = fq - i0
        v = self._mix(w, lambda level: self.g[level, i0] * (1 - b) + self.g[level, i0 + 1] * b)
        return np.where(np.asarray(q) >= 1.0, 0.0, v)


_levels = {}


def levels(flow, h):
    key = (round(float(flow), 3), round(float(h), 3))
    t = _levels.get(key)
    if t is None:
        if len(_levels) > 32:
            _levels.clear()
        t = _levels[key] = Levels(*key)
    return t


def smooth_normals(geo, tri, pos):
    """The mesh's smooth (vertex) normals at points `pos` of triangles `tri`; the flat ones where it has none."""
    tri = np.asarray(tri)
    flat = geo.normal[tri]
    flat = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    vn = getattr(geo, "VN", None)
    if vn is None or not len(tri):
        return flat
    T = geo.T[tri]
    a = geo.V[T[:, 0]]
    v0, v1, v2 = geo.V[T[:, 1]] - a, geo.V[T[:, 2]] - a, np.asarray(pos) - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    w1, w2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    n = (vn[T] * w[..., None]).sum(1)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-6, n / np.maximum(ln, 1e-12), flat)


def coverage(logt):
    return 1.0 - np.exp(-np.asarray(logt, np.float64))


def uv_density(geo, tris):
    """sqrt(UV area / scene area) of a set of triangles (normalised scene units)."""
    T = geo.T[tris]
    V = geo.V[T]
    UV = geo.UV[T]
    aw = 0.5 * np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1).sum()
    e1, e2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]
    au = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
    return float(np.sqrt(au / aw)) if aw > 0 and au > 0 else 1.0


def tri_density(geo):
    """Per-triangle sqrt(UV area / scene area) for the whole mesh (cached on geo)."""
    d = getattr(geo, "_tri_density", None)
    if d is None:
        V = geo.V[geo.T]
        UV = geo.UV[geo.T]
        aw = 0.5 * np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1)
        e1, e2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]
        au = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        d = np.sqrt(au / np.maximum(aw, 1e-20))
        d = np.where((aw > 0) & (au > 0), d, np.nan)
        geo._tri_density = d
    return d


def brush_params(action):
    """(size, space, flow, spacing, hardness) of a paint/eraser action."""
    from .masks import as_list
    b = action.get("brush") or {}
    em = b.get("stampsEmitter") or {}
    hard = 1.0
    for src in as_list(action.get("sourceTransparent")):
        for tw in ((src.get("procedural") or {}).get("tweaks") or []):
            if tw.get("identifier") == "hardness":
                hard = float(tw.get("value", 1.0))
    flow = float(b.get("flow", 1.0))
    return (float(b.get("brushSize", 0.01)), int(b.get("brushSizeSpace", SPACE_OBJECT)),
            flow, float(em.get("spacing", 0.15)), hard)
