"""Approximations of Substance procedural effects, in numpy only.

Substance runs filters and generators (.sbsar graphs) inside its own engine;
we can't run those. What we can do is approximate the common ones from their
recorded parameters and, for generators, the mesh maps baked into the .spp
(curvature, AO, position, thickness, world-space normals). Every function
here works on float32 images in [0, 1], H x W, row 0 = top (v = 1).
"""

import math

import numpy as np
from PIL import Image

# Measured in Substance 12.2 (calibration plugin, starter 'blur' on a hard
# mask edge): the result is a Gaussian, the same in UV units at 512/1024/2048,
# with sigma = 1.125 px at 512 per unit of intensity from intensity ~1.5 up
# (2 -> 2.35, 4 -> 4.5, 8 -> 9.0, 16 -> 18.0 px). Below that the kernel is
# relatively wider until it vanishes at 0.3 (table below, px at 512).
BLUR_SIGMA_PER_INTENSITY = 2.25    # pixels at 1024 for intensity 1.0 (linear part)
BLUR_LOW_TABLE = ((0.3, 0.0), (0.4, 0.33), (0.5, 0.69), (0.75, 1.13), (1.0, 1.31), (1.5, 1.85), (2.0, 2.35))
# Measured (tools/substance_feature_test.py): a linear ramp over the exact
# distance to the shape's edge, |distance| x 0.1 of the texture wide, inside the
# shape for a negative distance and outside for a positive one; 'smoothing' then
# blurs it like the blur filter of that intensity.
BEVEL_DISTANCE_SCALE = 0.1


def sbsar_name(proc):
    """'resource://starter_assets/blur/blur?version=..' -> 'blur'."""
    url = (proc or {}).get("urlToSbsRes") or ""
    return url.split("?")[0].rstrip("/").split("/")[-1].lower()


def tweaks(proc):
    return {t.get("identifier"): t.get("value") for t in (proc or {}).get("tweaks") or [] if t}


# -- blur ---------------------------------------------------------------------
def _gauss_kernel(sigma):
    r = max(1, int(math.ceil(sigma * 3)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2 * sigma * sigma))
    return k / k.sum()


def _blur_separable(a, sigma):
    k = _gauss_kernel(sigma)
    r = len(k) // 2
    p = np.pad(a, ((0, 0), (r, r)), mode="wrap")
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        out += w * p[:, i:i + a.shape[1]]
    p = np.pad(out, ((r, r), (0, 0)), mode="wrap")
    out2 = np.zeros_like(a)
    for i, w in enumerate(k):
        out2 += w * p[i:i + a.shape[0], :]
    return out2


def gaussian_blur(a, sigma):
    """Gaussian blur with texture wrap. Large sigmas run on a downsampled copy."""
    a = np.asarray(a, np.float32)
    if sigma < 0.3:
        return a.copy()
    h, w = a.shape
    f = 1
    while sigma / f > 6 and min(h, w) // (f * 2) >= 64:
        f *= 2
    if f == 1:
        return _blur_separable(a, sigma)
    small = np.asarray(Image.fromarray(a, "F").resize((w // f, h // f), Image.BOX))
    small = _blur_separable(small, sigma / f)
    return np.asarray(Image.fromarray(small, "F").resize((w, h), Image.BILINEAR))


def blur_sigma_px(intensity, res):
    """Gaussian sigma in pixels at `res` for a Substance blur intensity."""
    i = max(0.0, float(intensity))
    xs, ys = zip(*BLUR_LOW_TABLE)
    s512 = float(np.interp(i, xs, ys)) if i <= xs[-1] else i * BLUR_SIGMA_PER_INTENSITY / 2.0
    return s512 * res / 512.0


def blur(v, alpha, intensity, res):
    """Blur a (value, alpha) buffer the way a filter on a mask stack does."""
    sigma = blur_sigma_px(intensity, res)
    va = gaussian_blur(v * alpha, sigma)
    aa = gaussian_blur(alpha, sigma)
    vv = np.where(aa > 1e-4, va / np.maximum(aa, 1e-4), v)
    return np.clip(vv, 0, 1), np.clip(aa, 0, 1)


# -- bevel --------------------------------------------------------------------
def edge_distance(mask, limit):
    """Distance (texels, exact) from every texel inside `mask` to the nearest
    texel outside it, 0 outside, no more than `limit`. Across the texture's
    border nothing is outside. Two passes: along the rows, then the nearest
    combination over the rows within reach."""
    inside = np.asarray(mask, bool)
    h, w = inside.shape
    limit = float(max(limit, 1.0))
    far = limit + 1.0
    x = np.arange(w, dtype=np.float32)
    idx = np.where(~inside, x[None, :], -np.inf)
    left = x[None, :] - np.maximum.accumulate(idx, axis=1)
    idx = np.where(~inside, x[None, :], np.inf)
    right = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1] - x[None, :]
    row = np.minimum(np.minimum(left, right), far).astype(np.float32)
    row2 = row * row
    best = row2.copy()
    for dy in range(1, int(math.ceil(limit)) + 1):
        if dy >= h:
            break
        d2 = np.float32(dy * dy)
        np.minimum(best[dy:], row2[:-dy] + d2, out=best[dy:])
        np.minimum(best[:-dy], row2[dy:] + d2, out=best[:-dy])
    return np.minimum(np.sqrt(best), np.float32(limit)) * inside


def bevel(v, distance, smoothing, res):
    """Substance's bevel filter on a mask (see BEVEL_DISTANCE_SCALE)."""
    px = max(abs(float(distance)) * BEVEL_DISTANCE_SCALE * res, 1e-3)
    m = np.asarray(v) > 0.5
    f = 1                                       # wide ramps are smooth: work at a smaller size
    while px / f > 48 and res // (f * 2) >= 256:
        f *= 2
    if f > 1:
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((res // f, res // f), Image.BOX)) > 127
    w = px / f
    if distance < 0:
        ramp = np.clip(edge_distance(m, w + 1) / w, 0, 1)
    else:
        ramp = np.where(m, 1.0, np.clip(1.0 - edge_distance(~m, w + 1) / w, 0, 1))
    ramp = ramp.astype(np.float32)
    if f > 1:
        ramp = np.asarray(Image.fromarray(np.ascontiguousarray(ramp), "F").resize((res, res), Image.BILINEAR))
    return np.clip(gaussian_blur(ramp, blur_sigma_px(smoothing, res)), 0, 1)


# -- images in UV space ---------------------------------------------------------
def transform_uv(u, v, transform=None):
    """Apply a fill's Data2DTransformation (scale = tiling, rotation in
    radians, translation) to texture coordinates (v up)."""
    tr = transform or {}
    sx, sy = (tr.get("scaleFactors") or [1.0, 1.0])[:2]
    rot = float(tr.get("rotation") or 0.0)
    tx, ty = (tr.get("translation") or [0.0, 0.0])[:2]
    px, py = (tr.get("GUIPivot") or [0.5, 0.5])[:2]
    if (sx, sy, rot, tx, ty) == (1.0, 1.0, 0.0, 0.0, 0.0):
        return u, v
    # Measured on a test project's iris fills (colour fills shrunk to a window, four
    # layers, window edges within 0.0001 of Substance's per-layer export):
    # the translation is applied first, then the scale about the pivot.
    # (Before: scale first, then translate, which put the windows elsewhere.)
    # Then the rotation, which turns the picture, so the coordinates turn the
    # other way (measured with rotation, offset and unequal scale together).
    c, s = math.cos(rot), math.sin(rot)
    u0, v0 = u - px - tx, v - py - ty
    return (c * u0 + s * v0) * sx + px, (c * v0 - s * u0) * sy + py


def texel_uv(res, offset=None):
    """Texture coordinates of every texel centre (v up, row 0 = top).
    `offset` (u, v): the UV tile the texture is for, in a UDIM texture set.
    Substance places UV-space content in the mesh's whole UV space, not once
    per tile (measured: a fill at scale 0.5 that doesn't repeat covers tile
    1001, half of 1002 and 1011 and a quarter of 1012), so tile 1002's texels
    are at u 1..2."""
    t = (np.arange(res, dtype=np.float32) + 0.5) / res
    u, v = np.repeat(t[None, :], res, 0), np.repeat((1.0 - t)[:, None], res, 1)
    if offset is not None and (offset[0] or offset[1]):
        u, v = u + np.float32(offset[0]), v + np.float32(offset[1])
    return u, v


def as_picture(img):
    """An image as float32 0..1, H x W x channels."""
    a = np.asarray(img)
    a = a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32)
    return a[..., None] if a.ndim == 2 else a


def sample_at(img, u, v, smooth=True):
    """An image at texture coordinates in [0, 1] (v up): between the four
    nearest texels (Substance filters pictures; `smooth` False: the nearest
    one, for pictures that hold ids). The picture repeats at its borders."""
    a = as_picture(img)
    h, w = a.shape[:2]
    x, y = np.asarray(u, np.float32) * w, (1.0 - np.asarray(v, np.float32)) * h
    if not smooth:
        out = a[np.clip(y.astype(np.int64), 0, h - 1), np.clip(x.astype(np.int64), 0, w - 1)]
        return out[..., 0] if out.shape[-1] == 1 else out
    x, y = x - 0.5, y - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    x0, y0 = x0 % w, y0 % h
    out = ((a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy)
    return out[..., 0] if out.shape[-1] == 1 else out


def _shrunk(a, times):
    """An image averaged down by a power of two: what a texel sees of a
    picture that is tiled many times (without it, tiled pictures shimmer)."""
    f = 1
    while f * 2 <= times and a.shape[0] % (f * 2) == 0 and a.shape[1] % (f * 2) == 0:
        f *= 2
    if f == 1:
        return a
    h, w, c = a.shape
    return a.reshape(h // f, f, w // f, f, c).mean((1, 3), dtype=np.float32)


def sample_uv(img, res, transform=None, wrap=True, offset=None, smooth=True):
    """Resample an image onto a res x res UV-space texture through a fill's
    Data2DTransformation. `offset`: the UV tile (see texel_uv)."""
    a = as_picture(img)
    identity = transform_uv(0.25, 0.75, transform) == (0.25, 0.75)
    shifted = offset is not None and bool(offset[0] or offset[1])
    if identity and a.shape[:2] == (res, res) and (wrap or not shifted):
        return a[..., 0] if a.shape[2] == 1 else a
    if smooth:
        sx, sy = ((transform or {}).get("scaleFactors") or [1.0, 1.0])[:2]
        a = _shrunk(a, max(min(abs(sx), abs(sy)) * min(a.shape[:2]) / float(res), 1.0))
    u, v = transform_uv(*texel_uv(res, offset), transform)
    if wrap:
        u, v = np.mod(u, 1.0), np.mod(v, 1.0)
    else:
        u, v = np.clip(u, 0, 1), np.clip(v, 0, 1)
    return sample_at(a, u, v, smooth)


# -- Levels filter (DataActionFilterLevels / DataLevels) ---------------------------------
def _srgb_to_linear(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


def apply_levels(x, lv, kind="value"):
    """Substance's Levels: input range -> gamma -> output range. `x` is HxW or
    HxWx3 (0..1); per-channel settings come as RGB triples (the mean is used
    for single-channel data).

    Measured: the middle step is value ^ gamma (it was 1 / gamma here, so a
    gamma that brightens in Substance darkened), values outside the input range
    keep going unless 'clamp' is on, and it works on Substance's own values:
    `kind` 'colour' = `x` holds display (sRGB) colours, which are linear in
    there; 'signed' = a height, 0.5 here is 0 there; 'value' = as it is."""
    def get(k, d):
        v = lv.get(k, d)
        return np.asarray(v if isinstance(v, (list, tuple)) else [v] * 3, np.float32)[:3]
    lo, hi = get("inputMinimum", 0.0), get("inputMaximum", 1.0)
    g, olo, ohi = get("gamma", 1.0), get("outputMinimum", 0.0), get("outputMaximum", 1.0)
    if x.ndim == 2:
        lo, hi, g, olo, ohi = (float(a.mean()) for a in (lo, hi, g, olo, ohi))
    x = np.asarray(x, np.float32)
    if kind == "colour":
        x = _srgb_to_linear(x)
    elif kind == "signed":
        x = x * 2.0 - 1.0
    y = (x - lo) / np.maximum(hi - lo, 1e-6)
    if lv.get("clamp"):
        y = np.clip(y, 0.0, 1.0)
    if np.any(np.asarray(g) != 1.0):
        y = np.sign(y) * np.abs(y) ** np.maximum(g, 1e-3)
    y = olo + y * (ohi - olo)
    if kind == "colour":
        return _linear_to_srgb(y)
    if kind == "signed":
        y = y * 0.5 + 0.5
    return np.clip(y, 0.0, 1.0).astype(np.float32)


# -- colour filters (texel by texel, on display colours) -----------------------------
def _hue_shift(x, turns):
    mx, mn = x.max(-1), x.min(-1)
    c = mx - mn
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    cc = np.maximum(c, 1e-9)
    h = np.where(mx == r, ((g - b) / cc) % 6, np.where(mx == g, (b - r) / cc + 2, (r - g) / cc + 4))
    h = (h + turns * 6) % 6
    f = np.stack([np.abs(h - 3) - 1, 2 - np.abs(h - 2), 2 - np.abs(h - 4)], -1)
    return np.clip(f, 0, 1) * c[..., None] + mn[..., None]


def _lighten(x, k):
    return x + (1 - x) * k if k > 0 else x * (1 + k)


def hsl_perceptive(x, hue=0.5, saturation=0.5, luminosity=0.5):
    """Substance's 'HSL Perceptive' filter on display (sRGB) colours, 0.5 =
    unchanged (measured on a chart of 262,144 colours: mean difference 0.002
    to 0.004). In this order: hue turns by (hue - 0.5) x 2 turns; saturation
    down mixes towards the grey of the same HSL lightness, up mixes towards the
    colour stretched away from its mean; luminosity mixes with white or black."""
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    if abs(hue - 0.5) > 1e-6:
        x = _hue_shift(x, (float(hue) - 0.5) * 2)
    k = (float(saturation) - 0.5) * 2
    if k < -1e-6:
        x = x + (x - ((x.max(-1) + x.min(-1)) / 2)[..., None]) * k
    elif k > 1e-6:
        m = x.mean(-1, keepdims=True)
        x = x + (np.clip(m + (x - m) * (1 + 9 * k), 0, 1) - x) * k
    k = (float(luminosity) - 0.5) * 2
    if abs(k) > 1e-6:
        x = _lighten(x, k)
    return np.clip(x, 0, 1).astype(np.float32)


def contrast_luminosity(x, contrast=0.0, luminosity=0.0):
    """Substance's 'Contrast Luminosity' filter (measured like hsl_perceptive)."""
    x = np.asarray(x, np.float32)
    c = float(contrast)
    x = (x - 0.5) / max(1 - c, 1e-3) + 0.5 if c >= 0 else (x - 0.5) * (1 + c) + 0.5
    return np.clip(_lighten(np.clip(x, 0, 1), float(luminosity)), 0, 1).astype(np.float32)


def point_filter(name, tw):
    """A function (display colours or values -> the same) for a filter that
    works texel by texel, or None for any other filter."""
    low = {str(k).lower(): v for k, v in tw.items()}

    def num(key, default):
        v = low.get(key, default)
        return float(v) if isinstance(v, (int, float)) else default
    if name == "hsl_perceptive":
        def f(x):
            if x.shape[-1] != 3 or x.ndim == 2 and len(x) == 3 and x.shape[1] != 3:
                return x
            return hsl_perceptive(x, num("hue", 0.5), num("saturation", 0.5), num("luminosity", 0.5))
        return f
    if name == "contrast_luminosity":
        return lambda x: contrast_luminosity(x, num("contrast", 0.0), num("luminosity", 0.0))
    if name == "gradient":
        n = int(min(max(num("color_quantity", 3), 2), 10))
        at = np.array([num("color%d_position" % (i + 1), i / (n - 1.0)) for i in range(n)], np.float64)
        cols = np.array([(list(low.get("color%d" % (i + 1)) or [0, 0, 0]) + [0, 0, 0])[:3] for i in range(n)], np.float32)
        light = num("blend_linear_srgb", 1) != 0            # measured: the colours mix as linear light
        order = np.argsort(at, kind="stable")
        at, cols = at[order], (_srgb_to_linear(cols) if light else cols)[order]

        def ramp(x):
            g = balance_contrast(np.asarray(x, np.float32).mean(-1), num("position", 0.5), num("contrast", 0.0))
            if num("invert", 0):
                g = 1 - g
            y = np.stack([np.interp(g, at, cols[:, c]) for c in range(3)], -1).astype(np.float32)
            return _linear_to_srgb(y) if light else y
        return ramp
    if name == "invert":
        return (lambda x: 1 - np.asarray(x, np.float32)) if num("invert", 1) else (lambda x: x)
    return None


# -- UV-space patterns ----------------------------------------------------------------
def gradient_value(u, v, tw):
    """Substance's starter 'Gradient Linear 1' at texture coordinates (u, v),
    v up. Measured in Substance 12.2 to within 8-bit rounding:
      rotation (quarter turns): 0 -> v, 1 -> u, 2 -> 1-v, 3 -> 1-u
      Tiling T: frac((t - 0.5) * T + 0.5)
      Position p: p < .5 -> clip((t - (1-2p)) / 2p); p > .5 -> clip(t / (2(1-p)))
      Contrast c (after Position): clip((t - .5) / (1-c) + .5)
      invert: 1 - t"""
    rot = int(tw.get("rotation", 0) or 0) % 4
    t = [v, u, 1.0 - v, 1.0 - u][rot]
    tiles = max(int(tw.get("Tiling", tw.get("tiling", 1)) or 1), 1)
    if tiles != 1:
        t = np.mod((t - 0.5) * tiles + 0.5, 1.0)
    pos = float(tw.get("Position", tw.get("position", 0.5)))
    if pos < 0.5 - 1e-6:
        t = np.clip((t - (1.0 - 2.0 * pos)) / max(2.0 * pos, 1e-6), 0.0, 1.0)
    elif pos > 0.5 + 1e-6:
        t = np.clip(t / max(2.0 * (1.0 - pos), 1e-6), 0.0, 1.0)
    con = float(tw.get("Contrast", tw.get("contrast", 0.0)))
    if con > 0:
        t = np.clip((t - 0.5) / max(1.0 - con, 1e-4) + 0.5, 0.0, 1.0)
    if tw.get("invert") in (True, 1):
        t = 1.0 - t
    return np.clip(t, 0.0, 1.0).astype(np.float32)


def gradient_linear(tw, res):
    """'Gradient Linear 1' as a UV-projected res x res texture (row 0 = top)."""
    t = (np.arange(res, dtype=np.float32) + 0.5) / res
    u = np.repeat(t[None, :], res, 0)
    v = np.repeat((1.0 - t)[:, None], res, 1)
    return gradient_value(u, v, tw)


# -- 3D projections ---------------------------------------------------------------
# Projection ids as stored in DataActionFill.projection, measured in Substance
# 12.2 (one fill per sp.layerstack.ProjectionMode, read back from the .spp).
PROJ_UV, PROJ_PLANAR, PROJ_TRIPLANAR, PROJ_SPHERICAL, PROJ_CYLINDRICAL, PROJ_FILL, PROJ_WARP = 0, 1, 2, 3, 4, 6, 7
PROJECTION_NAMES = {0: "UV", 1: "planar", 2: "tri-planar", 3: "spherical", 4: "cylindrical", 6: "fill", 7: "warp"}
UV_LIKE_PROJECTIONS = (PROJ_UV, PROJ_FILL)
PROJECTIONS_3D = (PROJ_PLANAR, PROJ_TRIPLANAR, PROJ_SPHERICAL, PROJ_CYLINDRICAL, PROJ_WARP)


def scene_frame(V):
    """Substance's normalised scene space: centred on the bounding box and
    scaled by half its largest extent (measured: projection size 1 spans the
    whole calibration scene)."""
    bmin, bmax = np.min(V, 0), np.max(V, 0)
    return (bmin + bmax) / 2.0, max(float(np.max(bmax - bmin)) / 2.0, 1e-9)


def euler_matrix(e):
    """Rotation for dddEulerAngles (radians): X * Y * Z (measured with all
    three set; the Z * Y * X of before was a guess)."""
    ax, ay, az = (float(a) for a in (list(e or []) + [0, 0, 0])[:3])
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def warp_grid_is_flat(act):
    """True when a warp projection's grid has not been deformed (it is then a
    planar projection)."""
    g = act.get("dddGrid") or {}
    for vtx in g.get("vertices") or []:
        p, uv = vtx.get("position3D") or [0, 0, 0], vtx.get("positionUV") or [0, 0]
        if abs(p[0] - (uv[0] * 2 - 1)) > 1e-4 or abs(p[1] - (uv[1] * 2 - 1)) > 1e-4 or abs(p[2]) > 1e-4:
            return False
    return True


def planar_coords(pos, act, frame):
    """Projection coordinates of 3D points for a planar (or flat warp) fill.

    Measured: local = R^T (p_norm - dddPosition) / dddSize, and the texture
    coordinates are (local.xy + 1) / 2 (v up). Returns (u, v, depth) where
    depth = local z (larger is nearer the projector)."""
    q = local_coords(pos, act, frame)
    return (q[..., 0] + 1.0) / 2.0, (q[..., 1] + 1.0) / 2.0, q[..., 2]


def local_coords(pos, act, frame=(0.0, 1.0)):
    """3D points in the projection box of a fill (-1..1 inside the box)."""
    center, half = frame
    off = np.asarray((list(act.get("dddPosition") or []) + [0, 0, 0])[:3], np.float64)
    size = np.asarray((list(act.get("dddSize") or []) + [1, 1, 1])[:3], np.float64)
    size[np.abs(size) < 1e-9] = 1e-9
    return ((np.asarray(pos, np.float64) - center) / half - off) @ euler_matrix(act.get("dddEulerAngles")) / size


def _smoothstep(a, b, x):
    if b - a < 1e-6:
        return (np.asarray(x) >= b).astype(np.float64)
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def projection_views(pos, nrm, act):
    """How a 3D projection reads its picture at surface points `pos` with
    normals `nrm` (n x 3): [(u, v, share)], the texture coordinates before the
    fill's own UV transformation and how much each view counts (tri-planar has
    three), and the coverage (n,), 0 where the projection doesn't reach.

    All of it measured in Substance 12.2 on a bumpy ball per setting:
    planar, warp  coordinates local.xy. 'Depth culling' is a fade along the
                  projector's axis, 1 - smoothstep(hardness, 1, |z| / depth):
                  it is NOT about what hides what. Off: everything on the axis
                  is reached, front and back. Backface culling fades out by the
                  angle between surface and projector.
    tri-planar    one view per axis, mirrored so the picture reads right from
                  outside; the views mix by smoothstep(k, 1, |n| / max|n|)
                  with k = 0.5 + hardness / 2.
    spherical     u = angle around y, v = angle from pole to pole.
    cylindrical   u = angle around y over the cylinder's share of the turn, v = height."""
    mode = int(act.get("projection", 0) or 0)
    q = local_coords(pos, act)
    n = np.asarray(nrm, np.float64) @ euler_matrix(act.get("dddEulerAngles"))
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    cover = np.ones(len(q))
    cropped = int(act.get("dddWrap", 1)) == 0
    if mode == PROJ_TRIPLANAR:
        s = np.where(n < 0, -1.0, 1.0)
        a = np.abs(n)
        top = a.max(1, keepdims=True)
        k = 0.5 + 0.5 * min(max(float(act.get("sideHardness", 0.5)), 0.0), 1.0)
        w = _smoothstep(k, 1.0, a / np.maximum(top, 1e-9)) + 1e-9 * (a >= top)
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        views = [(-s[:, 0] * z, y, w[:, 0]), (x, -s[:, 1] * z, w[:, 1]), (s[:, 2] * x, y, w[:, 2])]
        if cropped:
            cover = (np.abs(q).max(1) <= 1).astype(np.float64)
        return [((u + 1) / 2, (v + 1) / 2, w_) for u, v, w_ in views], cover
    if mode in (PROJ_SPHERICAL, PROJ_CYLINDRICAL):
        around = (np.arctan2(-z, x) / (2 * math.pi) + 0.5) % 1.0
        if mode == PROJ_SPHERICAL:
            v = np.arcsin(np.clip(y / np.maximum(np.linalg.norm(q, axis=1), 1e-12), -1, 1)) / math.pi + 0.5
        else:
            v = (y + 1) / 2
            share = min(max(float(act.get("cylinderCullingAngle", 1.0) or 1.0), 1e-3), 1.0)
            if share < 1.0:
                cover = (around <= share).astype(np.float64)
                around = around / share
        if act.get("cylinderHideCaps") and mode == PROJ_CYLINDRICAL:
            tilt = np.arccos(np.clip(np.abs(n[:, 1]), 0, 1)) / math.pi       # 0 = a cap
            soft = 1.0 - min(max(float(act.get("backfaceCullingHardness", 0.5)), 0.0), 1.0)
            cover = cover * _smoothstep(0.25, 0.25 + 0.25 * soft, tilt)
        if cropped:         # to the ball or the cylinder itself, not to the box around it
            cover = cover * (np.linalg.norm(q, axis=1) <= 1 if mode == PROJ_SPHERICAL else
                             (np.hypot(x, z) <= 1) & (np.abs(y) <= 1))
        return [(around, v, np.ones(len(q)))], cover
    warp = mode == PROJ_WARP
    depth = float((act.get("dddGrid") or {}).get("depth", 1.0) or 1.0) if warp else 1.0
    if act.get("depthCulling", True):
        hard = min(max(float(act.get("depthCullingHardness", 0.75)), 0.0), 1.0)
        cover = 1.0 - _smoothstep(hard, 1.0, np.abs(z) / max(depth, 1e-6))
    elif warp:
        cover = (np.abs(z) <= depth).astype(np.float64)
    if act.get("backfaceCulling", False) and not warp:
        angle = np.arccos(np.clip(n[:, 2], -1, 1)) / math.pi
        limit = float(act.get("backfaceCullingAngle", 0.5))
        soft = 1.0 - min(max(float(act.get("backfaceCullingHardness", 0.5)), 0.0), 1.0)
        cover = cover * (1.0 - _smoothstep(limit - 0.25 * soft, limit, angle))
    if warp or cropped:
        cover = cover * ((np.abs(x) <= 1) & (np.abs(y) <= 1))
    return [((x + 1) / 2, (y + 1) / 2, np.ones(len(q)))], cover


def wrap_coords(u, v, wrap):
    """Apply uvSamplingWrap (0 none, 1 horizontal, 2 vertical, 3 both).
    Returns (u, v, inside) where inside is False where nothing is sampled."""
    wrap = int(wrap)
    inside = np.ones(np.shape(u), bool)
    if wrap in (1, 3):
        u = np.mod(u, 1.0)
    else:
        inside &= (u >= 0) & (u <= 1)
    if wrap in (2, 3):
        v = np.mod(v, 1.0)
    else:
        inside &= (v >= 0) & (v <= 1)
    return u, v, inside


# -- generators ------------------------------------------------------------------------
# Measured in Substance 12.2 against the baked maps of the same texture set
# (tools/substance_feature_test.py). The mg_* generators share their settings:
# '<part>_invert', '_balance', '_contrast', '_brightness', and 'global_...'.
def _gray(m):
    m = np.asarray(m)
    m = m.astype(np.float32) / 255.0 if m.dtype == np.uint8 else m.astype(np.float32)
    return m.mean(-1) if m.ndim == 3 else m


def _num(tw, key, default=0.0):
    v = tw.get(key, default)
    return float(v) if isinstance(v, (int, float)) else default


def balance_contrast(x, balance=0.5, contrast=0.0):
    """The balance / contrast pair of Substance's generators (the same curve as
    Position / Contrast of the starter gradients). Negative contrast does nothing."""
    b = min(max(balance, 0.0), 1.0)
    if b < 0.5 - 1e-6:
        x = (x - (1.0 - 2.0 * b)) / max(2.0 * b, 1e-6)
    elif b > 0.5 + 1e-6:
        x = x / max(2.0 * (1.0 - b), 1e-6)
    x = np.clip(x, 0.0, 1.0)
    if contrast > 1e-6:
        x = np.clip((x - 0.5) / max(1.0 - contrast, 1e-4) + 0.5, 0.0, 1.0)
    return x


def _part(x, tw, prefix):
    """One input of an mg_* generator after its own settings."""
    if tw.get(prefix + "invert") in (True, 1):
        x = 1 - x
    x = balance_contrast(x, _num(tw, prefix + "balance", 0.5), _num(tw, prefix + "contrast"))
    k = _num(tw, prefix + "brightness")
    return np.clip(_lighten(x, k), 0, 1) if k else x


# The curvature generator lays its bands over each other in this order, each at
# its own strength; a band is the distance from flat times this gain (the large
# ones are also blurred by Substance, which is not done here).
_CURVATURE_BANDS = (("sharp", 2.0), ("fine", 5.0), ("soft", 13.0), ("medium", 22.0), ("large", 40.0), ("big", 60.0),
                    ("huge", 80.0))


def curvature_mask(c, tw):
    t = _gray(c) - 0.5
    if int(_num(tw, "curvature_mode", 1)) == 2:       # concave
        t = -t
    y = np.zeros_like(t)
    given = any("curvature_" + b in tw for b, _ in _CURVATURE_BANDS)
    default = dict(sharp=1.0, fine=0.9, soft=0.75, medium=0.5, large=0.25, big=0.15, huge=0.1)
    for band, gain in _CURVATURE_BANDS:
        k = _num(tw, "curvature_" + band, 0.0 if given else default[band])
        if k > 0:
            y = y + (np.clip(t * gain, 0, 1) - y) * min(k, 1.0)
    return _part(y, tw, "curvature_")


def _directions(m, tw, prefix):
    """Position / world space normal generators: the axes laid over each other."""
    m = np.asarray(m)
    m = m.astype(np.float32) / 255.0 if m.dtype == np.uint8 else m.astype(np.float32)
    if m.ndim == 2:
        return m
    y = np.zeros(m.shape[:2], np.float32)
    for name, axis, default in (("rightleft", 0, 0.0), ("topbottom", 1, 1.0), ("frontback", 2, 0.0)):
        key = "%sdirection_%s_" % (prefix, name)
        k = _num(tw, key + "opacity", default)
        if k > 0:
            v = 1 - m[..., axis] if tw.get(key + "invert") in (True, 1) else m[..., axis]
            y = y + (v - y) * min(k, 1.0)
    return y


_GENERATOR_NAMES = {"light", "curvature", "ambient_occlusion", "ao", "thickness", "position", "dirt", "edge_wear",
                    "metal_edge_wear", "world_space_normals", "mask_editor", "mask_builder", "3d_linear_gradient"}


def generator(name, tw, baked):
    """A Substance generator from the baked mesh maps.

    `baked(usage)` returns an image for 'curvature', 'ao', 'position',
    'thickness' or 'world_normals' (or None). Returns (mask, label) or
    (None, reason). Without a grunge texture (Substance's own) wear and dirt
    are smoother than there."""
    n = name.lower()
    low = {str(k).lower(): v for k, v in tw.items()}

    def done(x, label):
        if low.get("global_invert") in (True, 1) or low.get("invert") in (True, 1):
            x = 1 - x
        x = balance_contrast(x, _num(low, "global_balance", 0.5), _num(low, "global_contrast"))
        return np.clip(x, 0, 1).astype(np.float32), label

    def need(usage, what):
        m = baked(usage)
        return m, "needs a baked %s map" % what

    if not n.startswith("mg_") and n not in _GENERATOR_NAMES:
        # (a texture can have such a word in its name too: 'grunge_scratches_dirty')
        return None, "not a generator that can be rebuilt from baked maps"
    if "edge" in n or "wear" in n:
        c, why = need("curvature", "curvature")
        if c is None:
            return None, why
        x = np.clip((_gray(c) - 0.5) * 3.95 * max(_num(low, "curvature_weight", 1.0), 0.0), 0, 1)
        ao = baked("ao")
        if ao is not None:
            x = x * (1 - _num(low, "ambient_occlusion_masking", 0.5) * (1 - _gray(ao)))
        x = balance_contrast(x, _num(low, "wear_level", 0.75), _num(low, "wear_contrast", 0.5))
        return done(x, "edge wear (from curvature)")
    if "dirt" in n or "cavity" in n or "grime" in n or "mask_builder" in n:
        ao, c = baked("ao"), baked("curvature")
        if ao is None and c is None:
            return None, "needs baked AO or curvature"
        x = 1 - _gray(ao) if ao is not None else np.clip((0.5 - _gray(c)) * 4.0, 0, 1)
        if "mask_builder" in n:
            # measured to 0.002 with no grunge
            x = x * 0.89 * _num(low, "ao", 1.0)
            if c is not None:
                x = x + np.maximum(_gray(c) - 0.5, 0) * 2.37 * _num(low, "curvature", 1.0)
            level, contrast = _num(low, "level", 0.6), _num(low, "contrast", 0.4)
        else:
            grunge = min(max(_num(low, "grunge_amount", 0.3), 0.0), 1.0)       # Substance's own texture: its mean
            x = x * (1 - grunge) + 0.5 * grunge
            level, contrast = _num(low, "dirt_level", 0.75), _num(low, "dirt_contrast", 0.5)
        return done(balance_contrast(x, level, contrast), "dirt (from AO/curvature)")
    if "mask_editor" in n:
        y = None
        for prefix, usage in (("curvature_", "curvature"), ("ws_", "world_normals"), ("position_", "position"),
                              ("thickness_", "thickness"), ("ao_", "ao")):
            k = _num(low, prefix + "opacity", 0.5 if prefix == "curvature_" else 0.0)
            m = baked(usage) if k > 0 else None
            if m is None:
                continue
            v = (curvature_mask(m, low) if prefix == "curvature_" else
                 _part(_directions(m, low, prefix), low, prefix) if prefix in ("ws_", "position_") else
                 _part(_gray(m), low, prefix))
            y = np.zeros_like(v) if y is None else y
            if int(_num(low, prefix + "blendmode", 3 if prefix == "ao_" else 1)) == 3:       # multiply
                v = y * v
            y = y + (v - y) * min(k, 1.0)
        return (None, "uses no baked map the project has") if y is None else done(y, "mask editor (from the baked maps)")
    if "curvature" in n:
        c, why = need("curvature", "curvature")
        return (None, why) if c is None else done(curvature_mask(c, low), "curvature")
    if "occlusion" in n or n in ("ao", "ambient_occlusion"):
        ao, why = need("ao", "AO")
        return (None, why) if ao is None else done(_part(_gray(ao), low, "ao_"), "ambient occlusion")
    if "thickness" in n:
        th, why = need("thickness", "thickness")
        return (None, why) if th is None else done(_part(_gray(th), low, "thickness_"), "thickness")
    if "world_space_normal" in n:
        wn, why = need("world_normals", "world-space normal")
        return (None, why) if wn is None else done(_part(_directions(wn, low, "ws_"), low, "ws_"), "world-space normals")
    if n == "light":
        wn, why = need("world_normals", "world-space normal")
        if wn is None:
            return None, why
        wn = np.asarray(wn)
        d = (wn.astype(np.float32) / 255.0 if wn.dtype == np.uint8 else wn.astype(np.float32))[..., :3] * 2 - 1
        a, b = _num(low, "horizontal_angle", 0.25) * 2 * math.pi, _num(low, "vertical_angle", 0.125) * 2 * math.pi
        to = np.array([math.cos(b) * math.cos(a), math.sin(b), math.cos(b) * math.sin(a)], np.float32)
        return done(np.clip(d @ to, 0, 1) * 0.7, "light (from world-space normals)")
    if "position" in n or n == "3d_linear_gradient":
        p, why = need("position", "position")
        if p is None:
            return None, why
        x = _directions(p, low, "position_")
        if n.startswith("3d_"):
            x = balance_contrast(x, _num(low, "position", 0.5), _num(low, "contrast"))
        return done(_part(x, low, "position_"), "position")
    return None, "not a generator that can be rebuilt from baked maps"
