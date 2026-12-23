"""Turn one Substance texture set into a PawPaint layer bundle."""

import json
import os
import re
import time

import numpy as np
from PIL import Image

from . import procedural as P
from . import sppfile as S
from .masks import (BLEND_DISABLE, BLEND_NORMAL, MASK_BLENDS, SOURCE_NAMES, MaskBuilder, RegionCover, _dilate, _source_url,
                    as_full, as_list, grey_of, pad)

# Substance blending mode ids as stored in .spp files: the position in
# Substance's own BlendingMode list (measured 2026-11-23 with the calibration
# plugin in Substance 12.2: one layer per mode, saved, read back). Layers with
# Normal blending store no entry; folders default to Passthrough (25).
SUBSTANCE_BLEND_LABELS = {
    0: "Disable", 1: "Replace", 2: "Normal", 3: "Darken", 4: "Multiply", 5: "Color Burn",
    6: "Linear Burn", 7: "Lighten", 8: "Screen", 9: "Color Dodge", 10: "Linear Dodge (Add)",
    11: "Overlay", 12: "Soft Light", 13: "Hard Light", 14: "Vivid Light", 15: "Linear Light",
    16: "Pin Light", 17: "Difference", 18: "Exclusion", 19: "Tint", 20: "Saturation", 21: "Color",
    22: "Value", 23: "Divide", 24: "Inverse Divide", 25: "Passthrough", 26: "Normal Map Combine",
    27: "Normal Map Detail", 28: "Normal Map Inverse Detail", 29: "Subtract", 30: "Inverse Subtract",
    31: "Signed Addition",
}
# ... and the PawPaint blend mode for each one it has
BLEND_NAMES = {
    2: "Normal", 1: "Normal", 25: "Normal",
    4: "Multiply", 8: "Screen", 10: "Add", 11: "Overlay", 12: "Soft Light", 13: "Hard Light",
}

# Substance channel flag -> (PawPaint channel id, kind, custom?)
CHANNEL_MAP = {
    S.CH_BASECOLOR: ("albedo", "color", False),
    S.CH_ROUGHNESS: ("roughness", "scalar", False),
    S.CH_METALLIC: ("metallic", "scalar", False),
    S.CH_NORMAL: ("normal", "vector", False),
    S.CH_HEIGHT: ("height", "signed", False),
    S.CH_EMISSIVE: ("emission", "color", False),
    S.CH_OPACITY: ("opacity", "scalar", True),
    S.CH_SPECULAR: ("specular", "color", True),
    S.CH_GLOSSINESS: ("glossiness", "scalar", True),
    S.CH_DISPLACEMENT: ("displacement", "signed", True),
}
# Channels beyond those: {bit number: (PawPaint channel id, name)}. Their kind
# follows the format Substance keeps them in (colour or one value).
OTHER_CHANNELS = {
    S.BIT_AO: ("ao", "Ambient Occlusion"), 8: ("anisotropy_level", "Anisotropy Level"),
    9: ("anisotropy_angle", "Anisotropy Angle"), 10: ("transmissive", "Transmissive"), 11: ("reflection", "Reflection"),
    12: ("ior", "IOR"), 24: ("diffuse", "Diffuse"), 25: ("specular_level", "Specular Level"),
    26: ("blending_mask", "Blending Mask"), 27: ("scattering", "Scattering"), 28: ("sheen_opacity", "Sheen Opacity"),
    29: ("sheen_roughness", "Sheen Roughness"), 30: ("sheen_color", "Sheen Color"), 40: ("coat_opacity", "Coat Opacity"),
    41: ("coat_color", "Coat Color"), 42: ("coat_roughness", "Coat Roughness"),
    43: ("coat_specular_level", "Coat Specular Level"), 45: ("scattering_color", "Scattering Color"),
    46: ("translucency", "Translucency"), 47: ("specular_edge_color", "Specular Edge Color"),
    48: ("absorption_color", "Absorption Color"),
}
COLOUR_FORMATS = (0, 2, 4, 6, 8)        # DataChannel.format of channels with three values
# What a channel does when a layer has no blending entry for it, where that isn't Normal
DEFAULT_BLENDS = {"ao": 4}              # Multiply (measured)
CUSTOM_KINDS = {cid: kind for cid, kind, custom in CHANNEL_MAP.values() if custom}
BUILTIN_CHANNELS = ("albedo", "roughness", "metallic", "normal", "height", "emission")
CUSTOM_NAMES = {"opacity": "Opacity", "specular": "Specular", "glossiness": "Glossiness",
                "displacement": "Displacement"}
COLOR_CHANNELS = ("albedo", "emission", "specular")
RGB_CHANNELS = ("albedo", "emission", "specular", "normal")
# Channels PawPaint has no fill value setter for: given as solid maps instead.
MAP_ONLY_CHANNELS = ("emission", "opacity", "specular", "glossiness", "displacement")
FLAT_NORMAL = (0.5, 0.5, 1.0)


MASK_MAX_RES = 2048
PNG_LEVEL = 1                # zlib level: lossless at any level, 1 is fastest
# Fit the rebuilt masks to Substance's own final texture (see refine.py)
FIT_TO_RESULT = True
BLACK_BASE_MIN_SHARE = 0.0005   # add a black base when this share of a set's texels isn't fully covered
UNCOVERED_MIN_SHARE = 0.005      # ... and its other channels a base value when this share isn't (not for soft edges)
HEAVY_STROKE_POINTS = 5000   # stroke points above which a mask/layer uses mb_low
LOOKING_CLASSES = ("DataSourceReference", "DataActionFilterCompareOp")
PARALLEL_MIN_POINTS = 2000   # masks with more stroke points go to the worker pool


# What Substance has where no layer covers a channel at all. The stored result
# is value x coverage; what it shows and exports is that + (1 - coverage) x
# this (measured on a layer behind a ramp per channel). User channels: the
# channel's own background colour, which newer files store. The base colour is
# left over black (see _add_base).
UNCOVERED = {"roughness": 0.3, "ao": 1.0, "opacity": 1.0}


def _blend_pixels(mode, dst, src):
    """PawPaint layer blend of src over dst (before opacity), for composites."""
    from .refine import blend
    return blend(mode, dst, src)


def refine_tol(times):
    from . import refine
    return refine.TOL * times


def action_blend(act, flag):
    """(Substance blend id, opacity) of an effect inside a layer for one channel."""
    out = (2, 1.0)
    for e in act.get("perChannelBlending") or []:
        if e and int(e.get("channelTypes", 0)) & flag:
            mode = int(e.get("blendingMode", 2))
            out = (2 if mode in (1, 25) else mode, float(e.get("opacity", 1.0)))
    return out


def is_point_filter(act):
    """True for an effect that only changes colours texel by texel (levels, HSL, contrast, invert)."""
    if act.get("__class") == "DataActionFilterLevels":
        return True
    proc = act.get("procedural")
    return isinstance(proc, dict) and P.point_filter(P.sbsar_name(proc), P.tweaks(proc)) is not None


def _has_content(actions):
    """True if a layer's actions hold anything besides empty groups/strokes."""
    for a in actions or []:
        if not a or not a.get("enabled", True):
            continue
        if a.get("__class") == "DataActionGroup":
            if _has_content((a.get("subStack") or {}).get("items")):
                return True
        elif a.get("__class") in ("DataActionPaint", "DataActionEraser", "DataActionSmudge"):
            if a.get("strokes") or a.get("strokes3D"):
                return True
        elif a.get("__class") == "DataActionAnchor":
            continue
        else:
            return True
    return False


def _stroke_points(obj):
    """Number of brush stroke points inside an action tree."""
    n, st = 0, [obj]
    while st:
        x = st.pop()
        if isinstance(x, dict):
            if x.get("__class") in ("DataStroke", "DataStroke3D"):
                n += len(x.get("points") or [])
            else:
                st.extend(v for v in x.values() if isinstance(v, (dict, list)))
        elif isinstance(x, list):
            st.extend(x)
    return n


def _has_class(obj, names):
    """True if an action tree contains an object of one of the classes."""
    st = [obj]
    while st:
        x = st.pop()
        if isinstance(x, dict):
            if x.get("__class") in names:
                return True
            st.extend(v for v in x.values() if isinstance(v, (dict, list)))
        elif isinstance(x, list):
            st.extend(x)
    return False


def unit(a):
    """A cached texture's values as float32 in Substance's own 0..1 terms."""
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0
    return a.astype(np.float32)


def display_colour(rgb, gl_format=None):
    """A cached colour texture as sRGB bytes, which is what PawPaint wants.

    Only GL_SRGB8_ALPHA8 (Substance's 'sRGB8', the default for colours) holds
    display values. Every other format holds LINEAR values (measured in
    Substance 12.2 with one fill of sRGB colour 128, 64, 191: 'RGB8' stores
    55, 13, 133 and still exports 128, 64, 191; 'L8' and 'L16F' store 0.2625,
    the mean of the three linear values). Without a known format, bytes are
    taken as display values, as before."""
    if rgb.dtype == np.uint8 and gl_format in (None, S.GL_SRGB8_ALPHA8):
        return rgb
    return (linear_to_srgb(unit(rgb)) * 255 + 0.5).astype(np.uint8)


def colour_and_alpha(img):
    """A colour texture from Substance's cache (H x W x channels) as
    (H x W x 3, alpha H x W or None). A colour channel normally has four
    values per texel. One that Substance keeps as greyscale has two (value,
    alpha) or one; taking 'the first three' of those left a two-channel
    picture, and the layer correction failed on it for the whole texture set
    ('operands could not be broadcast together with shapes (3,43008)
    (3,28672)': three values per texel against two)."""
    c = img.shape[2]
    if c >= 3:
        return img[..., :3], (img[..., 3] if c >= 4 else None)
    return np.repeat(img[..., :1], 3, -1), (img[..., 1] if c == 2 else None)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rnm_blend(base, detail):
    """Reoriented normal mapping: detail normal on top of base, both 0..1 RGB."""
    t = base.astype(np.float32) * np.array([2, 2, 2], np.float32) + np.array([-1, -1, 0], np.float32)
    u = detail.astype(np.float32) * np.array([-2, -2, 2], np.float32) + np.array([1, 1, -1], np.float32)
    r = t * (t * u).sum(-1, keepdims=True) / np.maximum(t[..., 2:3], 1e-4) - u
    r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)
    return np.clip(r * 0.5 + 0.5, 0, 1)


def _safe(name):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
    return s or "layer"


def _u8(a):
    return a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def _f(a):
    return a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32)


HEIGHT_FIX_TOL = 1.0 / 255.0      # the layers' height may be this far from Substance's before the detail fix takes over


def _straight(val, al):
    """Colours that were built up stroke by stroke from nothing (so they hold
    'colour x coverage') as plain colours for an image with a separate alpha."""
    a = al[..., None] if val.ndim == 3 else al
    return np.clip(np.where(a > 1e-6, val / np.maximum(a, 1e-6), 0.0), 0, 1).astype(np.float32)


def painted_height(val, alpha):
    """The height image of a painted layer: `val` where it is painted, flat
    (0.5) where it isn't, and in between by the coverage `alpha`."""
    return (0.5 + (np.asarray(val, np.float32) - 0.5) * alpha).astype(np.float32)


def never_flat(h):
    """A height image (0..1, 0.5 = flat) for a layer whose height replaces
    what is below it. PawPaint's Replace leaves a texel alone when the layer's
    height there is exactly flat (within 1/65535 of 0.5), so flat texels are
    moved by 2.5/65535, far too little to see, and the layer then replaces
    everywhere."""
    h = np.clip(np.asarray(h, np.float32), 0, 1)
    return np.where(np.abs(h - 0.5) < 2.0 / 65535.0, np.float32(0.5 + 2.5 / 65535.0), h)


class MaterialConverter:
    # a texture set with the usual channels (see _read_channels)
    chan_map, custom_names, custom_kinds = CHANNEL_MAP, CUSTOM_NAMES, CUSTOM_KINDS
    colour_ids, rgb_ids, srgb_stored = frozenset(COLOR_CHANNELS), frozenset(RGB_CHANNELS), frozenset()
    uncovered = UNCOVERED
    uncovered_share = {}

    def __init__(self, project, geo, mat_doc, scene_index, res, outdir, log, pool=None,
                 engine="cpu", lossless=False, tile=None):
        """`tile` (u, v): convert ONE UV tile of a UDIM texture set (udim.py
        merges the tiles). The images then carry the tile's number
        ('maps/result_albedo.1002.png'), no manifest.json is written, and
        what a layer is made of no longer depends on what happens to lie on
        this tile, so every tile gives the same list of layers."""
        self.p = project
        self.tile = None if tile is None else (int(tile[0]), int(tile[1]))
        self.suffix = "" if tile is None else ".%d" % S.tile_number(*self.tile)
        self.black_base = None    # tile mode: decided once for the whole texture set (udim.py)
        self.file_info = {}       # tile mode: written image -> (digest, 'zero' | 'full' | 'flat' | None)
        self.geo = geo
        self.doc = mat_doc
        self.name = mat_doc.get("sceneMaterialName") or "Material"
        self.res = res
        self.outdir = outdir
        self.mapdir = os.path.join(outdir, "maps")
        os.makedirs(self.mapdir, exist_ok=True)
        self.log = log
        self.warnings = []
        # Masks with heavy brush work are evaluated at up to MASK_MAX_RES and
        # scaled up when written (4K working buffers made hand-painted projects
        # several times slower for no visible gain). Everything else, such as
        # crisp polygon-fill masks, stays at full resolution.
        self.mask_res = res
        self.pool = pool          # parallel.MaskPool for heavy masks, or None
        self.scene_index = scene_index
        self._pmask = {}          # id(layer) -> pool key
        self.mb = self._new_builder(res) if scene_index is not None else None
        self.engine, self.lossless = engine, lossless
        if self.mb is not None:
            self.mb.engine, self.mb.lossless = engine, lossless
        self.mb_low = None
        # the GPU and the CPU's lossless mode keep every mask at full resolution
        if self.mb is not None and res > MASK_MAX_RES and engine == "cpu" and not lossless:
            self.mb_low = self._new_builder(MASK_MAX_RES)
        self._cov_full = None
        if self.mb_low is not None:
            def low_baked(usage):
                img = self.baked_map(usage)
                if img is None:
                    return None
                r = self._resize(img, MASK_MAX_RES)
                return r[..., 0] if r.ndim == 3 and r.shape[2] == 1 else r
            self.mb_low.baked_map = low_baked
            self.mb_low.resource_image = self._image
        if self.mb is not None:
            self.mb.baked_map = self.baked_map
            self.mb.resource_image = self._image
        by_index = bool(getattr(project, "channel_ids_are_indices", False))
        for b in (self.mb, self.mb_low):
            if b is not None:
                b.find_anchor = lambda uid: project.find_anchor(uid) if hasattr(project, "find_anchor") else None
                b.content_of = lambda uid, flag, res=b.res: self._anchor_values(uid, flag, res)
                b.layer_channel = lambda which, flag, res=b.res: self._layer_values(which, flag, res)
                b.channel_flag = lambda i: (1 << i) if by_index and 0 <= i < 128 else i
        self._rendering = set()      # anchors being rendered (a loop would never end)
        self._current = None         # the layer being converted
        stack = (mat_doc.get("stacks") or [{}])[0]
        self.channels = [c.get("type") for c in stack.get("channels") or []]
        self._read_channels(stack.get("channels") or [])
        self.items = ((stack.get("stack") or {}).get("items")) or []
        self.layers = []         # bundle layer specs (bottom first)
        self.custom = {}         # custom channel id -> (name, kind)
        self._count = 0
        self._total = 0
        self._context = ""
        self._writer = None
        self._writes = []
        self._discard_writes = False
        self._baked_urls = project.baked_maps(mat_doc)
        self._baked_cache = {}
        self.cache_albedo = None
        self.cache_albedo_alpha = None
        self.result_arrays = {}      # Substance's own channels (PawPaint space), for fitting
        self.fit_to_result = FIT_TO_RESULT
        self.fit_stats = None
        self.baked_files = {}
        self.normal_convention = "directx" if int(project.doc.get("normalMapSyscoord", 0) or 0) == 1 else "opengl"

    def _read_channels(self, channels):
        """This texture set's channels: `self.chan_map` like CHANNEL_MAP plus
        the ones it has beyond those (AO, user channels, ...).

        User channels are what avatar makers keep shader masks in. Substance
        12.2 numbers them 64 and up; before, User0 to User7 were 14 to 21 and
        User8 to User15 32 to 39 (12.2 gave 14 to 21 to other channels). They
        hold plain values: no colour is converted on the way in or out, only
        the sRGB format stores them encoded (measured: 0.5 painted is stored
        as 188 in an sRGB8 user channel and exported as 128)."""
        self.chan_map = dict(CHANNEL_MAP)
        self.custom_names, self.custom_kinds = dict(CUSTOM_NAMES), dict(CUSTOM_KINDS)
        self.colour_ids = set(COLOR_CHANNELS)          # shown as display (sRGB) colours
        self.rgb_ids = set(RGB_CHANNELS)
        self.srgb_stored = set()                       # plain values that Substance stores sRGB encoded
        self.uncovered = dict(UNCOVERED)
        self.uncovered_share = {}                      # channel -> share of the islands' texels no layer covers fully
        by_index = bool(getattr(self.p, "channel_ids_are_indices", False))
        for c in channels:
            flag = (c or {}).get("type")
            if not isinstance(flag, int) or flag <= 0 or flag in self.chan_map:
                continue
            bit = flag.bit_length() - 1
            if by_index:
                user = bit - 64 if 64 <= bit < 96 else None
            else:
                user = bit - 14 if 14 <= bit < 22 else bit - 24 if 32 <= bit < 40 else None
            colour = int(c.get("format", 1) or 0) in COLOUR_FORMATS
            if user is not None:
                cid, name = "user%d" % user, "User %d" % user
                if colour:                             # another set may have the same one as a single value
                    cid += "_rgb"
                if int(c.get("format", 1) or 0) == 0:
                    self.srgb_stored.add(cid)
                self.uncovered[cid] = float((c.get("backgroundColor") or [0.0])[0])
            elif bit in OTHER_CHANNELS:
                cid, name = OTHER_CHANNELS[bit]
                if colour:
                    self.colour_ids.add(cid)
            else:
                cid, name = "channel%d" % bit, "Channel %d" % bit
            if colour:
                self.rgb_ids.add(cid)
            self.custom_names[cid] = str(c.get("userName") or "").strip() or name
            self.custom_kinds[cid] = "color" if colour else "scalar"
            self.chan_map[flag] = (cid, self.custom_kinds[cid], True)

    def _map_only(self, cid):
        """PawPaint (before 1.28) has no fill value setter for this channel: it is given as a solid map."""
        return cid not in ("albedo", "roughness", "metallic", "normal", "height")

    def _image(self, url):
        """An embedded image; of this tile, where the project holds one per UV tile (baked maps of a UDIM set)."""
        return self.p.resource_image(url) if self.tile is None else self.p.resource_image(url, self.tile)

    def _new_builder(self, res):
        if self.tile is None:
            return MaskBuilder(self.geo, self.scene_index, res, self._warn)
        return MaskBuilder(self.geo, self.scene_index, res, self._warn, tile=self.tile)

    def _warn(self, msg):
        full = "%s / %s: %s" % (self.name, self._context, msg) if self._context else "%s: %s" % (self.name, msg)
        self._inexact = True       # the layer being converted isn't an exact rebuild
        if full not in self.warnings:
            self.warnings.append(full)

    # -- image output ---------------------------------------------------------
    def _save(self, arr, path):
        """Write a PNG on a background thread (zlib releases the GIL). PNG is
        lossless at any compression level; level 1 is just much faster."""
        if self._discard_writes:
            return
        if self.tile is not None:
            self._note_file(arr, path)
        img = Image.fromarray(np.ascontiguousarray(arr))
        if self._writer is None:
            from concurrent.futures import ThreadPoolExecutor
            self._writer = ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4) // 2)))
        self._writes.append(self._writer.submit(img.save, path, compress_level=PNG_LEVEL))

    def _note_file(self, arr, path, digest=None):
        """Tile mode: what merging the tiles needs to know about an image:
        a digest of its texels (the same picture on two tiles?) and whether it
        is a mask of 0 everywhere ('zero') or of 1 everywhere ('full'), a
        picture whose alpha is 0 everywhere ('clear') or a 16-bit height that
        is flat everywhere ('flat')."""
        kind = None
        if digest is None:
            import hashlib
            a = np.ascontiguousarray(arr)
            if a.ndim == 2:
                lo, hi = int(a.min()), int(a.max())
                if a.dtype == np.uint16:
                    kind = "flat" if lo == hi == 32768 else None
                elif hi == 0:
                    kind = "zero"
                elif lo == 255:
                    kind = "full"
            elif a.shape[2] == 4 and int(a[..., 3].max()) == 0:
                kind = "clear"
            digest = "%s %s %s" % (hashlib.blake2b(a.tobytes(), digest_size=16).hexdigest(), a.shape, a.dtype)
        self.file_info[os.path.relpath(path, self.outdir).replace(os.sep, "/")] = (digest, kind)

    def flush_writes(self):
        for f in self._writes:
            f.result()
        self._writes = []
        if self._writer is not None:
            self._writer.shutdown(wait=True)
            self._writer = None

    def _write_gray(self, arr, tag, pad_cov=None, bits=8):
        tag += self.suffix
        path = os.path.join(self.mapdir, "%s.png" % tag)
        if bits == 16:
            self._save((np.clip(arr, 0, 1) * 65535 + 0.5).astype(np.uint16), path)
        else:
            self._save(pad(_f(arr), pad_cov) if pad_cov is not None else _u8(arr).copy(), path)
        return "maps/%s.png" % tag

    def _write_rgb(self, arr, tag, alpha=None):
        tag += self.suffix
        path = os.path.join(self.mapdir, "%s.png" % tag)
        a = _u8(arr)
        self._save(np.dstack([a, _u8(alpha)]) if alpha is not None else a.copy(), path)
        return "maps/%s.png" % tag

    def _resize(self, img, res=None):
        res = res or self.res
        if img.ndim == 2:
            img = img[..., None]
        if img.shape[0] == res and img.shape[1] == res:
            return img
        dt = img.dtype
        if dt == np.uint8:
            chans = [np.asarray(Image.fromarray(np.ascontiguousarray(img[..., c])).resize((res, res), Image.BILINEAR))
                     for c in range(img.shape[2])]
        else:
            f = img.astype(np.float32)
            chans = [np.asarray(Image.fromarray(np.ascontiguousarray(f[..., c]), "F").resize((res, res), Image.BILINEAR))
                     for c in range(img.shape[2])]
        return np.stack(chans, -1).astype(dt)

    def _up(self, a):
        """Scale a mask-resolution float image up to the output resolution."""
        if a is None or a.shape[0] == self.res:
            return a
        return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32), "F")
                          .resize((self.res, self.res), Image.BILINEAR))

    def coverage(self):
        """UV island coverage at the output resolution."""
        if self._cov_full is None and self.mb is not None:
            self._cov_full = self.mb.coverage()
        return self._cov_full

    def _builder_for(self, obj):
        """Full-resolution mask builder, or the capped one for heavy brush work."""
        if self.mb_low is not None and _stroke_points(obj) > HEAVY_STROKE_POINTS:
            return self.mb_low
        return self.mb

    def _custom(self, cid, kind):
        self.custom[cid] = (self.custom_names.get(cid, cid), kind)

    # -- baked mesh maps --------------------------------------------------------
    def baked_map(self, usage):
        """Baked map resized to the import resolution (uint8/float array) or None."""
        if usage not in self._baked_cache:
            img = None
            url = self._baked_urls.get(usage)
            if url:
                raw = self._image(url)
                if raw is not None:
                    img = self._resize(raw)
                    if img.shape[2] == 1:
                        img = img[..., 0]
                    elif usage == "normal":
                        # Substance's baked normals often carry Z (blue) only in
                        # places (0 elsewhere); where present it matches
                        # sqrt(1-x²-y²) (corr 0.999), so rebuild it everywhere.
                        n = _f(img[..., :3]) if img.dtype == np.uint8 else img[..., :3].astype(np.float32)
                        x, y = n[..., 0] * 2 - 1, n[..., 1] * 2 - 1
                        z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
                        img = _u8(np.stack([n[..., 0], n[..., 1], z * 0.5 + 0.5], -1))
            self._baked_cache[usage] = img
        return self._baked_cache[usage]

    def export_baked_maps(self):
        """Write every baked map next to the bundle as reference images."""
        if not self._baked_urls:
            return {}
        folder = os.path.join(self.outdir, "baked")
        os.makedirs(folder, exist_ok=True)
        for usage in sorted(self._baked_urls):
            img = self.baked_map(usage)
            if img is None:
                self._warn("baked %s map could not be decoded" % usage)
                continue
            self._save(_u8(img).copy(), os.path.join(folder, "%s%s.png" % (usage, self.suffix)))
            self.baked_files[usage] = "baked/%s%s.png" % (usage, self.suffix)
        return self.baked_files

    def baked_normal_layer(self):
        n = self.baked_map("normal")
        if n is None:
            return None
        rgb = n[..., :3] if n.ndim == 3 else np.repeat(n[..., None], 3, -1)
        path = self._write_rgb(rgb, "baked_normal")
        return {"type": "Fill", "name": "Baked Normal (from Substance)", "visible": True,
                "channels": {"normal": path}, "normalConvention": self.normal_convention,
                "spp": {"role": "baked_normal", "tag": "#sppbaked", "onlyChannels": ["normal"]}}

    # -- the flattened result -------------------------------------------------
    def uncovered_counts(self):
        """(texels inside the UV islands, those of them that Substance's base
        colour doesn't fully cover): what _add_black_base decides on. udim.py
        adds these up over the tiles so a set gets one black base or none."""
        cache = (self.p.cached_channels(self.doc, self.tile, only=(S.CH_BASECOLOR,)) if self.tile is not None
                 else self.p.cached_channels(self.doc))
        img = cache.get(S.CH_BASECOLOR)
        if img is None or self.mb is None:
            return 0, 0
        alpha = colour_and_alpha(self._resize(img))[1]
        inside = self.coverage() > 0.5
        if alpha is None:
            return int(inside.sum()), 0
        return int(inside.sum()), int((inside & (unit(alpha) < 0.99)).sum())

    def flattened_layer(self):
        cache = self.p.cached_channels(self.doc) if self.tile is None else self.p.cached_channels(self.doc, self.tile)
        approximate = False
        if not cache:
            cache = self._composite_cache()
            approximate = True
            if not cache:
                self._warn("no saved texture cache and nothing to composite, so there is no result layer")
                return None
            self._warn("no saved texture cache (Substance had it turned off or the project was never "
                       "displayed); the 'Substance Result' layer was rebuilt from the converted layers "
                       "and is approximate")
        maps = {}
        replace = {}
        has_rough = S.CH_ROUGHNESS in cache
        detail = getattr(self.log, "detail", None)
        if detail:      # the log file says what Substance stored, for reports
            detail("    result textures%s: %s" % (
                " (rebuilt, no cache)" if approximate else "",
                ", ".join("%s %s x%d %dx%d" % (S.CHANNEL_NAMES.get(f, f), a.dtype, a.shape[2], a.shape[1], a.shape[0])
                          for f, a in sorted(cache.items()))))
        formats = {} if approximate or not hasattr(self.p, "cached_formats") else self.p.cached_formats(self.doc)
        for flag, img in cache.items():
            if flag == S.CH_GLOSSINESS and not has_rough:
                # spec/gloss project: PawPaint is metal/rough, so give it roughness
                g = unit(self._resize(img)[..., 0])
                maps["roughness"] = self._write_gray(1.0 - g, "result_roughness")
                self._warn("glossiness converted to roughness (1 - glossiness)")
            if flag not in self.chan_map:
                self._warn("channel %s has no PawPaint equivalent and was left out" % S.CHANNEL_NAMES.get(flag, flag))
                continue
            cid, kind, custom = self.chan_map[flag]
            img = self._resize(img)
            tag = "result_%s" % cid
            bare = None                 # how much of each texel no layer covers
            if img.shape[2] in (2, 4) and not approximate:
                bare = np.clip(1.0 - unit(img[..., -1]), 0, 1)
                if not bare.any():
                    bare = None
                elif self.mb is not None:
                    inside = self.coverage() > 0.5
                    self.uncovered_share[cid] = float((bare[inside] > 0.02).mean()) if inside.any() else 0.0
            if cid in self.rgb_ids and cid not in self.colour_ids and cid != "normal":
                # a user channel with three values: they are plain numbers
                rgb = unit(colour_and_alpha(img)[0])
                if cid in self.srgb_stored and not approximate:
                    rgb = P._srgb_to_linear(rgb)
                if bare is not None:
                    rgb = np.clip(rgb + bare[..., None] * self.uncovered.get(cid, 0.0), 0, 1)
                self.result_arrays[cid] = rgb
                maps[cid] = self._write_rgb(rgb, tag)
            elif cid in self.colour_ids:
                rgb, alpha = colour_and_alpha(img)
                if img.shape[2] < 3:
                    self._warn("the %s channel is stored as greyscale in this texture set" % S.CHANNEL_NAMES.get(flag, cid))
                if approximate:
                    rgb = rgb if rgb.dtype == np.uint8 else _u8(rgb)
                else:
                    rgb = display_colour(rgb, formats.get(flag))
                maps[cid] = self._write_rgb(rgb, tag)
                if cid != "albedo" and not approximate:
                    self.result_arrays[cid] = _f(rgb)
                if flag == S.CH_BASECOLOR and not approximate:
                    self.cache_albedo = rgb
                    if alpha is not None:
                        self.cache_albedo_alpha = unit(alpha)
            elif flag == S.CH_NORMAL:
                nrm = _f(img[..., :3]) if img.dtype == np.uint8 else img[..., :3].astype(np.float32)
                if bare is not None:            # partly covered: the rest is flat
                    nrm = nrm + bare[..., None] * np.array(FLAT_NORMAL, np.float32)
                # texels Substance never computed are stored as 0,0,0: they're flat
                empty = np.linalg.norm(nrm, axis=-1) < 0.1
                if empty.any():
                    nrm[empty] = FLAT_NORMAL
                self.result_arrays["normal_layers"] = nrm
                baked = self.baked_map("normal")
                if baked is not None:
                    b = _f(baked[..., :3]) if baked.dtype == np.uint8 else baked[..., :3].astype(np.float32)
                    nrm = rnm_blend(b, nrm)
                self.result_arrays[cid] = nrm
                maps[cid] = self._write_rgb(nrm, tag)
            elif flag in (S.CH_HEIGHT, S.CH_DISPLACEMENT):
                h = img[..., 0].astype(np.float32)
                h = h if approximate else 0.5 + 0.5 * h
                self.result_arrays[cid] = np.clip(h, 0, 1)
                # PawPaint ADDS a layer's height to what is below it unless
                # the layer's height is set to Replace. This layer sits on
                # layers that already give Substance's height, so without
                # Replace every bump showed twice as high while it was visible.
                maps[cid] = self._write_gray(never_flat(h), tag, bits=16)
                replace[cid] = {"blendMode": "Replace", "opacity": 1.0}
            else:
                v = unit(img[..., 0])
                if bare is not None and self.uncovered.get(cid):
                    v = np.clip(v + bare * self.uncovered[cid], 0, 1)
                self.result_arrays[cid] = v
                maps[cid] = self._write_gray(v, tag)
            if custom:
                self._custom(cid, kind)
        if "normal" not in maps and self.baked_map("normal") is not None:
            b = self.baked_map("normal")
            maps["normal"] = self._write_rgb(b[..., :3], "result_normal")
        name = "Substance Result (approximate)" if approximate else "Substance Result (flattened)"
        spec = {"type": "Paint", "name": name, "visible": True, "channels": maps,
                "normalConvention": self.normal_convention, "spp": {"role": "flattened"}}
        if replace:
            spec["channelOverrides"] = replace
        return spec

    # -- layer stack ------------------------------------------------------------
    def _set_channels(self):
        """PawPaint ids of the channels this texture set has."""
        cids = getattr(self, "_cids", None)
        if cids is None:
            cids = set()
            for c in ((self.doc.get("stacks") or [{}])[0].get("channels") or []):
                flag = (c or {}).get("type")
                if flag in self.chan_map:
                    cids.add(self.chan_map[flag][0])
            self._cids = cids
        return cids

    def _blend(self, layer):
        """Return (blendMode, opacity, channelOverrides, disabled channel ids,
        per-channel (blend, opacity) where a channel differs from the layer's).

        Substance stores blending per channel: a list of entries, each naming
        the channels it is for. A channel that no entry names keeps its
        default, 100 %. A PawPaint layer has one blend mode and opacity plus
        per-channel overrides, so the layer's own are the base colour's and
        every channel that differs gets an override; a channel set to
        'Disable' is switched off.

        (Until 0.6.3 the FIRST entry was taken for the whole layer. In a test
        project the main colour folder's only entries set height and normal to
        0 %, so the folder came out at 0 % opacity: everything in it was
        invisible in PawPaint and had to be painted over by the detail fix.)"""
        self._no_blend = set()       # channels whose blend mode PawPaint doesn't have
        entries = layer.get("perChannelBlending") or []
        folder = layer.get("__class") == "DataLayerGroup"
        own_default = {} if folder else {c: m for c, m in DEFAULT_BLENDS.items() if c in self._set_channels()}
        if not entries and not own_default:
            return "Normal", 1.0, None, set(), {}
        ALL = 0xFFFFFFFFFFFFFFFF
        base = None                           # an entry for every channel, if there is one
        per = {}
        for e in entries:
            mode = int(e.get("blendingMode", BLEND_NORMAL))
            op = float(e.get("opacity", 1.0))
            bits = int(e.get("channelTypes", 0))
            if (bits & ALL) == ALL:           # 64-bit masks, or 128-bit ones (Substance 12.2+)
                base = (mode, op)
            else:
                for flag, (cid, _, _) in self.chan_map.items():
                    if bits & flag:
                        per[cid] = (mode, op)
        cids = set(self._set_channels()) | set(per) | {"albedo"}
        fallback = base if base is not None else (None, 1.0)     # None: the channel's default mode
        eff = {cid: per.get(cid, fallback) for cid in cids}
        for cid, m in own_default.items():
            if eff.get(cid, (0, 1))[0] is None:
                eff[cid] = (m, eff[cid][1])
        disabled = set(cid for cid, (m, _) in eff.items() if m == BLEND_DISABLE)
        if not (cids - disabled):
            return "Normal", 0.0, None, set(c for c, _, _ in self.chan_map.values()), {}
        if base is not None and base[0] == BLEND_DISABLE:
            # 'Disable' for everything except the channels named on their own
            disabled |= set(c for c, _, _ in self.chan_map.values()) - set(per)

        def mapped(cid, m, o, warn=True):
            """Substance's mode for one channel as PawPaint's (blend, opacity)."""
            if cid == "normal":
                return "Normal", o            # PawPaint always lays normals over each other
            if cid in ("height", "displacement"):
                return ("Replace" if m == 1 else "Add"), o       # PawPaint adds height, or replaces it
            if m is not None and m not in BLEND_NAMES and warn:
                self._no_blend.add(cid)
                self._warn("blend mode '%s'%s is not in PawPaint, Normal used"
                           % (SUBSTANCE_BLEND_LABELS.get(m, "unknown (id %s)" % m),
                              "" if cid == "albedo" else " (%s)" % cid))
            return BLEND_NAMES.get(m, "Normal"), o

        lead = "albedo" if "albedo" not in disabled else sorted(cids - disabled)[0]
        name, op = mapped(lead, *eff[lead])
        if lead != "albedo" and lead in ("normal", "height", "displacement"):
            name = "Normal"
        ov, chan = {}, {}
        for cid in sorted(cids - disabled):
            if cid == lead:
                continue
            nm, o = mapped(cid, *eff[cid])
            if cid in ("height", "displacement"):
                differs = nm == "Replace" or o != op
            elif cid == "normal":
                differs = o != op
            else:
                differs = (nm, o) != (name, op)
            if differs:
                ov[cid] = {"blendMode": nm, "opacity": o}
                chan[cid] = (nm, o)
        return name, op, (ov or None), disabled, chan

    def _mask_entry(self, layer, tag):
        if self.mb is None:
            return None, None
        pkey = self._pmask.get(id(layer))
        m = None
        if pkey is not None:
            try:
                t_wait = time.time()
                m, msgs = self.pool.result(pkey)
                detail = getattr(self.log, "detail", None)
                if detail is not None:
                    detail("      mask from worker %s: computed in %.1f s, waited %.1f s for it" % (
                        getattr(self.pool, "last_worker", "?"), getattr(self.pool, "last_seconds", 0.0),
                        time.time() - t_wait))
                for msg in msgs:
                    self._warn(msg)
            except Exception as e:  # a worker died (e.g. out of memory): do it here instead
                self.log("    (worker failed on this mask: %s; computing it here)" % e)
                pkey = None
        if pkey is None:
            m = self._builder_for(layer.get("maskActions")).layer_mask(layer)
        if m is None:
            return None, None
        m = self._up(m)
        path = self._write_gray(m, "mask_%s" % tag, pad_cov=self.coverage())
        return [{"path": path, "name": "Mask (from Substance)"}], _u8(m)

    def _value_for(self, flag, c):
        cid = self.chan_map[flag][0]
        if cid in self.colour_ids:
            return [float(x) for x in linear_to_srgb(c[:3])]
        if cid in self.rgb_ids:
            return [float(min(max(x, 0.0), 1.0)) for x in c[:3]]
        if flag in (S.CH_HEIGHT, S.CH_DISPLACEMENT):
            return float(np.clip(0.5 + 0.5 * c[0], 0, 1))
        return float(np.clip(grey_of(c), 0, 1))

    def _fill_content(self, fill):
        """Per channel content of a fill action: ({cid: value entry}, {cid: image}).
        Returns None when a source can't be reproduced at all."""
        vals, maps = {}, {}
        self._fill_alpha = None      # coverage from an image source's transparency
        self._albedo_unknown = False  # a colour source existed but couldn't be rebuilt
        sources = [s for s in as_list(fill.get("sources")) if s]
        proj = int(fill.get("projection", 0) or 0)
        wrap = int(fill.get("uvSamplingWrap", 3))
        flat3d = proj not in P.UV_LIKE_PROJECTIONS and self.mb is not None

        def cover(a):
            if a is not None:
                self._fill_alpha = a if self._fill_alpha is None else self._fill_alpha * a

        def unknown(cid, what):
            self._warn("%s on the %s channel cannot be reproduced; left out" % (what, cid))
            if cid == "albedo":
                self._albedo_unknown = True
        if flat3d:
            # where the projection reaches (a cropped decal, a warp): the same for every source
            got = self.mb.project_fill(fill, None)
            if got is None:
                flat3d = False
            elif float(got[1].min()) < 0.999 and not (got[1][self.coverage() > 0.5] > 0.999).all():
                cover(got[1])
        # A fill that doesn't repeat (uvSamplingWrap 0/1/2) only covers its
        # own UV square, moved and scaled by the fill's transform; this holds
        # for plain colours too. a test project's 'Iris Main' is a colour fill shrunk to
        # the lower part of the iris and then blurred (checked against the
        # per-layer export).
        if wrap != 3 and proj in P.UV_LIKE_PROJECTIONS:
            u, v = P.transform_uv(*P.texel_uv(self.res, self.tile), fill.get("uvTransformation"))
            inside = P.wrap_coords(u, v, wrap)[2]
            if not inside.all():
                cover(inside.astype(np.float32))
        for src in sources:
            flag = int(src.get("channelTypes", 0))
            cls = src.get("__class")
            if cls == "DataSourceReference":
                self._reference_source(fill, src, flag, maps, cover, unknown)
                continue
            if flag not in self.chan_map:
                # one source feeding several channels: a Substance material
                if isinstance(src.get("procedural"), dict):
                    self._material_source(src, flag, vals)
                continue
            cid, kind, custom = self.chan_map[flag]
            if cls == "DataSourceUniform":
                vals[cid] = {"value": self._value_for(flag, list(src.get("color") or [0, 0, 0])),
                             "opacity": float(src.get("opacity", 1.0))}
            else:
                url = _source_url(src)
                img = self._image(url) if url else None
                if img is None and isinstance(src.get("procedural"), dict):
                    g = self._procedural_picture(fill, src["procedural"], cid)
                    if g is not None:
                        maps[cid] = g if cid in ("height", "displacement") else _u8(g)
                        if custom:
                            self._custom(cid, kind)
                        continue
                if img is None:
                    what = (P.sbsar_name(src.get("procedural")) if isinstance(src.get("procedural"), dict)
                            else SOURCE_NAMES.get(cls, "image"))
                    unknown(cid, "%s source" % (what or "procedural"))
                    continue
                if flat3d:
                    g = self.mb.project_fill(fill, img, colour=cid in self.colour_ids)[0]
                else:
                    g = P.sample_uv(img, self.res, fill.get("uvTransformation"), wrap != 0, self.tile)
                if g.ndim == 3 and g.shape[2] in (2, 4) and float(g[..., -1].min()) < 0.999:
                    # Substance only paints where the image is opaque
                    cover(g[..., -1].astype(np.float32))
                if g.ndim == 3 and g.shape[2] == 2:
                    g = g[..., 0]
                if cid in self.rgb_ids:
                    g = g if g.ndim == 3 else np.repeat(g[..., None], 3, -1)
                    g = g[..., :3]
                else:
                    g = g[..., :3].mean(-1) if g.ndim == 3 else g
                # heights keep their fine steps: 8 bits show as terraces once they are lit
                maps[cid] = np.clip(g, 0, 1).astype(np.float32) if cid in ("height", "displacement") else _u8(g)
            if custom:
                self._custom(cid, kind)
        # A flat normal fill doesn't override the baked normal in Substance
        # (that one is combined on top in the shader), so leave it out.
        nv = vals.get("normal")
        if nv and max(abs(a - b) for a, b in zip(nv["value"], FLAT_NORMAL)) < 0.01:
            vals.pop("normal")
        return vals, maps

    def _procedural_picture(self, fill, proc, cid):
        """A fill channel fed by a starter gradient or a generator that can be
        worked out from the baked maps, as a picture; None for anything else."""
        name, tw = P.sbsar_name(proc) or "", P.tweaks(proc)
        if cid == "normal" or self.mb is None or cid in getattr(self, "_no_blend", ()):
            return None             # (an approximate picture under a blend mode PawPaint lacks would cover what is below)
        if "gradient_linear" in name:
            got = self.mb.project_fill(fill, lambda u, v: P.gradient_value(u, v, tw))
            if got is not None:
                g = got[0]
            else:
                u, v = P.transform_uv(*P.texel_uv(self.res, self.tile), fill.get("uvTransformation"))
                u, v, _ = P.wrap_coords(u, v, fill.get("uvSamplingWrap", 3))
                g = P.gradient_value(u, v, tw)
        else:
            g, label = P.generator(name, tw, self.baked_map)
            if g is None:
                return None
            g = self.mb.placed(fill, g, colour=cid in self.colour_ids)[0]
            self._warn("generator '%s' on the %s channel approximated as %s" % (name, cid, label))
        g = np.asarray(g, np.float32)
        return np.repeat(g[..., None], 3, -1) if cid in self.rgb_ids else g

    # -- anchor points and other looks at what is already there ---------------------
    def _reference_source(self, fill, src, bits, maps, cover, unknown):
        """A fill whose source is an anchor point: the content of the layer the
        anchor sits in, as it is at the anchor, without that layer's mask
        (measured), or the mask an anchor in a mask marks."""
        uid = (src.get("reference") or {}).get("source")
        cflag = self.mb.channel_flag if self.mb is not None else (lambda i: i)
        moved = {}
        for b in (src.get("reference") or {}).get("bindings") or []:
            if int(b.get("output", 0)) > 0 or (int(b.get("output", 0)) == 0 and getattr(self.p, "channel_ids_are_indices", False)):
                moved[cflag(int(b["output"]))] = cflag(int(b.get("source", 0)))
        found = self.p.find_anchor(uid) if hasattr(self.p, "find_anchor") else None
        rendered = None
        if found is not None and found[1] == "content":
            rendered = self._anchor_render(uid)
        for flag, (cid, kind, custom) in self.chan_map.items():
            if not bits & flag or cid not in self._set_channels():
                continue
            img = None
            if found is not None and found[1] == "mask" and self.mb is not None:
                got = self.mb._reference(src)
                if got is not None:
                    img = linear_to_srgb(got[0]).astype(np.float32) if cid in self.colour_ids else got[0]
            elif rendered:
                got = rendered.get(self.chan_map.get(moved.get(flag, flag), (None,))[0])
                if got is None:
                    continue            # that layer has nothing on this channel, so neither has this one
                img, a = got
                if float(a.min()) < 0.999:
                    cover(a if self.mb is None else self.mb.placed(fill, a)[0])
            if img is None:
                unknown(cid, "an anchor point as source")
                continue
            if self.mb is not None:         # (where the fill reaches is known already: _fill_content)
                img = self.mb.placed(fill, img, colour=cid in self.colour_ids)[0]
            if cid in self.rgb_ids:
                img = img if img.ndim == 3 else np.repeat(img[..., None], 3, -1)
            elif img.ndim == 3:
                img = img.mean(-1)
            if src.get("levels"):
                img = P.apply_levels(img, src["levels"], self._value_kind(cid))
            maps[cid] = np.clip(img, 0, 1).astype(np.float32) if cid in ("height", "displacement") else _u8(img)
            if custom:
                self._custom(cid, kind)

    def default_roughness(self):
        """True if most of the texture set has the roughness every new fill
        starts with in Substance (0.3): nobody chose it, and it looks shiny in
        PawPaint, while avatars are mostly shown with toon shaders that don't
        use roughness at all. The plugin then offers its 'Matte look'."""
        r = (self.result_arrays or {}).get("roughness")
        if r is None:
            return False
        r = r.mean(-1) if r.ndim == 3 else r
        on = self.coverage() > 0.5
        return bool(on.any() and (np.abs(r[on] - 0.3) < 2 / 255).mean() > 0.5)

    def _value_kind(self, cid):
        """How this channel's numbers here relate to Substance's (see procedural.apply_levels)."""
        return "colour" if cid in self.colour_ids else "signed" if cid in ("height", "displacement") else "value"

    def _anchor_render(self, uid):
        """{cid: (picture, coverage)} of the content an anchor point marks, or None."""
        found = self.p.find_anchor(uid) if hasattr(self.p, "find_anchor") else None
        if found is None or found[1] != "content" or uid in self._rendering:
            return None
        owner, _, actions = found
        keep = (self._fill_alpha if hasattr(self, "_fill_alpha") else None, getattr(self, "_albedo_unknown", False))
        self._rendering.add(uid)
        try:
            if owner.get("__class") == "DataLayerGroup":
                node = getattr(self, "_nodes", {}).get(owner.get("uid"))
                if node is None:
                    return None
                out = {}
                for cid in self._set_channels():
                    got = self.composite(cid, node["children"], with_alpha=True, linear=True)
                    if got is not None:
                        out[cid] = got
                return out
            return self._render_paint([a for a in actions if a and a.get("enabled", True)])
        finally:
            self._rendering.discard(uid)
            self._fill_alpha, self._albedo_unknown = keep

    def _raw(self, cid, img):
        """A channel's picture here as Substance's own values."""
        kind = self._value_kind(cid)
        return P._srgb_to_linear(img) if kind == "colour" else img * 2 - 1 if kind == "signed" else img

    def _fit_size(self, img, res):
        if img.shape[0] == res:
            return img
        r = self._resize(img, res)
        return r[..., 0] if img.ndim == 2 else r

    def _anchor_values(self, uid, flag, res):
        got = (self._anchor_render(uid) or {}).get(self.chan_map.get(flag, (None,))[0])
        if got is None:
            return None
        return (self._fit_size(self._raw(self.chan_map[flag][0], got[0]).astype(np.float32), res),
                self._fit_size(got[1], res))

    def _layer_values(self, which, flag, res):
        """One value per texel of a channel, for the 'compare mask' effect:
        of the layers below the one being converted, or of that layer itself."""
        cid = self.chan_map.get(flag, (None,))[0]
        if cid is None or self._current is None:
            return None
        flat = 0.5 if cid in ("height", "displacement") else 0.0
        if which == "this":
            keep = (getattr(self, "_fill_alpha", None), getattr(self, "_albedo_unknown", False))
            acts = [a for a in ((self._current.get("actions") or {}).get("items") or []) if a and a.get("enabled", True)]
            got = (self._render_paint(acts) or {}).get(cid)
            self._fill_alpha, self._albedo_unknown = keep
            img = None if got is None else got[0]
        else:
            img = self.composite(cid, [n for level in self._stack for n in level], linear=True)
        if img is None:
            img = np.full((self.res, self.res), flat, np.float32)
        img = self._raw(cid, img)
        return self._fit_size((img.mean(-1) if img.ndim == 3 else img).astype(np.float32), res)

    # Tweak names Substance materials commonly expose, per channel.
    _MATERIAL_TWEAKS = {
        "albedo": ("color", "basecolor", "base_color", "basecolor_color", "albedo", "diffuse", "tint", "color_1"),
        "roughness": ("roughness", "roughness_value", "rough", "glossiness_inverse"),
        "metallic": ("metallic", "metalness", "metal"),
        "emission": ("emissive", "emissive_color", "emission"),
    }

    def _material_source(self, src, bits, vals):
        """Approximate a procedural Substance material (sbsar) as flat values
        taken from its own parameters. Its texture detail can't be rebuilt;
        the 'Substance Result' layer shows it exactly."""
        proc = src["procedural"]
        name = P.sbsar_name(proc) or "material"
        tw = {str(k).lower(): v for k, v in P.tweaks(proc).items()}
        got = []
        for flag, (cid, kind, custom) in self.chan_map.items():
            if not bits & flag or cid in vals:
                continue
            v = None
            for key in self._MATERIAL_TWEAKS.get(cid, ()):
                if key in tw:
                    v = tw[key]
                    break
            if v is None:
                continue
            if isinstance(v, (list, tuple)):
                c = [float(x) for x in v[:3]] + [0.0] * (3 - len(v[:3]))
            else:
                c = [float(v)] * 3
            # material colour parameters are display (sRGB) values, unlike
            # uniform fill colours which are stored linear
            v_out = [min(max(x, 0.0), 1.0) for x in c] if cid in self.colour_ids else self._value_for(flag, c)
            vals[cid] = {"value": v_out, "opacity": float(src.get("opacity", 1.0))}
            got.append(cid)
            if custom:
                self._custom(cid, kind)
        if got:
            self._warn("Substance material '%s' approximated as flat %s from its settings (its texture "
                       "detail is only in the Substance Result layer)" % (name, "/".join(got)))
        else:
            self._warn("Substance material '%s' cannot be reproduced; left out" % name)
        if bits & S.CH_BASECOLOR and "albedo" not in vals:
            self._albedo_unknown = True

    def _solid(self, value, tag):
        """A solid-colour map, for channels PawPaint has no value setter for."""
        tag += self.suffix
        path = os.path.join(self.mapdir, "%s.png" % tag)
        if self.tile is not None:
            self._note_file(None, path, digest="solid %r %d" % (value, self.res))
        if isinstance(value, list):
            Image.new("RGB", (self.res, self.res), tuple(int(round(x * 255)) for x in value[:3])).save(path, compress_level=PNG_LEVEL)
        else:
            Image.new("L", (self.res, self.res), int(round(value * 255))).save(path, compress_level=PNG_LEVEL)
        return "maps/%s.png" % tag

    def _convert_color_layer(self, L, spec, tag, inherited=()):
        """`inherited`: the colour filters placed on this layer's folders."""
        actions = [a for a in ((L.get("actions") or {}).get("items") or [])
                   if a and a.get("enabled", True) and a.get("__class") != "DataActionAnchor"
                   and not (a.get("__class") == "DataActionGroup" and not _has_content((a.get("subStack") or {}).get("items")))]
        actions = actions + (list(inherited) if actions else [])
        fills = [a for a in actions if a.get("__class") == "DataActionFill"]
        if actions and len(fills) == 1 and actions[0] is fills[0] and all(is_point_filter(a) for a in actions[1:]):
            vals, maps = self._fill_content(fills[0])
            for a in actions[1:]:       # levels, HSL ... on a plain fill: a fill with other values
                self._filter_fill(a, vals, maps)
            spec["type"] = "Fill"
            channels = {}
            for cid in sorted(vals):
                if self._map_only(cid):
                    channels[cid] = self._solid(vals[cid]["value"], "fill_%s_%s" % (tag, cid))
            for cid, img in maps.items():
                channels[cid] = (self._write_rgb(img, "fill_%s_%s" % (tag, cid)) if img.ndim == 3 else
                                 self._write_gray(img, "fill_%s_%s" % (tag, cid),
                                                  bits=16 if cid in ("height", "displacement") else 8))
            if channels:
                spec["channels"] = channels
            if maps and "normal" in maps:
                spec["normalConvention"] = self.normal_convention
            spec["spp"]["fill"] = {k: v for k, v in vals.items() if not self._map_only(k)}
            # The values behind the solid-colour images above. PawPaint 1.28 can
            # set any channel's value, so the plugin then uses these and leaves
            # the images out (an image on a fill layer costs 85 MB of video
            # memory at 4096).
            solid = {cid: vals[cid]["value"] for cid in vals if self._map_only(cid) and cid in channels}
            if solid:
                spec["spp"]["solid"] = solid
            spec["spp"]["mapChannels"] = sorted(channels)
            alpha = self._fill_alpha
            if alpha is not None:
                path = self._write_gray(alpha, "alpha_%s" % tag)
                masks = spec.get("masks") or []
                # masks are listed top-first; the top one multiplies the rest
                spec["masks"] = [{"path": path, "name": "Image transparency",
                                  "blendMode": "Multiply" if masks else "Max"}] + masks
            return {"kind": "fill", "values": vals, "maps": maps, "alpha": alpha,
                    "albedo_unknown": self._albedo_unknown}
        # Anything else becomes a paint layer rendered from its actions.
        spec["type"] = "Paint"
        self._unknown_colour = False
        start = self._adjusted(L, actions)
        rendered = self._render_paint(actions, start)
        for cid in start:
            # (a channel the effects left as it was is not this layer's)
            if rendered and cid in rendered and cid != "albedo" and np.array_equal(rendered[cid][0], start[cid][2]):
                del rendered[cid]
        if self._unknown_colour and "albedo" not in (rendered or {}) and actions and all(
                a.get("__class") == "DataActionFill" or isinstance(a.get("procedural"), dict)
                or a.get("__class") == "DataActionFilterLevels" for a in actions):
            # Nothing but fills and filters, and its colour comes from something that
            # can't be rebuilt (a noise, a material): a fill whose colour or texture is
            # taken from Substance's result (refine.py). It used to come in empty.
            spec["type"] = "Fill"
            maps = {cid: v if cid in ("height", "displacement") else _u8(v) for cid, (v, a) in (rendered or {}).items()
                    if float(a.min()) > 0.999}
            channels = {cid: (self._write_rgb(v, "fill_%s_%s" % (tag, cid)) if v.ndim == 3 else
                              self._write_gray(v, "fill_%s_%s" % (tag, cid), bits=16 if cid in ("height", "displacement") else 8))
                        for cid, v in maps.items()}
            if channels:
                spec["channels"] = channels
            spec["spp"].update(fill={}, mapChannels=sorted(channels))
            return {"kind": "fill", "values": {}, "maps": maps, "alpha": None, "albedo_unknown": True}
        if not rendered:
            spec["channels"] = {}
            if _has_content(actions):     # an empty paint layer is simply empty
                self._warn("layer content could not be reproduced, imported empty")
            return None
        channels, content = {}, {}
        for cid, (val, alpha) in rendered.items():
            if cid in ("height", "displacement"):
                # PawPaint reads a painted layer's height from the image as it
                # is and ignores the image's alpha (measured: a height image
                # with 0 where nothing is painted gave a pit everywhere outside
                # the strokes and a cliff along every stroke edge; a project
                # that is flat in Substance came out covered in bumps). So the
                # image is 'flat' where nothing is painted and fades to it
                # with the coverage, and has no alpha.
                h = painted_height(val, alpha)
                if float(np.abs(h - 0.5).max()) < 0.5 / 255.0 and self.tile is None:
                    continue                    # the strokes paint 'flat': no height at all
                    # (one tile of a UDIM set keeps it: another tile may not be flat; udim.py drops flat images)
                channels[cid] = self._write_gray(h, "paint_%s_%s" % (tag, cid), bits=16)
                content[cid] = (_u8(h), np.full(alpha.shape, 255, np.uint8))
            else:
                rgb = val if val.ndim == 3 else np.repeat(val[..., None], 3, -1)
                channels[cid] = self._write_rgb(rgb, "paint_%s_%s" % (tag, cid), alpha)
                content[cid] = (_u8(val), _u8(alpha))
            if cid in self.custom_kinds:
                self._custom(cid, self.custom_kinds[cid])
        spec["channels"] = channels
        if not channels:
            return None
        return {"kind": "paint", "channels": content}

    def _adjusted(self, L, actions):
        """What an adjustment layer starts from: {cid: (linear picture, coverage,
        the picture as shown)} of everything below it, for the channels where the
        layer is set to Passthrough and has a filter. Measured: such a layer shows
        its filter's result of what is below, through its mask, which is how
        projects get recoloured ('HSL to easily change color'). Only when one
        of its filters can be rebuilt: a layer whose lighting effect had to be
        skipped would be nothing but a solid copy of what is below, hiding the
        layers people want to edit (GitHub issue 6)."""
        if not any(is_point_filter(a) or a.get("__class") != "DataActionFill" and isinstance(a.get("procedural"), dict)
                   and P.sbsar_name(a["procedural"]) == "blur" for a in actions):
            return {}
        bits = 0
        for e in L.get("perChannelBlending") or []:
            if int(e.get("blendingMode", 2)) == 25:
                bits |= int(e.get("channelTypes", 0))
        out = {}
        for flag, (cid, _, _) in self.chan_map.items():
            if bits & flag and cid in self._set_channels() and cid not in ("normal", "height", "displacement"):
                img = self.composite(cid, [n for level in self._stack for n in level], linear=True)
                if img is not None:
                    out[cid] = (self._linear(cid, img).astype(np.float32),
                                np.ones((self.res, self.res), np.float32), img)
        return out

    def _filter_values(self, act, cid, img):
        """A texel-by-texel effect on one channel's picture or single value
        (last axis = the three colours for colour channels)."""
        flag = next((f for f, (c, _, _) in self.chan_map.items() if c == cid), 0)
        if not int(act.get("channelTypes", 0)) & flag:
            return img
        one = np.ndim(img) <= (1 if cid in self.rgb_ids else 0)
        x = np.asarray(img, np.float32)
        x = x.reshape((1, 1) + x.shape) if one else x
        if act.get("__class") == "DataActionFilterLevels":
            y = P.apply_levels(x, act.get("levels") or {}, self._value_kind(cid))
        else:
            if cid == "normal":
                return img
            f = P.point_filter(P.sbsar_name(act["procedural"]), P.tweaks(act["procedural"]))
            y = f(x) if x.shape[-1] == 3 and cid in self.rgb_ids else f(np.repeat(x[..., None], 3, -1))[..., 0]
            op = action_blend(act, flag)[1]
            if op < 1.0:
                if cid in self.colour_ids:
                    y = P._linear_to_srgb(P._srgb_to_linear(x) * (1 - op) + P._srgb_to_linear(y) * op)
                else:
                    y = x * (1 - op) + y * op
        return y.reshape(np.shape(img)) if one else y

    def _filter_fill(self, act, vals, maps):
        for cid, e in vals.items():
            v = self._filter_values(act, cid, np.asarray(e["value"], np.float32))
            e["value"] = [float(x) for x in v] if isinstance(e["value"], list) else float(v)
        for cid, img in maps.items():
            v = self._filter_values(act, cid, _f(img))
            maps[cid] = v if cid in ("height", "displacement") else _u8(v)

    def _content_cover(self, act):
        """Brush coverage of one paint/eraser action for the layer's content:
        (coverage, (row slice, column slice)) with the coverage cut to the part
        of the texture the strokes touch, or (None, None) without strokes.
        Outside that part the coverage is 0 and blending changes nothing, so
        _render_paint only blends there; it used to blend every action over
        the whole texture (a 4K paint layer of 43 actions took half a minute)."""
        c = self._builder_for(act)._stroke_cover(act)
        if c is None:
            return None, None
        if isinstance(c, RegionCover) and c.res == self.res:
            return c.data, c.slices()
        full = self._up(as_full(c))
        ys = np.nonzero(full.any(1))[0]
        xs = np.nonzero(full.any(0))[0]
        if len(ys) == 0:
            return full[:0, :0], (slice(0, 0), slice(0, 0))
        sl = (slice(int(ys[0]), int(ys[-1]) + 1), slice(int(xs[0]), int(xs[-1]) + 1))
        return full[sl], sl

    def _render_paint(self, actions, start=None):
        """Render a layer's own actions per channel -> {cid: (value HxWxC or HxW, alpha)}.
        The values are plain colours (not multiplied by the alpha). `start`: see _adjusted."""
        if self.mb is None:
            return None
        out = {cid: (v[0].copy(), v[1].copy()) for cid, v in (start or {}).items()}
        flat = []

        def collect(items):
            for a in items or []:
                if not a or not a.get("enabled", True):
                    continue
                if a.get("__class") == "DataActionGroup":
                    collect((a.get("subStack") or {}).get("items"))
                else:
                    flat.append(a)
        collect(actions)
        smudged = False
        for act in flat:
            cls = act.get("__class")
            maps = {}
            sl = (slice(None), slice(None))       # the part of the texture `cov` is for
            if cls == "DataActionFill":
                vals, maps = self._fill_content(act)
                self._unknown_colour = getattr(self, "_unknown_colour", False) or self._albedo_unknown
                cov = (self._fill_alpha if self._fill_alpha is not None
                       else np.ones((self.res, self.res), np.float32))
            elif cls == "DataActionPaint":
                vals = {}
                for src in as_list(act.get("sourceColor")):
                    if src.get("__class") != "DataSourceUniform":
                        continue
                    flag = int(src.get("channelTypes", 0))
                    if flag in self.chan_map:
                        vals[self.chan_map[flag][0]] = {"value": self._value_for(flag, list(src.get("color") or [0, 0, 0])),
                                                      "opacity": float(act.get("opacity", 1.0))}
                if not vals:
                    # Nothing this action paints can be used (e.g. a brush whose
                    # colour comes from a Substance material): don't replay its
                    # strokes. A layer of several hundred such actions took over
                    # a minute at 4K for a result that was thrown away.
                    continue
                cov, sl = self._content_cover(act)
                if cov is None:
                    if self.tile is None or not (act.get("strokes") or act.get("strokes3D")):
                        continue
                    # one tile of a UDIM set: the strokes are on other tiles. The layer still
                    # has this content (empty here), so every tile builds the same layers.
                    cov, sl = np.zeros((0, 0), np.float32), (slice(0, 0), slice(0, 0))
            elif cls == "DataActionEraser":
                if not out:
                    continue        # nothing painted yet, so nothing to erase
                cov, sl = self._content_cover(act)
                if cov is not None:
                    for cid in out:
                        val, al = out[cid]
                        val[sl] = val[sl] * ((1 - cov)[..., None] if val.ndim == 3 else (1 - cov))
                        al[sl] = al[sl] * (1 - cov)
                continue
            elif cls == "DataActionAnchor":
                continue
            elif cls == "DataActionSmudge":
                if not smudged:
                    self._warn("smudge strokes can't be replayed and were skipped")
                smudged = True
                continue
            elif is_point_filter(act):
                for cid in list(out):
                    val, al = out[cid]
                    v = self._linear(cid, self._filter_values(act, cid, self._shown(cid, _straight(val, al))))
                    out[cid] = ((v * (al[..., None] if v.ndim == 3 else al)).astype(np.float32), al)
                continue
            elif isinstance(act.get("procedural"), dict) and P.sbsar_name(act["procedural"]) == "blur":
                # a blur on the layer's content softens its coverage and colours
                inten = P.tweaks(act["procedural"]).get("intensity", 0.5)
                bits = int(act.get("channelTypes", 0) or 0)
                for cid in list(out):
                    flag = next((f for f, (c, _, _) in self.chan_map.items() if c == cid), 0)
                    op = action_blend(act, flag)[1]
                    if (bits and not bits & flag) or op <= 0:
                        continue
                    val, al = out[cid]
                    # (`val` is colour x coverage as linear light, which is what Substance blurs)
                    sigma = P.blur_sigma_px(inten, self.res)
                    v2 = (np.stack([P.gaussian_blur(val[..., k], sigma) for k in range(val.shape[2])], -1)
                          if val.ndim == 3 else P.gaussian_blur(val, sigma))
                    a2 = P.gaussian_blur(al, sigma)
                    out[cid] = ((val + (v2 - val) * op).astype(np.float32), (al + (a2 - al) * op).astype(np.float32))
                continue
            elif isinstance(act.get("procedural"), dict):
                self._warn("effect '%s' inside a paint layer cannot be reproduced and was skipped"
                           % P.sbsar_name(act["procedural"]))
                continue
            else:
                self._warn("layer content action %s was skipped" % cls)
                continue
            entries = list(vals.items()) + [(c, {"image": m, "opacity": 1.0}) for c, m in maps.items()]
            for cid, e in entries:
                if "image" in e:
                    v = _f(e["image"])
                else:
                    v = np.asarray(e["value"], np.float32)
                v = self._linear(cid, v)            # Substance mixes colours as linear light
                mode, op = 2, 1.0
                if cls == "DataActionFill":
                    mode, op = action_blend(act, next((f for f, (c, _, _) in self.chan_map.items() if c == cid), 0))
                    if mode == BLEND_DISABLE:
                        continue
                    if mode not in MASK_BLENDS and mode != 2:
                        self._warn("blend mode '%s' of an effect inside a layer was taken as Normal"
                                   % SUBSTANCE_BLEND_LABELS.get(mode, mode))
                k = cov * (e["opacity"] * op)
                if cid not in out:
                    shape = (self.res, self.res, 3) if (v.ndim == 1 or v.ndim == 3) else (self.res, self.res)
                    out[cid] = (np.zeros(shape, np.float32), np.zeros((self.res, self.res), np.float32))
                val, al = out[cid]
                kk = k[..., None] if val.ndim == 3 else k
                vs = v[sl] if "image" in e else v
                if mode in MASK_BLENDS and cid not in ("height", "displacement", "normal"):
                    # only where there is something underneath, like everywhere in Substance
                    under = al[sl][..., None] if val.ndim == 3 else al[sl]
                    vs = vs + (MASK_BLENDS[mode](_straight(val[sl], al[sl]), vs) - vs) * under
                val[sl] += (vs - val[sl]) * kk
                al[sl] += (1 - al[sl]) * k
        # Laying strokes over each other from nothing leaves 'colour x coverage'
        # in `val`. The image PawPaint gets has the coverage as its alpha, so
        # the colour must be the plain one; written as it was, soft stroke
        # edges came out darker than painted (and a painted height lower).
        return {cid: (self._shown(cid, _straight(val, al)), al) for cid, (val, al) in out.items()} or None

    def _linear(self, cid, v):
        return P._srgb_to_linear(v) if cid in self.colour_ids else v

    def _shown(self, cid, v):
        return P._linear_to_srgb(v) if cid in self.colour_ids else v

    def _walk(self, items, parent_idx, path, inherited=()):
        for L in items:
            if not L:
                continue
            self._count += 1
            name = L.get("label") or "Layer"
            self._context = "/".join(path + [name])
            # progress, so big hand-painted projects never look frozen
            self.log("    layer %d/%d: %s" % (self._count, self._total, self._context))
            builders = [b for b in (self.mb, self.mb_low) if b is not None]
            for b in builders:
                b.enter(L)
            self._current = L
            made, nodes = len(self.layers), len(self._stack[-1])
            try:
                try:
                    self._convert_one(L, name, parent_idx, path, inherited)
                except MemoryError:
                    # A layer lost because memory was short used to be one quiet
                    # note among many. Give back what can be given and try again.
                    self._free_memory()
                    del self.layers[made:]
                    del self._stack[-1][nodes:]
                    self._current = L
                    try:
                        self._convert_one(L, name, parent_idx, path, inherited)
                    except MemoryError:
                        del self.layers[made:]
                        del self._stack[-1][nodes:]
                        self.log("    NOT ENOUGH MEMORY for this layer; it is left out")
                        self._warn("NOT ENOUGH MEMORY: this layer was left out. Close other programs or convert at a "
                                   "smaller resolution, then convert again")
            except Exception as e:  # one broken layer must not stop the rest
                self._warn("layer could not be converted (%s); left out" % e)
            finally:
                for b in builders:
                    b.leave()
        self._context = ""

    def _free_memory(self):
        """Drop what can be made again, and the other processes' memory."""
        import gc
        self.log("    (memory is short; freeing some and trying again)")
        for b in (self.mb, self.mb_low):
            if b is not None:
                b._sel_cache.clear()
                b.__dict__.pop("_stroke_cache", None)
                b._stroke_cache_bytes = 0
                b._screen = None
        self._baked_cache.clear()
        try:
            self.flush_writes()
        except MemoryError:
            pass
        if self.pool is not None:
            for key in set(self._pmask.values()):       # keep the masks that are done
                try:
                    self.pool.result(key)
                except Exception:
                    pass
            self.pool.pause()
        gc.collect()

    def _submit_heavy_masks(self):
        """Queue masks with lots of brush strokes on the worker pool, heaviest
        first, so they compute on other cores while we walk the stack."""
        if self.pool is None or self.mb is None:
            return
        from . import parallel
        jobs = []

        def walk(items, ancestors):
            for L in items:
                if not L:
                    continue
                if L.get("maskEnabled") and L.get("maskActions"):
                    n = _stroke_points(L["maskActions"])
                    # a mask that looks at other layers can only be made here, where they are
                    if n > PARALLEL_MIN_POINTS and not _has_class(L["maskActions"], LOOKING_CLASSES):
                        jobs.append((n, L, list(ancestors)))
                if L.get("subStack"):
                    walk(L["subStack"].get("items") or [], ancestors + [L])
        walk(self.items, [])
        for n, L, anc in sorted(jobs, key=lambda j: -j[0]):
            res = self.mb_low.res if (self.mb_low is not None and n > HEAVY_STROKE_POINTS) else self.res
            key = parallel.mask_key(L, anc)
            self._pmask[id(L)] = self.pool.submit(key, self.scene_index, res, self._baked_urls, anc, L,
                                                  lossless=self.lossless, engine=self.engine, tile=self.tile)
        if jobs:
            self.log("  %d hand-painted masks are being computed by %d worker processes%s"
                     % (len(jobs), self.pool.workers, " (each using the GPU)" if self.engine == "gpu" else ""))

    def _convert_one(self, L, name, parent_idx, path, inherited=()):
        tag = "%03d_%s" % (self._count, _safe(name))
        mode, op, ov, disabled, chan = self._blend(L)
        spec = {"name": name, "visible": bool(L.get("enabled", True)), "opacity": op,
                "blendMode": mode, "spp": {"uid": L.get("uid"), "tag": "#spp%d" % self._count}}
        if parent_idx:
            spec["parent"] = parent_idx
        if ov:
            spec["channelOverrides"] = ov
        if disabled:
            spec["spp"]["disabledChannels"] = sorted(disabled)
        if L.get("__partial__"):
            self._warn("this layer uses Substance data the converter doesn't know yet; some settings may be missing")
        cls = L.get("__class")
        if cls not in ("DataLayerGroup", "DataLayerColor"):
            self._warn("layer type %s is not supported and was skipped" % cls)
            return
        self._inexact = False
        masks, mask_arr = self._mask_entry(L, tag)
        if masks:
            spec["masks"] = masks
        node = {"mask": mask_arr, "op": op if spec["visible"] else 0.0, "disabled": disabled, "mode": mode,
                "spec": spec, "tag": tag,
                # channels whose blend or opacity is not the layer's own (see _blend)
                "chan": {c: (nm, o if spec["visible"] else 0.0) for c, (nm, o) in chan.items()}}
        # 'exact': the mask comes only from steps that are rebuilt exactly
        # (fills, images, projections, polygon fills), with no brush strokes
        # and no warnings. The fitter leaves such layers alone (refine.py).
        # Polygon fills don't count: their picks depend on what was visible
        # (one test project's tail: 3.75% of texels off, and trusting them cost the
        # editable layers 3.3%).
        node["exact"] = (not self._inexact and _stroke_points(L.get("maskActions")) == 0
                         and not _has_class(L.get("maskActions"), ("DataActionDecal",)))
        if cls == "DataLayerGroup":
            spec["type"] = "Folder"
            self.layers.append(spec)
            idx = len(self.layers)
            # Effects on a folder change its flattened result. The ones that
            # work texel by texel give the same on each of its layers.
            own = [a for a in ((L.get("actions") or {}).get("items") or [])
                   if a and a.get("enabled", True) and a.get("__class") != "DataActionAnchor"
                   and not (a.get("__class") == "DataActionGroup" and not _has_content((a.get("subStack") or {}).get("items")))]
            # Passthrough is set per channel; colour filters are about the base colour
            through = any(int(e.get("channelTypes", 0)) & S.CH_BASECOLOR and int(e.get("blendingMode", 0)) == 25
                          for e in L.get("perChannelBlending") or [])
            points = [a for a in own if is_point_filter(a)]
            if len(points) < len(own) and not through:
                self._warn("effects placed directly on a folder were skipped")
            if not through:
                inherited = tuple(points) + tuple(inherited)
            node["children"] = []
            node["pass"] = through
            self._nodes[L.get("uid")] = node
            self._stack.append(node["children"])
            try:
                self._walk(((L.get("subStack") or {}).get("items")) or [], idx, path + [name], inherited)
                if through and own:
                    # On a Passthrough folder the effects act on everything below as
                    # well (measured): an adjustment layer on top, inside the folder.
                    self._walk([{"__class": "DataLayerColor", "uid": None, "label": "%s (its filter)" % name,
                                 "enabled": True, "maskInitial": 1, "actions": {"items": own},
                                 "perChannelBlending": [dict(e, opacity=1.0) for e in L["perChannelBlending"]
                                                        if int(e.get("blendingMode", 0)) == 25]}], idx, path + [name], ())
            finally:
                self._stack.pop()
            self._stack[-1].append(node)
        else:
            self._inexact = False
            # a filter on the folder acts on the blended result, which only is the same
            # as filtering the layer when the layer simply covers what is below it
            content = self._convert_color_layer(L, spec, tag, inherited if mode == "Normal" else ())
            node["exact"] = (node["exact"] and not self._inexact and _stroke_points(L.get("actions")) == 0
                             and not _has_class(L.get("actions"), ("DataActionDecal",)))
            if disabled and spec["type"] == "Fill":
                for cid in disabled:
                    spec["spp"].get("fill", {}).pop(cid, None)
                    if "channels" in spec:
                        spec["channels"].pop(cid, None)
            self.layers.append(spec)
            node["content"] = content
            self._stack[-1].append(node)

    def convert(self, include_layers=True, include_flat=True, include_baked=True, exact=None):
        """Write manifest.json + maps. `exact` (optional) is a list of layer
        specs from the Substance companion exporter that replaces the rebuilt
        layers for this texture set."""
        self._stack = [[]]
        self._nodes = {}             # folder uid -> its node (anchors on folders)
        if include_baked:
            self.export_baked_maps()
            bn = self.baked_normal_layer()
            if bn:
                self.layers.append(bn)
        if exact is not None:
            base = len(self.layers)
            for s in exact:
                s = dict(s)
                if s.get("parent"):
                    s["parent"] += base
                self.layers.append(s)
        elif include_layers:
            def n_layers(items):
                return sum(1 + n_layers(((L.get("subStack") or {}).get("items")) or []) for L in items if L)
            self._total = n_layers(self.items)
            self._submit_heavy_masks()
            self._walk(self.items, 0, [])
            if self.pool is not None and self._pmask:
                self.pool.release()     # every mask is in: free the workers' memory for the fit
        flat = None
        if include_flat:
            flat = self.flattened_layer()
        elif exact is None and include_layers and self.fit_to_result and self.mb is not None:
            # No result layer wanted, but the masks are still fitted to Substance's
            # result: read it without writing its images or declaring its channels.
            # (Before 0.6.2, leaving the result layer out silently skipped the fit
            # and the detail fix, so the layers came out as the raw replay.)
            custom, notes = dict(self.custom), list(self.warnings)
            self._discard_writes = True
            try:
                self.flattened_layer()
            finally:
                self._discard_writes = False
                self.custom, self.warnings = custom, notes      # notes about a layer that isn't written
        if exact is None and include_layers and self.fit_to_result and self.mb is not None:
            self._add_black_base()
            self._normal_where_nothing_below(self._stack[0])
            self._channels_where_nothing_below(self._stack[0])
            if self.cache_albedo is not None:
                self._fit_masks()
        if flat:
            flat["spp"]["tag"] = "#sppflat"
            self.layers.append(flat)
        self.flush_writes()
        # Every channel a layer names must be declared, or PawPaint refuses the
        # whole texture set ("unknown channel").
        for s in self.layers:
            for cid in list((s.get("channels") or {})) + list((s.get("channelOverrides") or {})):
                if cid not in BUILTIN_CHANNELS and cid not in self.custom:
                    self._custom(cid, self.custom_kinds.get(cid, "scalar"))
        manifest = {"format": "pawpaint-layer-bundle", "version": 1,
                    "channels": [{"id": c, "name": n, "kind": k} for c, (n, k) in sorted(self.custom.items())],
                    "layers": self.layers}
        if self.tile is None:       # the tiles of a UDIM set are merged into one manifest (udim.py)
            with open(os.path.join(self.outdir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=1)
        return manifest

    def _add_black_base(self):
        """What Substance has where no layer covers a texel (UNCOVERED), as a
        plain fill layer at the bottom. The base colour is over black there (a
        test project's eyes: the Blush glow sits on an island with nothing under
        it), and so is emission: without it a glow with a soft mask had hard
        edges at full strength, since PawPaint shows the plain colour of partly
        covered texels. Costs no video memory: it has values, not images."""
        if not self._stack[0]:
            return
        have = self._set_channels()
        values = {}
        a = self.cache_albedo_alpha
        if self.black_base is not None:
            # one tile of a UDIM set: decided for the whole set, so that every tile has the same layers
            black = self.black_base
            others = [c for c in have if c not in ("albedo", "normal", "height", "displacement")]
        else:
            black = False
            if a is not None:
                inside = self.coverage() > 0.5
                n_in = int(inside.sum())
                black = n_in > 0 and int((inside & (a < 0.99)).sum()) > BLACK_BASE_MIN_SHARE * n_in
            others = [c for c, share in self.uncovered_share.items()
                      if share > UNCOVERED_MIN_SHARE and c not in ("albedo", "normal", "height", "displacement")]
            # a channel the set has and nothing is painted on isn't stored at all
            others += [c for c in ("roughness", "metallic") if c in have and self.result_arrays
                       and c not in self.result_arrays and c not in others]
        if black:
            values["albedo"] = {"value": [0.0, 0.0, 0.0], "opacity": 1.0}
        for cid in sorted(set(others)):
            v = self.uncovered.get(cid, 0.0)
            values[cid] = {"value": [v] * 3 if cid in self.rgb_ids else v, "opacity": 1.0}
        if not values:
            return
        pos = 0
        while pos < len(self.layers) and (self.layers[pos].get("spp") or {}).get("role") == "baked_normal":
            pos += 1
        for sp in self.layers:
            if sp.get("parent", 0) > pos:
                sp["parent"] += 1
        spec = {"name": "Black base (as in Substance)" if black else "Substance defaults (nothing painted)",
                "type": "Fill", "visible": True, "opacity": 1.0, "blendMode": "Normal",
                "spp": {"uid": None, "tag": "#sppbase", "role": "black_base",
                        "fill": {c: dict(e) for c, e in values.items() if not self._map_only(c)}, "mapChannels": []}}
        solid = {c: e["value"] for c, e in values.items() if self._map_only(c)}
        if solid:
            spec["channels"] = {c: self._solid(v, "base_%s" % c) for c, v in sorted(solid.items())}
            spec["spp"].update(solid=solid, mapChannels=sorted(solid))
            for c in solid:
                if c in self.custom_kinds:
                    self._custom(c, self.custom_kinds[c])
        self.layers.insert(pos, spec)
        self._stack[0].insert(0, {"mask": None, "op": 1.0, "disabled": set(), "mode": "Normal", "spec": spec,
                                  "tag": "000_base", "exact": True,
                                  "content": {"kind": "fill", "values": values, "maps": {}, "alpha": None}})
        if black:
            self._warn("some areas have no fully opaque layer; Substance shows them over black, so a "
                       "'Black base (as in Substance)' layer was added at the bottom")

    # -- fitting to Substance's own result --------------------------------------
    def _normal_where_nothing_below(self, nodes, below=False):
        """PawPaint blends a Multiply/Screen/... layer against an empty
        background as if it were black; Substance shows it as is. A blend layer
        or folder with nothing under it becomes Normal. A folder set to
        Passthrough blends with what is under the folder too (`below`); any
        other folder starts empty (measured: a Multiply layer alone in a new
        folder covers what is under the folder)."""
        seen = below
        for n in nodes:
            if "children" in n:
                self._normal_where_nothing_below(n["children"], seen and n.get("pass", False)
                                                 and float(n.get("op", 1.0)) >= 0.999)
            has = "children" in n or bool(n.get("content"))
            if has and not seen and n.get("mode", "Normal") != "Normal":
                n["mode"] = "Normal"
                n["spec"]["blendMode"] = "Normal"
                self._warn("'%s' blends with nothing beneath it; imported as Normal so it shows like in "
                           "Substance" % n["spec"].get("name"))
            # a hidden layer is nothing to blend with
            seen = seen or (has and float(n.get("op", 1.0)) > 0)

    def _channels_where_nothing_below(self, nodes, below=()):
        """The same for each other channel: the lowest layer that has roughness
        (AO, a user channel ...) at all must not blend it with what isn't there."""
        def carries(n, cid):
            if cid in (n.get("disabled") or ()):
                return False
            if "children" in n:
                return any(carries(k, cid) for k in n["children"])
            c = n.get("content") or {}
            return any(cid in (c.get(k) or {}) for k in ("values", "maps", "channels"))
        under = [set(below)]                # the channels something visible under node k has
        cids = self._set_channels() - {"albedo", "normal", "height", "displacement"}
        for n in nodes:
            under.append(under[-1] | set(
                c for c in cids if carries(n, c)
                and ((n.get("chan") or {}).get(c) or (None, float(n.get("op", 1.0))))[1] > 0))
        for cid in cids - set(below):
            for n in nodes:
                own = (n.get("chan") or {}).get(cid)
                op = own[1] if own else float(n.get("op", 1.0))
                if op <= 0 or not carries(n, cid):
                    continue
                if (own[0] if own else n.get("mode", "Normal")) != "Normal":
                    n.setdefault("chan", {})[cid] = ("Normal", op)
                    shown = (n["spec"].get("channelOverrides") or {}).get(cid) or {"opacity": n["spec"].get("opacity", 1.0)}
                    n["spec"].setdefault("channelOverrides", {})[cid] = {"blendMode": "Normal", "opacity": shown["opacity"]}
                break
        for k, n in enumerate(nodes):
            if "children" in n:
                through = n.get("pass", False) and float(n.get("op", 1.0)) >= 0.999
                self._channels_where_nothing_below(n["children"], under[k] if through else ())

    def _fit_masks(self):
        from . import refine
        self.log("    fitting masks to Substance's result...")
        try:
            new, baked, resid, st = refine.fit(self, self.cache_albedo, self.coverage(), self.log)
        except MemoryError:
            raise
        except Exception as e:
            # The correction is an improvement on top of a texture set that is
            # already converted. If it fails, the set must not be lost with it
            # (it used to be: no layers and no result layer at all).
            import traceback
            self.log("    the masks could not be fitted (%s); the layers stay as rebuilt from the project" % e)
            detail = getattr(self.log, "detail", None)
            if detail:
                detail(traceback.format_exc())
            self._context = ""
            self._warn("the layers could not be corrected against Substance's result (%s). They are imported "
                       "as rebuilt from the project; the 'Substance Result' layer still shows Substance's "
                       "picture. Please report this with log.txt" % e)
            return
        n = max(st["texels"], 1)
        self.fit_stats = st
        self.log("    masks fitted: layers match Substance on %.2f%% of texels (was %.2f%%), %.2f%% need the "
                 "detail fix" % (100 - 100.0 * st["mismatch_after"] / n, 100 - 100.0 * st["mismatch_before"] / n,
                                 100.0 * st["fixed"] / n))
        if st.get("baked"):
            self._warn("textured in Substance, so its exact texture was baked into the layer: %s"
                       % ", ".join(st["baked"]))

        def walk(nodes):
            for nd in nodes:
                if "children" in nd:
                    nd["mask"] = None
                    nd["spec"].pop("masks", None)
                    walk(nd["children"])
                    continue
                m = new.get(id(nd))
                spec = nd.get("spec")
                if m is None or spec is None:
                    continue
                op = (st.get("opacity") or {}).get(id(nd))
                if op is not None:
                    self._set_opacity(nd, op)
                c = nd.get("content") or {}
                tex = baked.get(id(nd))
                if tex is not None:
                    # its content isn't a flat colour in Substance: use the exact texture
                    if c.get("kind") == "fill":
                        c.setdefault("maps", {})["albedo"] = tex
                        (c.get("values") or {}).pop("albedo", None)
                        spec.setdefault("channels", {})["albedo"] = self._write_rgb(tex, "tex_%s_albedo" % nd["tag"])
                        spec["spp"].get("fill", {}).pop("albedo", None)
                        spec["spp"]["mapChannels"] = sorted(set(spec["spp"].get("mapChannels") or []) | {"albedo"})
                    elif c.get("kind") == "paint" and "albedo" in (c.get("channels") or {}):
                        a = c["channels"]["albedo"][1]
                        c["channels"]["albedo"] = (tex, a)
                        spec.setdefault("channels", {})["albedo"] = self._write_rgb(tex, "tex_%s_albedo" % nd["tag"], a)
                est = (st.get("estimated") or {}).get(id(nd))
                if est is not None and tex is None and c.get("kind") == "fill":
                    # its material couldn't be rebuilt: use the colour Substance shows
                    e = {"value": [float(x) for x in est[:3]], "opacity": 1.0}
                    c.setdefault("values", {})["albedo"] = e
                    spec["spp"].setdefault("fill", {})["albedo"] = dict(e)
                if c.get("kind") == "fill":
                    c["alpha"] = None              # baked into the mask
                    for e in (c.get("values") or {}).values():
                        e["opacity"] = 1.0         # PawPaint has no per-source opacity
                if int(m.min()) >= 255:
                    nd["mask"] = None
                    spec.pop("masks", None)
                    continue
                nd["mask"] = _u8(m)
                path = self._write_gray(m, "fit_%s" % nd["tag"])
                spec["masks"] = [{"path": path, "name": "Mask (fitted to Substance)"}]
        walk(self._stack[0])
        self._apply_scalar_fits(refine.fit_scalars(
            self, new, self.coverage(),
            {c: self.result_arrays[c] for c in ("roughness", "metallic") if c in self.result_arrays}))
        self._dissolve_passthrough_folders()
        for cid in sorted(self.colour_ids - {"albedo", "specular"}):
            if cid in self.result_arrays:
                self._glow_coverage(cid)
        fix = {}
        resid = self._check_picture(resid, st)
        if resid is not None:
            fix["albedo"] = (resid[..., :3], resid[..., 3])
        fix.update(self._channel_fixes())
        if fix:
            channels, content, over = {}, {}, {}
            for cid, (v, a) in fix.items():
                if cid in ("height", "displacement"):
                    # Height replaces what is below wherever it isn't exactly
                    # flat (PawPaint ignores a layer's coverage for height), so
                    # it needs no alpha and can keep 16 bits: an 8-bit height
                    # shows as fine steps once PawPaint lights it.
                    channels[cid] = self._write_gray(v, "detail_fix_%s" % cid, bits=16)
                    over[cid] = {"blendMode": "Replace", "opacity": 1.0}
                else:
                    rgbv = v if v.ndim == 3 else np.repeat(_u8(v)[..., None], 3, -1)
                    channels[cid] = self._write_rgb(rgbv, "detail_fix_%s" % cid, a)
                    if cid in self.custom_kinds:
                        self._custom(cid, self.custom_kinds[cid])
                content[cid] = (_u8(v), a)
            spec = {"type": "Paint", "name": "Detail fix (from Substance)", "visible": True,
                    "opacity": 1.0, "blendMode": "Normal", "channels": channels,
                    "spp": {"tag": "#sppfix", "role": "detail_fix"}}
            if over:
                spec["channelOverrides"] = over
            self.layers.append(spec)
            self._stack[0].append({"mask": None, "op": 1.0, "mode": "Normal", "disabled": set(),
                                   "content": {"kind": "paint", "channels": content}})
            parts = []
            for cid, (v, a) in fix.items():
                parts.append("%s %.2f%%" % (cid, 100.0 * float((a > 0).mean())))
            self._warn("texels the layers can't reproduce (procedural textures, filters, blend modes PawPaint "
                       "doesn't have) are in the 'Detail fix (from Substance)' layer: %s" % ", ".join(parts))

    def _set_opacity(self, nd, op):
        """Another opacity for a layer's base colour (refine.mixing_shares). The other channels keep theirs: single
        values are mixed the same way in Substance and in PawPaint."""
        from .refine import channel_op
        spec, c = nd["spec"], nd.get("content") or {}
        for cid in sorted(set().union(*(c.get(k) or {} for k in ("values", "maps", "channels"))) - {"albedo"}):
            if cid not in (nd.get("chan") or {}) and cid not in (nd.get("disabled") or ()):
                mode, was = channel_op(nd, cid)
                nd.setdefault("chan", {})[cid] = (mode, was)
                spec.setdefault("channelOverrides", {}).setdefault(cid, {"blendMode": mode, "opacity": was})
        nd["op"] = spec["opacity"] = op

    def _check_picture(self, resid, st):
        """The fit works on the layers as one flat list. PawPaint composites a
        folder on its own first, which can give another picture where a blend
        layer sits in a folder that could not be dissolved. So the layers are
        composited once more the way PawPaint does it, and what is still off goes
        to the detail fix."""
        comp = self.composite("albedo")
        if comp is None:
            return resid
        ref = self.cache_albedo.astype(np.float32) / 255.0
        off = np.abs(comp - ref).max(-1)
        edge = st.get("edge")
        bad = (self.coverage() > 0.5) & ((off > refine_tol(3)) | ((off > refine_tol(1)) & ~edge if edge is not None
                                                                  else off > refine_tol(1)))
        if resid is not None:
            bad &= resid[..., 3] < 255
        n = int(bad.sum())
        if n <= 16:
            return resid
        if resid is None:
            resid = np.zeros((self.res, self.res, 4), np.uint8)
        grown = (_dilate(bad.astype(np.uint8), 1) > 0) & (resid[..., 3] < 255)
        resid[grown, :3] = self.cache_albedo[grown]
        resid[grown, 3] = 255
        st["fixed"] += n
        return resid

    def _glow_coverage(self, cid):
        """Soft edges of emission (and other extra colour channels). Substance
        fades them as linear light, PawPaint on the stored values, where the
        same mask falls off much faster: a glow came out thin and hard. The
        base colour's masks are fitted to the result anyway; here each layer
        gets the coverage that gives the same picture. A fill has one mask for
        all its channels, so only fills that are nothing but glow change; a
        painted layer has its coverage per channel."""
        under = np.zeros((self.res, self.res, 3), np.float32)          # linear light, bottom to top

        def walk(nodes, folder_op):
            for nd in nodes:
                own = (nd.get("chan") or {}).get(cid) or (nd.get("mode", "Normal"), float(nd.get("op", 1.0)))
                if cid in (nd.get("disabled") or ()):
                    continue
                if "children" in nd:
                    walk(nd["children"], folder_op * own[1])
                    continue
                c, op = nd.get("content") or {}, own[1] * folder_op
                paint = c.get("kind") == "paint"
                if paint and cid in (c.get("channels") or {}):
                    v, a = c["channels"][cid]
                    v, a = _f(v), _f(a)
                elif not paint and cid in (c.get("maps") or {}):
                    v, a = _f(c["maps"][cid]), 1.0
                elif not paint and cid in (c.get("values") or {}):
                    v, a = np.asarray(c["values"][cid]["value"], np.float32), 1.0
                else:
                    continue
                m = nd.get("mask")
                k = np.broadcast_to(np.float32(op) * a * (1.0 if m is None else _f(m)), under.shape[:2])
                vl = P._srgb_to_linear(v)
                now = under + (vl - under) * k[..., None]
                soft = (k > 0.004) & (k < 0.996)
                others = set(c.get("values") or {}) | set(c.get("maps") or {})
                if own[0] == "Normal" and op > 0.01 and soft.any() and nd.get("spec") is not None and (
                        paint or (m is not None and not others - {cid} - set(nd.get("disabled") or ()))):
                    # the coverage k2 with under + (v - under) k2 = the wanted colour, on stored values
                    base, want = P._linear_to_srgb(under), P._linear_to_srgb(now)
                    d = np.broadcast_to(v, base.shape) - base
                    k2 = ((want - base) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-6)
                    k2 = np.where(soft & ((d * d).sum(-1) > 1e-4), np.clip(k2, 0, 1), k)
                    if paint:
                        rest = np.float32(op) * (1.0 if m is None else _f(m))
                        a2 = np.where(rest > 1e-3, np.clip(k2 / np.maximum(rest, 1e-3), 0, 1), a)
                        c["channels"][cid] = (c["channels"][cid][0], _u8(a2))
                        rgb = c["channels"][cid][0]
                        rgb = rgb if rgb.ndim == 3 else np.repeat(rgb[..., None], 3, -1)
                        nd["spec"]["channels"][cid] = self._write_rgb(rgb, "glow_%s_%s" % (nd.get("tag"), cid), a2)
                    else:
                        nd["mask"] = _u8(np.clip(k2 / op, 0, 1))
                        nd["spec"]["masks"] = [{"path": self._write_gray(nd["mask"], "glow_%s" % nd.get("tag")),
                                                "name": "Mask (from Substance)"}]
                under[...] = now
        walk(self._stack[0], 1.0)

    def _apply_scalar_fits(self, fits):
        """Set roughness/metallic of layers to what Substance shows where they're on top."""
        if not fits:
            return

        def walk(nodes):
            for nd in nodes:
                if "children" in nd:
                    walk(nd["children"])
                    continue
                f = fits.get(id(nd))
                if not f:
                    continue
                c, spec = nd.get("content") or {}, nd["spec"]
                for cid, v in f.items():
                    if c.get("kind") == "fill":
                        if np.isscalar(v) or np.ndim(v) == 0:
                            e = {"value": float(v), "opacity": 1.0}
                            c.setdefault("values", {})[cid] = e
                            (c.get("maps") or {}).pop(cid, None)
                            spec["spp"].setdefault("fill", {})[cid] = dict(e)
                            if cid in (spec.get("channels") or {}):
                                spec["channels"].pop(cid)
                                spec["spp"]["mapChannels"] = sorted(set(spec["spp"].get("mapChannels") or []) - {cid})
                        else:
                            c.setdefault("maps", {})[cid] = _u8(v)
                            (c.get("values") or {}).pop(cid, None)
                            spec["spp"].get("fill", {}).pop(cid, None)
                            spec.setdefault("channels", {})[cid] = self._write_gray(v, "tex_%s_%s" % (nd["tag"], cid))
                            spec["spp"]["mapChannels"] = sorted(set(spec["spp"].get("mapChannels") or []) | {cid})
                    elif c.get("kind") == "paint" and cid in (c.get("channels") or {}):
                        a = c["channels"][cid][1]
                        vv = np.full(a.shape, float(v), np.float32) if np.ndim(v) == 0 else v
                        c["channels"][cid] = (_u8(vv), a)
                        spec.setdefault("channels", {})[cid] = self._write_rgb(
                            np.repeat(_u8(vv)[..., None], 3, -1), "tex_%s_%s" % (nd["tag"], cid), a)
        walk(self._stack[0])

    def _channel_fixes(self):
        """Roughness, metallic, height and normal: where the fitted layers
        don't give Substance's value, the detail fix layer holds it (per
        channel, so it never hides another channel)."""
        out = {}
        cov = self.coverage() > 0.5
        cids = [c for c in ("roughness", "metallic", "height") if c in self.result_arrays]
        cids += sorted(c for c in self.result_arrays if c not in cids + ["normal", "normal_layers", "albedo"])
        for cid in cids:
            target = self.result_arrays[cid]
            comp = self.composite(cid)
            signed = cid in ("height", "displacement")
            if comp is None:
                if cid not in ("roughness", "metallic", "height") and float(np.abs(target[cov]).max(initial=0)) < 0.5 / 255:
                    continue                    # an empty channel
                comp = np.full(target.shape, 0.5 if signed else 0.0, np.float32)
            # Height is lit from its slope, so the edge of a corrected patch
            # shows as a ridge as high as the tolerance: 8/255 gave 'random
            # bumps' around every patch (reported on a project with embossed
            # lines). It gets a tolerance PawPaint's lighting can't show.
            tol = HEIGHT_FIX_TOL if signed else 8.0 / 255.0
            off = np.abs(comp - target)
            bad = cov & ((off.max(-1) if off.ndim == 3 else off) > tol)
            if int(bad.sum()) > (0 if cid in ("roughness", "metallic", "height") else 16):
                bad = _dilate(bad.astype(np.uint8), 1) > 0
                v = np.where(bad[..., None] if target.ndim == 3 else bad, target, 0.5 if signed else 0.0).astype(np.float32)
                if signed:
                    # Replace only acts where the value isn't exactly flat
                    v = np.where(bad, never_flat(v), np.float32(0.5))
                out[cid] = (v, (bad * 255).astype(np.uint8))
        target = self.result_arrays.get("normal")
        detail = self.result_arrays.get("normal_layers")
        if target is not None and detail is not None:
            comp = self.composite("normal")
            has_detail = np.abs(detail - np.array(FLAT_NORMAL, np.float32)).max(-1) > 0.02
            differs = has_detail if comp is None else (has_detail | (np.abs(comp - detail).max(-1) > 0.03))
            bad = cov & differs
            if bad.any():
                bad = _dilate(bad.astype(np.uint8), 1) > 0
                out["normal"] = (np.where(bad[..., None], target, np.array(FLAT_NORMAL, np.float32)).astype(np.float32),
                                 (bad * 255).astype(np.uint8))
        return out

    def _dissolve_passthrough_folders(self):
        """Substance folders usually pass through: a blend layer inside one
        blends with everything beneath the folder. PawPaint folders composite
        their children on their own first, so a Multiply/Overlay/... layer in a
        folder would only blend with that folder's other layers. Such folders
        are dissolved (their layers move up a level, in order), which is what
        pass-through means. Folder masks are already baked into the layers."""
        def has_blend(nodes):
            return any(has_blend(n["children"]) if "children" in n else
                       (n.get("mode", "Normal") != "Normal" and n.get("content")) for n in nodes)

        index = {id(sp): i for i, sp in enumerate(self.layers)}
        parent_of = {id(sp): (self.layers[sp["parent"] - 1] if sp.get("parent") else None) for sp in self.layers}
        gone = set()

        def mute(nodes, off):
            for k in nodes:
                k["disabled"] = set(k.get("disabled") or ()) | off
                for c in off:
                    (k.get("chan") or {}).pop(c, None)
                sp = k.get("spec")
                if sp is not None:
                    info = sp.setdefault("spp", {})
                    info["disabledChannels"] = sorted(set(info.get("disabledChannels") or ()) | off)
                    ovr = sp.get("channelOverrides")
                    if ovr:
                        for c in off:
                            ovr.pop(c, None)
                        if not ovr:
                            sp.pop("channelOverrides", None)
                if "children" in k:
                    mute(k["children"], off)

        def walk(nodes, parent_spec):
            out = []
            for n in nodes:
                if "children" not in n:
                    out.append(n)
                    continue
                spec = n.get("spec")
                dissolve = (spec is not None and n.get("mode", "Normal") == "Normal"
                            and float(n.get("op", 1.0)) >= 0.999 and has_blend(n["children"]))
                kids = walk(n["children"], parent_spec if dissolve else spec)
                if dissolve:
                    gone.add(id(spec))
                    # the folder goes, so what it switched off for everything in
                    # it (a channel at 0 %, or 'Disable') is switched off in each
                    # of its layers instead
                    off = set(n.get("disabled") or ()) | set(c for c, (_, o) in (n.get("chan") or {}).items() if o <= 0)
                    if off:
                        mute(kids, off)
                    for k in kids:
                        if k.get("spec") is not None and parent_of.get(id(k["spec"])) is spec:
                            parent_of[id(k["spec"])] = parent_spec
                    out.extend(kids)
                else:
                    n["children"] = kids
                    out.append(n)
            return out

        self._stack[0][:] = walk(self._stack[0], None)
        if not gone:
            return
        names = [sp.get("name") for sp in self.layers if id(sp) in gone]
        keep = [sp for sp in self.layers if id(sp) not in gone]
        pos = {id(sp): i + 1 for i, sp in enumerate(keep)}
        for sp in keep:
            par = parent_of.get(id(sp))
            while par is not None and id(par) in gone:
                par = parent_of.get(id(par))
            if par is None:
                sp.pop("parent", None)
            else:
                sp["parent"] = pos[id(par)]
        self.layers[:] = keep
        self._warn("folders with blend layers inside were dissolved so the blends work like in Substance "
                   "(pass-through): %s" % ", ".join(str(x) for x in names))

    # -- compositing (validation + fallback result) -----------------------------
    def composite(self, cid, nodes=None, with_alpha=False, linear=False):
        """Render the rebuilt stack's `cid` channel (PawPaint space, float 0..1),
        or None if no layer touches it. `nodes`: these layers only. `linear`:
        mix colours as linear light, as Substance does (PawPaint mixes the
        stored values)."""
        linear = linear and cid in self.colour_ids
        res = self.res
        rgb = cid in self.rgb_ids
        touched = [False]

        def content_of(n):
            c = n.get("content")
            if not c or cid in n.get("disabled", ()):
                return None
            if c["kind"] == "paint":
                if cid not in c["channels"]:
                    return None
                v, a = c["channels"][cid]
                return (P._srgb_to_linear(_f(v)) if linear else _f(v)), _f(a)
            alpha = c.get("alpha")
            if cid in c["maps"]:
                v = _f(c["maps"][cid])
                v = P._srgb_to_linear(v) if linear else v
                return v, (alpha if alpha is not None else np.ones((res, res), np.float32))
            e = c["values"].get(cid)
            if e is None:
                return None
            v = np.asarray(e["value"], np.float32)
            v = P._srgb_to_linear(v) if linear else v
            v = np.broadcast_to(v, (res, res, 3) if rgb else (res, res))
            a = np.full((res, res), e["opacity"], np.float32)
            return v, (a * alpha if alpha is not None else a)

        signed = cid in ("height", "displacement")

        def blend_of(n):
            """(blend, opacity) of node n for this channel."""
            own = (n.get("chan") or {}).get(cid)
            return own if own is not None else (n.get("mode", "Normal"), n["op"])

        def render(nodes):
            if signed:
                # PawPaint: h = clamp(acc + (content - 0.5) * opacity * mask)
                h = np.full((res, res), 0.5, np.float32)
                for n in nodes:
                    if "children" in n:
                        if cid in (n.get("disabled") or ()):
                            continue
                        c = render(n["children"])
                        a = np.ones((res, res), np.float32)
                    else:
                        r = content_of(n)
                        if r is None:
                            continue
                        c, a = r
                        touched[0] = True
                    k = a * blend_of(n)[1]
                    if n["mask"] is not None:
                        k = k * _f(n["mask"])
                    h = np.clip(h + (c - 0.5) * k, 0, 1)
                return h
            col = np.zeros((res, res, 3) if rgb else (res, res), np.float32)
            al = np.zeros((res, res), np.float32)
            for n in nodes:
                if "children" in n:
                    if cid in (n.get("disabled") or ()):
                        continue
                    c, a = render(n["children"])
                else:
                    r = content_of(n)
                    if r is None:
                        continue
                    c, a = r
                    touched[0] = True
                mode, op_c = blend_of(n)
                k = a * op_c
                if n["mask"] is not None:
                    k = k * _f(n["mask"])
                # PawPaint's merge (layer_merge.frag), on stored values
                b = _blend_pixels(mode, col, c) if cid != "normal" else c
                a_out = k + al * (1 - k)
                safe = np.maximum(a_out, 1e-12)
                if rgb:
                    nc = (b * k[..., None] + col * (al * (1 - k))[..., None]) / safe[..., None]
                    col = np.where((a_out > 0)[..., None], nc, col)
                else:
                    nc = (b * k + col * al * (1 - k)) / safe
                    col = np.where(a_out > 0, nc, col)
                al = a_out
            return col, al

        out = render(self._stack[0] if nodes is None else nodes)
        if not touched[0]:
            return None
        if linear:
            out = P._linear_to_srgb(out[0]), out[1]
        if with_alpha:
            return (out, np.ones((res, res), np.float32)) if signed else out
        return out if signed else out[0]

    def composite_albedo(self):
        c = self.composite("albedo")
        return c if c is not None else np.zeros((self.res, self.res, 3), np.float32)

    def _composite_cache(self):
        """Fallback 'cache' made from our own composites, keyed by channel flag."""
        out = {}
        for flag, (cid, _, _) in self.chan_map.items():
            c = self.composite(cid)
            if c is None:
                continue
            if cid == "normal":
                c = np.where(np.linalg.norm(c, axis=-1, keepdims=True) < 1e-6, np.array(FLAT_NORMAL, np.float32), c)
            out[flag] = c if c.ndim == 3 else c[..., None]
        return out
