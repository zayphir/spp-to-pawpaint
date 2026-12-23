"""UDIM (UV tiles): one texture set, several tiles.

A texture set with UV tiles is converted one tile at a time by the same
MaterialConverter as every other texture set (layers.py, `tile=`), which
writes that tile's images ('maps/result_albedo.1002.png'). This module then
joins the tiles into ONE layer stack, the way PawPaint wants it:

    painted layers   one image per channel and tile: `channels` holds tile
                     1001's, `tiles` the others ({"1002": {"albedo": path}})
    fill layers      one value for the whole layer, like in Substance. An
                     image mask or image on a fill layer repeats on every
                     tile in PawPaint, so a mask that differs between tiles
                     becomes one mask per tile, each marked with its tile
                     (`tile`, `u`, `v`); the plugin pins it there. Several
                     pinned masks joined with 'Max' are their union.
    a fill whose values differ between tiles (a colour estimated per tile,
                     a texture fitted per tile) becomes a painted layer.

A layer is the same layer on every tile: they are matched by the tag the
converter gives each one (`spp.tag`, from its place in Substance's stack).
"""

import gc
import json
import os

import numpy as np
from PIL import Image

from . import sppfile as S
from .layers import BLACK_BASE_MIN_SHARE, BUILTIN_CHANNELS, CUSTOM_KINDS, PNG_LEVEL, MaterialConverter

MAX_MASKS = 16              # PawPaint's limit of masks on one layer
VALUE_TOL = 1.5 / 255.0     # fill values closer than this on every tile are one value
WHITE = "maps/white.png"    # 'no mask on this tile' next to tiles that have one
WHITE_SIZE = 64
SOLID_SIZE = 8              # PawPaint scales a painted layer's image to the tile
SIGNED = ("height", "displacement")


def _tag(spec):
    return (spec.get("spp") or {}).get("tag") or "name:%s" % spec.get("name")


def _same_value(a, b):
    a = a if isinstance(a, (list, tuple)) else [a]
    b = b if isinstance(b, (list, tuple)) else [b]
    try:
        return len(a) == len(b) and all(abs(float(x) - float(y)) <= VALUE_TOL for x, y in zip(a, b))
    except (TypeError, ValueError):
        return a == b


class Merger:
    """Joins the layer lists of the tiles of one texture set.

    tiles    [{'number', 'u', 'v'}] in order
    per      {tile number: [layer specs, bottom first]} as MaterialConverter made them
    info     {image path: (digest, kind)} from MaterialConverter.file_info
    """

    def __init__(self, tiles, per, info, outdir, warn):
        self.tiles = list(tiles)
        self.numbers = [t["number"] for t in self.tiles]
        self.uv = {t["number"]: (int(t["u"]), int(t["v"])) for t in self.tiles}
        self.per = per
        self.info = dict(info)
        self.outdir = outdir
        self.warn = warn
        self.used = set()

    # -- files ------------------------------------------------------------------
    def _abs(self, rel):
        return os.path.join(self.outdir, *rel.split("/"))

    def _digest(self, rel):
        return (self.info.get(rel) or (rel, None))[0]

    def _kind(self, rel):
        return (self.info.get(rel) or (None, None))[1]

    def _write(self, rel, arr, digest):
        os.makedirs(os.path.dirname(self._abs(rel)), exist_ok=True)
        Image.fromarray(np.ascontiguousarray(arr)).save(self._abs(rel), compress_level=PNG_LEVEL)
        self.info[rel] = (digest, None)
        return rel

    def _white(self):
        if WHITE not in self.info:
            self._write(WHITE, np.full((WHITE_SIZE, WHITE_SIZE), 255, np.uint8), "white")
        return WHITE

    def _solid(self, value, opacity, cid, rel):
        """A fill layer's value as a small image for a painted layer."""
        n = SOLID_SIZE
        if cid in SIGNED:
            v = float(value[0] if isinstance(value, (list, tuple)) else value)
            return self._write(rel, np.full((n, n), int(round(min(max(v, 0.0), 1.0) * 65535)), np.uint16),
                               "solid %r" % (value,))
        rgb = list(value[:3]) if isinstance(value, (list, tuple)) else [value] * 3
        px = [int(round(min(max(float(x), 0.0), 1.0) * 255)) for x in rgb]
        px.append(int(round(min(max(float(opacity), 0.0), 1.0) * 255)))
        return self._write(rel, np.tile(np.array(px, np.uint8), (n, n, 1)), "solid %r %r" % (value, opacity))

    def _load_mask(self, rel):
        return np.asarray(Image.open(self._abs(rel)).convert("L"), np.float32) / 255.0

    def _one_mask(self, spec):
        """A layer's masks on one tile as ONE image (a tile gets one pinned
        mask). The list is top first; the bottom one is used as it is and the
        ones above join it by their own mode."""
        masks = [m for m in spec.get("masks") or [] if m and m.get("path")]
        if len(masks) <= 1:
            return masks[0] if masks else None
        acc = self._load_mask(masks[-1]["path"])
        for m in reversed(masks[:-1]):
            img = self._load_mask(m["path"])
            if img.shape != acc.shape:
                img = np.asarray(Image.fromarray(img, "F").resize(acc.shape[::-1], Image.BILINEAR))
            acc = acc * img if m.get("blendMode") == "Multiply" else np.maximum(acc, img)
        arr = (np.clip(acc, 0, 1) * 255 + 0.5).astype(np.uint8)
        base, ext = os.path.splitext(masks[-1]["path"])
        rel = self._write(base + "_joined" + ext, arr, "joined " + " ".join(self._digest(m["path"]) for m in masks))
        lo, hi = int(arr.min()), int(arr.max())
        self.info[rel] = (self.info[rel][0], "zero" if hi == 0 else "full" if lo == 255 else None)
        return {"path": rel, "name": masks[-1].get("name") or "Mask"}

    def _mask_state(self, spec):
        """('W', None): no mask on this tile; ('Z', path): masked out
        everywhere; ('M', entry): an image mask."""
        if spec is None:
            return "Z", None
        m = self._one_mask(spec)
        if m is None:
            return "W", None
        kind = self._kind(m["path"])
        if kind == "zero":
            return "Z", m
        if kind == "full":
            return "W", None
        return "M", m

    # -- one layer --------------------------------------------------------------
    def _paint_images(self, spec):
        """A painted layer's images on one tile, without the empty ones
        (nothing painted on this tile: alpha 0 everywhere, or a flat height)."""
        out = {}
        for cid, rel in (spec.get("channels") or {}).items():
            if self._kind(rel) in ("clear", "flat"):
                continue
            out[cid] = rel
        return out

    def _fill_images(self, spec, number):
        """A fill layer's content on one tile as images for a painted layer."""
        out = dict(spec.get("channels") or {})
        tag = _tag(spec).lstrip("#").replace(":", "_")
        for cid, e in ((spec.get("spp") or {}).get("fill") or {}).items():
            if cid not in out and isinstance(e, dict) and e.get("value") is not None:
                out[cid] = self._solid(e["value"], e.get("opacity", 1.0), cid,
                                       "maps/tilefill_%s_%s.%d.png" % (tag, cid, number))
        return out

    def _fills_agree(self, a, b):
        fa, fb = (a.get("spp") or {}).get("fill") or {}, (b.get("spp") or {}).get("fill") or {}
        if set(fa) != set(fb):
            return False
        for cid in fa:
            if not _same_value(fa[cid].get("value"), fb[cid].get("value")):
                return False
            if abs(float(fa[cid].get("opacity", 1.0)) - float(fb[cid].get("opacity", 1.0))) > 0.01:
                return False
        ca, cb = a.get("channels") or {}, b.get("channels") or {}
        return set(ca) == set(cb) and all(self._digest(ca[c]) == self._digest(cb[c]) for c in ca)

    def _pinned(self, number, entry, white=False):
        u, v = self.uv[number]
        if white:
            return {"path": self._white(), "name": "Mask %d (whole tile)" % number, "blendMode": "Max",
                    "tile": number, "u": u, "v": v, "size": WHITE_SIZE}
        name = entry.get("name") or "Mask"
        label = name[name.index("("):] if "(" in name else ""
        return {"path": entry["path"], "name": ("Mask %d %s" % (number, label)).strip(), "blendMode": "Max",
                "tile": number, "u": u, "v": v}

    def _masks(self, relevant, state):
        """The merged layer's masks for the tiles it can show on."""
        st = [state[n] for n in relevant]
        if not st or all(k == "W" for k, _ in st):
            return []
        if all(m is not None for _, m in st) and len({self._digest(m["path"]) for _, m in st}) == 1:
            return [dict(st[0][1])]          # the same mask on every tile: PawPaint repeats it by itself
        out = []
        for n in relevant:
            kind, m = state[n]
            if kind == "M":
                out.append(self._pinned(n, m))
            elif kind == "W":
                out.append(self._pinned(n, None, white=True))
        return out

    def _bake(self, images, state, relevant):
        """Put each tile's mask into that tile's images (more tiles need a
        mask than a layer can have masks)."""
        for n in relevant:
            kind, m = state[n]
            if kind != "M":
                continue
            mask = self._load_mask(m["path"])
            size = mask.shape[::-1]
            for cid, rel in list(images[n].items()):
                im = Image.open(self._abs(rel))
                base, ext = os.path.splitext(rel)
                new = base + "_masked" + ext
                if cid in SIGNED:
                    h = np.asarray(im)
                    h = h.astype(np.float32) / (65535.0 if h.dtype == np.uint16 else 255.0)
                    if h.ndim == 3:
                        h = h[..., 0]
                    if h.shape != mask.shape:
                        h = np.asarray(Image.fromarray(h, "F").resize(size, Image.BILINEAR))
                    arr = (np.clip(0.5 + (h - 0.5) * mask, 0, 1) * 65535 + 0.5).astype(np.uint16)
                else:
                    rgba = im.convert("RGBA")
                    if rgba.size != size:
                        rgba = rgba.resize(size, Image.NEAREST if max(rgba.size) <= SOLID_SIZE else Image.BILINEAR)
                    arr = np.array(rgba)
                    arr[..., 3] = (arr[..., 3].astype(np.float32) * mask + 0.5).astype(np.uint8)
                images[n][cid] = self._write(new, arr, "masked %s %s" % (self._digest(rel), self._digest(m["path"])))

    def _merge_layer(self, specs):
        present = [n for n in self.numbers if n in specs]
        state = {n: self._mask_state(specs.get(n)) for n in self.numbers}
        visible = [n for n in present if state[n][0] != "Z"]
        base = specs[(visible or present)[0]]
        out = {k: v for k, v in base.items() if k not in ("masks", "channels", "tiles", "parent", "spp")}
        out["spp"] = dict(base.get("spp") or {})
        over = {}
        for n in present:
            for cid, o in (specs[n].get("channelOverrides") or {}).items():
                over.setdefault(cid, o)
        if over:
            out["channelOverrides"] = over
        types = set(specs[n].get("type") for n in present)
        name = out.get("name") or "Layer"

        if types == {"Folder"}:
            masks = self._masks(self.numbers, state)
            if len(masks) > MAX_MASKS:
                gone = [m["tile"] for m in masks[MAX_MASKS:]]
                masks = masks[:MAX_MASKS]
                self.warn("folder '%s' needs a mask on more UV tiles than the %d masks a PawPaint layer can have; "
                          "it is hidden on UV tile%s %s" % (name, MAX_MASKS, "s" if len(gone) > 1 else "",
                                                           ", ".join(str(g) for g in gone)))
            if masks:
                out["masks"] = masks
            return out

        images = None
        if types == {"Fill"}:
            if all(self._fills_agree(base, specs[n]) for n in visible[1:]):
                masks = self._masks(self.numbers, state)
                if len(masks) <= MAX_MASKS:
                    if base.get("channels"):
                        out["channels"] = dict(base["channels"])
                    if masks:
                        out["masks"] = masks
                    return out
                self.warn("'%s' needs a mask on more UV tiles than the %d masks a PawPaint layer can have, so it "
                          "is a painted layer here (one image per tile, the mask in it) instead of a fill layer"
                          % (name, MAX_MASKS))
            elif out["spp"].get("role") != "baked_normal":      # the baked normal is a picture per tile by nature
                self.warn("'%s' is not the same on every UV tile (a colour or texture the converter takes from "
                          "Substance's result), so it is a painted layer here, one image per tile, instead of a "
                          "fill layer" % name)
        # painted from here on: one image per channel and tile
        images = {}
        for n in visible:
            imgs = self._fill_images(specs[n], n) if specs[n].get("type") == "Fill" else self._paint_images(specs[n])
            if imgs:
                images[n] = imgs
        out["type"] = "Paint"
        for key in ("fill", "solid", "mapChannels", "onlyChannels"):
            if key in out["spp"]:
                out["spp"].pop(key)
                out["spp"]["wasFill"] = True
        if any(specs[n].get("normalConvention") for n in present):
            out["normalConvention"] = next(specs[n]["normalConvention"] for n in present
                                           if specs[n].get("normalConvention"))
        relevant = [n for n in self.numbers if n in images]
        masks = self._masks(relevant, state)
        if len(masks) > MAX_MASKS:
            self._bake(images, state, relevant)
            masks = []
            if types != {"Fill"}:
                self.warn("'%s' needs a mask on more UV tiles than the %d masks a PawPaint layer can have; the "
                          "masks were put into its images" % (name, MAX_MASKS))
        out["channels"] = dict(images.get(1001) or {})
        rest = {str(n): dict(images[n]) for n in relevant if n != 1001}
        if rest:
            out["tiles"] = rest
        if masks:
            out["masks"] = masks
        return out

    # -- the stack --------------------------------------------------------------
    def merge(self):
        order = []
        for n in self.numbers:
            at = 0
            for spec in self.per.get(n) or []:
                tag = _tag(spec)
                if tag in order:
                    at = order.index(tag) + 1
                else:
                    order.insert(at, tag)
                    at += 1
        by = {tag: {} for tag in order}
        parent = {}
        for n in self.numbers:
            layers = self.per.get(n) or []
            for spec in layers:
                tag = _tag(spec)
                by[tag][n] = spec
                p = spec.get("parent")
                if p and tag not in parent and 0 < p <= len(layers):
                    parent[tag] = _tag(layers[p - 1])
        merged = []
        for tag in order:
            layer = self._merge_layer(by[tag])
            if tag in parent and parent[tag] in order:
                layer["parent"] = order.index(parent[tag]) + 1
            merged.append(layer)
        for layer in merged:
            paths = list((layer.get("channels") or {}).values())
            for t in (layer.get("tiles") or {}).values():
                paths.extend(t.values())
            paths.extend(m["path"] for m in layer.get("masks") or [])
            self.used.update(paths)
        # images no layer uses any more (empty tiles, masks that were joined, copies of one picture)
        for rel in self.info:
            if rel not in self.used and rel.startswith("maps/"):      # not the baked maps kept for reference
                try:
                    os.remove(self._abs(rel))
                except OSError:
                    pass
        return merged


class UdimConverter:
    """A texture set with UV tiles -> one PawPaint layer bundle. Same use as
    MaterialConverter: convert() writes manifest.json and returns it."""

    def __init__(self, project, geo, mat_doc, scene_index, res, outdir, log, pool=None,
                 engine="cpu", lossless=False):
        self.p, self.geo, self.doc, self.scene_index = project, geo, mat_doc, scene_index
        self.res, self.outdir, self.log, self.pool = res, outdir, log, pool
        self.engine, self.lossless = engine, lossless
        self.name = mat_doc.get("sceneMaterialName") or "Material"
        self.mapdir = os.path.join(outdir, "maps")
        os.makedirs(self.mapdir, exist_ok=True)
        self.tiles = S.uv_tiles(mat_doc)
        self.warnings = []
        self.baked_files = {}
        self.score = None

    def _warn(self, msg):
        full = "%s: %s" % (self.name, msg)
        if full not in self.warnings:
            self.warnings.append(full)

    def _tile(self, t):
        return MaterialConverter(self.p, self.geo, self.doc, self.scene_index, self.res, self.outdir, self.log,
                                 self.pool, engine=self.engine, lossless=self.lossless, tile=(t["u"], t["v"]))

    def convert(self, include_layers=True, include_flat=True, include_baked=True, exact=None, check=False):
        tiles = self.tiles
        self.log("  %d UV tiles: %s" % (len(tiles), ", ".join(str(t["number"]) for t in tiles)))
        # One black base for the whole set or none (see MaterialConverter._add_black_base):
        # decided on all tiles together, so that every tile is built from the same layers.
        black = False
        if include_layers and self.scene_index is not None:
            n_in = n_open = 0
            for t in tiles:
                mc = self._tile(t)
                a, b = mc.uncovered_counts()
                n_in, n_open = n_in + a, n_open + b
                del mc
            black = n_in > 0 and n_open > BLACK_BASE_MIN_SHARE * n_in
        per, info, notes, custom = {}, {}, {}, {}
        hit = total = 0
        for k, t in enumerate(tiles):
            self.log("  UV tile %d (%d of %d)" % (t["number"], k + 1, len(tiles)))
            mc = self._tile(t)
            mc.black_base = black
            man = mc.convert(include_layers=include_layers, include_flat=include_flat, include_baked=include_baked)
            if check and include_layers and mc.mb is not None and mc.cache_albedo is not None:
                try:
                    cov = mc.coverage() > 0.99
                    if cov.any():
                        ok = np.abs(mc.composite_albedo() - mc.cache_albedo.astype(np.float32) / 255.0).max(-1)[cov]
                        hit += int((ok < 10 / 255).sum())
                        total += int(cov.sum())
                except MemoryError:
                    pass
            per[t["number"]] = man["layers"]
            info.update(mc.file_info)
            for c in man.get("channels") or []:
                custom.setdefault(c["id"], c)
            for w in mc.warnings:
                notes.setdefault(w, []).append(t["number"])
            for usage in mc.baked_files:
                self.baked_files.setdefault(usage, "baked/%s.<tile>.png" % usage)
            if t.get("size") and t["size"] != self.res:
                self._warn("UV tile %d has its own size in Substance (%d); it is converted at the texture set's "
                           "size (%d)" % (t["number"], t["size"], self.res))
            del mc, man
            gc.collect()
        if total:
            self.score = hit / float(total)
        for w, where in notes.items():
            if len(where) == len(tiles):
                full = w
            else:
                full = "%s (UV tile%s %s)" % (w, "s" if len(where) > 1 else "", ", ".join(str(n) for n in where))
            if full not in self.warnings:
                self.warnings.append(full)
        merger = Merger(tiles, per, info, self.outdir, self._warn)
        layers = merger.merge()
        for s in layers:
            cids = list(s.get("channels") or {}) + list(s.get("channelOverrides") or {})
            for t in (s.get("tiles") or {}).values():
                cids.extend(t)
            for cid in cids:
                if cid not in BUILTIN_CHANNELS and cid not in custom:
                    custom[cid] = {"id": cid, "name": cid, "kind": CUSTOM_KINDS.get(cid, "scalar")}
        manifest = {"format": "pawpaint-layer-bundle", "version": 1,
                    "channels": [custom[c] for c in sorted(custom)],
                    "udim": {"tiles": [{"tile": t["number"], "u": t["u"], "v": t["v"]} for t in tiles]},
                    "layers": layers}
        with open(os.path.join(self.outdir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
        return manifest
