# Substance Painter (.spp) → PawPaint importer

Brings a Substance 3D Painter project into PawPaint: mesh, every texture set,
and the layer stack (folders, fill layers, masks), plus an exact copy of what
Substance shows.

> **Community project by Zayphir.** This is an independent, unofficial tool.
> It is not made, endorsed or supported by PawWorks (the makers of PawPaint)
> or by Adobe. "Substance" and "Substance 3D Painter" are trademarks of Adobe.
> See [Disclaimer](#disclaimer).

> **Status: early release, still being worked on.** The picture you get in
> PawPaint matches Substance very closely, because each texture set includes
> an exact copy of Substance's result. The editable layers underneath are
> rebuilt, and **not every layer comes out 100% perfect**:
> - hand-painted masks can differ slightly at their edges;
> - some Substance-only effects (fur filters, noise and grunge textures,
>   smudge strokes, some blend modes) can't be rebuilt as separate layers.
>   Their look is kept in the result and 'Detail fix' layers;
> - it has been tested on a handful of projects, so yours may use something
>   it hasn't seen yet. `report.txt` in the converted folder lists what
>   couldn't be converted exactly.
>
> Keep your original `.spp`, and please report problems as an issue on this
> project.

It works for **everyone who has a `.spp`**, whether or not they own Substance
(for example, people who bought an avatar base that came with the creator's
`.spp`). Substance owners can optionally export exact layers.

| Part | What it does |
|---|---|
| `SppToPawPaint.exe` (`converter/`) | Reads the `.spp` and writes a folder PawPaint can import. Also installs the PawPaint plugin for you |
| `spp_importer.lua` (`plugin/`) | PawPaint plugin: opens the mesh and imports every texture set's layers |
| `pawpaint_exporter.py` (`substance_plugin/`, optional) | Substance plugin for owners: exports every layer exactly |

There are two parts because PawPaint plugins (Lua) can't run programs or read
binary files.

## For users

1. **Drag your `.spp` onto `SppToPawPaint.exe`** (or double-click the exe and
   pick the file). A window shows the progress. On Linux, run `./SppToPawPaint`
   from the Linux download instead (see [Linux](#linux)).
   - The first time, it offers to **install the PawPaint plugin**: it finds PawPaint through Steam, and never overwrites your own `autoload.lua`.
   - The result is a folder named `<project> (PawPaint import)` next to the `.spp`. That takes a few minutes at 4K (about 6 minutes for a hand-painted character with three texture sets, on a graphics card).
2. **Open PawPaint** (restart it once after the first install) and go to
   **Plugins › Substance Importer**. Your latest conversion is already filled
   in. Click **Import**.
3. When it says *Done*, use **File › Save As**. Plugins can't save projects.

**After updating to a new version, redo every step:** export again if you use
the optional Substance plugin, convert the `.spp` again, and import again. An
old export or conversion keeps the old version's result.

**What you get, per texture set**
- **Substance Result**: a paint layer on top with every channel exactly as
  Substance showed it. Hide it to work with the layers below.
- **Rebuilt layers**: the Substance stack as PawPaint layers. Folders stay
  folders, fill layers keep their colours and values, and each layer gets one
  mask image ('Mask (fitted to Substance)'). The masks are rebuilt from the
  project's own recipe (fills, images, projections, polygon fills, brush
  strokes) and then corrected against Substance's final textures, so the
  layers on their own look like Substance too. Recolour or hide a layer and
  the rest stays as it was.
- **Detail fix (from Substance)**: a small paint layer under the result layer
  with the few texels no layer can explain (usually well under 1%).
- **Black base (as in Substance)** or **Substance defaults (nothing
  painted)**: only where a texture set has areas or channels no layer fully
  covers. It holds what Substance shows there (black for colour and glow,
  roughness 0.3 ...).
- **Baked Normal (from Substance)**: the baked normal map, at the bottom. The
  other baked maps (ID, curvature, position, thickness, world-space normals)
  are in `materials/<set>/baked/`, ready to drop onto PawPaint fills or masks.
- `report.txt` gives a match score per texture set and lists anything that
  could not be reproduced exactly.
- `log.txt` is the whole run, line by line with times, written as it goes.
  If a conversion is slow or fails, press "Report a problem..." in the converter.

**Stopping early.** Every texture set is saved when it is finished. If you
close the converter before the end, the folder can still be imported with the
texture sets that were done, and the plugin tells you how many are missing.

**Mesh choices in the plugin**
- *Mesh from the .spp* (default). Rebuilt at its original size (`--mesh-units`, default cm).
- *My own model file*. Your FBX, OBJ or GLB, which keeps shape keys (Substance doesn't store them). With PawPaint 1.28 there is a *Browse* button for it, and one for the converted folder.
- *The project open now*. Open your model in PawPaint first; the layers are added on top.

An edited version of the model works too (other shape, added or removed parts):
the layers follow the UVs, so everything that kept its UVs looks right. Parts
that are new have no texture, and parts whose UVs you changed need repainting.

Texture sets are matched to materials by name: the exact name first, then
ignoring case, spaces and punctuation, then ignoring endings like `.001` where
that leaves no doubt. Names in any language work. Anything left over can be
matched by hand in the panel.

**Video memory and size.** PawPaint keeps every layer on the graphics card,
and (from 1.27) refuses a texture set that needs more video memory than is
free. What a layer takes goes with the texture area: a layer with a mask is
about 117 MB at 4096 and a quarter of that at 2048. So a texture set with 120
layers needs about 15 GB at 4096 and under 4 GB at 2048. Both parts work the
sizes out for you:
- **Every texture set keeps its own size.** A 1024 eye texture stays 1024
  next to a 4096 body. That converts faster and takes less video memory than
  bringing everything to the largest size. PawPaint 1.28 gives each material
  its own texture size; older versions open the project at the largest size
  and scale the smaller images up.
- **Converter, Resolution *Auto*.** It reads how much video memory your
  graphics card has and works out roughly what PawPaint will need. If the
  layers could not all be imported, the texture set that needs the most is
  converted a size smaller, then the next, until they can. It says which, and
  is several times faster for it. A resolution you pick yourself is the
  largest any texture set gets. The numbers are in `report.txt`.
- **Plugin, Size *Auto (fit graphics card)*.** With PawPaint 1.28 it asks
  PawPaint whether a material's layers fit before importing them. If they
  don't, only that material is made a size smaller, and it comes in with every
  layer from the same converted files (PawPaint scales them; in our test that
  matched Substance as closely as converting at the smaller size). The panel
  says when it did. Before 1.28 the whole project is opened a size smaller.
- **Size *As converted*, or a fixed size.** The sizes stay (a fixed size is
  the largest any material gets). A material that doesn't fit is imported
  without its baked normal layer, then without its hidden layers, and only as
  a last resort as the flattened result alone. The panel says which, with
  PawPaint's numbers.

Closing other programs that use the graphics card (Substance, games,
browsers) frees video memory.

**Everything looks shiny?** Then the project has Substance's default roughness
(0.3) and nobody changed it, which is common for avatars made for toon shaders.
Tick *Matte look (no shine)* in the plugin before importing: it adds one layer on
top with roughness 1 and no metal, and hiding that layer brings the original
values back.

**Height.** Untick *Height (bumps)* in the plugin to import a project without
any height: no layer then changes the height channel.

**Own Substance?** Install the optional Substance plugin (see
`substance_plugin/README.md`) and choose **File › Export for PawPaint...**,
then convert as usual. Every layer then comes over exactly, including blur,
bevel, generators and smart masks.

**Speed and detail settings** (in the window's *Processing* box; remembered between runs):
- **Engine.** Auto (default) uses your graphics card when one is found, and is always full detail. GPU or CPU can be forced.
- **CPU detail.** *Fast* computes masks with lots of brush strokes at up to 2K and scales them up. *Full detail (lossless, slower)* works at full resolution everywhere.
- **CPU cores.** 0 uses every core (limited only by free memory). This also sets how many cores correct the masks against Substance's result, which is the longest step on texture sets with many layers; that step always runs on the CPU and reports its progress.
- **Compare with Substance's result.** Writes match percentages to report.txt. Off by default because it's slower.

**Command line:** `SppToPawPaint.exe file.spp --cli` plus any of:
- `--resolution 512|1024|2048|4096` (the largest size any texture set gets; default: each at its own size, smaller where your graphics card couldn't import it)
- `--flat-only`, `--layers-only`, `--no-baked`
- `--mesh-units cm|m|mm|in|raw`
- `--engine auto|gpu|cpu`, `--detail fast|lossless` (CPU), `--workers N` (0 = all cores), `--check`
- `--substance-export FOLDER`
- `--install-plugin`, `--pawpaint-dir DIR`
- `--out FOLDER`

Run it with `--help` for the full list.

### Linux

PawPaint has a native Linux version on Steam, and the plugin works in it the
same way as on Windows.

**Download.** Get `SppToPawPaint-<version>-linux-x86_64.tar.gz` from the
Releases page (from 0.7.3 on), unpack it and run the program in it. Python and
every library are inside, so nothing has to be installed:

```sh
tar -xzf SppToPawPaint-*-linux-x86_64.tar.gz
cd SppToPawPaint-*-linux-x86_64
./SppToPawPaint                           # opens the window
./SppToPawPaint "/path/to/project.spp"    # or convert a file directly
```

It is built on Ubuntu 22.04, so it runs on distributions from 2022 or later
(Ubuntu 22.04, Debian 12, Fedora 36, Linux Mint 21, SteamOS 3 and newer). On
an older one, run it from source.

**From source.** Run it with Python 3.10 or newer (on Ubuntu and Debian you
may need `sudo apt install python3-venv` first):

```sh
git clone https://github.com/zayphir/spp-to-pawpaint
cd spp-to-pawpaint/converter
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m spp2pawpaint /path/to/project.spp
```

- Without a file it opens the same window as on Windows. That needs Tk
  (`sudo apt install python3-tk` on Ubuntu and Debian). Add `--cli` to stay
  in the terminal.
- PawPaint is looked for in Steam's usual folders, including Flatpak and Snap
  installs and extra Steam libraries. If it isn't found, pass
  `--pawpaint-dir FOLDER` or set `PAWPAINT_DIR`. Like on Windows, the
  converter installs the plugin and PawPaint offers the latest conversion in
  Plugins > Substance Importer (restart PawPaint once after the first install).
- PawPaint's own log on Linux is `~/.local/state/PawPaint/logs/pawpaint.log`
  (on Windows it is in PawPaint's folder). Look there for `[spp]` lines if a
  texture set doesn't come in.
- If you force PawPaint to run through Proton instead, it sees your files
  through drive letters (`Z:` is `/`). The converter notices and writes the
  folder that way for the plugin, e.g. `Z:\home\you\My project (PawPaint import)`.
  Use that form if you paste a folder into the plugin by hand. A Flatpak Steam
  can only open folders it has been given access to.
- Engine *Auto* uses the graphics card through OpenGL 4.3. It asks the desktop
  first and then the graphics devices directly (EGL), so the card is also
  found with no desktop at all (a terminal over SSH) and on a remote or
  virtual desktop that only offers software OpenGL (llvmpipe). Where nothing
  but software OpenGL exists, it uses the CPU engine, which is faster.
- If a conversion runs on the processor although the computer has a graphics
  card, look for the line `OpenGL asked for: ...` in the window or in
  `log.txt`: it says what each way of asking gave. Usual causes are a missing
  graphics driver, a Python from a sandbox or another distribution (Flatpak,
  Snap, conda) that can't load the system's driver, and a virtual machine or
  container without access to the card.

**How far this is tested:** on Ubuntu 24.04 with Ubuntu's own Steam package
and an NVIDIA RTX 4090 (driver 595): the converter found PawPaint, installed
the plugin and handed the conversion over; PawPaint's native version imported
every texture set with all its layers; and what PawPaint showed matched
Substance as closely as on Windows. The converter gives the same results as
on Windows on both engines (CPU, and OpenGL on the NVIDIA driver), and the
same files whether it reaches that card through the desktop, with no desktop,
or from a virtual desktop without a graphics driver. All of that was done
running from source. The Linux download was tested on the same computer
(Ubuntu 24.04, RTX 4090): it uses the card with and without a desktop, gives
exactly the files the source gives, and the same pictures and data as the
Windows exe on both engines; its window opens, it installs the plugin, and
PawPaint imported its conversion with every layer. It also runs in an Ubuntu
22.04 environment and on a computer with no graphics card (software OpenGL).
Not tested: AMD and Intel graphics, other distributions, Flatpak and Snap
Steam, and Proton. If you try one of those, please open an issue and say how
it went.

### Reporting a problem

There is a "Report a problem..." button in the converter and one in PawPaint (Plugins > Substance Importer). PawPaint
doesn't let plugins send anything, so the one in PawPaint opens the converter's window. If the converter is closed, start it
within an hour and it asks then.

A report holds your description, `log.txt`, `report.txt`, a list of the kinds of layers, masks, filters and settings your
project uses, PawPaint's log lines about the import and its errors, and a screenshot if you add one (Windows: Win+Shift+S,
then Paste). You can read all of it in the window first, and nothing is
sent until you press Send.

- **Never sent:** your `.spp`, your textures, your model.
- **Taken out:** your user name and the folders on your computer. A tick box also hides the names of the project,
  materials, layers and pictures. What you type yourself and what a screenshot shows is sent as it is.
- **Where it goes:** through a small service on Cloudflare into a private GitHub repository, with a copy in a private
  Discord channel. Only the maker of this tool can read them.
  To limit spam, the service keeps an unreadable, daily changing code made from your internet address for two days, not the address.
- **An answer:** leave your Discord or GitHub name if you want one. To have a report deleted, open an issue with its number.

If the inbox can't be reached, the converter saves the report as a file and opens GitHub's page for a new issue, which is public.

## What converts

| Substance | PawPaint | Notes |
|---|---|---|
| Texture sets | Materials | Matched by name, or by hand. Projects saved by Substance 9.1 up to the current 12.2 ('2026') are read, older ones too |
| Folders, nesting, visibility, opacity, blend modes | Same | Unsupported blend modes fall back to Normal, with a note. A see-through layer may get a higher opacity than in Substance, because PawPaint mixes colours differently and needs it for the same look |
| Fill layers with colour / value channels | Fill layers with the same values | Base colour and emission converted from linear to sRGB |
| Image fills (bitmaps) | Fill layers with that image | UV tiling, offset and rotation applied; transparency is respected. Planar, warp (undeformed), tri-planar, spherical and cylindrical projections are rebuilt, in layers and in masks, with their culling, cropping and symmetry |
| Gradient fills (Substance's starter linear gradient) | Mask or fill image | Position, contrast, tiling, rotation and invert, measured against Substance |
| Polygon-fill masks (triangle, polygon, mesh, UV chunk; click or rectangle; 3D or UV view; symmetry) | Mask image | Replayed against the mesh, so exact |
| Geometry masks (per mesh part) | Folded into the mask image | Exact |
| Brush, path and eraser strokes (3D view or 2D UV view) | Mask / paint image | Substance's brush engine as measured: size spaces, spacing, hardness falloff, flow, pen pressure, symmetry and culling (round brush; other brush shapes are approximated as round) |
| Blur, Levels, HSL, Contrast/Luminosity, Gradient, Invert and Bevel filters | Reproduced | Measured against Substance. A plain fill with a colour filter stays a fill layer, with the filtered colour |
| Adjustment layers (a layer or folder set to Passthrough with a filter, e.g. "HSL to change the color") | A layer with the recoloured picture, and its mask | PawPaint has no adjustment layers, so changes you make below it don't show through it |
| Colour selection and compare mask effects, anchor points | Reproduced in the mask or layer that uses them | An anchor point that feeds a generator or filter is not |
| Instanced layers | A normal layer with the same content and mask | Changing one no longer changes the other |
| Generators (AO, position, world-space normals, curvature, mask editor, mask builder, edge wear, dirt, light) | Rebuilt from the baked maps | AO, position and normals match exactly; wear and dirt are smoother because Substance's grunge texture isn't in the file. Noted in the report |
| Noise and grunge textures, other procedurals | Skipped, with a note | The Substance Result layer still shows them. Substance owners can use the exporter for exact layers |
| Baked mesh maps | Exported; baked normal imported as a layer | |
| AO, opacity, specular, scattering … and **user channels** | Custom PawPaint channels | User channels keep the name you gave them and their exact values, for shader masks. Glossiness is also converted to roughness. PawPaint has room for 16 channels in all |
| No saved texture cache | Approximate Substance Result built from the layers | Noted |
| UDIM projects (UV tiles) | Every tile. Painted layers get one image per tile; a fill layer keeps its value, with one mask per tile where the tiles differ | Needs PawPaint 1.29 or newer. See "UV tiles (UDIM)" below |

**UV tiles (UDIM).** A texture set that uses several UV tiles is converted
tile by tile and comes into PawPaint as one layer stack, like in Substance:
- A painted layer, the Detail fix and the Substance Result get one image per
  tile. A fill layer stays a fill layer with its one colour or value. PawPaint
  repeats a mask image on every tile, so where a layer's mask differs between
  tiles it gets one mask per tile, each pinned to its tile by the plugin
  (named "Mask 1002 ..."). A layer that Substance limits to some tiles gets a
  mask for those tiles only.
- A fill whose colour or texture the converter has to take from Substance's
  result separately on each tile becomes a painted layer (one image per tile),
  with a note. So does a layer that would need more than PawPaint's 16 masks.
- **PawPaint 1.29 or newer is needed.** An older PawPaint gets UV tile 1001
  only, and the plugin says so.
- Video memory goes with the number of tiles: every tile of a painted layer
  counts like a layer of its own. The converter and the plugin count this in
  when they pick a size.
- A tile with its own size in Substance is converted at its texture set's size.
- Baked mesh maps are read tile by tile (`baked/normal.1002.png` ...). The
  Baked Normal layer is one image per tile where the tiles differ.
- A fill or mask picture that doesn't repeat, or is scaled or rotated, lies
  across the tiles the way Substance places it.
- Not yet for a texture set with UV tiles: the layers of the optional
  Substance exporter (the layers are rebuilt from the project instead).
- This is new and was tested on small test projects. If a UDIM project of
  yours comes out wrong, please open an issue with its `log.txt`.

**How close is it?** On three hand-painted character projects, measured in
PawPaint itself (its own exported render against Substance's textures), the
editable layers alone match on 99–100% of texels, and 99.97–100% with the
Detail fix layer. Each layer was also checked on its own against Substance's
per-layer output, so that hiding a layer shows what Substance would show.
Projects that lean on Substance-only procedural effects
(fur filters, noise and grunge textures) keep the right picture, but those
effects end up baked into layers or in the Detail fix, not as separate
editable layers.

## For developers

```
converter/
  spp2pawpaint/
    sppfile.py    .spp = HDF5. Opens it, decodes texture-cache entries
    docbin.py     paint/document.bin reader (self-describing binary, see below)
    assbin.py     paint/scene.assbin reader (Substance's variant of Assimp binary)
    qtvariant.py  QDataStream QVariantMap headers
    geometry.py   triangle tables, picking, islands, UV rasterising
    images.py     embedded images (tiled JPEG 2000, raw LZ4) -> arrays
    masks.py      replays mask actions (polygon fill, strokes, fills, filters, generators, geometry masks)
    brushmodel.py Substance's brush stamp model (falloff, flow, spacing), as measured
    strokes2d.py  brush strokes on the CPU
    gpu.py        brush strokes on the graphics card (OpenGL 4.3, moderngl)
    procedural.py filters, gradients, projections, UV image sampling, generators from the baked maps
    layers.py     one texture set -> PawPaint layer bundle (manifest.json + PNGs)
    refine.py     fits the rebuilt masks to Substance's final textures; detail fix
    parallel.py   worker processes for heavy masks
    settings.py   saved settings
    exact.py      exact layers from the Substance companion exporter
    glb.py        mesh -> .glb
    install.py    find PawPaint via Steam, install plugin, handoff note
    cli.py        command line / drag-and-drop
    gui.py        the small window
  SppToPawPaint.py   PyInstaller entry point
plugin/scripts/
  spp_importer.lua   the PawPaint plugin
  autoload.lua       loads it at startup
substance_plugin/
  pawpaint_exporter.py  optional Substance plugin (official API) for exact layers
build.ps1           builds the exe and the release zip
build_linux.sh      builds the Linux program and the release tar.gz
release_readme.txt  the 'READ ME FIRST' text that goes into the zip
release_readme_linux.txt  the same for the Linux download
```

Run from source: `pip install -r converter/requirements.txt`, then
`python -m spp2pawpaint file.spp` from `converter/`.

Build the exe and release zip: `pip install pyinstaller`, then
`powershell -ExecutionPolicy Bypass -File build.ps1`. On Linux:
`sh build_linux.sh` (what it needs is at the top of the file).

### .spp format notes (reverse engineered)
- **Container:** HDF5. Every entry is a 1-D uint8 dataset with an `m3_x64_128`
  (MurmurHash3) attribute.
- **`paint/document.bin`:** magic `0x1b7c2fdd`, then a tree of objects. Each
  object is `u32 endOffset, i32 classIndex` (`-1` = class defined inline as
  name + `(fieldName, typeCode)` list), followed by its fields in order. The
  type codes are listed in `docbin.py`. The root `DataDocument` holds
  `materials[]` (texture sets) → `stacks[]` → `DataStackLayers` →
  `DataLayerColor` / `DataLayerGroup`. Masks are `maskActions` (a stack of
  `DataActionGroup`, `DataActionDecal` (polygon fill), `DataActionPaint`,
  `DataActionFill`, `DataActionFilterProcedural`, …). Lists are bottom first.
- **Polygon fill hits:** `projViewInvMatrix` is column-major. `position` is in
  screen 0..1 for `viewType 1` (3D view) and is a UV coordinate for
  `viewType 0` (UV view). Granularity: 0 triangle, 1 polygon, 2 mesh, 3 UV
  chunk. Rectangle picks select triangles that overlap the rectangle.
  `duplicateMatrix` is the symmetry mirror.
- **Channel flags:** basecolor 1, height 2, specular 4, opacity 8, emissive 16,
  roughness 128, metallic 8192, normal 4194304.
- **Blending modes:** the stored id is the index in Substance's own list
  (2 = Normal, 4 = Multiply, 8 = Screen, 11 = Overlay, 25 = Passthrough, …);
  see `SUBSTANCE_BLEND_LABELS` in `layers.py`.
- **`texture-cache/<sceneMaterialUID>/<stack>/<channelFlag>`:** a QVariantMap
  header (`width`, `height`, `internalFormat` GL enum, `bufferSize`), then
  `u32 BE size + LZ4 block` chunks. The pixels are a GL readback (bottom row
  first). They hold the final composited channels.
- **`paint/scene.assbin`:** a 512 byte header, then chunks prefixed by a
  `u64 size` that includes itself. Every vertex array has a `u32` count. Faces
  are `(u32 polygonStart, u32 n=3, 3×u32)`.

### How this was made
The `.spp` reader was written only by examining `.spp` files and the data
inside them, for interoperability, so people can open their own projects in
another program. No Adobe software was decompiled, disassembled or modified,
and this project contains no Adobe code, libraries, shaders or assets. The
PawPaint side uses only PawPaint's public, documented plugin API.

Where the files alone don't say how Substance behaves (brush falloff, blur
strength, projections, blend order), it was measured from the outside: small
test projects were made in a licensed copy of Substance 3D Painter through its
official Python scripting interface, exported, and the numbers compared.

### PawPaint side
The plugin uses only documented API: `pp.project.openMesh`,
`pp.import.layers` (the layer bundle format), `pp.fill.*`, `pp.layers.*`,
`pp.channels.add` and `pp.ui.panel`. Each imported layer gets a temporary
`#sppN` name suffix, so the plugin can find it after import, set its fill
values and rename it back.

## Disclaimer

- This is an unofficial community tool. It is not affiliated with, made,
  endorsed or supported by PawWorks or Adobe. Please don't send PawWorks bug
  reports about this tool; open an issue on this project instead.
- Only convert projects you own or have the right to use. You are responsible
  for following any licence or terms that apply to your files, models and
  assets, and to the software you made them with.
- Conversion is best effort. Always keep your original `.spp`. The tool only
  reads it and never changes it.
- Provided "as is", without warranty of any kind. The authors are not liable
  for any damage or data loss from using it.
- Substance and Substance 3D Painter are trademarks of Adobe. PawPaint is a
  product of PawWorks. Names are used only to say what the tool works with.
