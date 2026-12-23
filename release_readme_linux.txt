Substance Painter (.spp) -> PawPaint importer, Linux
====================================================

EARLY RELEASE - STILL BEING WORKED ON
  The picture in PawPaint matches Substance very closely, because every material gets
  an exact copy of Substance's result. The editable layers underneath are rebuilt, and
  not every layer comes out 100% perfect: hand-painted masks can differ slightly at
  their edges, and Substance-only effects (fur filters, noise and grunge textures, some
  blend modes) can't be rebuilt as separate layers. report.txt lists what couldn't be
  converted exactly. Keep your original .spp.

USE (no Substance and no Python needed)
  1. Unpack this folder anywhere, open a terminal in it and run
         ./SppToPawPaint
     A window opens: pick your .spp file and press Convert. Or give the file directly:
         ./SppToPawPaint "/path/to/project.spp"
     (add --cli to stay in the terminal, --help for every option).
     The first time, it offers to install the PawPaint plugin for you. Say yes.
  2. Open PawPaint (restart it if it was already open, the first time only).
     Plugins > Substance Importer: your conversion is already filled in. Click Import.
  3. When it says Done: File > Save As.

  If nothing happens when you run it, make the file executable first:
         chmod +x SppToPawPaint

WHAT IT NEEDS
  - A 64-bit (x86_64) distribution from 2022 or later: Ubuntu 22.04, Debian 12,
    Fedora 36, Linux Mint 21, SteamOS 3, or anything newer. Older ones: run it from
    source instead (see "Linux" in the README on GitHub).
  - For the fast engine, a graphics card with a working OpenGL 4.3 driver. Without
    one the conversion runs on the processor, which gives the same result, slower.

AFTER UPDATING TO A NEW VERSION
  Redo every step: export again if you use the optional Substance plugin, convert
  the .spp again, and import again. An old export or conversion keeps the old
  version's result.

WHAT YOU GET, PER MATERIAL
  - "Substance Result" on top: an exact copy of what Substance showed. Hide it to edit
    the rebuilt layers underneath.
  - The rebuilt Substance layers: folders, fill layers with their colours, and one
    mask per layer, corrected against Substance's own result. Recolour or hide a
    layer and the rest stays as it was.
  - "Detail fix (from Substance)": a small layer with the few spots no layer explains.
  - "Black base (as in Substance)": only where nothing fully covers an area (Substance
    shows those areas over black).
  - "Baked Normal (from Substance)": the baked normal map. Other baked maps (ID,
    curvature, position, thickness...) are in the converted folder under materials/<name>/baked.
  - report.txt in the converted folder lists anything that couldn't be converted exactly.
  - log.txt in the converted folder is the whole run with times. If a conversion is slow
    or fails, press "Report a problem..." in the converter. You see everything
    before it is sent; your .spp and textures never are.

TIPS
  - Want shape keys? In the plugin choose Mesh: "My own model file" and give your FBX.
    Or open your FBX in PawPaint first and choose "The project open now".
  - Texture sets that don't match a material by name can be matched by hand in the panel.
  - Everything looks shiny? The project then has Substance's default roughness. Tick
    "Matte look (no shine)" in the plugin before you click Import: one layer on top,
    hide it to get Substance's values back.
  - Don't want the height (bumps) from Substance? Untick "Height (bumps)" in the plugin
    before you click Import.
  - UDIM projects (several UV tiles): every tile is converted. Importing them needs
    PawPaint 1.29 or newer; an older PawPaint only gets UV tile 1001.
  - Big projects take a while: a material with over a hundred layers at 4096 can need
    several minutes for "fitting masks". The window shows how far it is. If you close the
    converter early, the materials that were finished can still be imported.
  - PawPaint keeps every layer on the graphics card. Leave Resolution (converter) and
    Size (plugin) on Auto: every material keeps its own size, and one that doesn't fit
    your graphics card is made a size smaller with every layer kept.
  - If the conversion runs on the processor although you have a graphics card, look for
    the line "OpenGL asked for: ..." in the window or in log.txt.
  - PawPaint's own log is ~/.local/state/PawPaint/logs/pawpaint.log. Look there for
    [spp] lines if a texture set doesn't come in.

MANUAL PLUGIN INSTALL (only if the automatic one can't find PawPaint)
  Steam > right-click PawPaint > Manage > Browse local files, then copy both files from
  "PawPaint scripts" into PawPaint's "scripts" folder. If scripts/autoload.lua already
  exists, add our dofile line to it instead of replacing it. Or tell the converter where
  PawPaint is: ./SppToPawPaint --pawpaint-dir "/path/to/PawPaint" --install-plugin

DISCLAIMER
  Unofficial community tool. Not made, endorsed or supported by PawWorks (PawPaint) or
  Adobe. Only convert projects you own or have the right to use. Keep your original .spp,
  which this tool only reads and never changes. Provided "as is", without warranty.
  Substance and Substance 3D Painter are trademarks of Adobe.
