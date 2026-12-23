# Changelog

## 0.9.0 – 2026-12-22
The editable layers are much closer to Substance, one by one, and problems can be reported from the program itself. Convert your projects again, and let the converter update the plugin.

### Better layers
On our test projects, about a third fewer spots are wrong when you look at a single layer.
- **Soft brushes** look like Substance's: the brush's real shape on curved parts, soft strokes at full strength, and paths that end in a thin point. Measured with single brush dabs in Substance.
- **A smooth gradient stays smooth.** It could carry the outlines of the spots painted over it, which showed when you hid or recoloured the spots.
- **Soft edges and see-through layers have the right look without the Detail fix.** PawPaint mixes colours differently from Substance, so some layers now come in with a higher opacity than in Substance (for example 69 % instead of 60 %). That is on purpose: it gives the same look.

### Fixed
- **Soft shading had contour lines**, like the lines on a map, when the 'Substance Result' layer was hidden. Shades are smooth now, and the editable layers are closer to Substance.
- **A layer with an effect that can't be rebuilt** (such as Baked Lighting Stylized) hid all the layers below it since 0.8.0.
- **Strokes with UV alignment** could draw a bar across the texture between two UV islands.
- **Blurred masks** mixed in the empty space around a UV island, which made their borders too light or too dark.

### New
- **"Report a problem..."** in the converter and in the PawPaint plugin. It shows you everything before you send it, takes out your user name and folders, and never sends your `.spp`, textures or model. See "Reporting a problem" in the README.

## 0.8.0 – 2026-12-22
A full review of the converter and the plugin against Substance itself, and UDIM projects. Convert your projects again, and let the converter update the plugin.

### Fixed
- **A material came in blank when the project had a leftover texture set with nearly the same name** (`Body` next to an unused, greyed-out `Body.002`). A texture set no part of the model uses no longer takes another one's place.
- **Parts of the model stayed blank** when their UVs lie outside the first tile (mirrored parts are often parked one tile aside). Substance repeats the texture there, PawPaint makes extra UV tiles. The converted model now has those UVs moved back; on your own model file the painted layers are repeated on the extra tiles.
- **A small copy of the whole UV layout could show up on the body.** A generator or an anchor point that is scaled or projected in Substance is now put where Substance puts it, and a layer that is wrong in one large area is corrected against Substance's result instead of only being covered by the Detail fix.
- **Linux: "X Error ... BadWindow (invalid Window parameter)"** closed the converter right after it opened.
- Moved, scaled or rotated fills in projects last saved by an older Substance were read as if they were not.
- **Materials got each other's textures, or none.** Material names in Japanese, Korean or any other non-Latin script all looked the same to the plugin, and so did `Material.001` and `Material.002`. Names are now compared exactly first, and a loose match is only used when there is no doubt.
- **Areas nothing is painted on were shiny like a mirror** in PawPaint, because roughness came in as 0 there. They now get Substance's default (0.3).
- **Soft glows had hard edges** in the editable layers. Emission now fades like in Substance.
- **Levels** with a gamma other than 1 went the wrong way (darker instead of brighter), and worked on the wrong values for colours and heights.
- **Rotated image fills** were hardly rotated at all.
- **Pictures with a colour profile** (most files saved by Photoshop), and pictures Substance stores uncompressed, could not be read. The layer came in without them.
- **Mesh maps baked just before saving** in Substance 12.2 were not found, so generators and baked maps were missing.
- **Generators** used 8-bit baked maps wrongly and ignored their own balance, contrast and invert settings. Ambient occlusion was upside down.
- **A blend layer above hidden layers** (typical for "pick one" options) came in black or with the wrong blending. Folders that are not set to Passthrough are no longer treated as if they were.
- **"Full detail (lossless)" for the CPU did nothing.** It works now.
- **When memory ran out, layers and brush strokes went missing** with only a small note. The converter now frees memory and tries again, and says so clearly if a layer still can't be made.
- Texture sets that aren't square (1024 x 2048) keep the detail of their longer side. Closed paths are closed. With the Substance exporter, layers in hidden folders no longer show up.

### New
- **AO, user channels and other extra channels come along**, as custom PawPaint channels with their own names and exact values. User channels are where many avatars keep their shader masks.
- **Adjustment layers:** a layer or folder set to Passthrough with a filter ("HSL to easily change color") shows its recolour. These came in empty.
- **Filters:** HSL Perceptive, Contrast/Luminosity, Gradient, Invert and Bevel are reproduced, and effect fills inside a layer keep their blend mode and opacity.
- **Anchor points, colour selection, compare mask and instanced layers** are reproduced.
- **3D projections** (planar, warp, tri-planar, spherical, cylindrical) work for fill layers too, not only in masks: decals, tattoos and logos land where they belong.
- All of Substance's simple blend modes in masks.
- A layer made only of textures that can't be rebuilt takes its picture from Substance's result and stays a layer with its mask, instead of coming in empty.
- **New option in the plugin: Matte look (no shine).** Many projects never set a roughness, so everything has Substance's default of 0.3, which looks shiny in PawPaint. The option puts one layer on top that takes the shine away; hide or delete it to get Substance's values back. The plugin tells you when a project is like that.

### UV tiles (UDIM)
UDIM projects: every UV tile is converted, not only tile 1001. Both the converter and the PawPaint plugin change, and **PawPaint 1.29 or newer is needed** to import the tiles (an older PawPaint gets tile 1001 only, and the plugin says so).
- **A texture set with several UV tiles is converted tile by tile and comes in as one layer stack.** Painted layers, the Detail fix and the Substance Result get one image per tile. A fill layer keeps its one colour or value; where its mask differs between tiles it gets one mask per tile, pinned to that tile by the plugin. A layer limited to some tiles in Substance (its geometry mask) shows on those tiles only.
- A fill whose colour or texture has to be taken from Substance's result separately on each tile becomes a painted layer, with a note in `report.txt`. So does a layer that would need more than the 16 masks a PawPaint layer can have.
- Brush strokes and polygon fills land on the tile they were made on, in the 3D view and in the 2D view, also where a stroke crosses from one tile to the next (checked against strokes painted in Substance on a test project).
- The video memory estimates count the tiles (in PawPaint every tile of a painted layer takes as much as a layer of its own), so `Auto` picks a size that fits.
- A tile with its own size in Substance is converted at its texture set's size.
- Baked mesh maps of a texture set with UV tiles are read (Substance stores one picture per tile): the `baked` folder holds them per tile (`normal.1002.png`), and the Baked Normal layer is one image per tile where the tiles differ.
- A fill or mask picture that doesn't repeat, or is scaled or rotated, lies across the tiles the way Substance places it (in the model's whole UV space, not once per tile).
- Not yet for texture sets with UV tiles: the layers of the optional Substance exporter (the layers are rebuilt from the project instead).
- The warning "This is a UDIM project; only UV tile 1001 is converted for now" is gone; the report now says which texture sets have UV tiles and how many.

## 0.7.4 – 2026-12-02
Fixes materials that came into PawPaint with no layers at all because their texture set had been renamed in Substance. Convert the project again with this version, and let the converter update the plugin (now 0.7.4).
- **A texture set renamed in Substance was treated as not belonging to the model.** The converter matched texture sets to the model's materials by name. When a texture set is renamed in Substance, the model inside the `.spp` keeps the material's first name, so the two no longer matched: the report said "this texture set isn't used by any part of the model", its masks came out empty, and it was skipped at import. A whole body could go missing this way. Texture sets are now matched by the id Substance itself uses, and by name only where there is none.
- The model's material gets the texture set's name, as Substance shows it. If you import onto **your own model file**, which still has the material's first name, the plugin matches that too.
- `log.txt` now lists the model's materials and says when a texture set was matched to a material with another name, or when a material has no texture set.

## 0.7.3 – 2026-12-02
The first Linux download. On Windows nothing changes but the version number, and the plugin stays 0.7.2.

- **Linux download: `SppToPawPaint-<version>-linux-x86_64.tar.gz`.** Unpack it and run `./SppToPawPaint`: the same window and the same options as the Windows exe, with Python and every library inside, so nothing has to be installed. It is built on Ubuntu 22.04 and runs on distributions from 2022 or later. Converting a test project with it gives the same pictures and data as the Windows exe, pixel for pixel. See "Linux" in the README. Running from source works as before.
- **Linux, computers without a usable graphics card** (virtual machines, WSL, some remote desktops): the converter could end with an X error (`BadAccess ... X_GLXMakeCurrent`) as soon as it looked for OpenGL, from the window and from the terminal alike. It went back to the desktop's OpenGL after asking the graphics devices directly, which the X server answers by ending the program. It now keeps to the graphics devices.
- `build_linux.sh` builds the Linux download (what `build.ps1` does for Windows).

## 0.7.2 – 2026-11-29
A small fix in the PawPaint plugin (now 0.7.2; the exe offers to install it). The converter itself is unchanged.

- **Roughness and metallic of layers with a blend mode.** A layer that multiplies (or screens, overlays ...) all of its channels in Substance came into PawPaint with only its colour blended that way; its roughness and metallic were laid over what is below instead. PawPaint keeps those channels on Normal unless the import says otherwise, and the plugin now always says so. Layers whose roughness is Normal in Substance (the usual case) were already right. Import your converted folder again to get it; no need to convert again.
- Checked with PawPaint 1.29.

## 0.7.1 – 2026-11-27
Fixes the optional Substance plugin (PawPaint Exporter, now 0.3.0), tested end to end for the first time. If you use it, update it, **export again**, then convert and import again. Nothing changes for conversions without it.

- **Roughness, metallic and emission were missing** with Substance 12.2 ("2026"). That version gives those channels new names, and the plugin skipped them without a word.
- **Height came in wrong** (bumps everywhere a layer was). Substance's "black" export background is flat height, not the lowest, which the converter didn't know.
- **Normals came in wrong or flat.** A layer's flat normal covered the baked normal map in PawPaint, and in projects that use DirectX normals the colours were mixed up completely. Flat layer normals are now left out and the others combined with the baked normal map, as Substance shows them.
- **Layer and folder opacities counted twice.** The plugin now exports each layer at 100 % and records every channel's blend mode and opacity, which PawPaint gets back. A layer at 50 % opacity comes in at 50 % and shows like in Substance.
- Height exports in 16 bits again (it was 8).
- Measured in PawPaint 1.28 on two test projects: height from 0 % to 100 % of texels matching Substance, normals from 0 to 75 % to 96 to 100 %.

## 0.7.0 – 2026-11-27
Uses what PawPaint 1.28 added for plugins. Update both parts: the zip has the new exe and the new plugin (0.7.0; the exe offers to install it). Everything still works with older PawPaint versions, the way it did before.

- **Every texture set keeps its own size.** Until now the whole project was converted and imported at the size of its largest texture set. Now a 1024 eye texture stays 1024 next to a 4096 body: conversions are faster, the files smaller, and PawPaint needs less video memory (2.3 GB instead of 4.6 GB for a test project with five texture sets). PawPaint 1.28 gives each material its own texture size; older versions open the project at the largest size and scale the smaller images up themselves.
- **Only the material that doesn't fit gets smaller.** The converter's Resolution *Auto* now makes just the texture sets that need the most video memory a size smaller, not the whole project. In PawPaint 1.28 the plugin's Size *Auto* asks PawPaint whether a material's layers fit before importing them, and makes only that material a size smaller when they don't. Before, it had to be refused first and then open the whole project again at a smaller size.
- **A resolution you pick yourself** is now the largest size any texture set gets. A set that is smaller in Substance is no longer enlarged to it, which added nothing.
- **Plugin with PawPaint 1.28: layers are found by their id** after an import, instead of by a tag that was put in their names for a moment.
- **Plugin with PawPaint 1.28: emission and custom-channel values are set directly** on fill layers. Each used to need a solid-colour image, which costs 85 MB of video memory per layer at 4096.
- **Plugin with PawPaint 1.28: Browse buttons** for the converted folder and for your own model file.

## 0.6.6 – 2026-11-27
Fixes projects saved with the current Substance 3D Painter (12.2, the '2026' version). If materials came into PawPaint blank, or without their 'Substance Result' layer, convert the project again with this version. The plugin is unchanged (0.6.5).

- **Projects saved by Substance 12.2 were read wrongly.** That version numbers a material's channels differently in the file (0, 1, 7, 13, 22 where older files have 1, 2, 128, 8192, 4194304). The converter took the height texture for the base colour and didn't recognise the others.
  - A material with a height channel failed completely (`operands could not be broadcast together ...` or `cannot reshape array ...` in the window) and came into PawPaint with nothing on it.
  - A material without one converted, but its 'Substance Result' layer was empty and its layers were not corrected against Substance's picture.
  - Polygon fills are stored differently too (the camera of each pick, and whether it adds or removes), and so are the keys of path strokes. Unread, every polygon fill was skipped and the correction step had to rebuild those masks on its own.
  - All of it is read correctly now. Checked by saving two older test projects with Substance 12.2: the old and the new file of the same project convert to exactly the same files. Files from older Substance versions convert exactly as before.
- **A failing correction step no longer costs you the material.** If fitting the layers to Substance's picture fails for any reason, the layers are imported as rebuilt and the 'Substance Result' layer stays. Before, the whole material was dropped.
- **Base colour kept in another format than the default sRGB8** (RGB8, 16-bit, or greyscale L8 / L16F) came out too dark or failed. Only sRGB8 holds display values; the others hold linear ones, and they are converted now. Measured in Substance.
- **Linux: the graphics card is found in more situations.** The converter asked only the desktop for OpenGL. With no desktop (a terminal over SSH) that failed, and on a remote or virtual desktop without a graphics driver of its own it got software OpenGL (llvmpipe); either way the conversion ran on the processor. It now also asks the graphics devices directly (EGL) and uses the first real card it finds. Tested on an NVIDIA card: with a desktop, with none, and on a virtual desktop that only offered llvmpipe, the converted files are identical. When it had to look further than the desktop, the window and `log.txt` say what each way gave (`OpenGL asked for: ...`).
- `log.txt` now also says how the project numbers its channels and what result textures each material has, which makes reports like the one behind this fix quicker to solve.

## 0.6.5 – 2026-11-26
Fixes the height bumps along painted lines, and the individual layers are truer to Substance, most of all in projects with soft, hand-painted layers. Convert your project again to get it, and let the converter update the plugin (now 0.6.5 too).

- **Bumps along painted lines, with the 'Substance Result' layer hidden.** PawPaint reads a painted layer's height from the image as it is and ignores the image's transparency. Painted layers were written with 'nothing' outside the strokes, which PawPaint took as a deep pit, with a cliff along every stroke edge. A project that has no height at all in Substance came out covered in bumps. A painted layer's height is now flat wherever nothing is painted, and a layer whose strokes carry no height gets no height image at all.
- **Soft edges of painted colour layers were too dark.** The same images stored the colour already multiplied by the stroke's coverage. They now hold the plain colour.
- **Plugin: new 'Height (bumps)' option.** Untick it to import without any height.
- **Soft brush strokes now reach around the model.** A brush with Substance's default alignment paints every surface inside its stamp. The converter skipped the surfaces facing away from the camera, which left stripes on round parts (a tail painted from several sides) and missed the far side of thin ones (fur tufts).
- **Overlapping soft layers keep their own shapes.** Where the rebuilt picture was slightly off, the correction step used to re-explain the spot as 'one layer' or 'one layer over another', which could throw away a third layer or push one to full strength. It now first tries to nudge all the layers there a little, and only rewrites when that can't reproduce Substance's picture. On the project this was tuned on, hiding or recolouring a single layer gives a result much closer to Substance's, and the layers on their own match Substance's picture on more of the texture as well (97.4 % to 98.2 % for its biggest material, measured in PawPaint).
- Conversions are a little faster.

## 0.6.4 – 2026-11-26
Two fixes for layers that came out wrong in PawPaint. Convert your project again to get them. Projects that use neither thing convert exactly as with 0.6.3. The plugin is unchanged (0.6.3).

- **Layers that only showed through the 'Detail fix' layer.** Substance stores blending per channel. A folder or layer whose settings named only some channels (say, height and normal turned down to 0 %) had those settings applied to the whole layer, so a folder could come into PawPaint at 0 % opacity with everything in it invisible. The picture still looked right, because the 'Detail fix' layer painted over it, but the layers were not doing the work: hiding or recolouring them changed nothing. Each channel now gets its own blend mode and opacity, and channels without a setting keep 100 %. On the project this was found on, the layers alone went from 44 % of the texture matching Substance to 97 % in PawPaint, and the 'Detail fix' layer shrank from half the texture to about 1 %.
- **'Random height bumps' on projects with height** (embossed lines, stitches, scales). PawPaint adds a layer's height to the layers below unless that layer's height is set to Replace. The 'Substance Result' layer sat on layers that already had the height, so bumps came out twice as high in patches, with a ridge around each patch. Its height is now set to Replace, so the height is exactly Substance's.
- **Smoother height with the result layer hidden.** The 'Detail fix' layer corrected height only where the layers were clearly off, which left a step around every corrected patch. It now corrects much finer and stores height in 16 bits instead of 8.

## 0.6.3 – 2026-11-26
The size now follows your graphics card, so big projects come in with all their layers instead of only the flattened result. Nothing about how layers are converted has changed: at the same size, every file the converter writes for the test projects is identical to 0.6.2's.

- **Why some materials came in with only 'Substance Result (flattened)'.** PawPaint keeps every layer on the graphics card and refuses a material that needs more video memory than is free. A layer with a mask takes about 117 MB at 4096, so a material with 120 layers needs about 15 GB there, and a quarter of that at 2048.
- **Plugin: new 'Size' option, on 'Auto (fit graphics card)'.** When PawPaint refuses a material, the plugin opens the project one size smaller and imports everything again with every layer, instead of leaving layers out. It uses the files you already converted (PawPaint scales them) and says so when it is done. 'As converted' keeps the size; 2048, 1024 and 512 set it by hand.
- **Converter: Resolution 'Auto' looks at your graphics card first.** It reads how much video memory the card has and has free, works out roughly what PawPaint will need, and converts at the largest size that can be imported. A smaller size also converts several times faster. It says what it chose and why. Pick a resolution yourself to decide otherwise.
- **The numbers are shown.** The window and `log.txt` say what the project will need, and `report.txt` lists it per material at the converted size and the next one down.
- **When the size can't go down** (importing into the open project, or a size set by hand), a material that doesn't fit is imported without its hidden layers before the plugin falls back to the flattened result alone, and the message gives PawPaint's numbers.
- The window's GPU line shows the card's video memory.
- The plugin is 0.6.3 too, so both parts carry the same number again.

## 0.6.2 – 2026-11-26
Big projects convert much faster, and a long run now says what it is doing. The layers come out exactly as with 0.6.1: every file the converter writes for the test projects is identical, byte for byte. The one exception is the fix at the end of this list.

- **Texture sets with many layers no longer take hours.** The step that corrects the masks against Substance's result ('fitting masks') repeated a lot of work when a texture set had many shading layers (Multiply, Add, Overlay), and it ran on one CPU core. It now does that work once and uses every core. For a project whose biggest texture set has 134 layers at 4096, this step was still running after two hours for the person who reported it. It now takes about two and a half minutes on the test PC.
- **Painting the masks is about three times faster on big projects.** Rectangle selections no longer test every ray against the whole model, selections and brush strokes are only processed over the part of the texture they touch, and brush actions whose result can't be used are skipped. The whole 6-texture-set project above converts in a little over 7 minutes on the test PC.
- **Progress while fitting.** The window shows how far the step is and roughly how long is left.
- **`log.txt`** in the converted folder holds the whole run with times, written line by line. Attach it when you report a slow or failed conversion.
- **Stopping early keeps what is done.** Each texture set is saved when it finishes. A folder from a run that was closed early can be imported, and the plugin says how many texture sets are missing.
- **Less memory while fitting.** The processes that paint masks are stopped once a texture set's masks are in, which frees several gigabytes at 4096. They start again for the next texture set.
- 'CPU cores' also sets how many cores the fitting uses.
- **Fixed:** with 'Substance result' unticked (or `--layers-only`), the masks were not corrected against Substance's result at all and no 'Detail fix' layer was written. Now only the result layer itself is left out.

## 0.6.1 – 2026-11-24
Linux, from source (see 'Linux' in the README). Conversions come out the same as with 0.6.0.

- The converter runs on Linux with Python. On Ubuntu 24.04 it gives the same results as on Windows. PawPaint itself on Linux picking up a conversion has not been tested yet.
- PawPaint is also found in Flatpak and Snap installs of Steam, and whatever letter case its program file has.
- When PawPaint runs through Proton, the folder handed to the plugin is written the way PawPaint sees it (`Z:\home\...`).
- 'The folder path is on your clipboard' is only said on Linux when a clipboard tool (wl-copy, xclip, xsel) really took it.
- Engine 'Auto' no longer picks software OpenGL (llvmpipe); the CPU engine is faster there.
- Settings follow `XDG_CONFIG_HOME` on Linux.

## 0.6.0 – 2026-11-23
First public release. The project is still being worked on: the picture matches Substance very closely, but not every editable layer comes out 100% perfect yet (see 'Status' in the README).

- Converts a Substance 3D Painter project (`.spp`) into a folder PawPaint can import: the mesh, every texture set, and the layer stack with folders, fill layers and one mask per layer.
- Works from the `.spp` alone. No copy of Substance is needed.
- Layer masks are rebuilt from the project's own recipe (fills, images, gradients, projections, polygon fills, brush strokes) and then corrected against Substance's final textures.
- Each texture set also gets an exact 'Substance Result' layer, a small 'Detail fix' layer, and the baked normal map.
- Runs on the graphics card when one is available (OpenGL 4.3), otherwise on the CPU.
- Installs the PawPaint plugin for you and hands the conversion over to it.
- Optional Substance plugin for people who own Substance: exports every layer exactly.
