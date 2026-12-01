#!/bin/sh
# Build the Linux SppToPawPaint program and the release tar.gz (what build.ps1
# does for Windows).
#   sh build_linux.sh
# Needs: Python 3.10+ with Tk and the usual binary tools
#   Ubuntu / Debian:  sudo apt install python3-venv python3-tk python3-dev binutils
#   then, in a venv:  pip install -r converter/requirements.txt pyinstaller
# A program built on one distribution runs on that one and on newer ones, not on
# older ones (it needs at least the C library it was built with). The download
# on the Releases page is built on Ubuntu 22.04.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
version=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$root/converter/spp2pawpaint/__init__.py")
[ -n "$version" ] || { echo "version not found" >&2; exit 1; }
"$python" -c "import tkinter" 2>/dev/null || { echo "this Python has no Tk (Ubuntu / Debian: sudo apt install python3-tk)" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
dist=${DIST:-$root/converter/dist}
(
    cd "$root/converter"
    "$python" -m PyInstaller.utils.cliutils.makespec --onefile --console --name SppToPawPaint \
        --specpath "$work" \
        --collect-submodules h5py \
        --collect-all moderngl --collect-all glcontext --collect-submodules numexpr \
        --hidden-import tkinter --hidden-import tkinter.ttk --hidden-import tkinter.filedialog \
        --hidden-import tkinter.messagebox \
        --add-data "$root/plugin/scripts:plugin_scripts" \
        --exclude-module matplotlib --exclude-module scipy --exclude-module pandas \
        --exclude-module zstandard --exclude-module xxhash --exclude-module pytest --exclude-module lupa \
        SppToPawPaint.py
    # Libraries that must be the system's own, not the build machine's older copies:
    # the graphics driver is loaded into this program and needs the ones it was built
    # for. With an older C++ runtime packed in, OpenGL failed on newer distributions
    # and every conversion ran on the processor; with an older libX11 the desktop's
    # OpenGL (GLX) failed. Every desktop distribution has these.
    keep="a.binaries = [b for b in a.binaries if not b[0].rsplit('/', 1)[-1].startswith(('libstdc++.so', 'libgcc_s.so', 'libX11.so', 'libexpat.so', 'libz.so', 'libfontconfig.so', 'libfreetype.so', 'libuuid.so'))]"
    awk -v keep="$keep" '/^pyz = PYZ/ { print keep } { print }' "$work/SppToPawPaint.spec" > "$work/build.spec"
    grep -q "libstdc++" "$work/build.spec" || { echo "could not adapt the spec file" >&2; exit 1; }
    "$python" -m PyInstaller --noconfirm --distpath "$dist" --workpath "$work/build" "$work/build.spec"
)

name="SppToPawPaint-$version-linux-x86_64"
out=${RELEASE:-$root/release}
rel="$out/$name"
rm -rf "$rel"
mkdir -p "$rel/PawPaint scripts" "$rel/Substance plugin (optional)"
cp "$dist/SppToPawPaint" "$rel/"
chmod 755 "$rel/SppToPawPaint"
cp "$root/plugin/scripts/spp_importer.lua" "$root/plugin/scripts/autoload.lua" "$rel/PawPaint scripts/"
cp "$root/substance_plugin/pawpaint_exporter.py" "$root/substance_plugin/README.md" "$rel/Substance plugin (optional)/"
cp "$root/release_readme_linux.txt" "$rel/READ ME FIRST.txt"
cp "$root/LICENSE" "$root/THIRD_PARTY_NOTICES.txt" "$rel/"
(
    cd "$out"
    rm -f "$name.tar.gz"
    tar -czf "$name.tar.gz" "$name"
    sha256sum "$name.tar.gz" | awk '{ print toupper($1) "  " $2 }' > "$name.tar.gz.sha256"
)
echo "Built $out/$name.tar.gz"
