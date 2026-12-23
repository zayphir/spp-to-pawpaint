"""Problem reports: what the "Report a problem" window shows and sends.

A report is a few words from the user plus log.txt, report.txt, project.json
(which kinds of layers, masks, filters and settings the project uses) and
pawpaint.txt (PawPaint's log lines about the import). It never
holds the .spp, a texture or the model. The user name and the folders on this
computer are taken out of every file, the names in the project too if asked, and
the window shows all of it before anything is sent. Nothing is sent by itself.
"""

import base64
import collections
import getpass
import gzip
import io
import json
import os
import re
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from . import __version__

# Where reports go. Empty: there is no inbox, and the window offers GitHub's page.
INBOX_URL = "https://spp-report-inbox.zayphir.workers.dev/report"
ISSUES_URL = "https://github.com/zayphir/spp-to-pawpaint/issues/new"

MAX_LOG, MAX_REPORT, MAX_PAWPAINT, MAX_PICTURE = 120_000, 60_000, 60_000, 300_000    # bytes
MAX_PROJECT = 100_000                                          # bytes, compressed (it is sent as .json.gz)
MESSAGE_MIN, MESSAGE_MAX, CONTACT_MAX = 5, 4000, 100
FOLDER = "<folder>"

# -- what must not be in a report ---------------------------------------------
# A folder path up to its last part: C:\a b\c -> <folder>\c. Paths are also found
# with doubled backslashes (error texts) and with forward slashes.
_PART = r"[^\\/:*?\"<>|\r\n]+"
_WINDOWS = re.compile(r"(?<![A-Za-z])(?:\\\\\?\\)?[A-Za-z]:[\\/]+(?:%s[\\/]+)*" % _PART)
_HOME = re.compile(r"(?:%%(?:USERPROFILE|HOME|APPDATA|LOCALAPPDATA)%%|\$HOME|(?<![\w/\\])~)[\\/]+(?:%s[\\/]+)*" % _PART, re.I)
_NETWORK = re.compile(r"(?<![\\\w:])\\\\+(?:%s\\+)+" % _PART)
_UNIX = re.compile(r"(?<![\w/\\.~:>-])/(?=[^\s/])(?:[^/\r\n\"':<>|]+/+)+")
# names that say nothing about a person, and are words in a log
_COMMON_USERS = {"user", "users", "admin", "administrator", "owner", "home", "root", "guest", "default", "public", "test", "desktop"}


def _user_names():
    names = {os.path.basename(os.path.expanduser("~"))}
    for key in ("USERNAME", "USER", "LOGNAME"):
        names.add(os.environ.get(key) or "")
    try:
        names.add(getpass.getuser())
    except Exception:
        pass
    return {n for n in names if len(n) > 2 and n.lower() not in _COMMON_USERS}


def remove_private(text, users=None):
    """`text` without the folders on this computer and without the user name."""
    for pattern in (_HOME, _WINDOWS, _NETWORK, _UNIX):
        text = pattern.sub(lambda m: FOLDER + m.group(0)[-1], text)
    for name in sorted(_user_names() if users is None else users, key=len, reverse=True):
        text = re.sub(r"(?<![^\W_])%s(?![^\W_])" % re.escape(name), "<user>", text, flags=re.I)
    return text


# layers the converter adds itself
_OURS = ("Substance Result", "Detail fix (", "Black base (", "Substance defaults (", "Baked Normal (")


class Names:
    """The project's own names and what stands in for them ('layer 12'), the
    same everywhere in a report."""

    def __init__(self):
        self.stand_in = {}
        self.count = collections.Counter()

    def add(self, name, kind):
        name = (name or "").strip() if isinstance(name, str) else ""
        if name and name not in self.stand_in and not name.startswith(_OURS):
            self.count[kind] += 1
            self.stand_in[name] = "<%s %d>" % (kind, self.count[kind])

    def of(self, name):
        return self.stand_in.get(name.strip(), name)

    def hide(self, text):
        # Longest first and in one go, so no stand-in is replaced again. A name
        # of one or two characters or only digits would match numbers all over
        # the log, and says nothing about anyone.
        names = sorted((n for n in self.stand_in if len(n) > 2 and not n.isdigit()), key=len, reverse=True)
        if not names:
            return text
        out = re.compile(r"(?<![^\W_])(?:%s)(?![^\W_])" % "|".join(map(re.escape, names)))
        return out.sub(lambda m: self.stand_in[m.group(0)], text)


_FILE_NAME = re.compile(r"[^\s'\"\\/<>(),:][^'\"\\/<>()\r\n,:]*?\.(?:spp|fbx|obj|blend|png|jpe?g|tga|tiff?|psd|exr|hdr|bmp)\b", re.I)


def _names_in_log(names, text):
    for m in re.finditer(r"layer \d+/\d+: (.+)", text):
        for part in [m.group(1)] + m.group(1).split("/"):
            names.add(part, "layer")
    for m in re.finditer(r"[Tt]exture set '([^'\r\n]+)'", text):
        names.add(m.group(1), "set")
    for m in re.finditer(r"model's materials?:? (.+)", text):
        for n in re.findall(r"'([^'\r\n]+)'", m.group(1)):
            names.add(n, "set")


def _names_in_output(names, folder):
    """The names a finished conversion wrote down (import.json, manifest.json)."""
    def read(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def layers(items):
        for L in items if isinstance(items, list) else []:
            if isinstance(L, dict):
                names.add(L.get("name"), "layer")
                for key in ("layers", "children"):
                    layers(L.get(key))
    info = read(os.path.join(folder, "import.json"))
    names.add(os.path.splitext(info.get("source") or "")[0], "project")
    for e in info.get("materials") or []:
        names.add(e.get("name"), "set")
        layers(read(os.path.join(folder, e.get("bundle") or "", "manifest.json")).get("layers"))


# -- project.json ---------------------------------------------------------------
_NAME_KEYS = {"label": "layer", "sceneMaterialName": "set", "userName": "channel"}
_PLAIN_KEYS = ("identifier", "outputIdentifierAlpha", "workflowACE", "workflowOCIO")     # names of settings
_POINTS = ("DataStroke", "DataDecal", "DataGrid", "DataTimeline", "DataEmitter")          # lists of these: how many, and the first
_OPEN, _CLOSE = "\ue000", "\ue001"      # around every name in project.json, until it is shown or sent
_MARKED = re.compile(_OPEN + "(.*?)" + _CLOSE, re.S)


def _resource(url):
    """'resource://starter_assets/blur/blur?version=..' -> 'starter_assets/', 'blur'"""
    parts = [p for p in url.split("?")[0].split("://")[-1].split("/") if p]
    if len(parts) < 2:
        return "", "".join(parts)
    return parts[0].split(".")[0] + "/", parts[-1]            # 'your_assets.<id>' -> 'your_assets'


def _shape(value, names, depth=0):
    """A part of the document as plain data: kinds and settings, no points and
    no pictures. Long lists (strokes) become how many there are of each kind."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            k = str(k)
            if k.lower().endswith("uid") or v is None:
                continue
            if k == "__class":
                out["is"] = str(v)
            elif isinstance(v, str):
                if not v:
                    continue
                where, kind = "", _NAME_KEYS.get(k, "text")
                if k.startswith("urlTo"):
                    (where, v), kind = _resource(v), "resource"
                if k in _PLAIN_KEYS or where in ("starter_assets/", "tool/", "allegorithmic/"):
                    out[k] = where + v[:80]
                else:
                    names.add(v, kind)
                    out[k] = where + _OPEN + v + _CLOSE
            else:
                v = _shape(v, names, depth + 1)
                if v not in ({}, []):
                    out[k] = v
        return out
    if isinstance(value, (list, tuple)):
        kinds = collections.Counter(str(v.get("__class")) if isinstance(v, dict) else type(v).__name__ for v in value)
        points = all(k.startswith(_POINTS) for k in kinds)
        plain = not any(k.startswith("Data") for k in kinds)
        if len(value) > (2 if points else 16) and (points or plain):
            return {"count": len(value), "kinds": dict(kinds.most_common(5)), "first": _shape(value[0], names, depth + 1)}
        return [_shape(v, names, depth + 1) for v in value] if depth < 60 else ["..."]
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        return float("%.4g" % value) if value == value and abs(value) != float("inf") else str(value)
    if hasattr(value, "shape"):
        return "array %s" % (tuple(value.shape),)
    if isinstance(value, (bytes, bytearray)):
        return "%d bytes" % len(value)
    if hasattr(value, "item"):
        return _shape(value.item(), names, depth)
    return type(value).__name__


def _usual(tree):
    """Take out what most nodes of a kind have in common, and list it once."""
    seen = {}

    def look(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k != "is" and not isinstance(x, (dict, list, str)):
                    seen.setdefault((v.get("is"), k), collections.Counter())[repr(x)] += 1
                look(x)
        elif isinstance(v, list):
            for x in v:
                look(x)
    look(tree)
    common = {key: c.most_common(1)[0][0] for key, c in seen.items() if c.most_common(1)[0][1] > 2}
    table = {}

    def strip(v):
        if isinstance(v, dict):
            out = {}
            for k, x in v.items():
                if k != "is" and not isinstance(x, (dict, list, str)) and common.get((v.get("is"), k)) == repr(x):
                    table.setdefault(str(v.get("is")), {})[k] = x
                else:
                    out[k] = strip(x)
            return out
        return [strip(x) for x in v] if isinstance(v, list) else v
    return strip(tree), table


def _cut(tree, depth):
    if isinstance(tree, dict):
        return {k: _cut(v, depth - 1) for k, v in tree.items()} if depth > 0 else {"is": tree.get("is"), "cut": True}
    if isinstance(tree, list):
        return [_cut(v, depth) for v in tree]
    return tree


def _dump(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _packed(text):
    return gzip.compress(text.encode("utf-8"), 9, mtime=0)


def describe_project(spp_path, names):
    """The text of project.json."""
    from .sppfile import SppProject
    proj = SppProject(spp_path)
    try:
        names.add(os.path.splitext(os.path.basename(spp_path))[0], "project")
        for n in getattr(proj.scene, "mesh_material_names", None) or proj.scene.material_names:
            names.add(n, "set")
        info = {"documentVersion": getattr(proj, "doc_version", None),
                "unread": {k: len(v) for k, v in proj.parse_report.items() if hasattr(v, "__len__")},
                "triangles": int(sum(len(getattr(p, "tris", ())) for p in proj.scene.parts)) or None,
                "meshParts": len(proj.scene.parts), "meshMaterials": len(proj.scene.material_names)}
        tree, usual = _usual(_shape(proj.doc, names))
    finally:
        proj.close()
    text = _dump({**info, "usual": usual, "document": tree})
    depth = 24
    while len(_packed(text)) > MAX_PROJECT and depth > 3:       # leave out the deepest settings until it fits
        depth -= 1
        text = _dump({**info, "usual": usual, "cutBelow": depth, "document": _cut(tree, depth)})
    if len(_packed(text)) > MAX_PROJECT:
        text = _dump({**info, "note": "too big to describe"})
    return text


# -- putting a report together --------------------------------------------------
def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _shorten(text, limit):
    """The start and the end of a long text, on whole lines."""
    if len(text.encode("utf-8")) <= limit:
        return text
    lines, head, size = text.splitlines(), [], 0
    for line in lines:
        size += len(line.encode("utf-8")) + 1
        if size > limit // 4:
            break
        head.append(line)
    tail, size = [], 0
    for line in reversed(lines[len(head):]):
        size += len(line.encode("utf-8")) + 1
        if size > limit // 2:
            break
        tail.append(line)
    if not head and not tail:
        return text.encode("utf-8")[-limit // 2:].decode("utf-8", "ignore")
    return "\n".join(head + ["[... %d lines left out ...]" % (len(lines) - len(head) - len(tail))] + tail[::-1])


class Report:
    """The files of a report about one conversion, with and without names.
    read_project() adds project.json; a big .spp takes half a minute to open."""

    def __init__(self, spp_path=None, out_dir=None, extra="", pawpaint=""):
        self.spp_path = spp_path if spp_path and os.path.isfile(spp_path) else None
        self.names = Names()
        self.raw = {}
        if out_dir:
            log, notes = _read(os.path.join(out_dir, "log.txt")), _read(os.path.join(out_dir, "report.txt"))
            _names_in_log(self.names, log)
            _names_in_output(self.names, out_dir)
            if log or extra:
                self.raw["log.txt"] = _shorten(log + ("\n" + extra if extra.strip() and extra.strip().splitlines()[-1] not in log else ""), MAX_LOG)
            if notes:
                self.raw["report.txt"] = _shorten(notes, MAX_REPORT)
        if pawpaint:
            for m in re.finditer(r"(?:material: \d+|Importing|into) '([^'\r\n]+)'", pawpaint):
                self.names.add(m.group(1), "set")
            self.raw["pawpaint.txt"] = _shorten(pawpaint, MAX_PAWPAINT)
        if spp_path:
            self.names.add(os.path.splitext(os.path.basename(spp_path))[0], "project")

    def read_project(self):
        if self.spp_path:
            try:
                self.raw["project.json"] = describe_project(self.spp_path, self.names)
            except Exception as e:                           # a project that can't be read is what the report is about
                self.raw["project.json"] = _dump({"couldNotRead": "%s: %s" % (type(e).__name__, e)})
        return self

    def files(self, hide_names=False):
        """{file name: text}, exactly as it will be sent."""
        out = {}
        for name, text in self.raw.items():
            if name == "project.json":
                text = _MARKED.sub(lambda m: json.dumps(self.names.of(json.loads('"%s"' % m.group(1))) if hide_names else
                                                        json.loads('"%s"' % m.group(1)), ensure_ascii=False)[1:-1], text)
            text = remove_private(text)
            if hide_names and name != "project.json":
                text = _FILE_NAME.sub(lambda m: "<file>" + os.path.splitext(m.group(0))[1], self.names.hide(text))
            out[name] = text
        return out


def picture(source):
    """A screenshot (a path or an image) as a small JPEG, without the camera and
    location data a file can carry."""
    from PIL import Image, ImageOps
    im = Image.open(source) if isinstance(source, (str, os.PathLike)) else source
    im = ImageOps.exif_transpose(im)
    if im.mode not in ("RGB", "L"):
        rgba = im.convert("RGBA")
        im = Image.new("RGB", rgba.size, (255, 255, 255))
        im.paste(rgba, mask=rgba.getchannel("A"))
    clean = Image.new("RGB", im.size)
    clean.paste(im)
    for side, quality in ((1600, 85), (1600, 70), (1280, 65), (1024, 60), (800, 50), (640, 40)):
        small = clean.copy()
        small.thumbnail((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=quality)
        if buf.tell() <= MAX_PICTURE:
            break
    return buf.getvalue()


def system_line():
    from .cli import _system_line
    return _system_line()


def body(message, contact="", files=None, jpeg=None):
    enc = {}
    for name, text in (files or {}).items():
        if text:
            zipped = name == "project.json"
            enc[name + ".gz" if zipped else name] = base64.b64encode(_packed(text) if zipped else text.encode("utf-8")).decode("ascii")
    if jpeg:
        enc["picture.jpg"] = base64.b64encode(jpeg).decode("ascii")
    return {"format": 1, "version": __version__, "system": system_line(), "message": message.strip()[:MESSAGE_MAX],
            "contact": contact.strip()[:CONTACT_MAX], "files": enc}


# -- sending ----------------------------------------------------------------------
class NotSent(Exception):
    """The text is for the user."""


def _certificates():
    """The Linux program carries an OpenSSL that looks where Ubuntu keeps the
    certificates; other systems have them elsewhere."""
    context = ssl.create_default_context()
    if sys.platform.startswith("linux") and not context.cert_store_stats().get("x509_ca"):
        for path in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem",
                     "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/ssl/cert.pem"):
            if os.path.isfile(path):
                context.load_verify_locations(path)
                break
    return context


def _windows_curl():
    path = os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32", "curl.exe")
    return path if os.name == "nt" and os.path.isfile(path) else None


def _post_curl(url, raw, timeout):
    """The same request with the curl that is part of Windows 10 and 11. Windows
    fetches root certificates only when one of its own programs asks for them,
    so Python can miss one that Windows would accept. Curl checks the
    certificate too, with Windows' own list."""
    run = subprocess.run([_windows_curl(), "-q", "--silent", "--show-error", "--proto", "=https", "--max-time", str(timeout),
                          "--user-agent", _agent(), "--header", "Content-Type: application/json", "--header", "Expect:",
                          "--data-binary", "@-", "--write-out", "\n%{http_code}", url],
                         input=raw, capture_output=True, timeout=timeout + 10, creationflags=0x08000000)      # no console window
    if run.returncode:
        raise OSError(run.stderr.decode("utf-8", "replace").strip()[:200] or "curl %d" % run.returncode)
    answer, _, status = run.stdout.rpartition(b"\n")
    return int(status), answer[:10_000]


def _agent():
    return "SppToPawPaint/%s" % __version__


def _post(url, raw, timeout):
    """(status, answer) of a POST."""
    request = urllib.request.Request(url, raw, method="POST", headers={"Content-Type": "application/json", "User-Agent": _agent()})
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=_certificates() if url.startswith("https") else None) as r:
            return r.status, r.read(10_000)
    except urllib.error.HTTPError as e:
        return e.code, e.read(10_000)
    except urllib.error.URLError as e:
        if isinstance(e.reason, ssl.SSLCertVerificationError) and _windows_curl():
            return _post_curl(url, raw, timeout)
        raise


def send(data, url=None, timeout=40):
    """Send a report. Returns its number; raises NotSent."""
    url = INBOX_URL if url is None else url
    if not url:
        raise NotSent("There is no inbox in this version.")
    try:
        status, answer = _post(url, json.dumps(data).encode("utf-8"), timeout)
    except Exception as e:
        raise NotSent("The inbox can't be reached (%s)." % (getattr(e, "reason", None) or str(e) or type(e).__name__)) from None
    try:
        answer = json.loads(answer.decode("utf-8"))
    except ValueError:
        answer = None
    if status == 200 and isinstance(answer, dict) and answer.get("ok"):
        return str(answer.get("id") or "")[:40]
    raise NotSent({"too_many": "There were too many reports just now. Please try again later.",
                   "closed": "The inbox is closed at the moment.", "too_big": "The report is too big to send."}.get(
        answer.get("error") if isinstance(answer, dict) else None, "The inbox did not take the report (%s)." % status))


def save_zip(path, message, files, jpeg=None):
    """The report as one file, to attach to a GitHub issue by hand."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("message.txt", "SppToPawPaint %s, %s\n\n%s\n" % (__version__, system_line(), message.strip()))
        for name, text in files.items():
            z.writestr(name, text)
        if jpeg:
            z.writestr("picture.jpg", jpeg)
    return path


def issue_page(message, zip_name=None):
    """GitHub's page for a new issue, filled in. It is public, so the name for
    an answer isn't in it."""
    text = "%s\n\nSppToPawPaint %s, %s\n" % (message.strip()[:2500], __version__, system_line())
    if zip_name:
        text += "\n(Please drag the file \"%s\" in here.)\n" % zip_name
    title = " ".join(message.split())[:70]
    return ISSUES_URL + "?" + urllib.parse.urlencode({"title": title, "body": text}, quote_via=urllib.parse.quote)
