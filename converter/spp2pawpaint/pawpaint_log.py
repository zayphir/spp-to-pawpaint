"""PawPaint's log file: 'Report a problem' in the PawPaint plugin, and what the
log says about the import.

A PawPaint script can't start a program or use the network. The plugin writes a
few '[spp-report]' lines to the log instead, and the converter's window looks for
them once a second. A request made while the converter was closed counts for an
hour."""

import datetime
import json
import os
import re

from . import install as I
from . import settings

MARK = "[spp-report] "
MAX_AGE = 3600
MAX_READ = 8_000_000          # bytes from the end of the log
_LINE = re.compile(r"^\[(\d\d):(\d\d):(\d\d)[.\d]*\] (.*)$")


def path(pawpaint_dir):
    """The log of the PawPaint in this folder, or None."""
    places = [os.path.join(pawpaint_dir, "logs", "pawpaint.log")] if pawpaint_dir else []
    if os.name != "nt":                                 # the native Linux build keeps it with the user's files
        state = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
        places.append(os.path.join(state, "PawPaint", "logs", "pawpaint.log"))
    places = [p for p in places if os.path.isfile(p)]
    return max(places, key=os.path.getmtime) if places else None


def read(log):
    try:
        with open(log, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            start = f.read(4000) if size > MAX_READ else b""
            f.seek(max(size - MAX_READ, 0))
            return ((start + b"\n" if start else b"") + f.read()).decode("utf-8", "replace")
    except OSError:
        return ""


def _seconds_ago(line, now):
    m = _LINE.match(line)
    if not m:
        return None
    then = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return (now.hour * 3600 + now.minute * 60 + now.second - then) % 86400      # the log has no date


def last_request(text, now=None):
    """(key, fields) of the newest complete request in the log, or None. The key
    is different for every request."""
    lines = text.splitlines()
    now = now or datetime.datetime.now()
    end = None
    for i in range(len(lines) - 1, -1, -1):
        if MARK not in lines[i]:
            continue
        what = lines[i].split(MARK, 1)[1]
        if what.startswith("end:"):
            end = i
        elif what.startswith("begin:") and end is not None:
            age = _seconds_ago(lines[i], now)
            if age is None or age > MAX_AGE:
                return None
            fields = {}
            for line in lines[i:end]:
                if MARK in line:
                    key, _, value = line.split(MARK, 1)[1].partition(": ")
                    fields.setdefault(key, value)
            return lines[0][:60] + " | " + lines[i], fields
    return None


def about_import(text):
    """The part of the log that goes with a report: the start (versions, graphics
    card), what the plugin wrote, and errors. Other lines, such as what
    was painted or exported, stay out."""
    lines = text.splitlines()
    head = [s for s in lines[:60] if re.search(r"\] \[(App|System)\] ", s)][:12]
    keep = [s for s in lines if s not in head and
            ("[spp] " in s or MARK in s or re.match(r"^\[[\d:.]+\] \[(ERROR|WARN ?|FATAL)\]", s) and "performance warning" not in s)]
    return "\n".join(head + ["..."] + keep[-400:]) if head or keep else ""


def local_folder(folder):
    """The plugin's folder as this system writes it. PawPaint's log has
    %USERPROFILE% in place of the user's folder; PawPaint in Proton sees / as Z:."""
    folder = re.sub(r"^(?:%USERPROFILE%|%HOME%|\$HOME|~)(?=[\\/]|$)", lambda m: os.path.expanduser("~"), folder, flags=re.I)
    if os.name != "nt" and re.match(r"^[Zz]:[\\/]", folder):
        folder = folder[2:].replace("\\", "/")
    return os.path.normpath(folder) if folder else folder


def project_of(folder):
    """The .spp a converted folder came from, when it is still next to it."""
    try:
        with open(os.path.join(folder, "import.json"), encoding="utf-8") as f:
            name = os.path.basename(json.load(f).get("source") or "")
    except (OSError, ValueError, AttributeError):
        return None
    spp = os.path.join(os.path.dirname(os.path.abspath(folder)), name)
    return spp if name and os.path.isfile(spp) else None


def _done_file():
    return os.path.join(os.path.dirname(settings._path()), "last_report.txt")


class Requests:
    """Looks for new requests from the plugin. poll() -> converted folder ('' when
    the plugin had none), or None when there is nothing new."""

    def __init__(self, find=I.find_pawpaint):
        self.find, self.dir, self.wait, self.seen = find, None, 0, None
        try:
            with open(_done_file(), encoding="utf-8") as f:
                self.done = f.read()
        except OSError:
            self.done = ""

    def poll(self):
        if self.dir is None:
            if self.wait > 0:
                self.wait -= 1
                return None
            self.dir, self.wait = self.find(), 30         # looking for PawPaint reads Steam's files: not every second
        log = path(self.dir)
        if not log:
            return None
        try:
            st = os.stat(log)
        except OSError:
            return None
        if self.seen == (log, st.st_size, st.st_mtime_ns):
            return None
        self.seen = (log, st.st_size, st.st_mtime_ns)
        found = last_request(read(log))
        if not found or found[0] == self.done:
            return None
        self.done = found[0]
        try:
            os.makedirs(os.path.dirname(_done_file()), exist_ok=True)
            with open(_done_file(), "w", encoding="utf-8") as f:
                f.write(self.done)
        except OSError:
            pass
        return local_folder(found[1].get("folder", ""))
