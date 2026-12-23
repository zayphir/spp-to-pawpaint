"""The "Report a problem" window. report.py makes and sends the report; this
shows all of it first, and sends only when Send is pressed."""

import os
import queue
import subprocess
import tempfile
import threading
import webbrowser

from . import report as R
from .cli import output_folder

INTRO = ("Say what went wrong. The report also holds the files below, which you can read before you send anything. "
         "Your .spp, your textures and your model are never sent, and your user name and folders are taken out.")
PRIVATE = "It goes to a private inbox that only the maker of this tool can read."
PUBLIC = ("This version sends nothing itself: it saves the report as a file and opens GitHub's page, where you add the "
          "file and post it. That page is public.")


class ReportWindow:
    def __init__(self, root, spp_path=None, extra="", folder=None):
        """`folder`: the converted folder; without it the one that belongs to the .spp."""
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.root = tk, root
        self.spp, self.msgs, self.jpeg, self.reading, self.busy = spp_path, queue.Queue(), None, True, False
        self.data = R.Report()
        self.folder = folder or (output_folder(spp_path) if spp_path else None)
        w = self.win = tk.Toplevel(root)
        w.title("Report a problem")
        w.minsize(640, 600)
        w.transient(root)
        f = ttk.Frame(w, padding=12)
        f.pack(fill="both", expand=True)
        f.columnconfigure(0, weight=1)

        self.intro = ttk.Label(f, text=INTRO + " " + (PRIVATE if R.INBOX_URL else PUBLIC), wraplength=600, justify="left")
        self.intro.grid(row=0, column=0, sticky="ew")
        self.intro.bind("<Configure>", lambda e: self.intro.configure(wraplength=max(e.width - 4, 200)))
        ttk.Label(f, text="What went wrong, and in which layer or material?").grid(row=1, column=0, sticky="w", pady=(10, 2))
        self.message = tk.Text(f, height=6, wrap="word", undo=True)
        self.message.grid(row=2, column=0, sticky="ew")

        if R.INBOX_URL:
            row = ttk.Frame(f)
            row.grid(row=3, column=0, sticky="ew", pady=(8, 0))
            row.columnconfigure(1, weight=1)
            ttk.Label(row, text="Your Discord or GitHub name, if you want an answer").grid(row=0, column=0, sticky="w")
        self.contact = tk.StringVar()
        if R.INBOX_URL:
            ttk.Entry(row, textvariable=self.contact).grid(row=0, column=1, sticky="ew", padx=(6, 0))

        pic = ttk.Frame(f)
        pic.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(pic, text="Screenshot").pack(side="left")
        ttk.Button(pic, text="Choose...", command=self.choose).pack(side="left", padx=6)
        ttk.Button(pic, text="Paste", command=self.paste).pack(side="left")
        self.remove_btn = ttk.Button(pic, text="Remove", command=lambda: self.set_picture(None), state="disabled")
        self.remove_btn.pack(side="left", padx=6)
        self.pic_label = ttk.Label(pic, text="none")
        self.pic_label.pack(side="left", padx=6)

        self.hide = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Hide the names of the project, materials, layers and pictures", variable=self.hide,
                        command=self.show).grid(row=5, column=0, sticky="w", pady=(8, 0))

        head = ttk.Frame(f)
        head.grid(row=6, column=0, sticky="ew", pady=(10, 2))
        ttk.Label(head, text="These files go with it:").pack(side="left")
        self.which = tk.StringVar()
        self.tabs = ttk.Combobox(head, textvariable=self.which, state="readonly", width=34)
        self.tabs.pack(side="left", padx=6)
        self.tabs.bind("<<ComboboxSelected>>", lambda e: self.show())
        self.view = tk.Text(f, height=12, wrap="char", state="disabled")
        self.view.grid(row=7, column=0, sticky="nsew")
        bar = ttk.Scrollbar(f, command=self.view.yview)
        bar.grid(row=7, column=1, sticky="ns")
        self.view.configure(yscrollcommand=bar.set)
        f.rowconfigure(7, weight=1)

        btns = ttk.Frame(f)
        btns.grid(row=8, column=0, sticky="ew", pady=(10, 0))
        self.send_btn = ttk.Button(btns, text="Send" if R.INBOX_URL else "Save and open GitHub", command=self.send, state="disabled")
        self.send_btn.pack(side="left")
        ttk.Button(btns, text="Cancel", command=self.close).pack(side="left", padx=6)
        self.status = tk.StringVar(value="Reading the project... (a very big one takes half a minute)")
        ttk.Label(btns, textvariable=self.status).pack(side="left", padx=6)

        w.protocol("WM_DELETE_WINDOW", self.close)
        w.update_idletasks()
        width, height = 720, min(720, w.winfo_screenheight() - 120)
        w.geometry("%dx%d+%d+%d" % (width, height, (w.winfo_screenwidth() - width) // 2, max((w.winfo_screenheight() - height) // 2 - 30, 0)))
        self.message.focus_set()
        threading.Thread(target=self._read, args=(extra,), daemon=True).start()
        self.show()
        self._pump()

    # -- background work: only talks to the window through self.msgs --
    def _read(self, extra):
        try:
            from . import install, pawpaint_log
            log = pawpaint_log.path(install.find_pawpaint())
            text = pawpaint_log.about_import(pawpaint_log.read(log)) if log else ""
            data = R.Report(self.spp, self.folder, extra, text).read_project()
        except Exception as e:
            data = R.Report()
            data.raw["log.txt"] = "The files could not be read: %s\n%s" % (e, extra)
        self.msgs.put(("read", data))

    def _send(self, data):
        try:
            self.msgs.put(("sent", R.send(data)))
        except R.NotSent as e:
            self.msgs.put(("failed", str(e)))
        except Exception as e:
            self.msgs.put(("failed", "It could not be sent (%s)." % type(e).__name__))

    def _pump(self):
        try:
            while True:
                kind, val = self.msgs.get_nowait()
                if kind == "read":
                    self.data, self.reading = val, False
                    self.status.set("")
                    self.send_btn.configure(state="normal")
                    self.show()
                elif kind == "sent":
                    self._sent(val)
                    return
                else:
                    self._failed(val)
        except queue.Empty:
            pass
        except self.tk.TclError:
            return
        if self.win.winfo_exists():
            self.win.after(100, self._pump)

    # -- the window --
    def files(self):
        return self.data.files(self.hide.get())

    def show(self):
        files = self.files()
        names = ["%s (%d KB)" % (n, max(1, len(t.encode("utf-8")) // 1024)) for n, t in files.items()]
        i = max(self.tabs.current(), 0)
        names = names or ["reading..." if self.reading else "none"]
        self.tabs.configure(values=names)
        self.tabs.current(min(i, len(names) - 1))
        text = list(files.values())[min(i, len(files) - 1)] if files else ""
        # a line of a million characters makes the text box crawl
        text = text.replace('{"is"', '\n{"is"') if text.startswith("{") else text
        self.view.configure(state="normal")
        self.view.delete("1.0", "end")
        self.view.insert("1.0", text)
        self.view.configure(state="disabled")

    def choose(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(parent=self.win, title="Choose a screenshot",
                                       filetypes=[("Pictures", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")])
        if p:
            self.set_picture(p)

    def paste(self):
        try:
            from PIL import ImageGrab
            got = ImageGrab.grabclipboard()
        except Exception:
            got = None
        if isinstance(got, list):                       # files copied in the file manager
            got = got[0] if got else None
        if got is None:
            self.status.set("There is no picture on the clipboard.")
        else:
            self.set_picture(got)

    def set_picture(self, source):
        self.jpeg, text = None, "none"
        if source is not None:
            try:
                self.jpeg = R.picture(source)
                text = "picture.jpg, %d KB" % (len(self.jpeg) // 1024)
                self._thumbnail()
            except Exception:
                text = "that picture can't be read"
        if self.jpeg is None:
            self.pic_label.configure(image="")
            self.thumb = None
        self.pic_label.configure(text=text, compound="left")
        self.remove_btn.configure(state="normal" if self.jpeg else "disabled")

    def _thumbnail(self):
        import base64
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(self.jpeg))
        im.thumbnail((160, 90))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        self.thumb = self.tk.PhotoImage(master=self.win, data=base64.b64encode(buf.getvalue()))
        self.pic_label.configure(image=self.thumb)

    def send(self):
        message = self.message.get("1.0", "end").strip()
        if len(message) < R.MESSAGE_MIN:
            self.status.set("Please say what went wrong first.")
            self.message.focus_set()
            return
        if self.busy or self.reading:
            return
        if not R.INBOX_URL:
            self.by_hand(message)
            return
        self.busy = True
        self.send_btn.configure(state="disabled")
        self.status.set("Sending...")
        data = R.body(message, self.contact.get(), self.files(), self.jpeg)
        threading.Thread(target=self._send, args=(data,), daemon=True).start()

    def _sent(self, number):
        from tkinter import messagebox
        messagebox.showinfo("Report a problem", "Thank you, the report has arrived.\n\nIts number is %s. Mention it if you "
                            "ask about it, or if you want it deleted." % number, parent=self.win)
        self.close()

    def _failed(self, why):
        from tkinter import messagebox
        self.busy = False
        self.send_btn.configure(state="normal")
        self.status.set("Not sent.")
        if messagebox.askyesno("Report a problem", "%s\n\nReport it on GitHub instead? The report is saved as a file, and "
                               "GitHub's page opens for you to add it. That page is public." % why, parent=self.win):
            self.by_hand(self.message.get("1.0", "end").strip())

    def by_hand(self, message):
        """Save the report as a file and open GitHub's page for a new issue."""
        name = "SppToPawPaint report.zip"
        for where in (self.folder, tempfile.gettempdir()):
            try:
                if where and os.path.isdir(where):
                    path = R.save_zip(os.path.join(where, name), message, self.files(), self.jpeg)
                    break
            except OSError:
                continue
        else:
            self.status.set("The report could not be saved.")
            return
        try:
            if os.name == "nt":
                subprocess.Popen('explorer /select,"%s"' % os.path.normpath(path))
            else:
                subprocess.Popen(["xdg-open", os.path.dirname(path)])
        except OSError:
            pass
        webbrowser.open(R.issue_page(message, name))
        self.status.set("Drag \"%s\" into the page that opened." % name)

    def to_front(self):
        """Over PawPaint, which is where the user is when the plugin asked for it."""
        self.win.deiconify()
        self.win.lift()
        self.win.attributes("-topmost", True)
        self.win.after(400, lambda: self.win.winfo_exists() and self.win.attributes("-topmost", False))
        self.message.focus_force()

    def close(self):
        self.win.destroy()
