"""Browse, search and audition original recordings without changing the archive."""
from pathlib import Path
import io
import json
import os
import tempfile
import tkinter as tk
from tkinter import messagebox,ttk,filedialog
from tkinter import font as tkfont
from library import CLASSES,TF,VPK,read_cues,classify
from widgets import *

def group(row):
    return ("Robot · " if row["collection"]=="Robots" else "")+row["speaker"]

ARCHIVE="tf2_sound_vo_english"

def read_index(parent):
    if (TF/(ARCHIVE+"_dir.vpk")).is_file():
        return archive_rows(TF)
    chosen=filedialog.askopenfilename(parent=parent,title="Open tf2_sound_vo_english_dir.vpk in Team Fortress 2 / tf",
        filetypes=[("TF2 English voice directory",ARCHIVE+"_dir.vpk")])
    if chosen:
        if Path(chosen).name.lower()!=ARCHIVE+"_dir.vpk":
            raise ValueError("Choose tf2_sound_vo_english_dir.vpk from your Team Fortress 2 folder.")
        return archive_rows(Path(chosen).parent)

def archive_rows(root):
    hints,events=read_cues(root) if (root/"tf2_misc_dir.vpk").is_file() else ({},{})
    lengths=json.loads(Path(__file__).with_name("durations.json").read_bytes())
    rows=[]
    with VPK(root,ARCHIVE) as v:
        for item in v:
            if not item.path.startswith("sound/vo/") or not item.path.endswith((".wav",".mp3")):continue
            try:kind,speaker,category=classify(item.path)
            except (ValueError,IndexError,KeyError):kind,speaker,category="Other","Other",""
            rows.append(dict(collection=kind,speaker=speaker,file=item.path,group=category,
                     seconds=lengths.get(str(item.crc)),lip_sync_hint=hints.get(item.path,""),
                     events=" | ".join(sorted(events.get(item.path,()))),root=root,item=item))
    rows.sort(key=lambda row:row["file"])
    for row in rows:
        row["label"]=group(row)
        row["search"]=" ".join(row[k].lower() for k in ("speaker","file","lip_sync_hint","events","label")).replace("_"," ")
    return rows

def matches(rows,speaker,query):
    words=query.casefold().replace("_"," ").split()
    return [r for r in rows if (speaker=="All speakers" or speaker==r["label"]) and
            all(w in r["search"] for w in words)]

def preview_file(row,tmp):
    import soundfile as sf
    with VPK(row["root"],ARCHIVE) as v:
        audio=v.read(row["item"])
    x,rate=sf.read(io.BytesIO(audio),dtype="float32")
    sf.write(tmp,x,rate,format="WAV",subtype="PCM_16")

class LibraryWindow:
    def __init__(self,app):
        self.app=app
        self.ui=ui=app.ui
        self.win=win=tk.Toplevel(app.root)
        win.title("Original voice lines")
        win.configure(bg=PAPER)
        win.transient(app.root)
        win.protocol("WM_DELETE_WINDOW",self.close)
        win.bind("<Escape>",lambda e:self.close())
        p=ui.px
        width=min(p(985),app.root.winfo_screenwidth()-p(56))
        height=min(p(624),app.root.winfo_screenheight()-p(86))
        x=max(0,(win.winfo_screenwidth()-width)//2)
        y=max(0,(win.winfo_screenheight()-height)//2)
        win.geometry(f"{width}x{height}+{x}+{y}")
        win.minsize(p(740),p(460))
        self.rows=app.catalog
        self.filtered=[]
        self.timer=None
        self.reflow=None
        self.cellfont=tkfont.Font(root=win,font=ui.font(13))
        self.playing=None
        self.temp=tempfile.TemporaryDirectory(prefix="MercenaryStudio-")
        self.text=tk.StringVar()
        self.speaker=tk.StringVar(value=app.voice)
        self.offset=0
        top=tk.Frame(win,bg=PAPER)
        top.pack(fill="x",padx=p(24),pady=(p(17),p(13)))
        ui.label(top,"Original voice lines",25,bold=True).pack(side="left")
        self.count=ui.label(top,"",14,color=MUTED)
        self.count.pack(side="right")
        filters=tk.Frame(win,bg=PAPER)
        filters.pack(fill="x",padx=p(24),pady=(0,p(13)))
        names=sorted({r["label"] for r in self.rows}-set(CLASSES))
        self.select=ttk.Combobox(filters,state="readonly",values=("All speakers",)+CLASSES+tuple(names),
                                textvariable=self.speaker,width=22,font=ui.font(14))
        self.select.pack(side="left",pady=2,ipady=p(4))
        ui.label(filters,"Search",14,color=MUTED).pack(side="left",padx=(p(18),p(8)))
        ent=tk.Entry(filters,textvariable=self.text,bg=WHITE,fg=INK,insertbackground=INK,relief="flat",
                     font=ui.font(15),highlightthickness=1,highlightbackground=EDGE,highlightcolor=RUST)
        ent.pack(side="left",fill="x",expand=True,ipady=p(6))
        Button(filters,ui,"Clear",self.clear,kind="flat",width=60,height=33).pack(side="right")
        table=tk.Frame(win,bg=WHITE)
        table.pack(fill="both",expand=True,padx=p(24))
        style=ttk.Style(win)
        style.configure("Original.Treeview",rowheight=p(29),font=ui.font(13),background=WHITE,
                        fieldbackground=WHITE,foreground=INK,borderwidth=0)
        style.configure("Original.Treeview.Heading",font=ui.font(13,True))
        style.map("Original.Treeview",background=[("selected",RUST)],foreground=[("selected",WHITE)])
        self.tree=t=ttk.Treeview(table,columns=("class","file","cue","time"),show="headings",
                                  style="Original.Treeview",selectmode="browse")
        for k,name,size,grow in (("class","Speaker",142,False),("file","File",330,True),
                                  ("cue","Lip-sync text",298,True),("time","Length",74,False)):
            t.heading(k,text=name,anchor="w")
            t.column(k,width=p(size),minwidth=p(min(110,size)),stretch=grow,anchor="w")
        scroll=ttk.Scrollbar(table,orient="vertical",command=t.yview)
        t.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y");t.pack(fill="both",expand=True)
        t.bind("<Double-Button-1>",self.play)
        t.bind("<Return>",self.play)
        t.bind("<<TreeviewSelect>>",self.selection)
        t.bind("<Configure>",self.resize)
        t.bind("<ButtonRelease-1>",self.resize)
        self.detail=ui.label(win,"",13,color=MUTED,anchor="w",justify="left")
        self.detail.pack(fill="x",padx=p(24),pady=(p(11),p(3)))
        self.cue=tk.Text(win,fg=INK,bg=PAPER,relief="flat",wrap="word",height=2,width=1,
                         font=ui.font(14),borderwidth=0,highlightthickness=0,state="disabled",
                         selectbackground=ADOBE,selectforeground=INK)
        self.cue.pack(fill="x",padx=p(24),pady=(p(1),p(2)))
        actions=tk.Frame(win,bg=PAPER)
        actions.pack(fill="x",padx=p(24),pady=(p(10),p(17)))
        self.listen=Button(actions,ui,"Play original",self.play,kind="primary",icon="play",width=152)
        self.listen.pack(side="left")
        self.reveal=Button(actions,ui,"Open folder",self.folder,icon="folder",width=142)
        self.reveal.pack(side="left",padx=p(10))
        self.next=Button(actions,ui,"",lambda:self.page(1),icon="forward",width=42)
        self.next.pack(side="right")
        self.status=ui.label(actions,"",13,color=MUTED)
        self.status.pack(side="right",padx=p(12))
        self.prev=Button(actions,ui,"",lambda:self.page(-1),icon="back",width=42)
        self.prev.pack(side="right")
        self.speaker.trace_add("write",self.schedule)
        self.text.trace_add("write",self.schedule)
        self.apply()
        ent.focus_set()
    def clear(self):self.text.set("")
    def resize(self,event=None):
        if self.reflow:self.win.after_cancel(self.reflow)
        self.reflow=self.win.after(95,self.fit_columns)
    def fit_columns(self):
        self.reflow=None
        widths={k:self.tree.column(k,"width")-self.ui.px(13) for k in ("file","cue")}
        def fit(txt,limit):
            if self.cellfont.measure(txt)<=limit:return txt
            low,high=0,len(txt)
            while low<high:
                mid=(low+high+1)//2
                if self.cellfont.measure(txt[:mid]+"…")<=limit:low=mid
                else:high=mid-1
            return txt[:low].rstrip()+"…"
        for item in self.tree.get_children():
            row=self.filtered[int(item)]
            self.tree.set(item,"file",fit(Path(row["file"]).name,widths["file"]))
            self.tree.set(item,"cue",fit(row["lip_sync_hint"] or "—",widths["cue"]))
    def schedule(self,*_):
        if self.timer:self.win.after_cancel(self.timer)
        self.timer=self.win.after(115,self.apply)
    def apply(self):
        self.timer=None
        self.filtered=matches(self.rows,self.speaker.get(),self.text.get())
        self.offset=0;self.page(0)
    def page(self,delta):
        self.stop()
        self.offset=max(0,self.offset+delta*200)
        n=len(self.filtered)
        self.count.config(text=f"{n:,} files")
        self.tree.delete(*self.tree.get_children())
        for i,r in enumerate(self.filtered[self.offset:self.offset+200],self.offset):
            self.tree.insert("",tk.END,iid=str(i),values=(r["label"],Path(r["file"]).name,r["lip_sync_hint"] or "—",
                             f"{r['seconds']:.1f} s" if r["seconds"] else "—"))
        self.prev.change(active=self.offset>0)
        self.next.change(active=self.offset+200<n)
        self.resize()
        self.status.config(text=(f"{self.offset+1:,}–{min(n,self.offset+200):,} of {n:,}" if n else "No matches"))
        if n:
            self.tree.selection_set(str(self.offset))
            self.tree.focus(str(self.offset))
            self.tree.yview_moveto(0)
        self.selection()
    def selected(self):
        chosen=self.tree.selection()
        if chosen and int(chosen[0])<len(self.filtered):return self.filtered[int(chosen[0])]
    def selection(self,event=None):
        row=self.selected()
        if self.playing and (not row or row["file"]!=self.playing):self.stop()
        self.detail.configure(text=row["file"] if row else "No matching files. Try a different name or phrase.")
        self.cue.configure(state="normal")
        self.cue.delete("1.0","end")
        if row:self.cue.insert("1.0",row["lip_sync_hint"] or "No lip-sync text for this file.")
        self.cue.configure(state="disabled")
        self.listen.change(active=bool(row));self.reveal.change(active=bool(row))
    def stop(self):
        if self.playing:
            self.app.player.stop()
            self.playing=None
            self.listen.change(text="Play original",icon="play")
    def play(self,event=None):
        if self.playing:self.stop();return
        r=self.selected()
        if not r:return
        try:
            path=Path(self.temp.name)/"original.wav"
            preview_file(r,path)
            self.app.player.play(path,lambda:self.stop())
            self.playing=r["file"]
            self.listen.change(text="Stop",icon="stop")
        except Exception as e:
            self.stop()
            messagebox.showerror("Could not play this clip",str(e),parent=self.win)
    def folder(self):
        if r:=self.selected():
            try:os.startfile(r["root"])
            except OSError as e:messagebox.showerror("Could not open the folder",str(e),parent=self.win)
    def close(self):
        self.stop()
        if self.timer:self.win.after_cancel(self.timer)
        if self.reflow:self.win.after_cancel(self.reflow)
        self.temp.cleanup()
        self.app.browser=None
        self.win.destroy()
