"""Desktop front end. Synthesis stays on a single background thread."""
from __future__ import annotations
from core import ROOT, HERE, RATE, PROFILES, np
from speech import Engine, save_wav, OUTBOX, MAX_CHARS, Cancelled, segments
from accelerator import Worker,Unavailable
from character import TRAINED, CHOICES
from library import CLASSES, LIBRARY
from collection import LibraryWindow, read_index
from review import ReviewWindow
from player import Player, Waveform
from widgets import *

from pathlib import Path
import os
import queue
import shutil
import threading
from tkinter import messagebox,filedialog

SAMPLES=ROOT/"Samples"

def clocktext(seconds):
    total=int(round(seconds))
    return f"{total//60}:{total%60:02d}"

def copy_wav(src,dest):
    src=Path(src);dest=Path(dest)
    if dest.suffix.casefold()!=".wav": raise ValueError("Please save as a .wav file.")
    if src.resolve()==dest.resolve():return
    # Never replace a source archive member, a model file or a built-in preview.
    if any(dest.resolve().is_relative_to(p.resolve()) for p in (SAMPLES,HERE,LIBRARY)):
        raise ValueError("Choose a folder outside the model, samples and original voice library.")
    shutil.copyfile(src,dest)

class Studio:
    def __init__(self,root):
        self.root=root
        self.ui=u=Theme(root)
        p=u.px
        self.player=Player(root)
        self.voice=CLASSES[0]
        self.engine=None
        self.warming=None
        self.catalog=None
        self.browser=None
        self.reviewer=None
        self.reviews={}
        self.busy=False
        self.closing=False
        self.take=None
        self.demo=False
        self.takes={}
        self.events=queue.Queue()
        self.abort=threading.Event()
        self.thread=None
        root.title("Mercenary Voice Studio")
        root.configure(bg=PAPER)
        w=min(p(1040),root.winfo_screenwidth()-p(32))
        h=min(p(715),root.winfo_screenheight()-p(80))
        x=(root.winfo_screenwidth()-w)//2;y=max(0,(root.winfo_screenheight()-h)//2-p(18))
        root.geometry(f"{w}x{h}+{x}+{y}")
        root.minsize(p(866),p(618))
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.bind("<Control-Return>",self.generate_key)
        root.bind("<Control-KP_Enter>",self.generate_key)
        root.bind("<Escape>",self.escape)
        self.sidebar()
        self.editor()
        self.choose(self.voice,initial=True)
        self.field.focus_set()
        self.monitor=root.after(65,self.poll)

    def sidebar(self):
        u=self.ui;p=u.px
        rail=tk.Frame(self.root,bg=BAR,width=p(242))
        rail.pack(side="left",fill="y")
        rail.pack_propagate(False)
        brand=tk.Frame(rail,bg=BAR)
        brand.pack(fill="x",padx=p(23),pady=(p(25),p(22)))
        u.label(brand,image=u.pic("waves",32,EMBER)).pack(side="left")
        u.label(brand,"Voice Studio",23,WHITE,bold=True).pack(side="left",padx=(p(12),0))
        tk.Frame(rail,bg="#3D4341",height=1).pack(fill="x",padx=p(22))
        u.label(rail,"MERCENARIES",12,SUB,bold=True).pack(anchor="w",padx=p(27),pady=(p(20),p(9)))
        foot=tk.Frame(rail,bg=BAR)
        foot.pack(side="bottom",fill="x",padx=p(14),pady=(p(10),p(18)))
        self.originals=Button(foot,u,"Original voice lines",self.browse,icon="library",icon_size=20,kind="dark",
                            height=43,size=14,left=True)
        self.originals.pack(fill="x")
        panel=tk.Frame(rail,bg=BAR)
        panel.pack(fill="both",expand=True,padx=p(13))
        panel.columnconfigure(0,weight=1)
        self.buttons={}
        for i,voice in enumerate(CLASSES):
            panel.rowconfigure(i,weight=1,uniform="class")
            b=Button(panel,u,voice,lambda v=voice:self.choose(v),kind="class",size=16,height=39,
                     icon=voice,icon_size=24,left=True,radius=7)
            b.grid(row=i,column=0,sticky="nsew",pady=p(2))
            b.bind("<Up>",lambda e,k=i:self.nav(k-1))
            b.bind("<Down>",lambda e,k=i:self.nav(k+1))
            self.buttons[voice]=b

    def editor(self):
        u=self.ui;p=u.px
        right=tk.Frame(self.root,bg=PAPER)
        right.pack(side="left",fill="both",expand=True,padx=p(36),pady=(p(27),p(28)))
        heading=tk.Frame(right,bg=PAPER)
        heading.pack(fill="x")
        self.title=u.label(heading,"",38,bold=True)
        self.title.pack(side="left")
        self.folder=Button(heading,u,"Recordings",self.open_folder,icon="folder",width=137,height=40)
        self.folder.pack(side="right")
        self.use_gpu=tk.BooleanVar(value=False)
        self.gpu_switch=tk.Checkbutton(heading,text="Use GPU",variable=self.use_gpu,command=self.device_changed,
             bg=PAPER,activebackground=PAPER,fg=INK,activeforeground=RUST,selectcolor=WHITE,
             font=u.font(14,True),cursor="hand2",highlightthickness=0,bd=0,padx=0,pady=0)
        self.gpu_switch.pack(side="right",padx=(0,p(20)))
        info=tk.Frame(right,bg=PAPER)
        info.pack(fill="x",pady=(p(2),p(23)))
        self.description=u.label(info,"",14,MUTED,anchor="w")
        self.description.pack(side="left")
        self.mask_choice=tk.BooleanVar(value=True)
        self.mask=tk.Checkbutton(info,text="Mumbles",variable=self.mask_choice,command=self.wording_state,
             bg=PAPER,activebackground=PAPER,fg=INK,activeforeground=RUST,selectcolor=WHITE,
             font=u.font(14,True),cursor="hand2",highlightthickness=0,bd=0,padx=0,pady=0)
        self.game_choice=tk.BooleanVar(value=True)
        self.game_setting=tk.Checkbutton(info,text="Game delivery",variable=self.game_choice,command=self.style_state,
             bg=PAPER,activebackground=PAPER,fg=INK,activeforeground=RUST,selectcolor=WHITE,
             font=u.font(14,True),cursor="hand2",highlightthickness=0,bd=0,padx=0,pady=0)
        self.expression=tk.StringVar(value="Auto")
        self.style=tk.Menubutton(info,bg=PAPER,fg=DARKRUST,activeforeground=INK,activebackground=ADOBE,
                                 text="Auto  ▾",font=u.font(14,True),takefocus=True,anchor="center",
                                 cursor="hand2",highlightthickness=0,bd=0,padx=p(6),pady=0)
        self.choices=menu=tk.Menu(self.style,tearoff=False)
        for option in CHOICES:
            menu.add_radiobutton(label=option,value=option,variable=self.expression,command=self.style_state)
        self.style.configure(menu=menu)
        card=tk.Frame(right,bg=BAR)
        card.pack(side="bottom",fill="x")
        self.card=card
        details=tk.Frame(card,bg=BAR)
        details.pack(fill="x",padx=p(19),pady=(p(13),p(2)))
        self.caption=u.label(details,"",15,WHITE,bold=True,anchor="w")
        self.caption.pack(side="left",fill="x",expand=True)
        self.export=Button(details,u,"Save as…",self.save_as,icon="save",width=100,height=32,kind="ghost",size=13)
        self.export.pack(side="right")
        self.change_take=Button(details,u,"",self.switch,kind="ghost",width=116,height=32,size=13)
        self.change_take.pack(side="right")
        self.review_button=Button(details,u,"Review",self.review_take,kind="ghost",width=95,height=32,size=13)
        strip=tk.Frame(card,bg=BAR)
        strip.pack(fill="x",padx=p(21),pady=(p(4),p(18)))
        self.play=Button(strip,u,"",self.toggle_audio,icon="play",width=48,height=48,icon_size=24,kind="play",radius=24)
        self.play.pack(side="left")
        self.time=u.label(strip,"0:00",14,WHITE,bold=True)
        self.time.pack(side="right",padx=(p(14),0))
        self.wave=Waveform(strip,u)
        self.wave.pack(side="left",fill="x",expand=True,padx=(p(19),0))
        tk.Frame(right,bg=PAPER,height=p(20)).pack(side="bottom")
        actions=tk.Frame(right,bg=PAPER,height=p(58))
        actions.pack(side="bottom",fill="x",pady=(p(16),0))
        actions.pack_propagate(False)
        self.action=Button(actions,u,"Generate speech",self.primary,kind="primary",icon="waves",
                           width=211,height=52,icon_size=22,size=17)
        self.action.pack(side="right")
        self.statusbox=tk.Frame(actions,bg=PAPER)
        self.statusbox.pack(side="left",fill="both",expand=True,padx=(0,p(18)))
        self.status=u.label(self.statusbox,"",14,MUTED,anchor="w",justify="left")
        self.status.pack(fill="x",expand=True)
        self.progress=tk.Canvas(self.statusbox,bd=0,highlightthickness=0,bg=EDGE,width=1,height=p(4))
        self.progress.bind("<Configure>",lambda e:self.paint_progress())
        self.fraction=0.
        self.border=tk.Frame(right,bg=EDGE,padx=1,pady=1)
        self.border.pack(fill="both",expand=True)
        panel=tk.Frame(self.border,bg=WHITE)
        panel.pack(fill="both",expand=True)
        top=tk.Frame(panel,bg=WHITE)
        top.pack(fill="x",padx=p(20),pady=(p(10),p(6)))
        u.label(top,"DIALOGUE",12,MUTED,bold=True).pack(side="left")
        self.clear=Button(top,u,"Clear",self.erase,kind="flat",width=45,height=30,size=13)
        self.clear.pack(side="right")
        self.check_words=tk.BooleanVar(value=True)
        self.check=tk.Checkbutton(top,text="Check wording",variable=self.check_words,
             bg=WHITE,activebackground=WHITE,fg=INK,activeforeground=RUST,selectcolor=WHITE,
             font=u.font(13,True),cursor="hand2",highlightthickness=0,bd=0,padx=0,pady=0)
        self.check.pack(side="right",padx=(0,p(17)))
        bottom=tk.Frame(panel,bg=WHITE)
        bottom.pack(fill="x",side="bottom",padx=p(20),pady=(p(9),p(14)))
        self.counter=u.label(bottom,"",13,MUTED)
        self.counter.pack(side="left")
        u.label(bottom,"Ctrl + Enter to generate",13,MUTED).pack(side="right")
        fieldbox=tk.Frame(panel,bg=WHITE)
        fieldbox.pack(fill="both",expand=True,padx=(p(20),p(11)))
        self.field=f=tk.Text(fieldbox,width=1,height=1,bg=WHITE,fg=INK,insertbackground=RUST,insertwidth=p(2),
                   highlightthickness=0,undo=True,maxundo=80,wrap="word",font=u.font(21),relief="flat",
                   padx=0,pady=p(3),bd=0,spacing2=p(6),spacing3=p(5),selectbackground=ADOBE,selectforeground=INK)
        self.scroll=tk.Scrollbar(fieldbox,orient="vertical",command=f.yview,width=p(12),bd=0)
        f.configure(yscrollcommand=self.scroll_state)
        f.pack(side="left",fill="both",expand=True)
        self.hint=u.label(fieldbox,"",20,"#898B82",anchor="w",justify="left",cursor="xterm")
        self.hint.bind("<Button-1>",lambda e:self.field.focus_set())
        f.bind("<<Modified>>",self.edited)
        f.bind("<FocusIn>",lambda e:self.border.config(bg="#C78E72"))
        f.bind("<FocusOut>",lambda e:self.border.config(bg=EDGE))
        f.bind("<Tab>",lambda e:self.focus_next())
        f.bind("<Control-Return>",self.generate_key)
        f.bind("<Control-KP_Enter>",self.generate_key)
        f.bind("<Control-a>",self.select_all)
        self.message("Saves automatically as a WAV file.")

    def scroll_state(self,lo,hi):
        self.scroll.set(lo,hi)
        if float(lo)>0 or float(hi)<1:
            if not self.scroll.winfo_manager():self.scroll.pack(side="right",fill="y")
        elif self.scroll.winfo_manager():self.scroll.pack_forget()

    def focus_next(self):
        self.action.focus_set()
        return "break"

    def select_all(self,event=None):
        self.field.tag_add("sel","1.0","end-1c");return "break"

    def nav(self,i):
        if not self.busy:
            name=CLASSES[i%len(CLASSES)];self.choose(name);self.buttons[name].focus_set()
        return "break"

    def message(self,text,error=False):
        self.status.config(text=text,fg=DARKRUST if error else MUTED,wraplength=self.ui.px(300))

    def choose(self,name,initial=False):
        if self.busy:return
        if name not in CLASSES:raise ValueError(name)
        if not initial and name==self.voice:return
        self.player.stop()
        self.voice=name
        for who,b in self.buttons.items():b.change(selected=who==name)
        self.title.configure(text=name)
        self.game_setting.pack_forget()
        self.style.pack_forget()
        self.mask.pack_forget()
        detail="English   /   24 kHz WAV   /   Local"
        if name=="Pyro":
            self.mask.pack(side="right")
        elif name in TRAINED:
            self.style.pack(side="right")
            self.game_setting.pack(side="right")
            self.style_state()
        self.description.configure(text=detail)
        self.wording_state()
        self.hint.config(text=f"Type a line for {name} to say…")
        self.refresh_text()
        self.load_take(self.takes.get(name,SAMPLES/(name+".wav")),name not in self.takes)
        self.message("Saves automatically as a WAV file.")
        if not initial:self.field.focus_set()

    def device_changed(self):
        if self.use_gpu.get():
            try:
                self.warming=Worker()
                self.message("Preparing GPU… You can start typing.")
            except (OSError,Unavailable):
                self.gpu_missing()
        else:
            self.release_device()
            self.message("Using the CPU for speech.")

    def release_device(self):
        if self.warming is not None:
            self.warming.close()
            self.warming=None
        if self.engine is not None:self.engine.release_gpu()

    def gpu_missing(self):
        self.release_device()
        self.use_gpu.set(False)
        self.message("GPU unavailable. Using the CPU.",True)

    def style_state(self):
        active=self.game_choice.get() and not self.busy
        self.style.configure(text=self.expression.get()+"  ▾",state="normal" if active else "disabled")

    def wording_state(self):
        muffled=self.voice=="Pyro" and self.mask_choice.get()
        if self.voice=="Pyro":
            self.description.config(text="Masked sounds   /   Clear Mumbles for words" if muffled
                                    else "English   /   Enable Mumbles for masked sounds")
        if muffled:
            self.check.pack_forget()
        elif not self.check.winfo_manager():
            self.check.pack(side="right",padx=(0,self.ui.px(17)))

    def refresh_text(self):
        content=self.field.get("1.0","end-1c")
        n=len(content)
        self.counter.config(text=f"{n:,} / {MAX_CHARS:,}",fg=DARKRUST if n>MAX_CHARS else MUTED)
        if content:self.hint.place_forget()
        else:self.hint.place(x=self.ui.px(4),y=self.ui.px(3))
        if not self.busy:self.clear.change(active=bool(n))

    def edited(self,event=None):
        if self.field.edit_modified():
            self.field.edit_modified(False);self.refresh_text()

    def erase(self):
        if not self.busy:
            self.field.delete("1.0","end");self.refresh_text();self.field.focus_set()

    def load_take(self,file,demo):
        self.player.stop()
        if self.reviewer:self.reviewer.close()
        self.take=None;self.demo=demo
        self.change_take.change(text=("Latest take" if demo else "Voice sample") if self.voice in self.takes else "",
                                active=self.voice in self.takes)
        self.change_take.pack_forget()
        self.review_button.pack_forget()
        if self.voice in self.takes:self.change_take.pack(side="right")
        self.caption.configure(text=self.voice+("   /   Voice sample" if demo else "   /   Latest take"))
        try:
            self.wave.load(file)
            self.time.configure(text=clocktext(self.wave.length))
            self.take=Path(file)
            if not demo and (notes:=self.reviews.get(self.voice)):
                self.review_button.change(text=f"Review ({len(notes)})")
                self.review_button.pack(side="right")
        except (OSError,ValueError,EOFError) as e:
            self.caption.config(text="Generate speech to preview a recording")
            self.wave.values=[];self.wave.paint();self.time.configure(text="0:00")
        self.play.change(active=self.take is not None)
        self.export.change(active=self.take is not None)

    def switch(self):
        if self.voice in self.takes:
            new=SAMPLES/(self.voice+".wav") if not self.demo else self.takes[self.voice]
            self.load_take(new,not self.demo)

    def review_take(self):
        if self.demo or not self.take or not self.reviews.get(self.voice):return
        self.player.stop()
        if self.reviewer:self.reviewer.win.lift();return
        self.reviewer=ReviewWindow(self,self.take,self.reviews[self.voice])

    def playback_progress(self,amount):
        self.wave.progress=amount
        self.wave.paint()
        self.time.config(text=clocktext(amount*self.wave.length))

    def reset_audio(self):
        self.play.change(icon="play");self.wave.progress=0.;self.wave.paint()
        self.time.configure(text=clocktext(self.wave.length))

    def toggle_audio(self):
        if not self.take:return
        if self.player.file==self.take:self.player.stop();return
        try:
            self.player.play(self.take,self.reset_audio,self.playback_progress)
            self.play.change(icon="stop")
        except (OSError,RuntimeError) as e:
            self.message("Windows could not play the WAV. You can still save it.",True)

    def save_as(self):
        if not self.take:return
        name=f"{self.voice} sample.wav" if self.demo else self.take.name
        dest=filedialog.asksaveasfilename(parent=self.root,title="Save a WAV copy",defaultextension=".wav",
                                            filetypes=[("WAV audio","*.wav")],initialfile=name)
        if dest:
            try:
                copy_wav(self.take,dest)
                self.message("Saved a WAV copy.")
            except (ValueError,OSError) as e:messagebox.showerror("Could not save",str(e),parent=self.root)

    def browse(self):
        try:
            self.player.stop()
            if self.browser:
                self.browser.win.lift();return
            if self.catalog is None:
                self.catalog=read_index(self.root)
                if not self.catalog:
                    self.catalog=None
                    return
            self.browser=LibraryWindow(self)
        except Exception as e:messagebox.showerror("Could not open the voice library",str(e),parent=self.root)

    def open_folder(self):
        try:
            OUTBOX.mkdir(parents=True,exist_ok=True)
            os.startfile(OUTBOX)
        except OSError as e:messagebox.showerror("Could not open Recordings",str(e),parent=self.root)

    def generate_key(self,event=None):
        if not self.busy:self.generate()
        return "break"

    def escape(self,event=None):
        if self.busy:self.cancel()
        else:self.player.stop()
        return "break"

    def primary(self):
        if self.busy:self.cancel()
        else:self.generate()

    def cancel(self):
        self.abort.set()
        self.action.change(text="Cancelling…",active=False)
        self.message("Finishing the current operation…")

    def paint_progress(self):
        c=self.progress;c.delete("all")
        c.create_rectangle(0,0,int(c.winfo_width()*self.fraction),c.winfo_height(),fill=RUST,outline="")

    def set_busy(self,value):
        self.busy=value
        self.field.configure(state="disabled" if value else "normal")
        self.mask.configure(state="disabled" if value else "normal")
        self.game_setting.configure(state="disabled" if value else "normal")
        self.style_state()
        self.check.configure(state="disabled" if value else "normal")
        self.gpu_switch.configure(state="disabled" if value else "normal")
        for b in self.buttons.values():b.change(active=not value)
        self.clear.change(active=not value and bool(self.field.get("1.0","end-1c")))
        if value:
            self.action.change(text="Cancel",icon="stop",kind="cancel")
            self.fraction=.015;self.progress.pack(fill="x",side="bottom",pady=(0,self.ui.px(7)))
            self.paint_progress()
        else:
            self.progress.pack_forget()
            self.action.change(active=True,text="Generate speech",icon="waves",kind="primary")
            self.field.focus_set()

    def generate(self):
        if self.busy:return
        text=self.field.get("1.0","end-1c")
        try:segments(text)
        except ValueError as e:
            self.message(str(e),True);self.field.focus_set();return
        self.player.stop()
        self.set_busy(True);self.abort.clear()
        self.message("Loading the local voice model…" if self.engine is None else "Generating speech…")
        options=(text,self.voice,self.mask_choice.get(),self.check_words.get(),self.game_choice.get(),
                 self.expression.get() if self.voice in TRAINED else "Auto",self.use_gpu.get())
        self.thread=threading.Thread(target=self.worker,args=options,daemon=True,name="speech")
        self.thread.start()

    def worker(self,text,voice,mask,check_words,game,delivery="Auto",gpu=False):
        def report(value,index,total):self.events.put(("progress",(value,index,total)))
        def announce(label,index,total):self.events.put(("phase",(label,index,total)))
        try:
            if self.engine is None:self.engine=Engine()
            if gpu and self.warming is not None:
                self.engine.gpu,self.warming=self.warming,None
            if self.abort.is_set():raise Cancelled()
            samples=self.engine.speak(text,voice,progress=report,cancel=self.abort.is_set,mask=mask,
                                      phase=announce,check_words=check_words,game=game,delivery=delivery,gpu=gpu)
            if self.abort.is_set():raise Cancelled()
            file=save_wav(samples,voice)
            self.events.put(("done",(file,tuple(self.engine.flagged))))
        except Cancelled:self.events.put(("cancel",None))
        except Exception as e:
            self.events.put(("error",str(e) or type(e).__name__))

    def poll(self):
        if not self.busy and self.warming is not None and self.warming.name is None and not self.warming.pending():
            try:
                self.warming.start(lambda:None)
                self.message("GPU ready · "+self.warming.name[:28])
            except Unavailable:self.gpu_missing()
        while True:
            try:kind,payload=self.events.get_nowait()
            except queue.Empty:break
            if kind=="progress":
                value,i,n=payload
                self.fraction=max(.015,value);self.paint_progress()
                continue
            if kind=="phase":
                label,i,n=payload
                if not self.abort.is_set():
                    self.message(f"{label}  ·  {i} of {n}…" if n>1 else f"{label}…")
                continue
            self.set_busy(False)
            if kind=="done":
                file,review=payload
                self.takes[self.voice]=file
                self.reviews[self.voice]=review
                self.load_take(file,False)
                fallback=self.engine.device=="CPU fallback"
                if fallback:self.use_gpu.set(False)
                status="GPU unavailable. Saved on CPU." if fallback else "Saved to Recordings · "+self.engine.device+"."
                if review:
                    desc="one phrase" if len(review)==1 else f"{len(review)} phrases"
                    status=("GPU unavailable. CPU used." if fallback else "Saved · "+self.engine.device+".")+f" Review {desc}."
                self.message(status,bool(review) or fallback)
            elif kind=="cancel":self.message("Cancelled. No file was saved.")
            else:
                self.message("Could not generate this take.",True)
                if not self.closing:messagebox.showerror("Generation failed",payload,parent=self.root)
            if self.closing:self.finish();return
        self.monitor=self.root.after(65,self.poll)

    def finish(self):
        self.release_device()
        # PhotoImage finalizers call Tcl. Release the theme while Tk is still alive.
        self.ui.pictures.clear()
        self.ui.icon=None
        self.root.destroy()

    def close(self):
        self.player.stop()
        if self.reviewer:self.reviewer.close()
        if self.browser:self.browser.close()
        if self.busy:
            self.closing=True;self.cancel();return
        self.root.after_cancel(self.monitor)
        self.finish()
