"""Compare uncertain phrases and play their exact spans from the saved recording."""
import tempfile
from pathlib import Path
from difflib import SequenceMatcher
import re
import wave
from tkinter import messagebox
from widgets import tk,Button,PAPER,WHITE,INK,MUTED,EDGE,ADOBE
from core import RATE

def difference_ranges(requested,heard):
    # Preserve the two original spellings and ignore punctuation and case.
    parts=[list(re.finditer(r"\w+(?:['’]\w+)*",text)) for text in (requested,heard)]
    seq=[[m[0].casefold().replace("’","'") for m in row] for row in parts]
    for action,i,j,k,l in SequenceMatcher(None,*seq,autojunk=False).get_opcodes():
        if action=="equal":continue
        for which,start,end in ((0,i,j),(1,k,l)):
            if end>start:yield which,parts[which][start].start(),parts[which][end-1].end()

def excerpt(source,part,dest):
    with wave.open(str(source),"rb") as src:
        if (src.getframerate(),src.getnchannels(),src.getsampwidth())!=(RATE,1,2):
            raise ValueError("The recording format has changed.")
        if not 0<=part.start<part.end<=src.getnframes():
            raise ValueError("The selected phrase no longer fits this file.")
        src.setpos(part.start)
        data=src.readframes(part.end-part.start)
        if len(data)!=(part.end-part.start)*2:raise ValueError("Incomplete recording.")
    with wave.open(str(dest),"wb") as dst:
        dst.setparams((1,2,RATE,0,"NONE","not compressed"))
        dst.writeframes(data)

class ReviewWindow:
    def __init__(self,app,file,issues):
        self.app=app
        self.file=file
        self.issues=issues
        self.index=0
        self.playing=False
        self.temp=tempfile.TemporaryDirectory(prefix="MercenaryReview-")
        self.preview=Path(self.temp.name)/"phrase.wav"
        ui=app.ui;p=ui.px
        self.win=win=tk.Toplevel(app.root)
        win.title(app.voice+"  /  Check wording")
        win.configure(bg=PAPER)
        win.transient(app.root)
        win.protocol("WM_DELETE_WINDOW",self.close)
        win.bind("<Escape>",lambda e:self.close())
        win.bind("<Left>",lambda e:self.move(-1))
        win.bind("<Right>",lambda e:self.move(1))
        w,h=p(585),p(429)
        x=max(0,app.root.winfo_rootx()+(app.root.winfo_width()-w)//2)
        y=max(0,app.root.winfo_rooty()+(app.root.winfo_height()-h)//2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.minsize(w,h)
        head=tk.Frame(win,bg=PAPER)
        head.pack(fill="x",padx=p(23),pady=(p(18),p(4)))
        self.title=ui.label(head,"",23,INK,bold=True)
        self.title.pack(side="left")
        self.count=ui.label(head,"",14,MUTED)
        self.count.pack(side="right")
        ui.label(win,"The recognizer may have misheard this line. Play it to check.",
                 14,MUTED).pack(anchor="w",padx=p(24),pady=(0,p(16)))
        actions=tk.Frame(win,bg=PAPER)
        actions.pack(side="bottom",fill="x",padx=p(23),pady=p(18))
        self.play=Button(actions,ui,"Play phrase",self.toggle,icon="play",kind="primary",width=143)
        self.play.pack(side="left")
        self.close_button=Button(actions,ui,"Done",self.close,width=83)
        self.close_button.pack(side="right")
        self.next=Button(actions,ui,"",lambda:self.move(1),icon="forward",width=43)
        self.prev=Button(actions,ui,"",lambda:self.move(-1),icon="back",width=43)
        if len(issues)>1:
            self.next.pack(side="right",padx=(p(6),p(15)))
            self.prev.pack(side="right")
        panel=tk.Frame(win,bg=EDGE,padx=1,pady=1)
        panel.pack(fill="both",expand=True,padx=p(23))
        def passage(label):
            section=tk.Frame(panel,bg=WHITE)
            section.pack(fill="both",expand=True)
            ui.label(section,label,12,MUTED,bold=True).pack(anchor="w",padx=p(16),pady=(p(10),p(4)))
            text=tk.Text(section,font=ui.font(16),height=2,width=1,bg=WHITE,fg=INK,highlightthickness=0,
                         wrap="word",relief="flat",padx=0,pady=0,bd=0,cursor="arrow",takefocus=0)
            text.tag_configure("difference",background=ADOBE,font=ui.font(16,True))
            text.pack(fill="both",expand=True,padx=p(16),pady=(0,p(8)))
            return text
        self.desired=passage("REQUESTED")
        tk.Frame(panel,bg=EDGE,height=1).pack(fill="x")
        self.actual=passage("RECOGNIZER HEARD")
        self.move(0)
        self.play.focus_set()

    def move(self,step):
        if not 0<=self.index+step<len(self.issues):return
        self.stop()
        self.index+=step
        part=self.issues[self.index]
        self.title.config(text=f"{self.app.voice}   /   Part {part.number}")
        self.count.config(text=f"{self.index+1} of {len(self.issues)} to review")
        self.prev.change(active=self.index>0)
        self.next.change(active=self.index+1<len(self.issues))
        for area,content in ((self.desired,part.requested),(self.actual,part.heard or "No words recognized")):
            area.config(state="normal")
            area.delete("1.0","end")
            area.insert("1.0",content)
            area.config(state="disabled")
            area.yview_moveto(0)
        for side,start,end in difference_ranges(part.requested,part.heard):
            area=(self.desired,self.actual)[side]
            area.tag_add("difference",f"1.0+{start}c",f"1.0+{end}c")

    def finished(self):
        self.playing=False
        self.play.change(text="Play phrase",icon="play")

    def stop(self):
        if self.playing:self.app.player.stop()

    def toggle(self):
        if self.playing:self.stop();return
        try:
            excerpt(self.file,self.issues[self.index],self.preview)
            self.app.player.play(self.preview,self.finished)
            self.playing=True
            self.play.change(text="Stop",icon="stop")
        except (OSError,ValueError,RuntimeError,wave.Error,EOFError) as exc:
            messagebox.showerror("Could not play this phrase",str(exc),parent=self.win)

    def close(self):
        self.stop()
        self.temp.cleanup()
        self.app.reviewer=None
        self.win.destroy()

