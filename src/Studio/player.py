"""Asynchronous playback of complete local WAVs, with no global volume changes."""
from pathlib import Path
import time
import wave
import winsound
from core import np
from widgets import *

def peaks(file,bars=560):
    with wave.open(str(file),"rb") as f:
        if f.getsampwidth()!=2 or f.getnchannels()!=1: raise ValueError("Expected a mono 16-bit WAV.")
        n=f.getnframes()
        seconds=n/f.getframerate()
        # Read bounded blocks for long scripts.
        step=max(1,(n+bars-1)//bars)
        heights=[]
        for i in range(0,n,step):
            pcm=np.frombuffer(f.readframes(step),dtype="<i2")
            heights.append(max(abs(int(pcm.min())),abs(int(pcm.max()))))
        if not heights: raise ValueError("This WAV is empty.")
    a=np.array(heights,dtype="float32")
    return np.power(a/max(a.max(),1),.70),seconds

class Player:
    def __init__(self,root):
        self.root=root
        self.tick_id=None
        self.end=None
        self.update=None
        self.file=None
    def stop(self):
        if self.tick_id:self.root.after_cancel(self.tick_id);self.tick_id=None
        if self.file is not None:
            self.file=None
            winsound.PlaySound(None,0)
            finish=self.end
            self.end=None
            if finish:finish()
    def play(self,file,finish,update=None):
        self.stop()
        with wave.open(str(file),"rb") as f:
            length=f.getnframes()/f.getframerate()
        winsound.PlaySound(str(file),winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_NODEFAULT)
        self.file=file
        self.end=finish
        self.update=update
        started=time.monotonic()
        def tick():
            self.tick_id=None
            progress=min(1,(time.monotonic()-started)/max(length,.001))
            if self.update:self.update(progress)
            if progress>=1 and time.monotonic()-started>=length+.16:
                self.file=None
                done=self.end
                self.end=None
                if done:done()
            else:self.tick_id=self.root.after(50,tick)
        tick()

class Waveform(tk.Canvas):
    def __init__(self,master,ui):
        super().__init__(master,bg=master["bg"],highlightthickness=0,bd=0,height=ui.px(57),width=1)
        self.ui=ui
        self.values=[]
        self.length=0.
        self.progress=0.
        self.bind("<Configure>",self.paint)
    def load(self,file):
        self.progress=0.
        self.values,self.length=peaks(file)
        self.paint()
    def paint(self,event=None):
        self.delete("all")
        px=self.ui.px
        n=len(self.values)
        w,h=self.winfo_width(),self.winfo_height()
        if not n or w<6:return
        columns=max(1,w//max(3,px(5)))
        for i in range(columns):
            start=i*n//columns
            end=max(start+1,(i+1)*n//columns)
            level=self.values[start:end].max()
            dy=max(px(1),int(level*h*.46))
            x=int((i+.5)*w/columns)
            color=EMBER if i<self.progress*columns else ("#778582" if self.progress else "#BCC7C0")
            self.create_line(x,h//2-dy,x,h//2+dy,fill=color,width=max(1,px(2)),capstyle="round")
