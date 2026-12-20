"""Optional local GPU helper. Keep driver initialization and failures outside Tk."""
import os
import json
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import time
from core import MODEL,np,session
GRAPHS=MODEL/"onnx"

class Unavailable(Exception):pass

class Worker:
    def __init__(self):
        if os.name!="nt" or sys.maxsize<=2**32:raise Unavailable("Windows x64 required")
        self.requests=queue.Queue()
        self.replies=queue.Queue()
        self.name=None
        self.sections=self.vocoder=self.front=None
        self.deadline=time.monotonic()+30
        self.process=subprocess.Popen(
            [sys.executable,"-E","-P","-B","-u",str(Path(__file__).with_name("cl_predict.py")),str(MODEL/"onnx")],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW|subprocess.IDLE_PRIORITY_CLASS)
        self.io=threading.Thread(target=self.transfer,name="GPU pipe",daemon=True)
        self.io.start()
        self.requests.put(((),64))

    def transfer(self):
        p=self.process
        try:
            with p.stdout,p.stdin:
                while True:
                    job=self.requests.get()
                    if job is None:return
                    parts,n=job
                    for b in parts:p.stdin.write(b)
                    p.stdin.flush()
                    result=p.stdout.read(n)
                    if len(result)!=n:raise EOFError()
                    self.replies.put(result)
        except Exception:
            self.replies.put(None)

    def receive(self,stop,end):
        while True:
            try:
                b=self.replies.get(timeout=.08)
                if b is None:raise Unavailable("GPU worker stopped")
                return b
            except queue.Empty:
                stop()
                if time.monotonic()>end:raise Unavailable("GPU timeout")

    def exchange(self,parts,n,stop,timeout=5):
        self.requests.put((parts,n))
        return self.receive(stop,time.monotonic()+timeout)

    def pending(self):
        return self.replies.empty() and time.monotonic()<self.deadline

    def start(self,stop):
        if self.name is not None:return
        hello=self.receive(stop,self.deadline)
        if not hello.startswith(b"GPU2"):raise Unavailable("GPU startup failed")
        self.name=hello[4:].decode("ascii","replace").strip()

    def begin(self,cache,position,lora,stop):
        if not 0<position<1024 or len(cache)!=48:raise Unavailable("Unsupported prompt")
        arrays=[a.numpy() for a in cache]
        if any(a.shape!=(1,16,position,64) or a.dtype!=np.float32 for a in arrays):
            raise Unavailable("Unsupported cache")
        ab=bytes(22*32*1024*4) if lora is None else lora.tobytes()
        if len(ab)!=22*32*1024*4:raise Unavailable("Invalid voice weights")
        parts=[b"P"+struct.pack("<I",position),*(a.tobytes() for a in arrays),ab]
        if self.exchange(parts,1,stop,10)!=b"K":raise Unavailable("GPU cache rejected")

    def step(self,x,stop):
        if x.shape!=(1,1,1024) or x.dtype!=np.float32:raise Unavailable("Unsupported embedding")
        b=self.exchange((b"S"+x.tobytes(),),6563*4,stop)
        scores=np.frombuffer(b,np.float32).copy()
        if not np.isfinite(scores).all() or scores.std()<.0001:raise Unavailable("Invalid GPU scores")
        return scores

    def verify(self,scores,ref):
        a=scores-scores.mean()
        b=ref-ref.mean()
        err=float(np.linalg.norm(a-b)/max(1.e-6,np.linalg.norm(b)))
        if not err<.08:raise Unavailable("GPU prediction mismatch")
        self.error=err

    def block(self,i,x,stop,base=None):
        stop()
        wave=base is not None
        n=256>>i if wave else 512 if i==28 else 256
        if x.ndim!=3 or x.shape[0]!=1 or x.shape[2]!=n or x.dtype!=np.float32:
            raise Unavailable("Unexpected GPU input")
        m=x.shape[1]
        if not 0<m or (wave and x.size>10_000_000) or (not wave and m>2048):
            raise Unavailable("GPU frame limit")
        parts=[struct.pack("<cBI",b"V" if wave else b"R",i,m),x.tobytes()]
        if wave:
            if base.shape!=x.shape or base.dtype!=np.float32:raise Unavailable("Invalid upsampling shape")
            parts.append(base.tobytes())
        b=self.exchange(parts,x.nbytes,stop,12)
        a=np.frombuffer(b,np.float32).reshape(x.shape)
        if not np.isfinite(a).all() or not a.any():raise Unavailable("Invalid GPU result")
        return a

    def spectrogram(self,feed,stop):
        if self.sections is None:
            self.ends=json.loads(Path(__file__).with_name("render.json").read_bytes())["ends"]
            self.sections=[session(GRAPHS/f"r{i}.onnx",3 if i==0 else 1) for i in range(29)]
        data=dict(feed)
        for i,part in enumerate(self.sections):
            stop()
            outputs=part.run(None,{k.name:data[k.name] for k in part.get_inputs()})
            if i==28:return outputs[0]
            data.update((k.name,v) for k,v in zip(part.get_outputs(),outputs))
            if not i and data["/Where_6_output_0"].any():raise Unavailable("Padded prompt")
            data[self.ends[i]]=self.block(i,outputs[0],stop)

    def waveform(self,mel,stop):
        if self.vocoder is None:
            self.vocoder=[session(GRAPHS/f"v{i}.onnx",2 if i in (0,3) else 1) for i in range(4)]
        x,*src=self.vocoder[0].run(None,{"/Slice_7_output_0":mel})
        for i,part in enumerate(self.vocoder[1:]):
            y=self.block(i,src[i].transpose(0,2,1),stop,x.transpose(0,2,1))
            x=part.run(None,{part.get_inputs()[0].name:y.transpose(0,2,1).copy()})[0]
        return x.reshape(-1)

    def listen(self,feed,stop):
        if self.front is None:self.front=session(GRAPHS/"listen.onnx",2)
        return self.block(28,self.front.run(None,feed)[0],stop)

    def close(self):
        p=self.process
        self.requests.put(None)
        try:
            try:p.wait(timeout=.4)
            except subprocess.TimeoutExpired:
                # Only the private helper created above. Never signal other apps.
                p.kill()
                p.wait(timeout=2)
            self.io.join(timeout=.2)
        except (OSError,subprocess.TimeoutExpired):pass
