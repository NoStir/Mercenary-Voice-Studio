"""English text to a complete PCM WAV, using only local model and class files."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import re
import secrets
import struct
import unicodedata
import wave
from typing import NamedTuple

from core import HERE, ROOT, MODEL, PROFILES, RATE, START, STOP, SILENCE, np, graph, session, tokenizer, ort
from library import CLASSES
from delivery import readable,phrase_lines
from character import TRAINED, CHOICES, read_model, select, weights, mumbles, adjust_mel
from accelerator import Worker,Unavailable

from localdata import DATA
OUTBOX = DATA/"Recordings"
MAX_CHARS = 5000
MAX_PART = 155

class Cancelled(Exception): pass
class SpeechError(Exception): pass

class ReviewPart(NamedTuple):
    number: int
    requested: str
    heard: str
    start: int
    end: int

def normalize(text):
    if len(text)>MAX_CHARS: raise ValueError(f"Please use {MAX_CHARS:,} characters or fewer per file.")
    text=unicodedata.normalize("NFKC",text)
    text=text.translate(str.maketrans({"’":"'","‘":"'","“":'"',"”":'"',"—":", ","–":", ","…":"...","\r":"\n"}))
    text=re.sub(r"[\x00-\x09\x0b-\x1f\x7f]"," ",text)
    text=re.sub(r"(?i)\bTF2\b","T F two",text)
    text=re.sub(r"\bMvM\b","M V M",text)
    text=re.sub(r"(?i)<\|endoftext\|>"," ",text)
    if not any(c.isalnum() for c in text): raise ValueError("Type a line for the mercenary to say.")
    return text

def segments(text,short=False):
    chunks=[]
    raw=normalize(text)
    if short:raw=re.sub(r"[,;:]\s+(?=[A-Z]{2,}\s+[A-Z]{2,}\b)",".\n",raw)
    script=readable(raw)
    lines=script.splitlines()
    if short:lines=[s for line in lines for s in phrase_lines(line)]
    for paragraph in lines:
        line=" ".join(paragraph.split())
        if not line: continue
        # Prefer complete sentences. Fall back to clause boundaries, spaces, then hard splits.
        while len(line)>MAX_PART:
            part=line[:MAX_PART+1]
            place=None
            for rule in [r'[.!?]["\x27]?\s',r'[,;:]\s',r'\s']:
                candidates=[m.end()-1 for m in re.finditer(rule,part) if m.end()>MAX_PART//3]
                if candidates: place=candidates[-1];break
            at=place or MAX_PART
            chunks.append(line[:at].strip());line=line[at:].strip()
        if line: chunks.append(line)
    out=[]
    for chunk in chunks:
        if not any(c.isalnum() for c in chunk): continue
        if chunk[0].islower(): chunk=chunk[0].upper()+chunk[1:]
        if chunk[-1] not in '.?!"\x27]': chunk+='.'
        out.append(chunk)
    if not out: raise ValueError("Please enter some words.")
    return out

def load_profile(name):
    if name not in CLASSES: raise ValueError("Unknown class")
    path=PROFILES/f"{name}.npz"
    if not path.is_file(): raise SpeechError("Missing profile for "+name+". Keep the Studio folder together.")
    with np.load(path,allow_pickle=False) as f:
        profile={k:f[k] for k in ("features","tokens","vector","mel","bias","temperature")}
    if name=="Pyro":
        profile["mask"]=np.load(PROFILES/"mask.npy",allow_pickle=False)
        if profile["mask"].shape!=(513,) or not np.isfinite(profile["mask"]).all():
            raise SpeechError("The Pyro mask filter is invalid.")
    if profile["bias"].shape!=(6563,) or profile["vector"].shape!=(1,192):
        raise SpeechError("Profile is inconsistent. Check the file for "+name+".")
    return profile

def sample(scores, history, rng, temperature):
    # Penalize repeated audio IDs, then sample from the high-probability region.
    scores[START]=-np.inf
    if history:
        ids=np.array(history[-150:],np.int64)
        used=scores[ids]
        scores[ids]=np.where(used<0,used*1.18,used/1.18)
    if not temperature: return int(np.argmax(scores))
    selected=np.argpartition(scores,-1000)[-1000:]
    selected=selected[np.argsort(scores[selected])[::-1]]
    p=np.exp((scores[selected]-scores[selected[0]])/temperature,dtype=np.float64)
    cdf=np.cumsum(p)
    k=min(len(p)-1,int(np.searchsorted(cdf,.94*cdf[-1])))
    return int(selected[np.searchsorted(cdf,rng.random()*cdf[k])])

def check_stop(cancel):
    if cancel and cancel(): raise Cancelled("Cancelled")

def output_audio(raw):
    if not np.isfinite(raw).all() or len(raw)<RATE*.12 or np.max(abs(raw))<.003:
        raise SpeechError("The speech model returned no usable audio. Try a longer phrase.")
    raw=raw.astype(np.float32,copy=True)
    raw-=np.mean(raw)
    block=RATE//100
    rms=np.sqrt(np.mean(raw[:len(raw)//block*block].reshape(-1,block)**2,axis=1))
    act=np.flatnonzero(rms>max(.0006,float(rms.max())*.008))
    if not len(act): raise SpeechError("The output is silent.")
    raw=raw[max(0,act[0]-6)*block:(act[-1]+10)*block]
    # Small fades prevent clicks without chopping leading or trailing consonants.
    fade=min(240,len(raw)//3)
    raw[:fade]*=np.linspace(0,1,fade)
    raw[-fade:]*=np.linspace(1,0,fade)
    raw*=min(.12/np.sqrt(np.mean(rms[act]**2)),.93/np.max(abs(raw)))
    return raw

def as_ort(a):
    return ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(a))

def pcm16(samples):
    return np.round(samples*32767).astype("<i2")

def review_audio(samples):
    # Match the exact waveform a reader will get from this take's 16-bit WAV.
    return pcm16(samples).astype(np.float32)*(1.0/32768)

class Engine:
    def __init__(self,threads=3,*,graphs=None):
        self.gpu=None
        self.device="CPU"
        self.gpu_error=None
        self.listener=None
        self.threads=max(1,min(threads,3))
        self.review=[]
        self.flagged=[]
        self.comparisons=[]
        self.tok=tokenizer()
        self.embed=graph("embed_tokens",1)
        folder=Path(graphs) if graphs else MODEL/"onnx"
        self.lm=session(folder/"adapted.onnx",self.threads)
        self.folder=folder
        self._mel=self._vocoder=None
        self.standard=weights(np.zeros((22,2,2,8,1024),np.float32))
        self.kv=[i.name for i in self.lm.get_inputs() if i.name.startswith("past_key_values.")]
        self.outputs=[o.name for o in self.lm.get_outputs()]
        if [n.replace("present.","past_key_values.") for n in self.outputs[1:]]!=self.kv:
            raise SpeechError("Unexpected model cache layout")
        self.zero=as_ort(np.empty((1,16,0,64),np.float32))

    @property
    def mel(self):
        if self._mel is None:self._mel=session(self.folder/"mel.onnx",self.threads)
        return self._mel

    @property
    def vocoder(self):
        if self._vocoder is None:self._vocoder=session(self.folder/"vocoder.onnx",self.threads)
        return self._vocoder

    def release_gpu(self):
        worker,self.gpu=self.gpu,None
        if worker is not None:worker.close()

    def fallback(self,exc):
        self.gpu_error=str(exc)
        self.device="CPU fallback"
        self.release_gpu()

    def tokenize(self, text):
        ids=self.tok.encode(text).ids
        if ids[-2:]!=[50256,50256] or len(ids)>1024: raise SpeechError("Tokenizer rejected this text")
        return np.array([ids],np.int64)

    def predict(self, text, profile, rng, temperature=.65, cancel=None, report=None):
        trained=profile.get("weights",self.standard)
        ids=self.tokenize(text)
        em=self.embed.run(None,{"input_ids":ids})[0]
        if "prefix" in profile:
            x=em
            position=profile["prefix"].shape[3]
            past={k:as_ort(a) for k,a in zip(self.kv,profile["prefix"],strict=True)}
        else:
            x=np.concatenate((profile["features"],em),axis=1)
            past=dict.fromkeys(self.kv,self.zero)
            position=0
        history=[]
        budget=min(640,max(100,55+int(len(text)*3.1),int(ids.size*10)))
        rough=max(20,int(len(text)*1.82))
        mask=np.ones((1,budget+position+x.shape[1]),dtype=np.int64)
        pos=np.arange(mask.shape[1],dtype=np.int64)[None]
        def stop():check_stop(cancel)
        def cpu():
            feeds=dict(inputs_embeds=as_ort(x),attention_mask=as_ort(mask[:,:last]),
                       position_ids=as_ort(pos[:,position:last]),**past,**trained)
            return self.lm.run_with_ort_values(self.outputs,feeds)
        for i in range(budget):
            check_stop(cancel)
            last=position+x.shape[1]
            if self.gpu is not None and i:
                if i==1:
                    if position+budget-1>1024:raise Unavailable("Long prompt")
                    self.gpu.begin(cache,position,profile.get("lora"),stop)
                scores=self.gpu.step(x,stop)
                if i==1:
                    self.gpu.verify(scores,cpu()[0].numpy()[0,-1])
                    past.clear()
                    del cache
            else:
                logits,*cache=cpu()
                scores=logits.numpy()[0,-1].copy()
                past=dict(zip(self.kv,cache))
            if not np.isfinite(scores).all(): raise SpeechError("Invalid speech token scores.")
            scores+=profile["bias"]
            tok=sample(scores,history,rng,temperature)
            if tok==STOP:
                if len(history)<4: raise SpeechError("The voice stopped too early. Try another take.")
                return np.array([history],np.int64)
            history.append(tok)
            if report and i%5==0: report(min(.86,i/rough*.80))
            position=last
            x=self.embed.run(None,{"input_ids":np.array([[tok]],np.int64)})[0]
        raise SpeechError("The voice did not finish the line. Add punctuation or split it into shorter sentences.")

    def decode(self, tokens, profile, stop=lambda:None):
        sequence=np.concatenate([profile["tokens"],tokens,np.full((1,3),SILENCE,np.int64)],axis=1)
        feed=dict(speech_tokens=sequence,speaker_embeddings=profile["vector"],speaker_features=profile["mel"])
        if self.gpu is not None:
            try:
                mel=self.gpu.spectrogram(feed,stop)
                stop()
                return output_audio(self.gpu.waveform(adjust_mel(mel,profile),stop))
            except Cancelled:
                self.release_gpu()
                raise
            except Exception as exc:
                self.fallback(exc)
                stop()
        mel=self.mel.run(None,feed)[0]
        raw=self.vocoder.run(None,{"/Slice_7_output_0":adjust_mel(mel,profile)})[0].reshape(-1)
        return output_audio(raw)

    def speak(self, text, voice, *, seed=None, progress=None, cancel=None, profile=None, temperature=None,
              mask=True, check_words=True, phase=None,game=True,delivery="Auto",gpu=False):
        if voice not in CLASSES: raise ValueError("Choose a mercenary.")
        if delivery not in CHOICES:raise ValueError("Unknown delivery setting")
        tuned=game and voice in TRAINED and (profile is None or "settings" in profile)
        masked=voice=="Pyro" and mask and (profile is None or "target" in profile)
        chunks=segments(text,short=tuned or masked)
        if profile is None:
            profile=load_profile(voice)
            if tuned or voice=="Pyro":profile.update(read_model(voice,profile))
        if "lora" in profile:
            profile=dict(profile,weights=weights(profile["lora"]))
        if masked:
            check_words=False
        if temperature is None:temperature=float(profile["temperature"])
        if not 0<=temperature<=1: raise ValueError("Invalid voice sampling temperature.")
        gen=np.random.default_rng(seed)
        parts=[]
        self.review=[]
        self.flagged=[]
        self.comparisons=[]
        offset=0
        pause=np.zeros(int(RATE*.22),np.float32)
        self.gpu_error=None
        self.device="GPU" if gpu else "CPU"
        if not gpu:self.release_gpu()
        elif self.gpu is None or self.gpu.name is None:
            check_stop(cancel)
            if phase:phase("Starting GPU",1,len(chunks))
            try:
                if self.gpu is None:self.gpu=Worker()
                self.gpu.start(lambda:check_stop(cancel))
            except Cancelled:
                self.release_gpu()
                raise
            except (OSError,Unavailable) as exc:self.fallback(exc)
        if check_words:
            from wording import Listener,cost
            check_stop(cancel)
            if self.listener is None:self.listener=Listener(min(2,self.threads))
        def stop():check_stop(cancel)
        def recognize(raw):
            pcm=review_audio(raw)
            if self.gpu is not None:
                def encode(feed,checkpoint):
                    try:return self.gpu.listen(feed,checkpoint)
                    except Cancelled:
                        self.release_gpu()
                        raise
                    except Exception as exc:
                        self.fallback(exc)
                        checkpoint()
                        return self.listener.enc.run(None,feed)[0]
                return self.listener.recognize(pcm,stop,encoder=encode)
            return self.listener.recognize(pcm,stop)
        for i,chunk in enumerate(chunks):
            phrase=select(profile,chunk,delivery)
            def update(amount):
                if progress: progress((i+amount)/len(chunks), i+1, len(chunks))
            def announce(label):
                if phase:phase(label,i+1,len(chunks))
            def take(temp,start,span):
                state=gen.bit_generator.state
                def predict():
                    return self.predict(chunk,phrase,gen,temp,cancel,lambda f:update(start+f*span))
                try:tokens=predict()
                except Cancelled:
                    self.release_gpu()
                    raise
                except Unavailable as exc:
                    self.fallback(exc)
                    gen.bit_generator.state=state
                    check_stop(cancel)
                    announce("GPU unavailable, using CPU")
                    tokens=predict()
                check_stop(cancel)
                update(start+.9*span)
                if masked:tokens=mumbles(tokens,phrase)
                announce("Rendering audio on "+("GPU" if self.gpu else "CPU"))
                signal=self.decode(tokens,phrase,stop)
                check_stop(cancel)
                return signal
            update(0)
            announce("GPU unavailable, using CPU" if self.gpu_error else
                     ("Generating mumbles" if masked else "Generating speech")+" on "+self.device)
            raw=take(temperature,0,.72 if check_words else 1)
            if i:
                parts.append(pause)
                offset+=len(pause)
            if check_words:
                announce("Checking wording on "+("GPU" if self.gpu else "CPU"))
                update(.73)
                heard=recognize(raw)
                first=cost(chunk,heard)
                second=None
                if first:
                    # Rank a contrasting delivery of this part only. Never alter the requested text.
                    announce("Comparing two takes")
                    try:
                        alternate=take(.4 if temperature>.5 else .59,.75,.21)
                        next_heard=recognize(alternate)
                        second=cost(chunk,next_heard)
                        if second<first:
                            raw,heard=alternate,next_heard
                    except SpeechError:
                        # Retain the completed first take and mark it for a listening check.
                        pass
                self.comparisons.append((first,second))
                if first and second!=0:
                    self.review.append(i+1)
                    self.flagged.append(ReviewPart(i+1,chunk,heard,offset,offset+len(raw)))
            check_stop(cancel)
            parts.append(raw)
            offset+=len(raw)
            update(1)
        return np.concatenate(parts)

def save_wav(samples,voice,directory=OUTBOX):
    if voice not in CLASSES: raise ValueError("Unknown class")
    if samples.ndim!=1 or len(samples)==0 or not np.isfinite(samples).all() or np.max(abs(samples))>1:
        raise ValueError("Invalid waveform.")
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    number=datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path=directory/f"{voice}_{number}_{secrets.token_hex(3)}.wav"
    tmp=path.with_suffix(".writing")
    pcm=pcm16(samples)
    try:
        with tmp.open("xb") as out:
            with wave.open(out,"wb") as f:
                f.setparams((1,2,RATE,0,"NONE","not compressed"))
                f.writeframes(pcm.tobytes())
            notes=f"AI-generated speech | Mercenary Voice Studio | {voice}".encode("ascii")+b"\x00"
            info=b"INFOICMT"+struct.pack("<I",len(notes))+notes+b"\0"*(len(notes)%2)
            out.write(b"LIST"+struct.pack("<I",len(info))+info)
            length=out.tell()
            out.seek(4)
            out.write(struct.pack("<I",length-8))
        tmp.rename(path)
    except Exception:
        if tmp.is_file(): tmp.unlink()
        raise
    return path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("class_name",choices=CLASSES)
    parser.add_argument("text")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--gpu",action="store_true",help="Try local GPU speech, rendering and wording checks with CPU fallback.")
    parser.add_argument("--lighter-mask",action="store_true",help="Use clear English for Pyro.")
    parser.add_argument("--basic",action="store_true",help="Use the original class conditioning without the learned performance.")
    parser.add_argument("--delivery",choices=CHOICES,default="Auto",help="Performance for a speaking class.")
    parser.add_argument("--no-check",action="store_true",help="Skip the optional wording check.")
    args=parser.parse_args()
    segments(args.text)
    engine=Engine()
    try:
        audio=engine.speak(args.text,args.class_name,seed=args.seed,mask=not args.lighter_mask,check_words=not args.no_check,game=not args.basic,delivery=args.delivery,gpu=args.gpu)
        if args.gpu:print(engine.device,engine.gpu_error or engine.gpu.name)
    finally:engine.release_gpu()
    print(save_wav(audio,args.class_name))
    if engine.review:print("Listen back to the wording in parts",*engine.review)
if __name__=="__main__": main()
