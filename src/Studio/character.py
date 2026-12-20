"""Speech performance, masked vocalization and acoustic models for the local studio."""
from pathlib import Path
import hashlib
import json
import re
from core import np,START,ort

ROOT=Path(__file__).resolve().parent/"characters"
TRAINED=("Scout","Soldier","Demoman","Heavy","Engineer","Medic","Sniper","Spy")
STYLES=("ordinary","quiet","forceful","laugh","special")
CHOICES=("Auto","Regular","Quiet","Shout")

def read_model(voice,profile):
    if voice not in TRAINED+("Pyro",):raise ValueError("Choose a mercenary.")
    spec=json.loads((ROOT/"voices.json").read_bytes())[voice]
    if hashlib.sha256(profile["features"].tobytes()).hexdigest()!=spec["reference"]:
        raise ValueError("The voice model does not match its reference. Keep the Studio folder together.")
    f=ROOT/(voice+".npz")
    with f.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=spec["sha256"]:
            raise ValueError("Incomplete performance model for "+voice)
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as data:p=dict(data)
    shapes={"bias":(6563,),"vector":(1,192),"tone":(6,81,80)}
    if voice in TRAINED:
        shapes.update(prefix=(24,2,16,151,64),styles=(5,24,2,16,5,64),lora=(22,2,2,8,1024))
    for k,shape in shapes.items():
        if p[k].shape!=shape or not np.isfinite(p[k]).all():
            raise ValueError("Damaged "+voice+" model, "+k)
        p[k]=p[k].astype("float32",copy=False)
    p["settings"]=spec
    p["temperature"]=float(spec["temperature"])
    if voice=="Pyro":
        n=p["target"].size
        if (p["space"].shape!=(6563,160) or not 2000<n<14000 or p["energy"].shape!=(6563,) or
            p["target"].min()<0 or p["target"].max()>=START or
            any(p[k].shape!=(n,) for k in ("amp","penalty","role","cont")) or p["cont"][0]):
            raise ValueError("Damaged Pyro sound bank")
        p["space"]=p["space"].astype("float32")
    return p

def as_value(x):
    return ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(x))
def weights(arr):
    z={}
    for j in range(22):
        for i,tag in enumerate(("q","v")):
            a,b=arr[j,i]
            key="voice."+str(j+2)+"."+tag
            z[key+".A"]=as_value(a.T)
            z[key+".B"]=as_value(b)
    return z
def delivery(text,mode="Auto"):
    if mode not in CHOICES:raise ValueError("Unknown delivery setting")
    if re.fullmatch(r"\s*\[(?:chuckle|laugh)\][.?! ]*",text):return 3
    if re.fullmatch(r"\s*\[[a-z ]+\][.?! ]*",text):return 4
    if mode!="Auto":return CHOICES.index(mode)-1
    if "!" in text and (text.rstrip().endswith("!") or len(text)<55):return 2
    return 0
def select(profile,text,mode="Auto"):
    if "settings" not in profile:return profile
    style=delivery(text,mode)
    out=profile.copy()
    out["style"]=style
    settings=profile["settings"]
    if "styles" in out:
        prefix=out["prefix"].copy()
        view=prefix[:,:,:,1:].reshape(24,2,16,5,30,64)
        view+=np.float32(settings["expression"])*out["styles"][style][:,:,:,:,None,:]
        out["prefix"]=prefix.reshape(48,1,16,151,64)
    tone=out["tone"]
    mix=np.float32(settings["tone_style"])
    out["adapter"]=tone[0]+(tone[style+1]-tone[0])*mix
    return out
def adjust_mel(mel,profile):
    if "adapter" not in profile or not profile["settings"]["tone_strength"]:return mel
    x=mel[0].T
    a=profile["adapter"]
    delta=x@a[:80]+a[80]
    amount=np.clip((x.max(axis=1,keepdims=True)+6.2)*.28,.04,1.)*np.float32(profile["settings"]["tone_strength"])
    return np.clip(x+np.clip(delta,-1.85,1.85)*amount,-11.513,2.9).T[None].copy()
def mumbles(tokens,bank):
    # A dynamic program follows the timing of the generated speech. Successive
    # frames may advance, sustain, or move to another compatible masked sound.
    y=tokens[0]
    t=bank["target"];space=bank["space"]
    score=space[y]@space[t].T
    score-=np.float32(.67)*np.square(bank["energy"][y,None]-bank["amp"][None])
    if bank.get("style")==3:score-=np.float32(.55)*(bank["role"]!=1)[None]
    elif bank.get("style")==4:score-=np.float32(.22)*(bank["role"]==0)[None]
    else:score-=bank["penalty"][None]
    back=np.empty(score.shape,np.int32)
    val=score[0]
    idx=np.arange(len(t),dtype=np.int32)
    jump=bank["settings"]["jump"]
    for i in range(1,len(y)):
        best=val.argmax()
        seq=np.where(bank["cont"],np.roll(val,1),-np.inf)
        opts=np.stack([seq,val-.20,np.full_like(val,val[best]-jump)])
        choose=opts.argmax(0)
        back[i]=np.where(choose==0,idx-1,np.where(choose==1,idx,best))
        val=opts.max(0)+score[i]
    states=[val.argmax()]
    for i in range(len(y)-1,0,-1):states.append(back[i,states[-1]])
    return t[states[::-1]][None]

