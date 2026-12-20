"""Local class-specific performance conditioning for Mercenary Voice Studio."""
from pathlib import Path
import json
import re
import hashlib
from core import np,START

ROOT=Path(__file__).resolve().parent/"performance"
TRAINED=("Scout","Soldier","Demoman","Heavy","Medic","Spy")
_NAMES={k.upper():k for k in TRAINED+("Pyro","Engineer","Sniper")}
# Keep short initials and acronyms intact. Only fold common short words in capitalized passages.
_SHORT=set("A AN AND ARE AS AT BE BIG BUT BY CAN DID DIE DO FOR GET GO GOT HAD HAS HE HER HEY HIM HIS HOW IF IN IS IT ITS LET MAY ME MEN MY NO NOT NOW OF OFF OH ON OR OUR OUT PUT RUN SAY SEE SHE SO THE TO TOO UP US WAS WE WHO WHY WIN YES YOU".split())
_KEEP=set("USA USSR NATO NASA HTTP HTTPS JPEG JSON ASAP HTML ASCII YMCA ADHD ROFL AWOL BLU RED TF AI CPU GPU HUD MVP RPG SFM DNA CPR HP OK EU UK US PC TNT VHS BBQ GPS VIP PDF FBI CIA FAQ LOL".split())

def readable(text):
    def change(m):
        w=m[0]
        if w in _NAMES:return _NAMES[w]
        if w in _KEEP:return w
        if w in ("I'M","I'LL","I'VE","I'D"):return 'I'+w[1:].lower()
        if w in _SHORT or len(w)>=4 or "'" in w:return w.lower()
        return w
    def phrase(m):
        s=m[0]
        s=re.sub(r"\b[A-Z]+(?:'[A-Z]+)?\b",change,s)
        return re.sub(r"^(\s*[\x22']?)([a-z])",lambda z:z[1]+z[2].upper(),s)
    # Punctuation keeps question and command intonation while common shouted
    # words receive the tokenizer's normal whole-word spelling.
    return re.sub(r'[^.?!\n]+',phrase,text)

def phrase_lines(line):
    # Short natural units keep each prediction close to the length of its training dialogue.
    sentences=re.split(r'(?<=[!?])\s+|(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bSt\.)(?<!\b[A-Z]\.)(?<=\.)\s+(?=[A-Z"\x27])',line)
    result=[]
    for s in sentences:
        if result and len(result[-1])+len(s)<80 and (len(result[-1])<21 or len(s)<22):
            result[-1]+=" "+s
        else:result.append(s)
    units=[]
    for part in result:
        while len(part)>88:
            stops=[m.start() for m in re.finditer(r"[,;:]\s+",part) if 24<=m.start()<=85 and len(part)-m.end()>=23]
            if not stops:break
            pivot=min(stops,key=lambda k:abs(k-len(part)*.5))
            units.append(part[:pivot]+".")
            part=part[pivot+1:].lstrip()
        units.append(part)
    return units

def apply_prefix(profile,voice):
    if voice not in TRAINED:raise ValueError("Unknown performance")
    spec=json.loads((ROOT/"voices.json").read_bytes())[voice]
    if hashlib.sha256(profile["features"].tobytes()).hexdigest()!=spec["reference"]:
        raise ValueError("The performance and voice reference differ. Clear Game delivery to use the basic voice.")
    array=np.load(ROOT/(voice+".npy"),allow_pickle=False)
    if array.shape!=(24,2,16,151,64) or array.dtype!=np.float16 or not np.isfinite(array).all():
        raise ValueError("Damaged performance file for "+voice)
    profile["prefix"]=array.astype('float32').reshape(48,1,16,151,64)
    profile["temperature"]=float(spec["temperature"])

def load_mumbles():
    with np.load(ROOT/'Pyro.npz',allow_pickle=False) as f:
        bank=dict(f)
    if (bank["space"].shape!=(6563,160) or bank["target"].shape!=(710,)
        or bank["target"].min()<0 or bank["target"].max()>=START):
        raise ValueError("Damaged Pyro performance file.")
    bank['space']=bank['space'].astype('float32')
    return bank

def mumbles(tokens,bank):
    # Find a coherent sequence of masked sound units with the timing and energy of the requested speech.
    y=tokens[0];t=bank['target'];x=bank['space']
    sim=x[y]@x[t].T
    feat=bank['energy'][y]
    score=sim-.67*np.square(feat[:,None]-bank['amp'][None])
    back=np.empty(score.shape,np.int32)
    a=score[0]
    ids=np.arange(len(t),dtype=np.int32)
    for i in range(1,len(y)):
        prev=a.argmax()
        go=np.where(bank['cont'],np.roll(a,1),-np.inf)
        costs=np.stack([go,a-.20,np.full_like(a,a[prev]-1.6)])
        decision=costs.argmax(0)
        back[i]=np.where(decision==0,ids-1,np.where(decision==1,ids,prev))
        a=costs.max(0)+score[i]
    states=[a.argmax()]
    for i in range(len(y)-1,0,-1):states.append(back[i,states[-1]])
    return t[states[::-1]][None]

