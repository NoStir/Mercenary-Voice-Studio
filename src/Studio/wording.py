"""Optional local English take ranking with Whisper Base. Never rewrites the input."""
from __future__ import annotations
import json
import re
import unicodedata
from core import HERE, RATE, session, Tokenizer, np
import soxr

CHECK=HERE/"wordcheck"
NUMBERS=("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen twenty").split()
NEGATIVES={"never","no","not","without","neither","nor","nothing","nobody","nowhere"}
CONTRACTIONS={"won't":"will not","can't":"can not","cannot":"can not","ain't":"is not",
              "i'm":"i am","let's":"let us","shan't":"shall not"}
TENS=("", "", "twenty", "thirty","forty","fifty","sixty","seventy","eighty","ninety")
def cardinal(n):
    if n<20:return NUMBERS[n]
    if n<100:prefix,remainder=TENS[n//10],n%10
    else:
        size,label=(1000,"thousand") if n>=1000 else (100,"hundred")
        prefix,remainder=cardinal(n//size)+" "+label,n%size
    return prefix+(" "+cardinal(remainder) if remainder else "")

def words(text):
    text=unicodedata.normalize("NFKC",text).casefold().replace("’","'")
    text=re.sub(r"\[(?:laugh|chuckle|sigh|cough|gasp|sniff|groan|shush|clear throat|crying)\]"," ",text)
    # The TTS front end spells these out. ASR usually joins the letters and digits.
    text=re.sub(r"\bt[.\s-]*f[.\s-]*(?:2|two)\b","t f two",text)
    text=re.sub(r"\bm[.\s-]*v[.\s-]*m\b","m v m",text)
    text=re.sub(r"\b([1-9]\d{0,2}),(\d{3})\b",r"\1\2",text)
    text=re.sub(r"\b([a-z]{2,})in'(?=\W|$)",r"\1ing",text)
    out=[]
    for token in re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text):
        if token in CONTRACTIONS:token=CONTRACTIONS[token]
        elif token.endswith("n't"):token=token[:-3]+" not"
        elif token.endswith("'ve"):token=token[:-3]+" have"
        elif token.endswith("'re"):token=token[:-3]+" are"
        elif token.endswith("'ll"):token=token[:-3]+" will"
        elif token.isdigit() and len(token)<=6 and str(int(token))==token:
            token=cardinal(int(token))
        out.extend(token.replace("'","").split())
    return out

def cost(text,heard):
    a,b=words(text),words(heard)
    if not a or a==b:return 0
    if "".join(a)=="".join(b) and [w for w in a if w in NEGATIVES]==[w for w in b if w in NEGATIVES]:
        return 0
    def penalty(w):return 4 if w in NEGATIVES else 1
    last=[0]
    for y in b:last.append(last[-1]+penalty(y))
    for x in a:
        row=[last[0]+penalty(x)]
        for i,y in enumerate(b):
            row.append(min(row[-1]+penalty(y),last[i+1]+penalty(x),
                           last[i]+(0 if x==y else max(penalty(x),penalty(y)))))
        last=row
    return last[-1]

def mel_bank():
    m=np.linspace(0,15+np.log(8)/(np.log(6.4)/27),82)
    f=np.where(m<15,m*200/3,1000*np.exp((m-15)*(np.log(6.4)/27)))
    delta=f[:,None]-(np.arange(201)*40)[None,:]
    step=np.diff(f)[:,None]
    filt=np.maximum(0,np.minimum(-delta[:-2]/step[:-1],delta[2:]/step[1:]))
    return (filt*(2/(f[2:]-f[:-2]))[:,None]).astype("float32")

def features(samples,bank):
    x=soxr.resample(samples,RATE,16000)
    if len(x)>480000: raise ValueError("Speech segment exceeds thirty seconds.")
    padded=np.pad(np.pad(x,(0,480000-len(x))),(200,200),mode="reflect")
    frames=np.lib.stride_tricks.sliding_window_view(padded,400)[::160][:-1]
    power=np.abs(np.fft.rfft(frames*np.hanning(401)[:-1].astype("float32")))**2
    log=np.log10(np.maximum(1e-10,bank@power.T))
    return ((np.maximum(log,log.max()-8)+4)*.25)[None].astype("float32")

class Listener:
    def __init__(self,threads=2):
        self.bank=mel_bank()
        self.enc=session(CHECK/"onnx/encoder_model_quantized.onnx",threads)
        self.dec=session(CHECK/"onnx/decoder_model_merged_quantized.onnx",threads)
        self.tokenizer=Tokenizer.from_file(str(CHECK/"tokenizer.json")).compile()
        self.config=json.loads((CHECK/"generation_config.json").read_bytes())
        self.cache_names=[o.name.replace("present.","past_key_values.") for o in self.dec.get_outputs()[1:]]

    def recognize(self,samples,checkpoint,encoder=None):
        checkpoint()
        feed={"input_features":features(samples,self.bank)}
        source=encoder(feed,checkpoint) if encoder else self.enc.run(None,feed)[0]
        self.rechecked=False
        return self._decode(source,checkpoint,feed if encoder else None)

    def _decode(self,source,checkpoint,confirm):
        inp={k:np.zeros((1,8,0,64),np.float32) for k in self.cache_names}
        inp["encoder_hidden_states"]=source
        tokens=[self.config["decoder_start_token_id"],self.config["no_timestamps_token_id"]]
        stop=self.config["eos_token_id"]
        for i in range(96):
            checkpoint()
            inp["use_cache_branch"]=np.array([i>0],bool)
            inp["input_ids"]=np.array([tokens if i==0 else tokens[-1:]],np.int64)
            logits,*cache=self.dec.run(None,inp)
            values=logits[0,-1].copy()
            values[self.config["suppress_tokens"]]=-np.inf
            values[stop+1:]=-np.inf
            if not i:values[self.config["begin_suppress_tokens"]]=-np.inf
            token=int(np.argmax(values))
            # Tiny differences in dynamic quantization can flip close word
            # choices. Resolve ambiguous wording with the original CPU graph.
            if confirm is not None:
                best=values[token]
                values[token]=-np.inf
                other=int(np.argmax(values))
                if best-values[other]<.25:
                    pair=[self.tokenizer.decode([i]) for i in (token,other)]
                    if any(c.isalnum() for c in "".join(pair)):
                        checkpoint()
                        self.rechecked=True
                        return self._decode(self.enc.run(None,confirm)[0],checkpoint,None)
            if token==stop:break
            tokens.append(token)
            for key,v in zip(self.cache_names,cache):
                if not i or ".decoder." in key:inp[key]=v
        return self.tokenizer.decode(tokens[2:]).strip()
