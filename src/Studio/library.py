"""Index and extract the installed, stock English TF2 voice archive read-only."""
from __future__ import annotations
import argparse
import collections
from contextlib import ExitStack
import csv
import io
from pathlib import Path, PurePosixPath
import re
import struct
import zlib
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LIBRARY = ROOT / "Voice Lines"
TF = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Team Fortress 2\tf")
CLASSES = ("Scout", "Soldier", "Pyro", "Demoman", "Heavy", "Engineer", "Medic", "Sniper", "Spy")
ALIASES = {k.lower():k for k in CLASSES} | {"demo":"Demoman", "eng":"Engineer", "engy":"Engineer", "engie":"Engineer"}
NPC = {"halloween_merasmus":"Merasmus", "halloween_bombinomicon":"Bombinomicon",
       "halloween_eyeball":"MONOCULUS", "halloween_boss":"Horseman",
       "items/wheatley_sapper":"Wheatley", "bot_worker":"Worker robots",
       "pauling":"Miss Pauling", "killstreak":"Announcer", "taunts/common":"Shared taunts"}

class Member(NamedTuple):
    path: str
    crc: int
    preload: bytes
    part: int
    offset: int
    size: int

class VPK:
    def __init__(self, root, name):
        self.root, self.name = Path(root), name
        self.index = self.root / (name + "_dir.vpk")
        self.stack, self.handles = ExitStack(), {}
        with self.index.open("rb") as f:
            magic, ver, size = struct.unpack("<3I", f.read(12))
            if magic != 0x55aa1234 or ver not in (1,2) or size > 16*1024**2:
                raise ValueError(f"Unrecognized VPK directory {self.index}")
            if ver == 2:
                f.read(16)
            self.tree = f.read(size)
            self.embedded = f.tell()
            if len(self.tree) != size: raise ValueError("Truncated VPK directory")
    def __enter__(self): return self
    def __exit__(self, *args): self.stack.close()
    def __iter__(self):
        b = self.tree
        pos = 0
        def string():
            nonlocal pos
            end = b.index(0, pos)
            value = b[pos:end].decode("utf-8")
            pos = end+1
            return value
        while ext := string():
            while folder := string():
                while name := string():
                    crc, p, part, off, length, end = struct.unpack_from("<IHHIIH", b, pos)
                    pos += 18
                    if end != 0xffff or pos+p > len(b): raise ValueError("Invalid VPK record")
                    path = ("" if folder==" " else folder+"/")+name+("" if ext==" " else "."+ext)
                    yield Member(path, crc, b[pos:pos+p], part, off, length)
                    pos += p
        if pos != len(b): raise ValueError("Unaccounted VPK directory bytes")
    def read(self, item):
        if item.size > 32*1024**2: raise ValueError("Unexpected member size")
        data = item.preload
        if item.size:
            internal = item.part == 0x7fff
            if item.part not in self.handles:
                path = self.index if internal else self.root/f"{self.name}_{item.part:03d}.vpk"
                self.handles[item.part] = self.stack.enter_context(path.open("rb"))
            fp = self.handles[item.part]
            fp.seek(item.offset + (self.embedded if internal else 0))
            data += fp.read(item.size)
        if len(data) != item.size+len(item.preload) or zlib.crc32(data) != item.crc:
            raise ValueError("Bad member length or CRC for " + item.path)
        return data

def read_cues(tf):
    # Lip-sync spellings are preserved as hints, never silently treated as transcripts.
    hints,events = {},collections.defaultdict(set)
    with VPK(tf,"tf2_misc") as v:
        for e in v:
            if not re.fullmatch(r"scripts/game_sounds_(?:vo(?:_\w+)?|player|taunt_workshop)\.txt", e.path): continue
            text = v.read(e).decode("cp1252","replace").replace("\\","/")
            if e.path.endswith("vo_phonemes.txt"):
                for path, cue in re.findall(r"(?im)^(vo/\S+\.(?:mp3|wav))\s*\{\s*VERSION[^\n]+\s+PLAINTEXT\s*\{([^}]*)",text):
                    cue = " ".join(cue.split())
                    if cue and cue.lower()!="[textless]": hints["sound/"+path.lower()] = cue
            else:
                event = ""
                for line in text.splitlines():
                    line = line.split("//",1)[0].strip()
                    if m:=re.fullmatch(r'"([\w \-\.]+)"',line):
                        if m[1].lower()!="rndwave": event = m[1]
                    if event and (m:=re.search(r'(?i)"?wave"?\s+"[^"]*?\b(vo/[^"]+\.(?:mp3|wav))"',line)):
                        events["sound/"+m[1].lower()].add(event)
    return hints,events

def classify(path):
    """Only use speaker-bearing path segments, never search for class substrings."""
    if not re.fullmatch(r"sound/vo/(?:[a-z0-9_ -]+/)*[a-z0-9_ .()-]+\.(?:mp3|wav)",path):
        raise ValueError("Unexpected or unsafe voice member "+repr(path))
    folder,filename = path[9:].rpartition("/")[::2]
    stem = filename.rsplit(".",1)[0]
    parts = stem.split("_")
    key=parts[0]
    if folder == "compmode":
        if key!="cm": raise ValueError(path)
        if parts[1]=="admin": return "Other","Announcer","Competitive"
        return "Class",ALIASES[parts[1]],"Competitive"
    if folder.startswith("mvm/"):
        robot = {"norm":"Standard","mght":"Giant"}[folder.split("/")[1]]
        return "Robots",ALIASES[key],robot+(" taunts" if folder.endswith("taunts") else "")
    if folder in NPC: return "Other",NPC[folder],""
    if folder=="halloween_mann_brothers":
        return "Other",{"blutarch":"Blutarch","redmond":"Redmond","mannbros":"Mann brothers"}[parts[1]],""
    if folder.startswith("taunts/"):
        who = ALIASES[folder.split("/")[1]]
        if key in ALIASES and ALIASES[key]!=who: raise ValueError(path)
        return "Class",who,"Taunts"
    if folder=="taunts":
        if key=="skateboard": return "Class","Scout","Taunt sounds"
        # Valve retains both legacy and nested paths for seven Medic takes.
        return "Class",ALIASES[key],"Classic taunts"
    if folder=="toughbreak":
        if key=="plng": return "Other","Miss Pauling","Contracts"
        return "Class",ALIASES[key],"Contracts"
    if not folder:
        if key in ALIASES: return "Class",ALIASES[key],"Core"
        if stem=="sandwicheat09": return "Class","Heavy","Taunt sounds"
        if key in ("announcer","intel","mvm"): return "Other","Announcer",{"announcer":"Core","intel":"Intelligence","mvm":"MvM"}[key]
        if key=="sword": return "Other","Eyelander",""
        if key in ("wolf","halloween"): return "Other","Halloween",""
        if re.fullmatch(r"medic[12]|test_(one|two)|null|puff|burp\d+",stem):
            return "Other","Shared and test",""
    raise ValueError("Review new speaker "+path)

def inventory(tf, dest):
    with VPK(tf,"tf2_sound_vo_english") as voice:
        items = list(voice)
    seen=set()
    checked_dirs=set()
    base=dest.resolve()
    plan=[]
    for e in items:
        kind,who,group=classify(e.path)
        target=PurePosixPath("" if kind=="Class" else kind,who,group,PurePosixPath(e.path).name)
        full = dest / target
        if full.parent not in checked_dirs:
            if not full.parent.resolve().is_relative_to(base): raise ValueError("Unsafe output directory")
            checked_dirs.add(full.parent)
        if str(target).casefold() in seen or full.is_symlink():
            raise ValueError("Unsafe, duplicate or conflicting output "+str(full))
        seen.add(str(target).casefold())
        plan.append((e,kind,who,group,target.as_posix()))
    return sorted(plan,key=lambda x:(x[0].part,x[0].offset))

def csvsafe(s):
    return "'"+s if s.startswith(("=","+","-","@")) else s

def extract(tf, dest, plan):
    import soundfile as sf
    hints,events = read_cues(tf)
    print("Read lip-sync hints and sound events.",len(hints),len(events),flush=True)
    rows=[]
    with VPK(tf,"tf2_sound_vo_english") as voice:
        for e,kind,who,group,target in plan:
            data=voice.read(e)
            out=dest/target
            out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():
                with out.open("xb") as f: f.write(data)
            if out.read_bytes()!=data: raise ValueError("Different bytes on disk "+str(out))
            try:
                info=sf.info(io.BytesIO(data))
                seconds=round(info.duration,4)
                rate=info.samplerate
            except (RuntimeError,ValueError) as error:
                print("Metadata unavailable",e.path,str(error),flush=True)
                seconds,rate=0,0
            rows.append(dict(collection=kind,speaker=who,group=group,file=target,source=e.path,
                       bytes=len(data),crc32=f"{e.crc:08x}",seconds=seconds,rate=rate,
                       lip_sync_hint=csvsafe(hints.get(e.path,"")),events=csvsafe(" | ".join(sorted(events[e.path])))))
            if len(rows)%2000==0: print("Saved and compared",len(rows),flush=True)
    rows.sort(key=lambda r:r["file"])
    tmp=dest/"index.csv.partial"
    with tmp.open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    tmp.replace(dest/"index.csv")
    print("Checked",len(rows),"files,",sum(r["bytes"] for r in rows),"bytes,",
          sum(bool(r["lip_sync_hint"]) for r in rows),"with hints,",
          sum(bool(r["events"]) for r in rows),"with events,",
          sum(not r["seconds"] for r in rows),"without duration")
    for who in CLASSES:
        rs=[r for r in rows if r["speaker"]==who and r["collection"]=="Class"]
        print(who,len(rs),round(sum(r["seconds"] for r in rs)/60,1),"min")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tf",type=Path,default=TF)
    ap.add_argument("--extract",action="store_true")
    args=ap.parse_args()
    if LIBRARY.is_symlink() or not LIBRARY.resolve().is_relative_to(ROOT.resolve()):
        raise RuntimeError("Unexpected output root")
    plan=inventory(args.tf, LIBRARY)
    print("Planned",len(plan),"entries,",sum(e.size+len(e.preload) for e,*_ in plan),"bytes.",
          "Archives",sorted(set(e.part for e,*_ in plan)),flush=True)
    print(collections.Counter((kind,who) for _,kind,who,_,_ in plan),flush=True)
    if args.extract:
        extract(args.tf,LIBRARY,plan)
if __name__=="__main__": main()
