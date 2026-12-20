"""Optional offline installation check. No playback or action on existing files."""
import ctypes as c
from pathlib import Path
import os,sys,time,wave,tempfile,json
from localdata import DATA

def check(studio,root,gpu):
    from core import HERE,ROOT,RATE,np
    from character import read_model
    from speech import load_profile,save_wav
    import soundfile,soxr
    def require(ok,reason):
        if not ok:raise RuntimeError(reason)
    def fail(*a,**kw):raise RuntimeError(str(a))
    require(sys.flags.isolated and sys.flags.no_site,"Unexpected Python configuration")
    require(all(Path(s).resolve().is_relative_to(HERE) for s in sys.path),"External import path")
    require(Path(sys.executable).resolve()==HERE/'engine/pythonw.exe',"External interpreter")
    for var in ('tcl_library','tk_library'):
        require(Path(str(root.tk.getvar(var))).resolve().is_relative_to(HERE),"External Tcl/Tk")
    root.report_callback_exception=fail
    studio.messagebox.showerror=fail
    app=studio.Studio(root)
    status={}
    try:
        for name in studio.CLASSES:
            app.choose(name)
            require(app.demo and app.take and app.wave.length>0,"Missing sample "+name)
            read_model(name,load_profile(name))
        require(not app.use_gpu.get(),"Expected CPU default")
        app.choose("Engineer")
        require(not root.winfo_viewable(),"Unexpected window")
        with tempfile.TemporaryDirectory(prefix="VoiceStudioCheck-") as temp:
            studio.save_wav=lambda a,v:save_wav(a,v,Path(temp))
            if gpu:app.gpu_switch.invoke()
            app.field.insert("1.0","That door was locked.")
            app.action.invoke()
            until=time.monotonic()+120
            while app.busy:
                root.update()
                require(time.monotonic()<until,"Check timed out")
                time.sleep(.02)
            require(not app.demo and app.take and app.take.parent==Path(temp),"No new WAV")
            with wave.open(str(app.take)) as f:
                require(f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==RATE and f.getnframes()>RATE//4,"Invalid audio")
                status['frames']=f.getnframes()
            require(app.engine.comparisons,"Missing wording check")
            dev=app.engine.gpu
            status.update(device=app.engine.device,classes=len(studio.CLASSES),review=app.engine.review,
                          gpu_stages=bool(dev and dev.front and dev.sections and dev.vocoder))
            exported=Path(temp)/'copy.wav'
            studio.copy_wav(app.take,exported)
            require(exported.read_bytes()==app.take.read_bytes(),"WAV export mismatch")
        modules=[m for m in list(sys.modules.values()) if getattr(m,"__file__",None)]
        for m in modules:
            require(Path(m.__file__).resolve().is_relative_to(HERE),"External module "+m.__name__)
        status['modules']=len(modules)
        kernel=c.WinDLL("kernel32")
        kernel.GetModuleHandleW.restype=c.c_void_p
        loaded=[]
        for name in ('python314.dll','python3.dll','vcruntime140.dll','vcruntime140_1.dll','msvcp140.dll','msvcp140_1.dll',
                     'msvcp140_2.dll','msvcp140_atomic_wait.dll','tk86t.dll','tcl86t.dll','zlib1.dll','libffi-8.dll','libsndfile_x64.dll'):
            mod=kernel.GetModuleHandleW(c.c_wchar_p(name))
            if mod:
                buf=c.create_unicode_buffer(32768)
                kernel.GetModuleFileNameW(c.c_void_p(mod),buf,len(buf))
                require(Path(buf.value).resolve().is_relative_to(HERE),"External runtime "+name)
                loaded.append(name)
        status["local_dlls"]=loaded
    finally:
        app.close()
    DATA.mkdir(exist_ok=True,parents=True)
    (DATA/"diagnostic.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
