"""Minimal OpenCL 1.2 discovery. Imported only inside the optional worker."""
import ctypes as c
import re

P=c.c_void_p
U=c.c_uint
I=c.c_int
L=c.c_uint64
S=c.c_size_t

def api(lib,name,result,*types):
    fn=getattr(lib,"cl"+name)
    fn.restype=result
    fn.argtypes=types
    return fn

def check(status):
    if status:raise RuntimeError("OpenCL error %d"%status)

def device():
    # Resolve the Windows system loader, never an unrelated DLL in the work folder.
    lib=c.WinDLL("OpenCL.dll",winmode=0x800)
    platforms=api(lib,"GetPlatformIDs",I,U,P,P)
    devices=api(lib,"GetDeviceIDs",I,P,L,U,P,P)
    query=api(lib,"GetDeviceInfo",I,P,U,S,P,P)
    ids=(P*32)()
    count=U()
    check(platforms(len(ids),ids,c.byref(count)))
    options=[]
    for platform in ids[:count.value]:
        devs=(P*32)()
        if devices(platform,4,len(devs),devs,c.byref(count)):continue
        for dev in devs[:count.value]:
            def info(key,dtype=U):
                v=dtype()
                check(query(dev,key,c.sizeof(v),c.byref(v),None))
                return v.value
            try:
                version=info(0x102f,c.c_char*256)
                match=re.match(rb"OpenCL (\d+)\.(\d+)",version)
                if not match or tuple(map(int,match.groups()))<(1,2):continue
                mem=info(0x101f,L)
                if (not info(0x1027) or not info(0x1028) or not info(0x1026) or
                    info(0x1004,S)<256 or info(0x1010,L)<192*1024**2 or mem<2*1024**3):continue
                name=info(0x102b,c.c_char*256).decode("ascii","replace").strip()
                options.append(((not info(0x1035),info(0x1002),mem),dev,name,version.decode("ascii","replace")))
            except RuntimeError:continue
    if not options:raise RuntimeError("No compatible OpenCL GPU")
    rank,dev,name,version=max(options)
    return lib,P(dev),name,version,rank
