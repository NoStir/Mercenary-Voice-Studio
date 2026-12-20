"""Additional speech and Whisper transformer passes in the isolated OpenCL worker."""
from pathlib import Path
import json,ctypes as c,mmap,hashlib
import numpy as np
from cl_device import api,check,P,I,U,S
HOME=Path(__file__).resolve().parent
LIMIT=2048

def require(ok):
    if not ok:raise ValueError("Incompatible render model or shape")

class Render:
    def __init__(self,d,folder):
        self.d=d
        src=c.c_char_p((HOME/"render.cl").read_bytes())
        lib=d.lib
        maximum=S()
        check(api(lib,"GetDeviceInfo",I,P,U,S,P,P)(d.dev,0x1004,c.sizeof(maximum),c.byref(maximum),None))
        require(maximum.value>=256)
        err=I()
        self.program=P(api(lib,"CreateProgramWithSource",P,P,U,P,P,P)(d.ctx,1,c.byref(src),None,c.byref(err)))
        check(err.value)
        status=api(lib,"BuildProgram",I,P,U,P,P,P,P)(self.program,1,c.byref(d.dev),b"-cl-std=CL1.2",None,None)
        if status:
            log=c.create_string_buffer(16384)
            api(lib,"GetProgramBuildInfo",I,P,P,U,S,P,P)(self.program,d.dev,0x1183,len(log),log,None)
            raise RuntimeError(log.value[:500])
        self.kernels={name:d.make(self.program,name.encode()) for name in ('gemm','prob','layer','extrema','params','quant','snake','blend')}
        self.bytes=0
        self.x,self.a,self.qkv,self.probs,self.heads,self.wide,self.pair=[
            self.alloc(n) for n in (LIMIT*512,LIMIT*512,LIMIT*1536,8*LIMIT**2,LIMIT*512,LIMIT*2048,512)]
        spec=json.loads((HOME/"render.json").read_bytes())
        self.blocks=self.weights(folder/'conditional_decoder_quantized.onnx_data',spec,False,
            '4918ca09e05e41d2b4aa1ace6201d1cd911ffc58a42801002bab177d495cfe0a')
        self.listen=self.weights(folder.parents[1]/'wordcheck/onnx/encoder_model_quantized.onnx',spec['listen'],True,
            '6e8001198c490bbae018c0044f630c2915efb826bad957006ce36152d0ab2a10')
        require(len(self.blocks)==56 and len(self.listen)==6)
        self.wavebuf=[self.alloc(10_000_000) for _ in range(4)]
        self.check_math()

    def check_math(self):
        # Check partial tiles and reduction behavior on the current driver.
        rng=np.random.default_rng(514)
        x=rng.standard_normal((73,256),dtype=np.float32)
        w=rng.standard_normal((256,64),dtype=np.float32)*np.float32(.04)
        b=np.zeros(64,np.float32)
        d=self.d
        for buf,a in [(self.x,x),(self.a,w),(self.pair,b)]:
            check(d.write(d.queue,buf,1,0,a.nbytes,a.ctypes.data,0,None,None))
        self.run('gemm',(2,1,1),self.x,self.a,self.wide,self.pair,73,64,256,0,2,self.pair)
        self.run('prob',(73,1,1),self.wide,64)
        z=x@w
        import math
        y=np.array([.5*t*(1+math.erf(t/math.sqrt(2))) for t in z.ravel()],np.float32).reshape(z.shape)
        y=np.exp(y-y.max(axis=1,keepdims=True))
        y/=y.sum(axis=1,keepdims=True)
        check(d.read(d.queue,self.wide,1,0,z.nbytes,z.ctypes.data,0,None,None))
        require(np.allclose(y,z,atol=1.e-6,rtol=1.e-4))

    def alloc(self,n,arr=None):
        self.bytes+=4*n
        require(0<n<=8*LIMIT**2 and self.bytes<=760*1024**2)
        if arr is None:return self.d.alloc(self.d.ctx,1,n*4,None)
        a=np.ascontiguousarray(arr,dtype=np.float32)
        require(a.size==n and np.isfinite(a).all())
        return self.d.alloc(self.d.ctx,4|32,n*4,a.ctypes.data)

    def weights(self,path,spec,asr,digest):
        with path.open('rb') as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==digest)
            with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
                return self.unpack(data,spec,asr)

    def unpack(self,data,spec,asr):
        def get(key):
            if len(spec["layout"][key])==1:return np.float32(spec["layout"][key][0])
            off,t,dims=spec["layout"][key]
            return np.ndarray(tuple(dims),{1:np.float32,2:np.uint8}[t],buffer=data,offset=off)
        d=512 if asr else 256
        def norm(keys):return tuple(self.alloc(d,get(k)) for k in keys)
        def project(keys,k,n):
            if asr:
                key,tag=keys
                w=get(key+'_quantized').astype(np.float32)-get(key+'_zero_point')
                scale=np.full(n,get(key+'_scale'),np.float32)
                b=get(tag+'.bias') if tag+'.bias' in spec['layout'] else np.zeros(n,np.float32)
                b=np.concatenate((b,scale))
            else:
                q,s,z=map(get,keys[:3])
                w=((q.astype(np.float32)-z[:,:,None])*s[:,:,None]).reshape(n,k).T
                b=get(keys[3]) if len(keys)==4 else np.zeros(n,np.float32)
            require(w.shape==(k,n))
            return self.alloc(k*n,w),self.alloc(n*(2 if asr else 1),b)
        result=[]
        if asr:
            def ln(tag):return [tag+".weight",tag+".bias"]
            layers=[]
            for i in range(6):
                root=f'layers.{i}.'
                names=['self_attn.'+t+'_proj' for t in ('q','k','v','out')]+['fc1','fc2']
                keys=[(spec['keys'][i*6+j],root+name) for j,name in enumerate(names)]
                layers.append([ln(root+'self_attn_layer_norm'),*keys[:4],ln(root+'final_layer_norm'),*keys[4:]])
            self.final=norm(ln("layer_norm"))
        else:layers=spec["layers"]
        if not asr:
            original=spec
            spec=json.loads((HOME/'wave.json').read_bytes())
            def value(key):
                if len(spec["layout"][key])!=3:return np.asarray(spec["layout"][key],np.float32)
                return get(key)
            self.convs=[]
            for group in spec['blocks']:
                stack=[]
                n=(256,128,64)[len(self.convs)//4]
                for dilation,alpha,inv,weight,bias in group:
                    w=get(weight)
                    require(w.shape[:2]==(n,n) and w.shape[2] in (3,7,11) and dilation in (1,3,5))
                    stack.append((dilation,self.alloc(n,value(alpha)),self.alloc(n,value(inv)),
                                  self.alloc(w.size,w.transpose(2,1,0)),self.alloc(n,value(bias)),w.shape[2]))
                require(len(stack)==6)
                self.convs.append(stack)
            require(len(self.convs)==12)
            spec=original
        for a,q,k,v,o,b,u,z in layers:
            result.append((norm(a),[project(m,d,512) for m in (q,k,v)],project(o,512,d),norm(b),
                           project(u,d,d*4),project(z,d*4,d)))
        return result

    def run(self,name,shape,*args):
        d=self.d
        kernel=self.kernels[name]
        for i,a in enumerate(args):
            val=I(a) if isinstance(a,int) else a
            check(d.setarg(kernel,i,c.sizeof(val),c.byref(val)))
        x,y,z=shape
        check(d.run(d.queue,kernel,3,None,(S*3)(x*256,y,z),(S*3)(256,1,1),0,None,None))

    def apply(self,group,m,raw):
        asr=group==28
        dim=512 if asr else 256
        require(0<=group<=28 and 0<m<=LIMIT and len(raw)==m*dim*4 and (not asr or m==1500))
        d=self.d
        check(d.write(d.queue,self.x,1,0,len(raw),raw,0,None,None))
        start=group%14*4
        layers=self.listen if asr else self.blocks[start:start+4]
        def norm(src,wb,dst):self.run('layer',(m,1,1),src,*wb,dst,dim)
        def quant(x,k):
            if not asr:return
            self.run('extrema',(256,1,1),x,self.pair,m*k)
            self.run('params',(1,1,1),self.pair)
            self.run('quant',(m*k//256,1,1),x,self.pair)
        def mat(x,w,y,k,n,act=0,mode=0):
            a,b=w
            self.run('gemm',((m+63)//64,(n+63)//64,8 if mode else 1),x,a,y,b,m,n,k,
                     mode or (3 if asr else 0),act,self.pair)
        for l1,projs,o,l2,u,z in layers:
            norm(self.x,l1,self.a)
            quant(self.a,dim)
            for j,w in enumerate(projs):mat(self.a,w,self.qkv,dim,512,3+j)
            mat(self.qkv,(self.qkv,self.pair),self.probs,64,m,mode=1)
            self.run('prob',(m*8,1,1),self.probs,m)
            mat(self.probs,(self.qkv,self.pair),self.heads,m,64,mode=2)
            quant(self.heads,512)
            mat(self.heads,o,self.x,512,dim,1)
            norm(self.x,l2,self.a)
            quant(self.a,dim)
            mat(self.a,u,self.wide,dim,dim*4,2)
            quant(self.wide,dim*4)
            mat(self.wide,z,self.x,dim*4,dim,1)
        if asr:norm(self.x,self.final,self.a)
        result=np.empty((1,m,dim),np.float32)
        check(d.read(d.queue,self.a if asr else self.x,1,0,result.nbytes,result.ctypes.data,0,None,None))
        return result.tobytes()

    def wave(self,index,m,raw):
        d=self.d
        n=(256,128,64)[index]
        size=m*n
        require(0<size<=10_000_000 and len(raw)==size*8)
        x,base,temp,buf,total=self.probs,*self.wavebuf
        check(d.write(d.queue,x,1,0,size*4,raw,0,None,None))
        check(d.write(d.queue,base,1,0,size*4,raw[size*4:],0,None,None))
        grid=((size+255)//256,1,1)
        for j,stack in enumerate(self.convs[index*4:index*4+4]):
            for i,(dil,alpha,inv,w,b,k) in enumerate(stack):
                self.run("snake",grid,temp if i%2 else x,buf,alpha,inv,n,size)
                self.run("gemm",((m+63)//64,n//64,1),buf,w,x if i%2 else temp,b,m,n,n*k,3+dil,i%2,self.pair)
            self.run("blend",grid,x,base,total,size,j)
        result=np.empty((m,n),np.float32)
        check(d.read(d.queue,x,1,0,result.nbytes,result.ctypes.data,0,None,None))
        return result.tobytes()
