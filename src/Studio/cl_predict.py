"""One local, GPU-only, OpenCL 1.2 autoregressive speech-token decoder."""
from pathlib import Path
import os,sys,ctypes as c,hashlib,json,mmap,struct
HOME=Path(__file__).resolve().parent
if __name__=="__main__":
    sys.path.insert(0,str(HOME))
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    c.windll.kernel32.SetErrorMode(0x8003)
    c.windll.kernel32.SetPriorityClass(c.c_void_p(-1),0x40)
from cl_device import device,api,check,P,U,I,L,S
import numpy as np

def require(ok):
    if not ok:raise ValueError("Incompatible GPU input or model")

class Decoder:
    # All OpenCL objects belong to this private process. Cache at most one voice.
    def __init__(self,folder):
        lib,self.dev,self.name,self.version,_=device()
        self.lib=lib
        def fn(name,ret,*args):return api(lib,name,ret,*args)
        def create(name,*args):
            fun=fn("Create"+name,P,*args,P)
            def go(*a):
                status=I()
                result=fun(*a,c.byref(status))
                check(status.value)
                require(result)
                return P(result)
            return go
        dp=c.byref(self.dev)
        self.ctx=create("Context",P,U,P,P,P)(None,1,dp,None,None)
        self.queue=create("CommandQueue",P,P,L)(self.ctx,self.dev,0)
        src=c.c_char_p((HOME/"speech.cl").read_bytes())
        self.program=create("ProgramWithSource",P,U,P,P)(self.ctx,1,c.byref(src),None)
        status=fn("BuildProgram",I,P,U,P,P,P,P)(self.program,1,dp,b"-cl-std=CL1.2",None,None)
        if status:
            log=c.create_string_buffer(16384)
            fn("GetProgramBuildInfo",I,P,P,U,S,P,P)(self.program,self.dev,0x1183,len(log),log,None)
            raise RuntimeError("OpenCL build failed "+str(log.value[:500]))
        self.make=create("Kernel",P,P)
        self.setarg=fn("SetKernelArg",I,P,U,S,P)
        self.alloc=create("Buffer",P,L,S,P)
        self.run=fn("EnqueueNDRangeKernel",I,P,P,U,P,P,P,U,P,P)
        self.rect=fn("EnqueueWriteBufferRect",I,P,P,U,P,P,P,S,S,S,S,P,U,P,P)
        self.write=fn("EnqueueWriteBuffer",I,P,P,U,S,S,P,U,P,P)
        self.read=fn("EnqueueReadBuffer",I,P,P,U,S,S,P,U,P,P)
        self.steps=[]
        self.bytes=0
        self.kv=self.buffer(48*1024*1024*4)
        self.ab=self.buffer(22*32*1024*4)
        self.result=self.buffer(6563*4)
        self.x=self.buffer(1025*4)
        self.input=np.empty(1025,np.float32)
        self.output=np.empty(6563,np.float32)
        self.pos=None
        with (folder/"language_model_quantized.onnx_data").open("rb") as file:
            require(hashlib.file_digest(file,"sha256").hexdigest()=="ec9945df36cb5d131d46688f2609fd715fbfcb0b8ee9681af5c84118de2d55a2")
            with mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as data:
                self.prepare(data)

    def buffer(self,size,arr=None):
        self.bytes+=size
        require(0<size<=192*1024**2 and self.bytes<600*1024**2)
        if arr is None:return self.alloc(self.ctx,1,size,None)
        require(arr.nbytes==size and arr.flags.c_contiguous)
        return self.alloc(self.ctx,4|32,size,arr.ctypes.data)

    def bind(self,name,groups,*args):
        kernel=self.make(self.program,name.encode("ascii"))
        for i,arg in enumerate(args):
            v=I(arg) if isinstance(arg,int) else arg
            check(self.setarg(kernel,i,c.sizeof(v),c.byref(v)))
        self.steps.append((self.queue,kernel,1,None,c.pointer(S(64*groups)),c.pointer(S(64)),0,None,None))

    def prepare(self,data):
        layout=json.loads((HOME/"cl_layout.json").read_bytes())
        def get(name,shape,kind=1):
            offset,ty,dims=layout[name]
            require(ty==kind and tuple(dims)==shape)
            return np.ndarray(shape,np.float32 if kind==1 else np.uint8,buffer=data,offset=offset)
        def upload(a):return self.buffer(a.nbytes,a)
        def quant(key,n,d):
            shape=(n,d//32)
            return (get(key+"_quant",shape+(32,),2),get(key+"_scales",shape),get(key+"_zp",shape,2))
        def projection(keys,src,dst,rows,width,op=0):
            chunks=[]
            for key in keys:
                if key=="lm_head":weight=bias=key
                else:
                    bias=f"model.layers.{i}."+key
                    weight=bias.replace(".","_")
                chunks.append((*quant(weight+"_MatMul_weight",rows,width),get(bias+".Add.bias",(rows,))))
            params=[upload(np.concatenate(seq)) for seq in zip(*chunks)]
            self.bind("project",rows*len(keys),src,*params,dst,width,op)
        def norm(layer,src,dst):
            self.bind("norm",1,src,*(upload(get(f"model.layers.{i}.{layer}_layernorm."+k,(1024,))) for k in ("weight","bias")),dst)
        key="transformer_wpe_weight_"
        q=get(key+"quant",(8196,1024),2)[:1024].reshape(1024,32,32)
        s=get(key+"scales",(8196,32))[:1024]
        z=get(key+"zp",(8196,32),2)[:1024]
        self.positions=((q.astype(np.float32)-z[:,:,None])*s[:,:,None]).reshape(1024,1024)
        a,tri,low,heads,ff=[self.buffer(n*4) for n in (1024,3072,16,1024,4096)]
        for i in range(24):
            norm("ln_1",self.x,a)
            if i>=2:self.bind("rank8",16,a,self.ab,i-2,low)
            projection(["attn."+k+"_proj" for k in "qkv"],a,tri,1024,1024)
            self.bind("attend",16,tri,self.kv,self.ab,low,i,self.x,heads)
            projection(["attn.o_proj"],heads,self.x,1024,1024,1)
            norm("ln_2",self.x,a)
            projection(["mlp.fc1"],a,ff,4096,1024,2)
            projection(["mlp.fc2"],ff,self.x,1024,4096,1)
        i=24
        norm("final_norm",self.x,a)
        projection(["lm_head"],a,self.result,6563,1024)

    def begin(self,pos,cache,ab):
        require(0<pos<1024 and len(cache)==48*1024*pos*4 and len(ab)==22*32*1024*4)
        start=(S*3)(0,0,0)
        region=(S*3)(pos*256,48*16,1)
        check(self.rect(self.queue,self.kv,1,start,start,region,1024*256,0,0,0,cache,0,None,None))
        check(self.write(self.queue,self.ab,1,0,len(ab),ab,0,None,None))
        self.pos=pos

    def step(self,b):
        require(self.pos is not None and self.pos<1024 and len(b)==4096)
        self.input[:1024]=np.frombuffer(b,np.float32)+self.positions[self.pos]
        self.input[-1]=self.pos
        check(self.write(self.queue,self.x,1,0,self.input.nbytes,self.input.ctypes.data,0,None,None))
        for args in self.steps:check(self.run(*args))
        check(self.read(self.queue,self.result,1,0,self.output.nbytes,self.output.ctypes.data,0,None,None))
        self.pos+=1
        return self.output.tobytes()

def serve(folder):
    # Only bounded numeric arrays cross the pipes. No filenames or pickle.
    src=sys.stdin.buffer
    out=sys.stdout.buffer
    d=Decoder(folder)
    from cl_render import Render
    renderer=Render(d,folder)
    def send(b):
        out.write(b)
        out.flush()
    send(b"GPU2"+d.name.encode("ascii","replace")[:60].ljust(60,b" "))
    while True:
        cmd=src.read(1)
        if not cmd:return
        if cmd==b"P":
            pos,=struct.unpack("<I",src.read(4))
            require(0<pos<1024)
            d.begin(pos,src.read(48*1024*pos*4),src.read(22*32*1024*4))
            send(b"K")
        elif cmd==b"S":send(d.step(src.read(4096)))
        elif cmd==b"R":
            i,m=struct.unpack("<BI",src.read(5))
            require(0<=i<=28 and 0<m<=2048)
            send(renderer.apply(i,m,src.read(m*(2048 if i==28 else 1024))))
        elif cmd==b"V":
            i,m=struct.unpack("<BI",src.read(5))
            require(0<=i<3 and 0<m*(256>>i)<=10_000_000)
            send(renderer.wave(i,m,src.read(m*(256>>i)*8)))
        else:raise ValueError("Unexpected input")

if __name__=="__main__":
    require(len(sys.argv)==2)
    serve(Path(sys.argv[1]))
