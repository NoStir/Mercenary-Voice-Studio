// FP32 64x64 tiles. Mode 1 computes Q K^T. Mode 2 applies attention to V.
// Each head is a separate matrix in the score buffer.
#define G __global
#define L __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define T ((int)get_local_id(0))
#define R ((int)get_group_id(0))
__kernel void gemm(G const float* a,G const float* b,G float* dst,
                   G const float* bias,int m,int n,int k,int mode,int act,G const float* scale) {
    int x=T%16,y=T/16,h=get_group_id(2);
    int row=R*64,col=get_group_id(1)*64;
    L float A[16][65],B[16][65];
    float c[4][4]={{0}};
    int off=h*m*m;
    if(mode==1)b+=m*512;
    if(mode==2)b+=m*1024;
    if(act>=3)dst+=(act-3)*m*512;
    for(int s=0;s<k;s+=16){
        #pragma unroll
        for(int j=0;j<4;j++){
            int p=T%64, t=(T/64)+4*j;
            int r=row+p, l=s+t;
            if(mode>=4){
                int pos=r+(l/n-k/n/2)*(mode-3);
                A[t][p]=(pos>=0 && pos<m)?a[pos*n+l%n]:0.f;
            }else A[t][p]=(r<m && l<k)?a[mode==1?r*512+h*64+l:mode==2?off+r*m+l:r*k+l]:0.f;
            int u=col+p;
            if(mode==1){
                // Load consecutive dimensions of each key.
                int id=(T%16),key=(T/16)+16*j;
                B[id][key]=(col+key<n)?b[(col+key)*512+h*64+s+id]:0.f;
            }else{
                B[t][p]=(l<k && u<n)?b[mode==2?l*512+h*64+u:l*n+u]:0.f;
            }
        }
        SYNC;
        #pragma unroll
        for(int t=0;t<16;t++){
            float av[4],bv[4];
            #pragma unroll
            for(int i=0;i<4;i++){
                av[i]=A[t][y+i*16];
                bv[i]=B[t][x+i*16];
            }
            #pragma unroll
            for(int i=0;i<4;i++){
                #pragma unroll
                for(int j=0;j<4;j++) c[i][j]=fma(av[i],bv[j],c[i][j]);
            }
        }
        SYNC;
    }
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int r=row+y+i*16,u=col+x+j*16;
        if(r>=m || u>=n)continue;
        float z=c[i][j];
        if(mode==1)dst[off+r*m+u]=z*0.125f;
        else if(mode==2)dst[r*512+h*64+u]=z;
        else {
            if(mode==3)z*=scale[0]*bias[n+u];
            z+=bias[u];
            if(act==1)z+=dst[r*n+u];
            if(act==2)z=0.5f*z*(1.f+erf(z*0.7071067811865475f));
            dst[r*n+u]=z;
        }
    }
}
inline float fold(float v,L float *s,int op){
    s[T]=v;SYNC;
    for(int d=128;d;d/=2){
        if(T<d)s[T]=op==1?fmax(s[T],s[T+d]):op==2?fmin(s[T],s[T+d]):s[T]+s[T+d];
        SYNC;
    }
    float z=s[0];SYNC;return z;
}
__kernel void prob(G float* a,int n){
    L float tmp[256];
    a+=R*n;
    float hi=-INFINITY;
    for(int i=T;i<n;i+=256)hi=fmax(hi,a[i]);
    hi=fold(hi,tmp,1);
    float sum=0;
    for(int i=T;i<n;i+=256){float v=exp(a[i]-hi);a[i]=v;sum+=v;}
    sum=fold(sum,tmp,0);
    for(int i=T;i<n;i+=256)a[i]/=sum;
}
__kernel void layer(G const float *a,G const float *w,G const float *b,G float *z,int d){
    L float tmp[256];
    int j=R*d+T;
    float x=a[j], y=d==512?a[j+256]:0;
    float mean=fold(x+y,tmp,0)/d;
    x-=mean;y=d==512?y-mean:0;
    float inv=rsqrt(fold(x*x+y*y,tmp,0)/d+1.e-5f);
    z[j]=x*inv*w[T]+b[T];
    if(d==512)z[j+256]=y*inv*w[T+256]+b[T+256];
}
// Whisper uses per-tensor dynamic unsigned byte quantization.
__kernel void extrema(G const float *a,G float *pair,int n){
    L float tmp[256];
    float lo=0,hi=0;
    for(int i=R*256+T;i<n;i+=65536){lo=fmin(lo,a[i]);hi=fmax(hi,a[i]);}
    lo=fold(lo,tmp,2);hi=fold(hi,tmp,1);
    if(T==0){pair[R]=lo;pair[R+256]=hi;}
}
__kernel void params(G float *pair){
    L float tmp[256];
    float lo=fold(pair[T],tmp,2),hi=fold(pair[T+256],tmp,1);
    if(T==0){
        float scale=(hi==lo)?1.f:(hi-lo)/255.f;
        pair[0]=scale;pair[1]=rint(-lo/scale);
    }
}
__kernel void quant(G float *data,G const float *pair){
    int i=get_global_id(0);
    data[i]=clamp(rint(data[i]/pair[0])+pair[1],0.f,255.f)-pair[1];
}
__kernel void snake(G const float *x,G float *dst,G const float *alpha,G const float *inv,int n,int size){
    int i=get_global_id(0);
    if(i>=size)return;
    float z=x[i],s=sin(z*alpha[i%n]);
    dst[i]=z+inv[i%n]*(s*s);
}
__kernel void blend(G float *x,G float *base,G float *sum,int size,int index){
    int i=get_global_id(0);
    if(i>=size)return;
    if(index==0){base[i]+=x[i];sum[i]=0.f;}
    else sum[i]+=x[i];
    x[i]=index==3?sum[i]/3.f:base[i];
}
