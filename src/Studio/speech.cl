// OpenCL C 1.2. One 64-lane work group per output row or attention head.
// No vendor extensions. All lane reductions use explicit local barriers.
#define G __global
#define L __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define T ((int)get_local_id(0))
#define R ((int)get_group_id(0))

inline float reduce(float v,L float *tmp,int maximum) {
    tmp[T]=v;
    SYNC;
    for (int n=32;n;n>>=1) {
        if(T<n) tmp[T]=maximum?fmax(tmp[T],tmp[T+n]):tmp[T]+tmp[T+n];
        SYNC;
    }
    float result=tmp[0];
    SYNC;
    return result;
}

__kernel void norm(G const float *src,G const float *w,G const float *b,G float *dst) {
    L float tmp[64];
    float a[16],sum=0;
    for(int i=0;i<16;i++) { a[i]=src[i*64+T]; sum+=a[i]; }
    float mean=reduce(sum,tmp,0)/1024.0f;
    sum=0;
    for(int i=0;i<16;i++) { a[i]-=mean; sum+=a[i]*a[i]; }
    float inv=rsqrt(reduce(sum,tmp,0)/1024.0f+1.e-5f);
    for(int i=0;i<16;i++) {
        int j=i*64+T;
        dst[j]=a[i]*inv*w[j]+b[j];
    }
}

// The two 8-row input projections for learned query and value updates.
__kernel void rank8(G const float *x,G const float *ab,int layer,G float *low) {
    L float tmp[64];
    int base=(layer*32+R+(R>=8?8:0))*1024;
    float v=0;
    for(int i=T;i<1024;i+=64) v+=x[i]*ab[base+i];
    v=reduce(v,tmp,0);
    if(T==0) low[R]=v;
}

// Weights are original unsigned bytes with a scale and zero point per 32 values.
__kernel void project(G const float4 *x,G const uchar4 *q,G const float *sc,G const uchar *zp,
                      G const float *bias,G float *out,int width,int op) {
    L float tmp[64];
    int base=R*(width/4);
    float v=0;
    for(int i=T;i<width/4;i+=64) {
        int j=base+i;
        float4 w=convert_float4(q[j])-(float)zp[j/8];
        v+=dot(x[i],w)*sc[j/8];
    }
    v=reduce(v,tmp,0)+bias[R];
    if(T==0) {
        if(op==1) v+=out[R];
        if(op==2) v*=0.5f*(1.f+tanh(0.7978845608f*v*(1.f+0.044715f*v*v)));
        out[R]=v;
    }
}

// kv is [24,2,16,1024,64]. Position is supplied with the current embedding.
__kernel void attend(G const float *tri,G float *kv,G const float *ab,G const float *low,
                     int layer,G const float *state,G float *dst) {
    L float tmp[64],scores[1024],query[64];
    int pos=(int)state[1024], h=R*64+T;
    int k=(layer*32+R)*65536, v=k+16*65536;
    float q=tri[h], val=tri[h+2048];
    if(layer>=2) {
        int base=(layer-2)*32768+8192+h;
        for(int i=0;i<8;i++) {
            q+=low[i]*ab[base+i*1024];
            val+=low[8+i]*ab[base+16384+i*1024];
        }
    }
    query[T]=q;
    kv[k+pos*64+T]=tri[h+1024];
    kv[v+pos*64+T]=val;
    barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
    float hi=-INFINITY;
    for(int j=T;j<=pos;j+=64) {
        float s=0;
        for(int t=0;t<16;t++) s+=dot(vload4(t,query),vload4(t,kv+k+j*64));
        scores[j]=s*0.125f;
        hi=fmax(hi,scores[j]);
    }
    hi=reduce(hi,tmp,1);
    float sum=0;
    for(int j=T;j<=pos;j+=64) {
        scores[j]=exp(scores[j]-hi);
        sum+=scores[j];
    }
    sum=reduce(sum,tmp,0);
    float z=0;
    for(int j=0;j<=pos;j++) z+=scores[j]*kv[v+j*64+T];
    dst[h]=z/sum;
}
