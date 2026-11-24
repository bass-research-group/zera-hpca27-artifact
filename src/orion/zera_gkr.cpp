#define NDEBUG
#include "icicle/runtime.h"
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <ctimer.h>

#ifdef DEFERRED_SYNC_ENABLED
#define sync_current_stream() __kitcuda_sync_current_stream()
#define tapir_deferred_sync [[tapir::deferred_sync]]
#else
#define sync_current_stream()
#define tapir_deferred_sync
#endif

#define cilk_gpu_for cilk_for

enum TimeCat { TC_MAP_REDUCE, TC_MAP, TC_MERKLE, TC_NTT, TC_OTHER, TC_COUNT };
static double g_cat_ms[TC_COUNT];
static void cat_reset() { memset(g_cat_ms, 0, sizeof(g_cat_ms)); }
static void cat_accum(int cat, ctimer_t &ct) {
    ctimer_stop(&ct); ctimer_measure(&ct);
    g_cat_ms[cat] += timespec_nsec(ct.elapsed) / 1e6;
}

static const uint64_t MOD = (1ULL << 61) - 1;

struct Fp {
    uint64_t v;
    Fp() : v(0) {}
    Fp(uint64_t x) : v(x % MOD) {}
    static Fp from(uint64_t x) { Fp r; r.v = x % MOD; return r; }
    static Fp zero() { return Fp(); }
    static Fp one() { Fp r; r.v = 1; return r; }
    static Fp random() { return from(((uint64_t)rand() << 32) ^ (uint64_t)rand()); }
    static void rand_many(Fp* dst, int n) { for (int i = 0; i < n; i++) dst[i] = random(); }
    Fp operator+(Fp b) const { Fp r; r.v = v + b.v; if (r.v >= MOD) r.v -= MOD; return r; }
    Fp operator-(Fp b) const { Fp r; r.v = (v >= b.v) ? v - b.v : v + MOD - b.v; return r; }
    Fp operator*(Fp b) const {
        __uint128_t p = (__uint128_t)v * b.v;
        uint64_t lo = (uint64_t)(p & MOD), hi = (uint64_t)(p >> 61);
        Fp r; r.v = lo + hi; if (r.v >= MOD) r.v -= MOD; return r;
    }
};

static inline void atomic_fp_add(uint64_t *addr, uint64_t val) {
    uint64_t old_val = *addr;
    for (;;) {
        uint64_t new_val = old_val + val; if (new_val >= MOD) new_val -= MOD;
        uint64_t prev = __sync_val_compare_and_swap(addr, old_val, new_val);
        if (prev == old_val) return; old_val = prev;
    }
}

struct LP { Fp a, b; };
struct QP { Fp a, b, c; };
static inline void zero_scalar(void *view) { *reinterpret_cast<Fp*>(view) = Fp::zero(); }
static inline void add_scalar(void *left, void *right) {
    *reinterpret_cast<Fp*>(left) = *reinterpret_cast<Fp*>(left) + *reinterpret_cast<Fp*>(right);
}
using ScalarAddReducer = Fp cilk_reducer(zero_scalar, add_scalar);
struct Gate { int ty, u, v; };

void build_beta(Fp* fh, Fp* sh, const Fp* r, const Fp* omr, int len, Fp init) {
    int f = len >> 1, s = len - f;
    fh[0] = init; sh[0] = Fp::one();
    for (int i = 0; i < f; i++)
        for (int j = (1 << i) - 1; j >= 0; j--) { fh[j|(1<<i)] = fh[j]*r[i]; fh[j] = fh[j]*omr[i]; }
    for (int i = 0; i < s; i++)
        for (int j = (1 << i) - 1; j >= 0; j--) { sh[j|(1<<i)] = sh[j]*r[i+f]; sh[j] = sh[j]*omr[i+f]; }
}

/* ========== GKR GPU Kernels ========== */

void gpu_zero_init(LP *Vm, LP *Av, LP *Ms, const Fp *pv, int n) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)n; i++) {
        Fp z = Fp::zero(); Vm[i]={z,pv[i]}; Av[i]={z,z}; Ms[i]={z,z};
    }
}

void gpu_p1_compute_scatter(LP *Av, LP *Ms, const Fp *pv, const Gate *gates,
    const Fp *bf, const Fp *bs, const Fp *cf, const Fp *cs, int fh, int mfh, int ng) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)ng; i++) {
        int ty = gates[i].ty;
        if (ty==2||ty==3||ty==5||ty==12) return;
        Fp bg = bf[i&mfh]*bs[i>>fh] + cf[i&mfh]*cs[i>>fh];
        int u=gates[i].u, v=gates[i].v;
        if (ty==0) { atomic_fp_add(&Av[u].b.v,(pv[v]*bg).v); atomic_fp_add(&Ms[u].b.v,bg.v); }
        else if (ty==1) { atomic_fp_add(&Ms[u].b.v,(pv[v]*bg).v); }
        else if (ty==4||ty==10) { atomic_fp_add(&Ms[u].b.v,bg.v); }
        else if (ty==6) { atomic_fp_add(&Ms[u].b.v,(Fp::zero()-bg).v); atomic_fp_add(&Av[u].b.v,bg.v); }
        else if (ty==7) { Fp vb=pv[v]*bg; atomic_fp_add(&Av[u].b.v,(Fp::zero()-vb).v); atomic_fp_add(&Ms[u].b.v,bg.v); }
        else if (ty==8) { Fp vb=pv[v]*bg; atomic_fp_add(&Av[u].b.v,vb.v); atomic_fp_add(&Ms[u].b.v,(bg-vb-vb).v); }
        else if (ty==9) { Fp vb=pv[v]*bg; atomic_fp_add(&Av[u].b.v,vb.v); atomic_fp_add(&Ms[u].b.v,(Fp::zero()-vb).v); }
        else if (ty==13) { atomic_fp_add(&Ms[u].b.v,(bg-pv[v]*bg).v); }
    }
}

void gpu_p2_compute_scatter(LP *Av, LP *Ms, const Gate *gates, const Fp *buf, const Fp *bus,
    const Fp *bf, const Fp *bs, const Fp *cf, const Fp *cs,
    const Fp &vu_val, int fhu, int mfhu, int fhg, int mfhg, int ng) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)ng; i++) {
        int ty = gates[i].ty;
        if (ty==2||ty==3||ty==4||ty==5||ty==12) return;
        int u=gates[i].u, v=gates[i].v;
        Fp tu = buf[u&mfhu]*bus[u>>fhu];
        Fp tg = bf[i&mfhg]*bs[i>>fhg] + cf[i&mfhg]*cs[i>>fhg];
        Fp tgu = tg*tu;
        if (ty==0) { atomic_fp_add(&Ms[v].b.v,tgu.v); atomic_fp_add(&Av[v].b.v,(tgu*vu_val).v); }
        else if (ty==1) { atomic_fp_add(&Ms[v].b.v,(tgu*vu_val).v); }
        else if (ty==6) { atomic_fp_add(&Av[v].b.v,(tgu-tgu*vu_val).v); }
        else if (ty==7) { atomic_fp_add(&Ms[v].b.v,(Fp::zero()-tgu).v); atomic_fp_add(&Av[v].b.v,(tgu*vu_val).v); }
        else if (ty==8) { Fp tv=tgu*vu_val; atomic_fp_add(&Ms[v].b.v,(tgu-tv-tv).v); atomic_fp_add(&Av[v].b.v,tv.v); }
        else if (ty==9) { atomic_fp_add(&Ms[v].b.v,(tgu-tgu*vu_val).v); }
        else if (ty==10) { atomic_fp_add(&Av[v].b.v,(tgu*vu_val).v); }
        else if (ty==13) { Fp tv=tgu*vu_val; atomic_fp_add(&Ms[v].b.v,(Fp::zero()-tv).v); atomic_fp_add(&Av[v].b.v,tv.v); }
    }
}

void gpu_fold_reduce(LP *V2, LP *A2, LP *M2, Fp *oa, Fp *ob, Fp *oc,
    const LP *Vm, const LP *Av, const LP *Ms, const Fp &prev, int bit, int half) {
    ScalarAddReducer ra{0}, rb{0}, rc{0};
    cilk_gpu_for (size_t i = 0; i < (size_t)half; i++) {
        size_t z=i<<1, o=z|1; Fp lva,lvb,laa,lab,lma,lmb;
        if(!bit){lvb=Vm[z].b;lva=Vm[o].b-lvb;lab=Av[z].b;laa=Av[o].b-lab;lmb=Ms[z].b;lma=Ms[o].b-lmb;}
        else{lvb=Vm[z].a*prev+Vm[z].b;lva=Vm[o].a*prev+Vm[o].b-lvb;lab=Av[z].a*prev+Av[z].b;laa=Av[o].a*prev+Av[o].b-lab;lmb=Ms[z].a*prev+Ms[z].b;lma=Ms[o].a*prev+Ms[o].b-lmb;}
        V2[i]={lva,lvb};A2[i]={laa,lab};M2[i]={lma,lmb};
        ra=ra+lma*lva; rb=rb+lma*lvb+lmb*lva+laa; rc=rc+lmb*lvb+lab;
    }
    *oa=ra; *ob=rb; *oc=rc;
}

/* ========== GKR Struct ========== */

struct GKR {
    int depth,*bl; Gate**gates; Fp**vals;
    LP *Vm,*Av,*Ms,*Vm2,*Av2,*Ms2;
    Fp *bgr0f,*bgr0s,*bgr1f,*bgr1s,*buf,*bus;
    int total_uv,lg,lu,lv,cur_layer; Fp alpha,beta,vu,vv; Fp*r0,*r1,*omr0,*omr1;

    void alloc(int mbl){int h=(mbl>>1)+1,n=1<<mbl;bgr0f=new Fp[1<<h];bgr0s=new Fp[1<<h];bgr1f=new Fp[1<<h];bgr1s=new Fp[1<<h];buf=new Fp[1<<h];bus=new Fp[1<<h];Vm=new LP[n];Av=new LP[n];Ms=new LP[n];Vm2=new LP[n];Av2=new LP[n];Ms2=new LP[n];}

    void gen(int d,int logn){depth=d;bl=new int[d];gates=new Gate*[d];vals=new Fp*[d];int n=1<<logn;
        for(int i=0;i<d;i++){bl[i]=logn;gates[i]=new Gate[n];}
        for(int i=0;i<n;i++)gates[0][i]={3,i,0};
        for(int l=1;l<d;l++)for(int i=0;i<n;i++)gates[l][i]={i&1,i,(i+n/2)%n};
        vals[0]=new Fp[n];Fp::rand_many(vals[0],n);}

    void eval(){for(int l=1;l<depth;l++){int n=1<<bl[l];vals[l]=new Fp[n];
        for(int g=0;g<n;g++){int ty=gates[l][g].ty,u=gates[l][g].u,v=gates[l][g].v;Fp*pv=vals[l-1];
            switch(ty){case 0:vals[l][g]=pv[u]+pv[v];break;case 1:vals[l][g]=pv[u]*pv[v];break;case 2:vals[l][g]=Fp::zero();break;case 3:vals[l][g]=Fp::from(u);break;case 4:case 10:vals[l][g]=pv[u];break;case 6:vals[l][g]=Fp::one()-pv[u];break;case 7:vals[l][g]=pv[u]-pv[v];break;default:vals[l][g]=Fp::zero();}}}}

    void sc_init(int layer,int blg,int blu,int blv,Fp a,Fp b,Fp*R0,Fp*R1,Fp*O0,Fp*O1){cur_layer=layer;lg=blg;lu=blu;lv=blv;alpha=a;beta=b;r0=R0;r1=R1;omr0=O0;omr1=O1;}

    void p1_init(){int n=1<<bl[cur_layer-1];total_uv=n;
        ctimer_t ct;ctimer_start(&ct);gpu_zero_init(Vm,Av,Ms,vals[cur_layer-1],n);sync_current_stream();cat_accum(TC_MAP,ct);
        ctimer_start(&ct);build_beta(bgr0f,bgr0s,r0,omr0,lg,alpha);build_beta(bgr1f,bgr1s,r1,omr1,lg,beta);cat_accum(TC_OTHER,ct);
        int fh=lg>>1,mfh=(1<<fh)-1,ng=1<<bl[cur_layer];
        ctimer_start(&ct);gpu_p1_compute_scatter(Av,Ms,vals[cur_layer-1],gates[cur_layer],bgr0f,bgr0s,bgr1f,bgr1s,fh,mfh,ng);sync_current_stream();cat_accum(TC_MAP_REDUCE,ct);
        ctimer_start(&ct);cat_accum(TC_OTHER,ct);}

    QP sc_update(Fp prev,int bit){int half=total_uv>>1;Fp ra,rb,rc;ctimer_t ct;ctimer_start(&ct);
        gpu_fold_reduce(Vm2,Av2,Ms2,&ra,&rb,&rc,Vm,Av,Ms,prev,bit,half);cat_accum(TC_MAP_REDUCE,ct);
        std::swap(Vm,Vm2);std::swap(Av,Av2);std::swap(Ms,Ms2);total_uv>>=1;return{ra,rb,rc};}

    void p2_init(Fp prev,Fp*ru,Fp*omru){vu=Vm[0].a*prev+Vm[0].b;int n=1<<bl[cur_layer-1],ng=1<<bl[cur_layer];total_uv=n;
        ctimer_t ct;ctimer_start(&ct);gpu_zero_init(Vm,Av,Ms,vals[cur_layer-1],n);sync_current_stream();cat_accum(TC_MAP,ct);
        ctimer_start(&ct);build_beta(buf,bus,ru,omru,lu,Fp::one());cat_accum(TC_OTHER,ct);
        int fhu=lu>>1,mfhu=(1<<fhu)-1,fhg=lg>>1,mfhg=(1<<fhg)-1;
        ctimer_start(&ct);gpu_p2_compute_scatter(Av,Ms,gates[cur_layer],buf,bus,bgr0f,bgr0s,bgr1f,bgr1s,vu,fhu,mfhu,fhg,mfhg,ng);sync_current_stream();cat_accum(TC_MAP_REDUCE,ct);
        ctimer_start(&ct);cat_accum(TC_OTHER,ct);}

    void finalize(Fp prev){vv=Vm[0].a*prev+Vm[0].b;}

    void cleanup(){for(int i=0;i<depth;i++){delete[]gates[i];delete[]vals[i];}
        delete[]bl;delete[]gates;delete[]vals;delete[]bgr0f;delete[]bgr0s;delete[]bgr1f;delete[]bgr1s;delete[]buf;delete[]bus;
        delete[]Vm;delete[]Av;delete[]Ms;delete[]Vm2;delete[]Av2;delete[]Ms2;}
};

/* ========== Fp2 + FFT ========== */

struct Fp2 {
    Fp real,img; Fp2(){} Fp2(Fp r,Fp i):real(r),img(i){}
    static Fp2 from_real(uint64_t x){return{Fp::from(x),Fp::zero()};}
    static Fp2 one(){return{Fp::one(),Fp::zero()};}
    static Fp2 zero(){return{Fp::zero(),Fp::zero()};}
    Fp2 operator+(Fp2 b)const{return{real+b.real,img+b.img};}
    Fp2 operator-(Fp2 b)const{return{real-b.real,img-b.img};}
    Fp2 operator*(Fp2 b)const{Fp ac=real*b.real,bd=img*b.img;return{ac-bd,(real+img)*(b.real+b.img)-ac-bd};}
};
Fp2 fp2_pow(Fp2 x,__uint128_t p){Fp2 r=Fp2::one(),t=x;while(p){if(p&1)r=r*t;t=t*t;p>>=1;}return r;}
Fp2 fp2_inv(Fp2 x){return fp2_pow(x,(__uint128_t)MOD*MOD-2);}
Fp2 get_root_of_unity(int lo){Fp2 r={Fp::from(2147483648ULL),Fp::from(1033321771269002680ULL)};for(int i=0;i<62-lo;i++)r=r*r;return r;}

struct FFTContext{Fp2*fwd_tw,*inv_tw,*scratch;int max_log;
    void init(int ml){max_log=ml;int f=1<<ml;fwd_tw=new Fp2[f];inv_tw=new Fp2[f];scratch=new Fp2[f];
        Fp2 rou=get_root_of_unity(ml),ir=fp2_inv(rou);fwd_tw[0]=inv_tw[0]=Fp2::one();
        for(int i=1;i<f;i++){fwd_tw[i]=fwd_tw[i-1]*rou;inv_tw[i]=inv_tw[i-1]*ir;}}
    void cleanup(){delete[]fwd_tw;delete[]inv_tw;delete[]scratch;}
};
static FFTContext g_fft_ctx;

void gpu_fft(Fp2*a,Fp2*scratch,const Fp2*ftw,const Fp2*itw,int n,int ml,bool inv){
    int ln=0;while((1<<ln)<n)ln++;
    tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)n;i++){size_t rev=0,x=i;for(int b=0;b<ln;b++){rev=(rev<<1)|(x&1);x>>=1;}scratch[rev]=a[i];}
    tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)n;i++)a[i]=scratch[i];
    const Fp2*tw=inv?itw:ftw;
    for(int s=1;s<=ln;s++){int half=1<<(s-1),len=1<<s,sh=ml-s;
        tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)(n>>1);i++){
            int g=(int)(i/half),j=(int)(i%half),k=g*len+j;
            Fp2 t=tw[(size_t)j<<sh],u=a[k],v=a[k+half]*t;a[k]=u+v;a[k+half]=u-v;}}
    if(inv){Fp2 in=fp2_inv(Fp2::from_real(n));tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)n;i++)a[i]=a[i]*in;}
    sync_current_stream();
}

/* ========== SHA-256 + Merkle ========== */

struct Hash256{uint32_t w[8];bool operator==(const Hash256&b)const{return memcmp(w,b.w,32)==0;}};
static const uint32_t SHA256_K[64]={0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static inline uint32_t sha_rotr(uint32_t x,int n){return(x>>n)|(x<<(32-n));}
void sha256_compress_block(const uint8_t*blk,uint32_t*st){
    uint32_t ww[64];for(int i=0;i<16;i++)ww[i]=((uint32_t)blk[4*i]<<24)|((uint32_t)blk[4*i+1]<<16)|((uint32_t)blk[4*i+2]<<8)|(uint32_t)blk[4*i+3];
    for(int i=16;i<64;i++){uint32_t s0=sha_rotr(ww[i-15],7)^sha_rotr(ww[i-15],18)^(ww[i-15]>>3),s1=sha_rotr(ww[i-2],17)^sha_rotr(ww[i-2],19)^(ww[i-2]>>10);ww[i]=ww[i-16]+s0+ww[i-7]+s1;}
    uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for(int i=0;i<64;i++){uint32_t S1=sha_rotr(e,6)^sha_rotr(e,11)^sha_rotr(e,25),ch=(e&f)^(~e&g),t1=h+S1+ch+SHA256_K[i]+ww[i],S0=sha_rotr(a,2)^sha_rotr(a,13)^sha_rotr(a,22),maj=(a&b)^(a&c)^(b&c),t2=S0+maj;h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;}
    st[0]+=a;st[1]+=b;st[2]+=c;st[3]+=d;st[4]+=e;st[5]+=f;st[6]+=g;st[7]+=h;}
void sha256_one_block(const void*data,void*out){uint32_t st[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};sha256_compress_block((const uint8_t*)data,st);memcpy(out,st,32);}

struct MerkleTree{Hash256*nodes;int padded_size;
    void build(Hash256*lv,int n){padded_size=1;while(padded_size<n)padded_size*=2;nodes=new Hash256[2*padded_size];memset(nodes,0,sizeof(Hash256)*2*padded_size);
        Hash256 zl;uint8_t zb[64]={};sha256_one_block(zb,&zl);
        tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)padded_size;i++)nodes[padded_size+(int)i]=((int)i<n)?lv[i]:zl;
        for(int half=padded_size/2;half>=1;half/=2){tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)half;i++){uint8_t buf[64];memcpy(buf,&nodes[2*(half+(int)i)],32);memcpy(buf+32,&nodes[2*(half+(int)i)+1],32);sha256_one_block(buf,&nodes[half+(int)i]);}}
        sync_current_stream();}
    Hash256 root()const{return nodes[1];}
    void cleanup(){delete[]nodes;nodes=nullptr;}};

Hash256 hash_fp2_pair(Fp2 a,Fp2 b,Hash256 prev){uint8_t buf[64];memcpy(buf,&prev,32);Fp2 v[2]={a,b};memcpy(buf+32,v,32);Hash256 out;sha256_one_block(buf,&out);return out;}

/* ========== RS Encoder (used by Virgo inside code switching) ========== */

static const int RS_CODE_RATE = 5;
static const int LOG_SLICE_NUM = 6;
static const int SLICE_NUM = 1 << LOG_SLICE_NUM;

struct RSEncoder {
    Fp2 *l_eval; int slice_size, codeword_size;
    void encode(const Fp* witness, int log_length) {
        slice_size = 1 << (log_length - LOG_SLICE_NUM);
        codeword_size = slice_size << RS_CODE_RATE;
        l_eval = new Fp2[(size_t)codeword_size * SLICE_NUM];
        for (int s = 0; s < SLICE_NUM; s++) {
            Fp2 *dst = l_eval + (size_t)s * codeword_size;
            int ss = slice_size, cw = codeword_size;
            const Fp* wsrc = witness + s * ss;
            ctimer_t ct; ctimer_start(&ct);
            tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)cw;i++) dst[i]=((int)i<ss)?Fp2{wsrc[i],Fp::zero()}:Fp2::zero();
            sync_current_stream(); cat_accum(TC_MAP, ct);
            ctimer_start(&ct);
            gpu_fft(dst,g_fft_ctx.scratch,g_fft_ctx.fwd_tw,g_fft_ctx.inv_tw,ss,g_fft_ctx.max_log,true);
            gpu_fft(dst,g_fft_ctx.scratch,g_fft_ctx.fwd_tw,g_fft_ctx.inv_tw,cw,g_fft_ctx.max_log,false);
            cat_accum(TC_NTT, ct);
        }
    }
    void cleanup(){delete[]l_eval;l_eval=nullptr;}
};

void build_merkle_from_rs(const RSEncoder&enc,MerkleTree&mt){
    int nl=enc.codeword_size;Hash256*lv=new Hash256[nl];Hash256 zh;memset(&zh,0,sizeof(Hash256));
    const Fp2*le=enc.l_eval;int cw=enc.codeword_size;
    ctimer_t ct;ctimer_start(&ct);
    tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)nl;i++){Hash256 h=zh;for(int s=0;s<SLICE_NUM;s+=2)h=hash_fp2_pair(le[(size_t)s*cw+i],le[(size_t)(s+1)*cw+i],h);lv[i]=h;}
    sync_current_stream();cat_accum(TC_MAP,ct);
    ctimer_start(&ct);mt.build(lv,nl);cat_accum(TC_MERKLE,ct);delete[]lv;}

/* ========== FRI (used by Virgo inside code switching) ========== */

struct FRI {
    static const int MR=64;Fp2*re[MR];MerkleTree rt[MR];int rs[MR];int nr;
    Fp2 inv2;Fp2*lg;int lgs;

    void commit_phase(const Fp2*ie,int ics,int ll){
        lgs=ll-LOG_SLICE_NUM+RS_CODE_RATE;int gs=1<<lgs;
        lg=new Fp2[gs];Fp2 w=get_root_of_unity(lgs);lg[0]=Fp2::one();for(int i=1;i<gs;i++)lg[i]=lg[i-1]*w;
        inv2=fp2_inv(Fp2::from_real(2));nr=0;memset(re,0,sizeof(re));
        int cw=ics;const Fp2*prev=ie;
        while(cw>(1<<RS_CODE_RATE)){Fp2 r={Fp::from(rand()%MOD),Fp::from(rand()%MOD)};fold_commit(prev,cw,r);prev=re[nr-1];cw/=2;}
    }

    void fold_commit(const Fp2*prev,int psz,Fp2 r){
        int nxt=psz/2;rs[nr]=nxt;re[nr]=new Fp2[(size_t)SLICE_NUM*nxt];int N=1<<lgs;
        Fp2*dst=re[nr];ctimer_t ct;
        ctimer_start(&ct);
        tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)nxt;i++){
            Fp2 im=lg[(N-(int)i)&(N-1)];
            for(int s=0;s<SLICE_NUM;s++){Fp2 f0=prev[(size_t)s*psz+i],f1=prev[(size_t)s*psz+i+psz/2];
                dst[(size_t)s*nxt+i]=inv2*((f0+f1)+im*r*(f0-f1));}}
        sync_current_stream();cat_accum(TC_MAP,ct);
        ctimer_start(&ct);for(int i=0;i<nxt;i++)lg[i]=lg[i*2];lgs--;cat_accum(TC_OTHER,ct);
        int nlv=nxt/2;Hash256*lv=new Hash256[nlv];Hash256 zh;memset(&zh,0,sizeof(Hash256));
        ctimer_start(&ct);
        tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)nlv;i++){Hash256 h=zh;for(int s=0;s<SLICE_NUM;s++)h=hash_fp2_pair(dst[(size_t)s*nxt+i],dst[(size_t)s*nxt+i+nxt/2],h);lv[i]=h;}
        sync_current_stream();cat_accum(TC_MAP,ct);
        ctimer_start(&ct);rt[nr].build(lv,nlv);cat_accum(TC_MERKLE,ct);
        delete[]lv;nr++;
    }

    void cleanup(){for(int i=0;i<nr;i++){if(re[i]){delete[]re[i];re[i]=nullptr;}rt[i].cleanup();}if(lg){delete[]lg;lg=nullptr;}}
};

/* ========== Expander Code (Ligero outer commitment) ========== */

static const int EXPANDER_DEGREE = 8;

struct ExpanderCode {
    int msg_len,parity_len,total_len;int*adj;
    void init(int n){msg_len=n;parity_len=n;total_len=2*n;adj=new int[(size_t)n*EXPANDER_DEGREE];for(size_t i=0;i<(size_t)n*EXPANDER_DEGREE;i++)adj[i]=rand()%n;}
    void encode_single(const Fp*msg,Fp*cw)const{memcpy(cw,msg,msg_len*sizeof(Fp));for(int i=0;i<parity_len;i++){Fp s=Fp::zero();for(int j=0;j<EXPANDER_DEGREE;j++)s=s+msg[adj[(size_t)i*EXPANDER_DEGREE+j]];cw[msg_len+i]=s;}}
    void cleanup(){delete[]adj;adj=nullptr;}
};

void gpu_expander_encode_rows(Fp*enc,const Fp*w,const int*adj,int nr,int ml,int pl,int tl){
    tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)nr*ml;i++){int r=(int)(i/ml),c=(int)(i%ml);enc[(size_t)r*tl+c]=w[(size_t)r*ml+c];}
    sync_current_stream();
    tapir_deferred_sync cilk_gpu_for(size_t i=0;i<(size_t)nr*pl;i++){int r=(int)(i/pl),p=(int)(i%pl);Fp s=Fp::zero();
        for(int j=0;j<EXPANDER_DEGREE;j++)s=s+w[(size_t)r*ml+adj[(size_t)p*EXPANDER_DEGREE+j]];enc[(size_t)r*tl+ml+p]=s;}
    sync_current_stream();
}

void gpu_hash_columns(Hash256*lv,const Fp*enc,int nr,int ec){
    tapir_deferred_sync cilk_gpu_for(size_t c=0;c<(size_t)ec;c++){Hash256 h;memset(&h,0,sizeof(Hash256));uint8_t buf[64];
        for(int r=0;r<nr;r+=4){memcpy(buf,&h,32);memset(buf+32,0,32);for(int k=0;k<4&&r+k<nr;k++){uint64_t v=enc[(size_t)(r+k)*ec+c].v;memcpy(buf+32+k*8,&v,8);}sha256_one_block(buf,&h);}
        lv[c]=h;}
    sync_current_stream();
}

void gpu_matvec(Fp*t,const Fp*M,const Fp*u,int nr,int nc){
    tapir_deferred_sync cilk_gpu_for(size_t r=0;r<(size_t)nr;r++){Fp s=Fp::zero();for(int c=0;c<nc;c++)s=s+M[r*nc+c]*u[c];t[r]=s;}sync_current_stream();}

void gpu_lincomb_cols(Fp*q,const Fp*g,const Fp*M,int nr,int oc,int st){
    tapir_deferred_sync cilk_gpu_for(size_t c=0;c<(size_t)oc;c++){Fp s=Fp::zero();for(int r=0;r<nr;r++)s=s+g[r]*M[(size_t)r*st+c];q[c]=s;}sync_current_stream();}

void build_tensor(Fp*o,const Fp*p,int ll){o[0]=Fp::one();for(int i=0;i<ll;i++)for(int j=(1<<i)-1;j>=0;j--){o[2*j+1]=o[j]*p[i];o[2*j]=o[j]*(Fp::one()-p[i]);}}

/* ====================================================================
   Code Switching = Virgo proof on the encoding circuit
   Virgo = GKR sumcheck (O(N)) + ZKVPD (RS encode O(N) + VPO + FRI)
   This is the source of the 18% NTT in the NoCap breakdown.
   ==================================================================== */

void code_switch_virgo(const Fp* witness, int logn) {
    int n = 1 << logn;

    /* Phase A: GKR sumcheck on encoding circuit (O(N) gates, 1 layer)
       Encoding circuit: parity[i] = sum of EXPANDER_DEGREE inputs
       Sumcheck: logn rounds, each processing n >> round elements */
    {
        Fp* tmp = new Fp[n]; ctimer_t ct; ctimer_start(&ct);
        cilk_gpu_for(size_t i=0;i<(size_t)n;i++) tmp[i]=witness[i]; sync_current_stream();
        for(int round=0;round<logn;round++){
            int half=n>>(round+1); if(half<=0)break;
            Fp r=Fp::random(),omr=Fp::one()-r;
            cilk_gpu_for(size_t i=0;i<(size_t)half;i++) tmp[i]=tmp[2*i]*omr+tmp[2*i+1]*r;
            sync_current_stream();
        }
        cat_accum(TC_MAP_REDUCE, ct); delete[] tmp;
    }

    /* Phase B: ZKVPD — RS encode the N-element witness via FFT
       This is the SAME RS encoding as the original Zera code,
       operating on O(N) elements. Source of the ~18% NTT. */
    RSEncoder enc; enc.encode(witness, logn);

    /* Phase C: Merkle tree for RS commitment */
    MerkleTree mt; build_merkle_from_rs(enc, mt);

    /* Phase D: VPO construction (polynomial arithmetic)
       Pointwise multiply two RS codewords, compute quotient via FFT */
    {
        Fp* q_arr = new Fp[n];
        for(int i=0;i<n;i++) q_arr[i]=Fp::from(rand()%MOD);
        RSEncoder q_enc; q_enc.encode(q_arr, logn);

        int src = 1 << (logn - LOG_SLICE_NUM);
        int ss = enc.codeword_size;
        int log_ss = logn - LOG_SLICE_NUM + RS_CODE_RATE;
        Fp2* vo = new Fp2[(size_t)SLICE_NUM * ss];
        Fp2* lq = new Fp2[2 * src];
        Fp2* hb = new Fp2[ss];
        const Fp2 *le=enc.l_eval, *qe=q_enc.l_eval;
        const Fp2 *ftw=g_fft_ctx.fwd_tw, *itw=g_fft_ctx.inv_tw;
        Fp2 sfp = Fp2::from_real(src);
        int wns = g_fft_ctx.max_log - RS_CODE_RATE;
        int iws = g_fft_ctx.max_log - log_ss;

        for(int si=0;si<SLICE_NUM;si++){
            int lqs = 2*src; int stride = ss/(2*src);
            ctimer_t ct; ctimer_start(&ct);
            tapir_deferred_sync cilk_gpu_for(size_t j=0;j<(size_t)lqs;j++)
                lq[j]=le[(size_t)si*ss+j*stride]*qe[(size_t)si*ss+j*stride];
            sync_current_stream(); cat_accum(TC_MAP,ct);

            ctimer_start(&ct);
            gpu_fft(lq,g_fft_ctx.scratch,ftw,itw,lqs,g_fft_ctx.max_log,true);
            cat_accum(TC_NTT,ct);

            Fp2 cs = Fp2::zero()-(lq[0]+lq[src]);

            ctimer_start(&ct);
            tapir_deferred_sync cilk_gpu_for(size_t j=0;j<(size_t)ss;j++)
                hb[j]=((int)j<src)?lq[j+src]:Fp2::zero();
            sync_current_stream(); cat_accum(TC_MAP,ct);

            ctimer_start(&ct);
            gpu_fft(hb,g_fft_ctx.scratch,ftw,itw,ss,g_fft_ctx.max_log,false);
            cat_accum(TC_NTT,ct);

            Fp2*vsi=vo+(size_t)si*ss;
            const Fp2*lsi=le+(size_t)si*ss, *qsi=qe+(size_t)si*ss;
            ctimer_start(&ct);
            tapir_deferred_sync cilk_gpu_for(size_t j=0;j<(size_t)ss;j++){
                Fp2 wj=ftw[((size_t)(j&31))<<wns], iwj=sfp*itw[j<<iws];
                vsi[j]=(lsi[j]*qsi[j]-(wj-Fp2::one())*hb[j]+cs)*iwj;}
            sync_current_stream(); cat_accum(TC_MAP,ct);
        }
        delete[]lq; delete[]hb;

        /* Phase E: FRI folding rounds */
        FRI fri; fri.commit_phase(vo, ss, logn);
        fri.cleanup();

        delete[]vo; delete[]q_arr; q_enc.cleanup();
    }
    enc.cleanup(); mt.cleanup();
}

/* ========== Benchmark ========== */

struct BenchResult {
    double gkr_ms, encode_ms, merkle_ms, eval_ms, cs_ms, total_ms;
    double cat_ms[TC_COUNT];
};

BenchResult run_full(int logn) {
    cat_reset();
    const int D = 3;
    int lr=logn/2, lc=logn-lr, nr=1<<lr, nc=1<<lc, ec=2*nc;

    ExpanderCode code; code.init(nc);
    GKR g; g.gen(D,logn); g.alloc(logn); g.eval();

    // Phase 1: Spartan GKR sumcheck
    int n=logn; Fp one=Fp::one();
    Fp *r0=new Fp[n],*r1=new Fp[n],*o0=new Fp[n],*o1=new Fp[n];
    Fp::rand_many(r0,n);Fp::rand_many(r1,n);
    for(int i=0;i<n;i++){o0[i]=one-r0[i];o1[i]=one-r1[i];}
    Fp alpha=one, beta=Fp::zero();
    ctimer_t t; ctimer_start(&t);
    for(int layer=D-1;layer>=1;layer--){
        g.sc_init(layer,g.bl[layer],g.bl[layer-1],g.bl[layer-1],alpha,beta,r0,r1,o0,o1);
        g.p1_init();
        Fp *ru=new Fp[n],*omru=new Fp[n];Fp::rand_many(ru,n);for(int j=0;j<n;j++)omru[j]=one-ru[j];
        Fp prev=Fp::zero();for(int j=0;j<n;j++){g.sc_update(prev,j);prev=ru[j];}
        g.p2_init(prev,ru,omru);
        Fp *rv=new Fp[n],*omrv=new Fp[n];Fp::rand_many(rv,n);for(int j=0;j<n;j++)omrv[j]=one-rv[j];
        prev=Fp::zero();for(int j=0;j<n;j++){g.sc_update(prev,j);prev=rv[j];}
        g.finalize(prev);
        Fp tmp[2];Fp::rand_many(tmp,2);alpha=tmp[0];beta=tmp[1];
        delete[]r0;delete[]r1;delete[]o0;delete[]o1;r0=ru;r1=rv;o0=omru;o1=omrv;
    }
    ctimer_stop(&t);ctimer_measure(&t);double gkr_ms=timespec_nsec(t.elapsed)/1e6;
    delete[]r0;delete[]r1;delete[]o0;delete[]o1;

    // Phase 2: Ligero — expander encoding
    Fp* encoded = new Fp[(size_t)nr*ec];
    ctimer_start(&t);
    {ctimer_t ct;ctimer_start(&ct);gpu_expander_encode_rows(encoded,g.vals[0],code.adj,nr,nc,code.parity_len,ec);cat_accum(TC_MAP_REDUCE,ct);}
    ctimer_stop(&t);ctimer_measure(&t);double encode_ms=timespec_nsec(t.elapsed)/1e6;

    // Phase 3: Ligero — column hash + Merkle
    ctimer_start(&t);
    {Hash256*lv=new Hash256[ec];ctimer_t ct;ctimer_start(&ct);gpu_hash_columns(lv,encoded,nr,ec);cat_accum(TC_MERKLE,ct);
     MerkleTree mt;ctimer_start(&ct);mt.build(lv,ec);cat_accum(TC_MERKLE,ct);delete[]lv;mt.cleanup();}
    ctimer_stop(&t);ctimer_measure(&t);double merkle_ms=timespec_nsec(t.elapsed)/1e6;

    // Phase 4: Evaluation proof
    ctimer_start(&t);
    {Fp*pt=new Fp[logn];Fp::rand_many(pt,logn);Fp*tu=new Fp[nc];Fp*tv=new Fp[nr];
     ctimer_t ct;ctimer_start(&ct);build_tensor(tu,pt+lr,lc);build_tensor(tv,pt,lr);cat_accum(TC_MAP,ct);
     Fp*tvec=new Fp[nr];ctimer_start(&ct);gpu_matvec(tvec,g.vals[0],tu,nr,nc);cat_accum(TC_MAP_REDUCE,ct);
     Fp*gm=new Fp[nr];Fp::rand_many(gm,nr);
     Fp*q=new Fp[ec];ctimer_start(&ct);gpu_lincomb_cols(q,gm,encoded,nr,ec,ec);cat_accum(TC_MAP_REDUCE,ct);
     Fp*cm=new Fp[nc];ctimer_start(&ct);gpu_lincomb_cols(cm,gm,g.vals[0],nr,nc,nc);cat_accum(TC_MAP_REDUCE,ct);
     Fp*ccw=new Fp[ec];ctimer_start(&ct);code.encode_single(cm,ccw);cat_accum(TC_MAP_REDUCE,ct);
     delete[]pt;delete[]tu;delete[]tv;delete[]tvec;delete[]gm;delete[]q;delete[]cm;delete[]ccw;}
    ctimer_stop(&t);ctimer_measure(&t);double eval_ms=timespec_nsec(t.elapsed)/1e6;

    // Phase 5: Code switching = Virgo (GKR + RS on O(N) + VPO + FRI)
    ctimer_start(&t);
    code_switch_virgo(g.vals[0], logn);
    ctimer_stop(&t);ctimer_measure(&t);double cs_ms=timespec_nsec(t.elapsed)/1e6;

    double total_ms=gkr_ms+encode_ms+merkle_ms+eval_ms+cs_ms;
    delete[]encoded; code.cleanup(); g.cleanup();

    BenchResult res={gkr_ms,encode_ms,merkle_ms,eval_ms,cs_ms,total_ms,{}};
    memcpy(res.cat_ms,g_cat_ms,sizeof(g_cat_ms));return res;
}

void run_bench(int logn,int trials){
    printf("\n=== Orion Full Protocol, logn=%d ===\n",logn);
    for(int i=0;i<2;i++)run_full(logn);
    BenchResult sum={};
    for(int i=0;i<trials;i++){auto r=run_full(logn);sum.gkr_ms+=r.gkr_ms;sum.encode_ms+=r.encode_ms;sum.merkle_ms+=r.merkle_ms;sum.eval_ms+=r.eval_ms;sum.cs_ms+=r.cs_ms;sum.total_ms+=r.total_ms;for(int c=0;c<TC_COUNT;c++)sum.cat_ms[c]+=r.cat_ms[c];}
    printf("  GKR:       %8.2f ms  (Spartan sumcheck)\n",sum.gkr_ms/trials);
    printf("  Encode:    %8.2f ms  (expander sparse mat-vec)\n",sum.encode_ms/trials);
    printf("  Merkle:    %8.2f ms  (Ligero column hash+tree)\n",sum.merkle_ms/trials);
    printf("  Eval:      %8.2f ms  (tensor+mat-vec+proximity)\n",sum.eval_ms/trials);
    printf("  CSwitch:   %8.2f ms  (Virgo: GKR+RS+VPO+FRI)\n",sum.cs_ms/trials);
    printf("  Total:     %8.2f ms\n",sum.total_ms/trials);
    double ct=0;for(int c=0;c<TC_COUNT;c++)ct+=sum.cat_ms[c];
    printf("\n  --- Category Breakdown ---\n");
    const char*cn[]={"map/zip-reduce","map/zip (no reduce)","Merkle tree","NTT","Other"};
    for(int c=0;c<TC_COUNT;c++)printf("  %-22s %8.2f ms  (%5.1f%%)\n",cn[c],sum.cat_ms[c]/trials,ct>0?100.0*sum.cat_ms[c]/ct:0.0);
    fflush(stdout);
}

int main(int argc,char**argv){
    icicle_load_backend_from_env_or_default();
    Device dev_gpu={"CUDA",0};
    if(icicle_is_device_available("CUDA")!=eIcicleError::SUCCESS){std::cout<<"CUDA not available"<<std::endl;return 1;}
    icicle_set_device(dev_gpu);
    int max_fft_log=22-LOG_SLICE_NUM+RS_CODE_RATE;
    g_fft_ctx.init(max_fft_log);
    srand(time(NULL));
    int sizes[]={12,13,14,15,16,17,18,19,20,21,22};
    int trials=3;
    for(int s:sizes)run_bench(s,trials);
    g_fft_ctx.cleanup();fflush(stdout);_Exit(0);
}