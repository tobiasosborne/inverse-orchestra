// Greedy block coordinate search in a nonnegative spectral surrogate.
// One iteration costs only the affected frames. The final waveform loss
// and its gradients are evaluated separately, on actual synthesized PCM.
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>
#include <random>
using std::vector;
struct State { int s,e,k,p; float a; };
static float envelope(int t,int s,int e,float tau,int k) {
    if(t<s) return 0.f;
    float x=(t==s?0.68f:1.f);
    if(k==7 || k==14 || k==15) x*=std::exp(-.058f*(t-s));
    if(t>=e)x*=std::exp(-(t-e+.65f)/tau);
    return x;
}
extern "C" void climb(float *R,const float *D,const float *orig,const float *options,
                       float *result,int T,int B,int N,int sweeps,float tau,float *trace) {
    const int tail=std::min(17,int(3*tau)+1);
    vector<State> state(N);
    vector<int> order(N);
    std::iota(order.begin(),order.end(),0);
    std::mt19937 gen(935);
    auto atom=[&](int k,int p){return D+(k*128+p)*B;};
    auto add=[&](State a,float sign) {
        if(a.a==0)return;
        auto d=atom(a.k,a.p);
        for(int t=a.s;t<std::min(T,a.e+tail);t++) {
            float gain=sign*a.a*envelope(t,a.s,a.e,tau,a.k);
            float *r=R+t*B;
            for(int j=0;j<B;j++) r[j]+=gain*d[j];
        }
    };
    for(int i=0;i<N;i++){
        auto v=orig+10*i;
        State z{int(v[0]),int(v[1]),int(v[2]),int(v[3]),v[4]};
        state[i]=z;add(z,-1.f);
    }
    auto loss=[&](){double a=0.;for(int i=0;i<T*B;i++)a+=R[i]*R[i];return float(a);};
    trace[0]=loss();
    for(int pass=0;pass<sweeps;pass++){
        std::shuffle(order.begin(),order.end(),gen);
        for(int i:order){
            auto v=orig+10*i;
            const int s0=v[0], e0=v[1], k0=v[2], p0=v[3];
            const bool seed=v[4]>0;
            const float pr=v[5];
            const bool edit=(pass>=2);
            if(!edit && !seed)continue;
            State z=state[i];
            add(z,1.f);
            State best{s0,e0,k0,p0,0};
            const float duration=std::min(1.7f,std::sqrt((e0-s0)*.20f));
            // The edit penalties are measured in units of locally normalized
            // residual energy. Selecting 'off' is also an explicit proposal.
            float cost=(seed && (!edit || pr>.69f))?1e20f:0.f;
            const int left=std::max(0,s0-2),right=std::min(T,e0+tail+4);
            vector<float> dot(right-left);
            for(int alt=0;alt<(edit?4:1);alt++){
                auto opt=options+12*i+3*alt;
                int k=opt[0],p=opt[1];
                if(k<0)continue;
                auto d=atom(k,p);
                for(int t=left;t<right;t++){
                    const float *r=R+B*t;
                    float a=0;
                    for(int j=0;j<B;j++)a+=d[j]*r[j];
                    dot[t-left]=a;
                }
                float penalty = opt[2]*duration;
                if(seed)penalty+=.032f-.063f*pr;
                else penalty+=.105f+.17f*(.36f-pr);
                for(int ds=edit?-1:0;ds<=(edit?1:0);ds++){
                    int s=s0+ds;
                    if(s<0 || s>=T) continue;
                    for(int de=edit?-2:0;de<=(edit?4:0);de++){
                        int e=e0+de;
                        if(e<=s || e>T)continue;
                        float prod=0, norm=.01f;
                        for(int t=s;t<std::min(T,e+tail);t++){
                            float y=envelope(t,s,e,tau,k);
                            prod+=dot[t-left]*y; norm+=y*y;
                        }
                        float a=std::max(.003f,prod/norm);
                        float val=penalty+.023f*ds*ds+.008f*std::abs(de)+a*(a*norm-2*prod);
                        if(val<cost){best=State{s,e,k,p,a};cost=val;}
                    }
                }
            }
            state[i]=best; add(best,-1.f);
        }
        trace[pass+1]=loss();
    }
    // With the discrete choices held fixed, allow a slowly changing dynamic.
    for(int i=0;i<N;i++){
        State z=state[i]; float *w=result+6*i;
        w[0]=z.s;w[1]=z.e;w[2]=z.k;w[3]=z.p;w[4]=z.a;
        w[5]=0;
        if(!z.a) continue;
        auto d=atom(z.k,z.p);
        float sum=0;
        for(int t=z.s;t<z.e;t++){
            float y=0;
            for(int j=0;j<B;j++)y+=R[t*B+j]*d[j];
            sum+=std::abs(y);
        }
        w[5]=sum/std::max(1,z.e-z.s);
    }
}
