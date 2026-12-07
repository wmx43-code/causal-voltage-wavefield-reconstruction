/* Ranks single-bus held and released shunts with the frozen two-axis NNLS objective.
   All arrays are row-major. The caller fixes the window length at 128. */
#define DBL_MAX __DBL_MAX__
#define DBL_MIN __DBL_MIN__
#define DBL_EPSILON __DBL_EPSILON__
#define EXPORT __declspec(dllexport)
static double nn(double aa,double ab,double bb,double h,double k,double *u,double *v) {
    double x=h>0?h/(aa>DBL_MIN?aa:DBL_MIN):0, y=k>0?k/(bb>DBL_MIN?bb:DBL_MIN):0;
    if (x*h>=y*k) y=0; else x=0;
    double det=aa*bb-ab*ab;
    if(det>DBL_EPSILON*aa*bb) {
        double a=(h*bb-k*ab)/det, b=(k*aa-h*ab)/det;
        if(a>=0 && b>=0){x=a;y=b;}
    }
    *u=x;*v=y;return x*h+y*k;
}
EXPORT void rank_ports(int n,int t,int win,const float *dots,const double *G,const float *P,double *H,int *hist,double *out) {
    double top=-DBL_MAX,release=-DBL_MAX,u,v;int bs=0,bj=0,rs=0,rj=0,re=0;
    for(int s=0;s<=t;s++){
        int age=t-s,best=0;double local=-DBL_MAX;
        for(int j=0;j<n;j++){
            int jj=age*n+j,row=s*n+j;double *h=H+2*row;
            h[0]+=dots[2*jj];h[1]+=dots[2*jj+1];const double *g=G+3*jj;
            double a=nn(g[0],g[1],g[2],h[0],h[1],&u,&v);
            if(a>local){local=a;best=j;}
            if(a>top){top=a;bs=s;bj=j;out[3]=u;out[4]=v;}
        }
        hist[t*win+s]=best;
    }
    for(int e=1;e<=t;e++) for(int s=0;s<e;s++){
        int j=hist[(e-1)*win+s],l=e-s;
        const double *g=G+3*((l-1)*n+j);
        const float *p=P+3*((l*win+t-e)*n+j);
        const double *a=H+2*(s*n+j),*b=H+2*(e*n+j);
        double gain=nn(g[0]+p[0],g[1]+p[1],g[2]+p[2],a[0]-b[0],a[1]-b[1],&u,&v);
        if(gain>release){release=gain;rs=s;rj=j;re=e;out[9]=u;out[10]=v;}
    }
    out[0]=top;out[1]=bs;out[2]=bj;out[5]=release;out[6]=rs;out[7]=rj;out[8]=re;
}

int port_entry(void *module,unsigned reason,void *reserved){ return 1; }
