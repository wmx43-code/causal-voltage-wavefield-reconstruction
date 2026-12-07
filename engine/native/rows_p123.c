/* Per-frame passive nodal bounds, for the case without a prior magnitude bound.
   Coefficient pairs use interleaved real/imaginary doubles (NumPy complex128). */
#define API __declspec(dllexport)
API int port_entry(void *a,unsigned long b,void *c){return 1;}
static double ab(double x){return x<0?-x:x;}
static double mn(double x,double y){return x<y?x:y;}
static double mx(double x,double y){return x>y?x:y;}
static double norm2(double x,double y){return __builtin_sqrt(x*x+y*y);}
API void row_interval(int count,int n,int candidates,const int *indices,const int *starts,const double *weights,
 const double *values,const double *rad,const int *own,const int *bus,const unsigned char *known,
 const unsigned char *usable,const double *diag,const double *l0,const double *h0,const double *L,
 const double *U,const double *abc,const double *guard,const int *lookup,const unsigned char *prior,
 unsigned char *keep,double *low,double *high,double *rowlo,double *rowhi,unsigned char *bad){
 const double inf=__builtin_inf();
 for(int r=0;r<count;r++){
   int j=bus[r],p=own[r];double x=values[2*p],y=values[2*p+1],d=rad[p];
   double h=0,i=0,hr=0;
   for(int k=starts[r];k<starts[r+1];k++){
     int t=indices[k];double a=weights[2*k],b=weights[2*k+1],v=values[2*t],w=values[2*t+1];
     h+=a*v-b*w;i+=a*w+b*v;hr+=norm2(a,b)*rad[t];
   }
   double dx=diag[2*r],dy=diag[2*r+1],den=norm2(dx,dy),center=norm2(h,i);
   double ml=mx(0,norm2(x,y)-d),mh=norm2(x,y)+d,lo=-inf,hi=inf;bad[r]=0;
   if(usable[r] && known[r] && den>1e-12 && ml>0){
     double bound2=0;
     for(int k=0;k<2;k++){
       int s=6*r+3*k;
       double left=mn(L[s]/ml,L[s]/mh)+L[s+1]+mn(L[s+2]*ml,L[s+2]*mh);
       double right=mx(U[s]/ml,U[s]/mh)+U[s+1]+mx(U[s+2]*ml,U[s+2]*mh);
       double a=mx(ab(left),ab(right));bound2+=a*a;
     }
     double B=__builtin_sqrt(bound2)+guard[j];
     bad[r]=norm2(dx*x-dy*y+h,dy*x+dx*y+i)-(den*d+hr+B)>1e-9;
     lo=mx(0,(center-hr-B)/den)-h0[j];hi=(center+hr+B)/den-l0[j];
   }
   double lead=den-abc[3*r+2];
   if(usable[r] && lead>1e-12){
     double linear=center+hr+abc[3*r+1]+guard[j];
     lo=mx(lo,-h0[j]);hi=mn(hi,(linear+__builtin_sqrt(linear*linear+4*lead*abc[3*r]))/(2*lead)-l0[j]);
   }
   if(known[r]){lo=mx(lo,ml-h0[j]);hi=mn(hi,mh-l0[j]);}
   rowlo[r]=lo;rowhi[r]=hi;
 }
 int valid=0;
 for(int a=0;a<candidates;a++){
    keep[a]=prior[a];
    if(!keep[a])continue;
    for(int j=0;j<n;j++)if(bad[lookup[a*n+j]]){keep[a]=0;break;}
    valid+=keep[a];
 }
 for(int j=0;j<n;j++){low[j]=inf;high[j]=-inf;}
 for(int a=0;a<candidates;a++)if(valid?keep[a]:prior[a]){
   for(int j=0;j<n;j++){int k=lookup[a*n+j];low[j]=mn(low[j],rowlo[k]);high[j]=mx(high[j],rowhi[k]);}
 }
}
