// Paired nonlinear fits. Profile over the gap after QR of the whitened amplitudes.
#include <algorithm>
#include <cmath>
#include <limits>
using std::abs;
using std::max;
using std::min;
constexpr int L=40;
inline double dot(int n,const double *x,const double *y){
    double a=0.;for(int j=0;j<n;j++) a+=x[j]*y[j];return a;
}
struct Profile {
    int n; const int *t,*u; const double *y;
    double a,mean,sd,D[L],C[L],X[L][L],aa,ya,par[5];
    double eval(double g){
        double p[L],B[L],E[L],b[L],e[L];
        p[0]=1.;const double f=std::exp(-g*a);
        for(int k=1;k<=t[n-1];k++) p[k]=p[k-1]*f;
        for(int i=0;i<n;i++){B[i]=p[u[i]]+p[t[i]-u[i]];E[i]=p[t[i]];}
        for(int i=0;i<n;i++){
            double b0=0,e0=0;
            for(int j=0;j<n;j++){b0+=X[i][j]*B[j];e0+=X[i][j]*E[j];}
            b[i]=b0;e[i]=e0;
        }
        double ab=dot(n,C,b)/aa,ae=dot(n,C,e)/aa;
        for(int i=0;i<n;i++){b[i]-=ab*C[i];e[i]-=ae*C[i];}
        double bb=dot(n,b,b),be=dot(n,b,e)/bb;
        for(int i=0;i<n;i++)e[i]-=be*b[i];
        double ee=dot(n,e,e);
        if(!(bb>0 && ee>0))return 1.e100;
        double dd=dot(n,e,y)/ee,bbeta=dot(n,b,y)/bb,mm=ya-ab*(bbeta-be*dd)-ae*dd;
        double chi=0.;
        for(int i=0;i<n;i++){
            double r=y[i]-ya*C[i]-bbeta*b[i]-dd*e[i];chi+=r*r;
        }
        par[0]=mm;par[1]=bbeta-be*dd;par[2]=dd;par[3]=g;par[4]=chi;
        return chi+(g-mean)*(g-mean)/(sd*sd);
    }
    double solve(){
        double grid[32];int size=0;
        for(int k=0;k<=12;k++)grid[size++]=0.1+2.9*k/12.;
        for(int k=-8;k<=8;k++)grid[size++]=min(3.,max(.1,mean+.5*k*sd));
        std::sort(grid,grid+size);size=std::unique(grid,grid+size)-grid;
        double best=1.e102;int index=-1;
        double low=max(.1,min(mean,3.));
        best=eval(low);
        index=std::lower_bound(grid,grid+size,low)-grid;
        for(int k=0;k<size;k++){
            if(grid[k]==low || (grid[k]-mean)*(grid[k]-mean)>=best*sd*sd)continue;
            double objective=eval(grid[k]);if(objective<best){best=objective;index=k;}
        }
        double x=grid[index];
        if(index>0 && index<size-1){
            double l=grid[index-1],h=grid[index+1];
            double w=x,v=x,fw=best,fv=best,step=0,span=0;
            for(int it=0;it<55;it++){
                const double mid=(l+h)*.5,tol=1.0e-8*abs(x)+1.e-8;
                if(abs(x-mid)<=2*tol-.5*(h-l))break;
                bool para=false;
                if(abs(span)>tol){
                    double r=(x-w)*(best-fv),q=(x-v)*(best-fw),p=(x-v)*q-(x-w)*r;
                    q=2*(q-r);if(q>0)p=-p;q=abs(q);
                    double prev=span;span=step;
                    if(abs(p)<abs(.5*q*prev)&&p>q*(l-x)&&p<q*(h-x)){
                        step=p/q;para=true;
                        if(x+step-l<2*tol || h-x-step<2*tol)step=std::copysign(tol,mid-x);
                    }
                }
                if(!para){span=(x<mid?h:l)-x;step=.381966011250105*span;}
                double z=x+std::copysign(max(abs(step),tol),step),fz=eval(z);
                if(fz<=best){
                    if(z<x)h=x;else l=x;
                    v=w;fv=fw;w=x;fw=best;x=z;best=fz;
                }else{
                    if(z<x)l=z;else h=z;
                    if(fz<=fw||w==x){v=w;fv=fw;w=z;fw=fz;}
                    else if(fz<=fv||v==x||v==w){v=z;fv=fz;}
                }
            }
        }
        return eval(x);
    }
};
extern "C" void profile(int N,int n,const int *t,const int *u,double a,const double *Y,const double *W,
                        const double *den,const double *center,double sd,double *result){
    Profile m;m.n=n;m.t=t;m.u=u;m.a=a;m.sd=sd;
    for(int k=0;k<N;k++){
        m.mean=center[k];m.y=Y+k*n;
        for(int i=0;i<n;i++){
            double sum=0;
            for(int j=0;j<n;j++){m.X[i][j]=W[i*n+j]*den[k*n+j];sum+=m.X[i][j];}
            m.C[i]=sum;
        }
        m.aa=dot(n,m.C,m.C);m.ya=dot(n,m.C,m.y)/m.aa;
        m.solve();
        for(int j=0;j<5;j++)result[k*5+j]=m.par[j];
    }
}

