// One-to-one matching for disjoint label maps, Eq. S1, S3 and S4.
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
using Vec=std::vector<double>;
double med(Vec& a){
  size_t k=a.size()/2;
  std::nth_element(a.begin(),a.begin()+k,a.end());
  if(a.size()%2)return a[k];
  return (a[k]+*std::max_element(a.begin(),a.begin()+k))*.5;
}
struct Match {
  int g,p;
  double iou;
};
struct Acc {
  Vec xyz[3];
  double sum=0.;
  void add(double x,double y,double z){
    xyz[0].push_back(x*z);xyz[1].push_back(y*z);xyz[2].push_back(z);
  }
};
extern "C" int objects(const double* xy,const float* zg,const float* zp,
                       const uint8_t* g,const uint16_t* p,int n,int npred,
                       double* result,double* details,int* areas) {
  int width=npred+1;
  std::vector<int> inter(256*width),a(256),b(width),pair(256,-1),rev(width,-1);
  for(int i=0;i<n;i++){
    if(p[i]>=width)return -1;
    if(g[i])++a[g[i]];
    if(p[i])++b[p[i]];
    if(g[i] && p[i]) ++inter[g[i]*width+p[i]];
  }
  std::vector<Match> candidate,found;
  int ng=0, np=0;
  for(int i=1;i<width;i++){
    areas[256+i]=b[i]; np+=b[i]>0;
  }
  for(int i=1;i<256;i++)if(a[i]){
    areas[i]=a[i]; ++ng;
    for(int j=1;j<width;j++)if(b[j]){
      int k=inter[i*width+j],u=a[i]+b[j]-k;
      if(2*k>=u)candidate.push_back({i,j,k/double(u)});
    }
  }
  // With disjoint masks, two eligible edges can meet only in an exact
  // half-split tie; neither leaf can match another vertex in that case.
  std::stable_sort(candidate.begin(),candidate.end(),[](Match x,Match y){return x.iou>y.iou;});
  for(auto m:candidate) if(pair[m.g]<0 && rev[m.p]<0){
    pair[m.g]=rev[m.p]=found.size();
    found.push_back(m);
  }
  int tp=found.size();
  std::vector<Acc> G(tp),P(tp);
  if(tp) for(int i=0;i<n;i++){
    int j=pair[g[i]],k=rev[p[i]];
    double zr=zg[i],zs=zp[i];
    if(j>=0 && zr>0) {
      G[j].add(xy[2*i],xy[2*i+1],zr);
      if(k==j && zs>0)G[j].sum+=std::exp(-std::abs(zs-zr)/.05);
    }
    if(k>=0 && zs>0) P[k].add(xy[2*i],xy[2*i+1],zs);
  }
  double depth=0,pos=0;
  for(int k=0;k<tp;k++){
    auto m=found[k];
    int nr=G[k].xyz[0].size(),ns=P[k].xyz[0].size();
    double dep=nr?G[k].sum/nr:0.,dist=-1,qual=0;
    if(nr && ns){
      double d2=0;
      for(int j=0;j<3;j++){
        double d=med(G[k].xyz[j])-med(P[k].xyz[j]); d2+=d*d;
      }
      dist=sqrt(d2);qual=exp(-dist/.05);
    }
    double *row=details+8*k;
    row[0]=m.g;row[1]=m.p;row[2]=m.iou;row[3]=nr;row[4]=ns;
    row[5]=dep;row[6]=qual;row[7]=dist;
    depth+=dep;pos+=qual;
  }
  int den=ng+np-tp;
  result[0]=ng;result[1]=np;result[2]=tp;
  result[3]=den?2.*tp/(np+ng):NAN;result[4]=den?depth/den:NAN;result[5]=den?pos/den:NAN;
  return tp;
}
