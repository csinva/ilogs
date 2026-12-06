// words.cpp: per-word totals of the shipped model's nats. Dictionary words by rank; out-of-dictionary words by string.
// usage: words <english.dic> <nats.f32> ; reads wrt.u8 lex.u8 in cwd; writes dictwords.tsv oovwords.tsv
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
template<class T> const T* mm(const char*p,size_t&n){int fd=open(p,O_RDONLY); struct stat s; fstat(fd,&s); n=s.st_size/sizeof(T); return (const T*)mmap(0,s.st_size,PROT_READ,MAP_PRIVATE,fd,0);}
struct W{uint64_t c=0; double n=0; uint64_t cap=0; double flagn=0;};
int main(int argc,char**argv){
  std::vector<std::string> words; { FILE*d=fopen(argv[1],"rb"); std::string line; int c; while(true){c=getc(d); if(c>='a'&&c<='z') line+=(char)c; else if(!line.empty()){words.push_back(line); line.clear();} if(c==EOF)break;} }
  size_t n,n2,n3; const uint8_t*w=mm<uint8_t>("wrt.u8",n); const uint8_t*lex=mm<uint8_t>("lex.u8",n2); const float*nats=mm<float>(argv[2],n3); nats+=6;
  std::vector<W> dw(words.size()); std::unordered_map<std::string,W> oov; oov.reserve(8000000);
  size_t i=0; bool cap=false; double fn=0;
  while(i<n){
    uint8_t l=lex[i];
    if(l==6||l==7){ cap=true; fn=nats[i]; i++; continue; }
    if(l<=5){ // code
      int idx; double s=0; 
      if(l==0){ idx=w[i]-0x80; s=nats[i]; i+=1; }
      else if(l==1){ idx=80+(w[i]-0xD0)*80+(w[i+1]-0x80); s=nats[i]+nats[i+1]; i+=2; }
      else { idx=3920+((w[i]-0xF0)*32+(w[i+1]-0xD0))*80+(w[i+2]-0x80); s=nats[i]+nats[i+1]+nats[i+2]; i+=3; }
      W&x=dw[idx]; x.c++; x.n+=s; if(cap){x.cap++; x.flagn+=fn;} cap=false; continue; }
    if(l==13){ std::string s; double t=0; while(i<n && (lex[i]==13||lex[i]==14)){ if(lex[i]==13&&!s.empty()) break; s+=(char)w[i]; t+=nats[i]; i++; }
      W&x=oov[s]; x.c++; x.n+=t; if(cap){x.cap++; x.flagn+=fn;} cap=false; continue; }
    cap=false; i++;
  }
  FILE*o=fopen("dictwords.tsv","w"); for(size_t k=0;k<words.size();k++) fprintf(o,"%zu\t%s\t%lu\t%.2f\t%lu\t%.2f\n",k,words[k].c_str(),dw[k].c,dw[k].n,dw[k].cap,dw[k].flagn); fclose(o);
  std::vector<std::pair<std::string,W>> v(oov.begin(),oov.end()); std::sort(v.begin(),v.end(),[](auto&a,auto&b){return a.second.n>b.second.n;});
  o=fopen("oovwords.tsv","w"); for(auto&p:v) if(p.second.c>=2) fprintf(o,"%s\t%lu\t%.2f\t%lu\t%.2f\n",p.first.c_str(),p.second.c,p.second.n,p.second.cap,p.second.flagn); fclose(o);
  double sn=0; uint64_t sc=0, single=0; double singn=0; for(auto&p:v){ sn+=p.second.n; sc+=p.second.c; if(p.second.c==1){single++; singn+=p.second.n;} }
  fprintf(stderr,"oov types %zu tokens %lu nats %.0f ; singletons %lu nats %.0f\n",v.size(),sc,sn,single,singn);
}
