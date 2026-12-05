// annotate.cpp: re-run fx2-cmix-T's WRT dictionary encode on .ready4cmix, with a label per output symbol.
// Outputs (in out dir): wrt.u8 (stream bytes before the byte permutation), perm.u8 (after), lex.u8, ctx.u8, src.u32
// usage: annotate <ready4cmix> <english.dic> <main_size> <header_size> <lang_size> <outdir>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
typedef unsigned char U8;
enum Lex {L_C1,L_C2A,L_C2B,L_C3A,L_C3B,L_C3C,L_CAP,L_UP,L_ENDUP,L_ESC,L_U8LEAD,L_U8CONT,L_ESCOTHER,L_OOV1,L_OOVR,L_DIGIT,L_SPACE,L_NL,L_PUNCT,L_PARTLET,L_HDR,L_N};
enum Ctx {C_PROSE,C_LINK,C_EXTLINK,C_URL,C_TEMPLATE,C_TABLE,C_HTML,C_MATH,C_HEADING,C_XMLTAG,C_TITLE,C_COMMENT,C_REDIRECT,
  C_H_PAGEID,C_H_REVID,C_H_TS,C_H_USER,C_H_USERID,C_H_IP,C_H_OTHER,C_LANG,C_INTRO,C_CODA,C_CATLINK,C_IMGLINK,C_ENTITY,C_N};
std::vector<U8> src, ctx;
static bool starts(size_t i,const char*s){size_t n=strlen(s); return i+n<=src.size() && memcmp(&src[i],s,n)==0;}
void context(size_t mainsz,size_t hdrsz,size_t langsz,size_t intro){
  size_t n=src.size(); ctx.assign(n,C_PROSE);
  // ---- main body, line based
  bool intext=false; int tdepth=0, tabdepth=0; bool math=false, comment=false;
  size_t i=0;
  while(i<mainsz){
    size_t e=i; while(e<mainsz && src[e]!='\n') e++;   // line [i,e), newline at e
    size_t p=i;
    if(!intext){
      size_t q=i; while(q<e && src[q]==' ') q++;
      if(q<e && src[q]=='<'){
        if(starts(q,"<title>")){ for(size_t k=i;k<=e&&k<mainsz;k++) ctx[k]=C_TITLE; for(size_t k=i;k<q+7;k++) ctx[k]=C_XMLTAG; if(e>=8) for(size_t k=e-8;k<=e&&k<mainsz;k++) ctx[k]=C_XMLTAG; i=e+1; continue; }
        if(starts(q,"<comment>")){
          size_t k=i; for(;k<q+9;k++) ctx[k]=C_XMLTAG;
          // comment may span lines until </comment>
          while(k<mainsz && !starts(k,"</comment>")) ctx[k++]=C_COMMENT;
          for(int t=0;t<10 && k<mainsz;t++) ctx[k++]=C_XMLTAG;
          if(k<mainsz && src[k]=='\n') ctx[k++]=C_XMLTAG;
          i=k; continue; }
        if(starts(q,"<text")){
          size_t k=i; while(k<e && src[k]!='>') ctx[k++]=C_XMLTAG; if(k<e){ctx[k]=C_XMLTAG; 
            if(src[k-1]=='/'){ if(e<mainsz) ctx[e]=C_XMLTAG; i=e+1; continue; }
            k++; }
          intext=true; tdepth=0; tabdepth=0; math=false; comment=false; p=k;
        } else { for(size_t k=i;k<=e&&k<mainsz;k++) ctx[k]=C_XMLTAG; i=e+1; continue; }
      } else { // stray line outside text (after </text> removed by lang move): e.g. blank or "    </revision>"
        for(size_t k=i;k<=e&&k<mainsz;k++) ctx[k]=C_XMLTAG; i=e+1; continue; }
    }
    // inside text: process [p,e)
    bool heading = (p<e && src[p]=='=');
    bool redirect = (p<e && src[p]=='#' && (starts(p,"#REDIRECT")||starts(p,"#redirect")||starts(p,"#Redirect")));
    int ldepth=0; int linkkind=C_LINK; bool ext=false; bool url=false; bool tag=false;
    size_t k=p;
    while(k<e){
      U8 c=src[k];
      if(starts(k,"</text>")){ for(int t=0;t<7;t++) ctx[k+t]=C_XMLTAG; k+=7; intext=false; continue; }
      if(comment){ ctx[k]=C_HTML; if(starts(k,"-->")){ctx[k+1]=ctx[k+2]=C_HTML; k+=3; comment=false; continue;} k++; continue; }
      if(math){ if(starts(k,"</math>")){ for(int t=0;t<7;t++) ctx[k+t]=C_HTML; k+=7; math=false; continue;} ctx[k++]=C_MATH; continue; }
      if(tag){ ctx[k]=C_HTML; if(c=='>') tag=false; k++; continue; }
      if(url){ if(c==' '||c==']'||c=='|'||c=='<'||c=='}'||c=='"'||c=='\''&&k+1<e&&src[k+1]=='\'') url=false; else { ctx[k++]=C_URL; continue; } }
      if(c=='<'){
        if(starts(k,"<!--")){ comment=true; continue; }
        if(starts(k,"<math>")){ for(int t=0;t<6;t++) ctx[k+t]=C_HTML; k+=6; math=true; continue; }
        if(k+1<e && (src[k+1]=='/'|| (src[k+1]|32)>='a'&&(src[k+1]|32)<='z')){ tag=true; continue; }
      }
      if(starts(k,"http://")||starts(k,"https://")||starts(k,"ftp://")){ url=true; continue; }
      int base = redirect?C_REDIRECT: heading?C_HEADING: C_PROSE;
      if(c=='{'){
        if(k+2<e+1 && src[k+1]=='{' && src[k+2]=='|'){ tabdepth++; ctx[k]=ctx[k+1]=ctx[k+2]=C_TABLE; k+=3; continue; }
        if(!(k+1<e && src[k+1]=='{')){ tdepth++; ctx[k++]=C_TEMPLATE; continue; }
      }
      if(c=='|' && starts(k,"|}}") && tabdepth>0){ ctx[k]=ctx[k+1]=ctx[k+2]=C_TABLE; k+=3; tabdepth--; continue; }
      if(c=='}' && tdepth>0 && !(k+1<e && src[k+1]=='}')){ tdepth--; ctx[k++]=C_TEMPLATE; continue; }
      if(c=='['){
        if(k+1<e && src[k+1]=='['){ ext=true; ctx[k]=ctx[k+1]=C_EXTLINK; k+=2; continue; }
        ldepth++; if(ldepth==1){ linkkind = starts(k+1,"Category:")?C_CATLINK: (starts(k+1,"Image:")||starts(k+1,"image:")||starts(k+1,"Media:"))?C_IMGLINK: C_LINK; }
        ctx[k++]=linkkind; continue;
      }
      if(c==']'){
        if(ext && k+1<e && src[k+1]==']'){ ext=false; ctx[k]=ctx[k+1]=C_EXTLINK; k+=2; continue; }
        if(ldepth>0){ ctx[k++]=linkkind; ldepth--; continue; }
      }
      if(c=='&' ){ // entity: &name; within 8 chars
        size_t t=k+1; while(t<e && t<k+9 && ((src[t]|32)>='a'&&(src[t]|32)<='z'||src[t]=='#'||src[t]>='0'&&src[t]<='9')) t++;
        if(t<e && src[t]==';' && t>k+1){ for(size_t u=k;u<=t;u++) ctx[u]=C_ENTITY; k=t+1; continue; }
      }
      if(ldepth>0) ctx[k]=linkkind; else if(ext) ctx[k]=C_EXTLINK; else if(tdepth>0) ctx[k]=C_TEMPLATE; else if(tabdepth>0) ctx[k]=C_TABLE; else ctx[k]=base;
      k++;
    }
    if(e<mainsz){ ctx[e]= intext ? (comment?C_HTML: math?C_MATH: tdepth>0?C_TEMPLATE: tabdepth>0?C_TABLE: redirect?C_REDIRECT: heading?C_HEADING:C_PROSE) : C_XMLTAG; }
    i=e+1;
  }
  // ---- tail: two size lines, header stream, lang stream
  size_t t=mainsz; int nl=0; while(nl<2){ ctx[t]=C_H_OTHER; if(src[t]=='\n') nl++; t++; }
  size_t hend=t+hdrsz; int field=0;
  while(t<hend){
    size_t e=t; while(e<hend && src[e]!='\n') e++;
    int c=C_H_OTHER; 
    if(src[t]=='>') c=C_H_PAGEID;
    else if(starts(t,"timestamp>")) c=C_H_TS;
    else if(starts(t,"username>")) c=C_H_USER;
    else if(starts(t,"ip>")) c=C_H_IP;
    else if(starts(t,"id>")){ c = field==0 ? C_H_REVID : C_H_USERID; }
    if(starts(t,"revision>")) field=0; if(starts(t,"contributor>")) field=1;
    for(size_t k=t;k<=e&&k<hend;k++) ctx[k]=c;
    t=e+1;
  }
  for(size_t k=hend;k<hend+langsz;k++) ctx[k]=C_LANG;
  size_t m=hend+langsz;
  for(size_t k=m;k<m+intro;k++) ctx[k]=C_INTRO;
  for(size_t k=m+intro;k<n;k++) ctx[k]=C_CODA;
}
// ---- dictionary encode (port of upstream dictionary.cpp, with labels)
std::unordered_map<std::string,unsigned> byte_map; unsigned longest=0;
std::vector<U8> o_wrt,o_lex; std::vector<uint32_t> o_src;
void put(U8 c,U8 lex,uint32_t s){o_wrt.push_back(c);o_lex.push_back(lex);o_src.push_back(s);}
void EncodeByte(U8 c,uint32_t s){
  bool esc=(c==0x06||c==0x0C||c==0x07||c==0x40||c>=0x80);
  if(esc) put(0x0C,L_ESC,s);
  U8 l = esc ? (c>=0xC0?L_U8LEAD: c>=0x80?L_U8CONT: L_ESCOTHER) : (c>='0'&&c<='9')?L_DIGIT: c==' '?L_SPACE: c=='\n'?L_NL: L_PUNCT;
  put(c,l,s);
}
void EncodeBytes(unsigned b,uint32_t s){
  if(!(b&0xFF00)){ put(b&0xFF,L_C1,s); return; }
  if(!(b&0xFF0000)){ put(b&0xFF,L_C2A,s); put((b>>8)&0xFF,L_C2B,s); return; }
  put(b&0xFF,L_C3A,s); put((b>>8)&0xFF,L_C3B,s); put((b>>16)&0xFF,L_C3C,s);
}
bool EncodeSubstring(const std::string&word,uint32_t s){
  if(word.size()<=7) return false;
  unsigned size=word.size()-1; if(size>longest) size=longest;
  std::string suffix=word.substr(word.size()-size,size);
  while(suffix.size()>=7){ auto it=byte_map.find(suffix);
    if(it!=byte_map.end()){ for(unsigned i=0;i<word.size()-suffix.size();i++) put(word[i],L_PARTLET,s); EncodeBytes(it->second,s); return true; }
    suffix.erase(0,1); }
  std::string prefix=word.substr(0,size);
  while(prefix.size()>=7){ auto it=byte_map.find(prefix);
    if(it!=byte_map.end()){ EncodeBytes(it->second,s); for(unsigned i=prefix.size();i<word.size();i++) put(word[i],L_PARTLET,s); return true; }
    prefix.erase(prefix.size()-1,1); }
  return false;
}
void EncodeWord(const std::string&word,int num_upper,bool next_lower,uint32_t s){
  if(num_upper>1) put(0x07,L_UP,s); else if(num_upper==1) put(0x40,L_CAP,s);
  auto it=byte_map.find(word);
  if(it!=byte_map.end()) EncodeBytes(it->second,s);
  else if(!EncodeSubstring(word,s)){ for(unsigned i=0;i<word.size();i++) put(word[i],i==0?L_OOV1:L_OOVR,s); }
  if(num_upper>1&&next_lower) put(0x06,L_ENDUP,s);
}
int main(int argc,char**argv){
  if(argc<7){fprintf(stderr,"usage\n");return 1;}
  FILE*f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t n=ftell(f); fseek(f,0,SEEK_SET); src.resize(n); if(fread(src.data(),1,n,f)!=n) return 1; fclose(f);
  size_t tail=atol(argv[3]), hdr=atol(argv[4]), lang=atol(argv[5]); size_t intro=atol(argv[7]); size_t mainsz=tail; // argv[3]=main body size
  context(mainsz,hdr,lang,intro);
  { FILE*d=fopen(argv[2],"rb"); std::string line; int lc=0; int c; const int B1=80,B2=B1+3840,B3=B2+40960;
    while(true){ c=getc(d); if(c>='a'&&c<='z') line+=(char)c; else if(!line.empty()){ if(line.size()>longest) longest=line.size(); unsigned b=0;
        if(lc<B1) b=0x80+lc; else if(lc<B2){ b=0xD0+((lc-B1)/80); b+=(0x80+((lc-B1)%80))<<8; }
        else if(lc<B3){ b=0xF0+(((lc-B2)/80)/32); b+=(0xD0+(((lc-B2)/80)%32))<<8; b+=(0x80+((lc-B2)%80))<<16; }
        byte_map[line]=b; lc++; line.clear(); }
      if(c==EOF) break; }
    fprintf(stderr,"dict words %d longest %u\n",lc,longest); }
  o_wrt.reserve(600000000); o_lex.reserve(600000000); o_src.reserve(600000000);
  // 6 header symbols: TEXT,len(4),flag
  std::string word; int num_upper=0,num_lower=0; uint32_t ws=0; int len=(int)n;
  for(int pos=0;pos<len;pos++){
    U8 c=src[pos]; bool advance=false;
    if(word.size()>longest) advance=true;
    else if(c>='a'&&c<='z'){ if(num_upper>1) advance=true; else { if(word.empty()) ws=pos; ++num_lower; word+=c; } }
    else if(c>='A'&&c<='Z'){ if(num_lower>0) advance=true; else { if(word.empty()) ws=pos; ++num_upper; word+=(char)(c-'A'+'a'); } }
    else advance=true;
    if(pos==len-1&&!advance) EncodeWord(word,num_upper,false,ws);
    if(advance){
      if(word.empty()) EncodeByte(c,pos);
      else { bool next_lower=(c>='a'&&c<='z'); EncodeWord(word,num_upper,next_lower,ws); num_lower=0; num_upper=0; word.clear();
        if(next_lower){ ws=pos; ++num_lower; word+=c; } else if(c>='A'&&c<='Z'){ ws=pos; ++num_upper; word+=(char)(c-'A'+'a'); } else EncodeByte(c,pos);
        if(pos==len-1&&!word.empty()) EncodeWord(word,num_upper,false,ws); }
    }
  }
  size_t m=o_wrt.size(); fprintf(stderr,"encoded %zu symbols (+6 header = %zu)\n",m,m+6);
  std::string od=argv[6];
  auto wr=[&](const char*name,const void*p,size_t bytes){ FILE*o=fopen((od+"/"+name).c_str(),"wb"); fwrite(p,1,bytes,o); fclose(o); };
  wr("wrt.u8",o_wrt.data(),m); wr("lex.u8",o_lex.data(),m); wr("src.u32",o_src.data(),m*4);
  std::vector<U8> oc(m); for(size_t i=0;i<m;i++) oc[i]=ctx[o_src[i]]; wr("ctx.u8",oc.data(),m);
  for(size_t i=0;i<m;i++){ int c=o_wrt[i];
    if(c>='{'&&c<127) c+='P'-'{'; else if(c>='P'&&c<'T') c-='P'-'{'; else if((c>=':'&&c<='?')||(c>='J'&&c<='O')) c^=0x70;
    if(c=='X'||c=='`') c^='X'^'`'; oc[i]=c; }
  wr("perm.u8",oc.data(),m);
  return 0;
}
