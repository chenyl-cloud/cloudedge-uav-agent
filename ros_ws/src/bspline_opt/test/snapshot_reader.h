#pragma once
#include "bspline_opt/rebound_snapshot.h"
#include <map>
#include <iterator>
#include <cstring>
struct Reader {
 struct Block {size_t offset,length;std::string type;};
 std::map<std::string,std::string> meta;
 std::map<std::string,Block> blocks;
 std::vector<char> data; std::string manifest;
 Reader(const std::string &dir) {
  std::ifstream f(dir+"/manifest.txt",std::ios::binary),b(dir+"/data.bin",std::ios::binary);
  if(!f||!b)throw std::runtime_error("missing snapshot files");
  manifest.assign(std::istreambuf_iterator<char>(f),{}); data.assign(std::istreambuf_iterator<char>(b),{});
  std::istringstream lines(manifest);std::string l;
  size_t expected=0;
  while(std::getline(lines,l)) {
   if(l.compare(0,6,"block=")==0) {
    std::istringstream tokens(l);std::map<std::string,std::string> v;std::string t;
    while(tokens>>t){auto p=t.find('=');if(p!=std::string::npos)v[t.substr(0,p)]=t.substr(p+1);}
    Block x{std::stoull(v.at("offset")),std::stoull(v.at("bytes")),v.at("type")};
    if(x.offset!=expected||x.offset>data.size()||x.length>data.size()-x.offset)throw std::runtime_error("invalid block range");
    if(ego_planner::snapshot::hash(data.data()+x.offset,x.length)!=v.at("sha256"))throw std::runtime_error("block hash mismatch");
    if(!blocks.emplace(v.at("block"),x).second)throw std::runtime_error("duplicate block");expected+=x.length;
   } else {auto p=l.find('=');if(p!=std::string::npos)meta[l.substr(0,p)]=l.substr(p+1);}
  }
  if(expected!=data.size()||meta.at("schema")!="ego_rebound_entry_v1"||meta.at("endianness")!="little"||meta.at("double_bytes")!="8"||meta.at("ieee754")!="1")throw std::runtime_error("unsupported schema/layout");
  if(meta.count("payload_sha256")&&ego_planner::snapshot::hash(data.data(),data.size())!=meta.at("payload_sha256"))throw std::runtime_error("payload hash mismatch");
 }
 template<class T>T get(const std::string &k)const {auto b=blocks.at(k);if(b.length!=sizeof(T))throw std::runtime_error("type length mismatch: "+k);T v;std::memcpy(&v,data.data()+b.offset,sizeof(T));return v;}
 template<class T>Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic> matrix(const std::string &k)const {
  std::string shape=meta.at(k+".shape");auto comma=shape.find(',');int rows=std::stoi(shape.substr(0,comma)),cols=std::stoi(shape.substr(comma+1));
  auto b=blocks.at(k);if(rows<0||cols<0||size_t(rows)*cols*sizeof(T)!=b.length)throw std::runtime_error("shape mismatch");
  Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic> m(rows,cols);std::memcpy(m.data(),data.data()+b.offset,b.length);return m;
 }
};
