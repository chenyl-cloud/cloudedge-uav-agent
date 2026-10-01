#pragma once
// Diagnostic-only binary serialization. Never used by cost or solver decisions.
#include <openssl/sha.h>
#include <Eigen/Core>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>

namespace ego_planner { namespace snapshot {
inline std::string hex(const unsigned char *p) {
  std::ostringstream s; s << std::hex << std::setfill('0');
  for (int i=0;i<SHA256_DIGEST_LENGTH;++i) s << std::setw(2) << unsigned(p[i]);
  return s.str();
}
inline std::string hash(const void *p, size_t n) {
  unsigned char d[SHA256_DIGEST_LENGTH]; SHA256(static_cast<const unsigned char*>(p),n,d); return hex(d);
}
inline std::string fileHash(const std::string &path) {
  std::ifstream f(path, std::ios::binary); if (!f) return "UNAVAILABLE";
  SHA256_CTX ctx; SHA256_Init(&ctx); char block[65536];
  while(f) { f.read(block,sizeof(block)); if(f.gcount()) SHA256_Update(&ctx,block,f.gcount()); }
  if(!f.eof()) return "UNAVAILABLE";
  unsigned char d[SHA256_DIGEST_LENGTH]; SHA256_Final(d,&ctx); return hex(d);
}
struct Bundle {
  std::vector<char> bytes;
  std::ostringstream manifest;
  Bundle() {
    unsigned short x=1;
    manifest << "schema=ego_rebound_entry_v1\nendianness="
      << (*reinterpret_cast<unsigned char*>(&x)?"little":"big")
      << "\ndouble_bytes=" << sizeof(double) << "\nieee754=" << std::numeric_limits<double>::is_iec559
      << "\nchar_signed=" << std::numeric_limits<char>::is_signed << "\n";
  }
  void text(const std::string &k,const std::string &v) { manifest << k << "=" << v << "\n"; }
  void block(const std::string &k,const void *p,size_t n,const std::string &type) {
    if(n>64*1024*1024 || bytes.size()>64*1024*1024-n) throw std::runtime_error("snapshot_size_limit");
    manifest << "block=" << k << " type=" << type << " offset=" << bytes.size()
      << " bytes=" << n << " sha256=" << hash(p,n) << "\n";
    if(n) bytes.insert(bytes.end(),static_cast<const char*>(p),static_cast<const char*>(p)+n);
  }
  template<class T> void value(const std::string &k,const T &v) {
    block(k,&v,sizeof(v),std::numeric_limits<T>::is_integer ?
      (std::numeric_limits<T>::is_signed?"signed_integer":"unsigned_integer") : "float");
  }
  template<class D> void matrix(const std::string &k,const Eigen::MatrixBase<D> &v) {
    Eigen::Matrix<typename D::Scalar,Eigen::Dynamic,Eigen::Dynamic> m=v;
    text(k+".shape",std::to_string(m.rows())+","+std::to_string(m.cols()));
    block(k,m.data(),m.size()*sizeof(typename D::Scalar),std::numeric_limits<typename D::Scalar>::is_integer?"int_column_major":"float64_column_major");
  }
  std::string id() const { const auto s=manifest.str(); return hash(s.data(),s.size()); }
};
inline void mkdirChecked(const std::string &p) {
  if(::mkdir(p.c_str(),0700)!=0 && errno!=EEXIST) throw std::runtime_error("snapshot_mkdir_failed");
  struct stat st; if(lstat(p.c_str(),&st)!=0 || !S_ISDIR(st.st_mode) || st.st_uid!=geteuid())
    throw std::runtime_error("snapshot_unsafe_directory");
}
inline void writeFile(const std::string &p,const void *data,size_t n) {
  std::ofstream f(p,std::ios::binary|std::ios::trunc); f.write(static_cast<const char*>(data),n); f.close();
  if(!f) throw std::runtime_error("snapshot_write_failed");
}
inline void save(const Bundle &b,const std::string &root,const std::string &name) {
  const std::string tmp=root+"/."+name+".tmp",dst=root+"/"+name;
  struct stat existing;
  if(::lstat(dst.c_str(),&existing)==0) {
    if(!S_ISDIR(existing.st_mode) || existing.st_uid!=geteuid()) throw std::runtime_error("snapshot_existing_unsafe");
    std::ifstream f(dst+"/manifest.txt",std::ios::binary);
    std::ostringstream contents; contents << f.rdbuf();
    if(!f || contents.str()!=b.manifest.str() || fileHash(dst+"/data.bin")!=hash(b.bytes.data(),b.bytes.size()))
      throw std::runtime_error("snapshot_existing_mismatch");
    return; // Identical map: never rewrite its buffer.
  }
  if(::mkdir(tmp.c_str(),0700)!=0) throw std::runtime_error("snapshot_temp_exists_or_failed");
  try {
    const auto m=b.manifest.str();
    writeFile(tmp+"/data.bin",b.bytes.data(),b.bytes.size());
    writeFile(tmp+"/manifest.txt",m.data(),m.size());
    if(::rename(tmp.c_str(),dst.c_str())!=0) throw std::runtime_error("snapshot_rename_failed");
  } catch(...) { ::unlink((tmp+"/data.bin").c_str()); ::unlink((tmp+"/manifest.txt").c_str()); ::rmdir(tmp.c_str()); throw; }
}
}} // namespace
