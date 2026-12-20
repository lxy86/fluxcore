#include "fluxcore/repack_store.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace fluxcore {
namespace {

// On-disk header (fixed 128 bytes, then the entry table).
struct Header {
  char magic[8];        // "FLUXRPK1"
  uint32_t version;     // 2 = compact layout (v1 was R16)
  uint32_t n_entries;
  uint64_t src_size;
  int64_t src_mtime_sec;
  int64_t src_mtime_nsec;
  uint64_t src_head_hash;  // FNV-1a64 of first 64 KiB
  uint64_t total_bytes;    // expected file size
  uint64_t reserved[9];  // layout is arch-neutral (LE); no arch tag needed
};
static_assert(sizeof(Header) == 128, "header layout");

struct DiskEntry {
  uint64_t offset;
  uint32_t rows, cols;
  uint32_t type;  // GgufType of the source matrix
  uint32_t reserved;
};
static_assert(sizeof(DiskEntry) == 24, "entry layout");

uint64_t fnv1a64(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

struct Fingerprint {
  uint64_t size = 0;
  int64_t mtime_sec = 0, mtime_nsec = 0;
  uint64_t head_hash = 0;
};

bool fingerprint(const std::string& path, Fingerprint& fp, std::string& err) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) {
    err = "cannot stat " + path;
    return false;
  }
  fp.size = (uint64_t)st.st_size;
#if defined(__APPLE__)
  fp.mtime_sec = (int64_t)st.st_mtimespec.tv_sec;
  fp.mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
#else
  fp.mtime_sec = (int64_t)st.st_mtim.tv_sec;
  fp.mtime_nsec = (int64_t)st.st_mtim.tv_nsec;
#endif
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    err = "cannot open " + path;
    return false;
  }
  uint8_t buf[65536];
  size_t want = fp.size < sizeof(buf) ? (size_t)fp.size : sizeof(buf);
  size_t got = 0;
  while (got < want) {
    ssize_t r = ::read(fd, buf + got, want - got);
    if (r <= 0) break;
    got += (size_t)r;
  }
  ::close(fd);
  if (got != want) {
    err = "short read on " + path;
    return false;
  }
  fp.head_hash = fnv1a64(buf, got);
  return true;
}

size_t entry_bytes_for(GgufType type, int rows, int cols) {
  return CompactView::bytes_for(type, rows, cols);
}
uint64_t align64(uint64_t x) { return (x + 63) & ~uint64_t(63); }

bool write_all(int fd, const void* p, size_t n) {
  const uint8_t* c = (const uint8_t*)p;
  while (n) {
    ssize_t w = ::write(fd, c, n);
    if (w <= 0) return false;
    c += w;
    n -= (size_t)w;
  }
  return true;
}

}  // namespace

RepackStore::~RepackStore() { close(); }

void RepackStore::close() {
  if (base_) munmap((void*)base_, size_);
  if (fd_ >= 0) ::close(fd_);
  base_ = nullptr;
  fd_ = -1;
  size_ = 0;
  entries_.clear();
}

bool RepackStore::build(const std::string& store_path,
                        const std::string& src_path,
                        const std::vector<RepackStoreInput>& inputs,
                        std::string& err) {
  close();
  auto t0 = std::chrono::steady_clock::now();
  Fingerprint fp;
  if (!fingerprint(src_path, fp, err)) return false;

  Header hdr{};
  std::memcpy(hdr.magic, "FLUXRPK1", 8);
  hdr.version = 2;
  hdr.n_entries = (uint32_t)inputs.size();
  hdr.src_size = fp.size;
  hdr.src_mtime_sec = fp.mtime_sec;
  hdr.src_mtime_nsec = fp.mtime_nsec;
  hdr.src_head_hash = fp.head_hash;

  std::vector<DiskEntry> table(inputs.size());
  uint64_t off = align64(sizeof(Header) + table.size() * sizeof(DiskEntry));
  for (size_t i = 0; i < inputs.size(); ++i) {
    table[i] = {off, (uint32_t)inputs[i].rows, (uint32_t)inputs[i].cols,
                (uint32_t)inputs[i].type, 0};
    off += align64(entry_bytes_for(inputs[i].type, inputs[i].rows,
                                   inputs[i].cols));
  }
  hdr.total_bytes = off;

  std::string tmp = store_path + ".tmp." + std::to_string((long long)getpid());
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    err = "cannot create " + tmp;
    return false;
  }
  auto fail = [&](const std::string& e) {
    err = e;
    ::close(fd);
    ::unlink(tmp.c_str());
    return false;
  };
  if (ftruncate(fd, (off_t)hdr.total_bytes) != 0)
    return fail("ftruncate failed on " + tmp);
  if (!write_all(fd, &hdr, sizeof(hdr)) ||
      !write_all(fd, table.data(), table.size() * sizeof(DiskEntry)))
    return fail("write failed on " + tmp);

  // Convert + write entries in parallel (pwrite at fixed offsets).
  // gguf_repack's inner OpenMP region nests as serial here, which is
  // fine: entry-level parallelism saturates both CPU and disk.
  // Peak extra RAM is one matrix per thread (~2.6 MiB).
  std::atomic<int> build_fail{-1};
#pragma omp parallel
  {
    CompactMatrix m;
#pragma omp for schedule(dynamic, 8)
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (build_fail.load() >= 0) continue;
      if (inputs[i].rows > 0 &&
          !gguf_repack_compact(inputs[i].type, inputs[i].data,
                               inputs[i].rows, inputs[i].cols, m)) {
        build_fail.store((int)i);
        continue;
      }
      auto pwrite_all = [&](const void* p, size_t n, uint64_t off) {
        const uint8_t* c = (const uint8_t*)p;
        while (n) {
          ssize_t w = ::pwrite(fd, c, n, (off_t)off);
          if (w <= 0) return false;
          c += w; off += (uint64_t)w; n -= (size_t)w;
        }
        return true;
      };
      uint64_t off = table[i].offset;
      if (inputs[i].rows > 0 &&
          (!pwrite_all(m.w.data(), m.w.size(), off) ||
           !pwrite_all(m.hi.data(), m.hi.size(), off + m.w.size()) ||
           !pwrite_all(m.meta.data(), m.meta.size(),
                       off + m.w.size() + m.hi.size())))
        build_fail.store((int)i);
    }
  }
  if (build_fail.load() >= 0)
    return fail("repack/write failed at entry " +
                std::to_string(build_fail.load()));
  if (fsync(fd) != 0) return fail("fsync failed on " + tmp);
  if (::close(fd) != 0) {
    ::unlink(tmp.c_str());
    err = "close failed on " + tmp;
    return false;
  }
  if (std::rename(tmp.c_str(), store_path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    err = "rename to " + store_path + " failed";
    return false;
  }
  stats_.built = true;
  stats_.build_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  return open_mmap(store_path, src_path, inputs, err);
}

bool RepackStore::open_mmap(const std::string& store_path,
                            const std::string& src_path,
                            const std::vector<RepackStoreInput>& expected,
                            std::string& err) {
  close();
  Fingerprint fp;
  if (!fingerprint(src_path, fp, err)) return false;
  int fd = ::open(store_path.c_str(), O_RDONLY);
  if (fd < 0) {
    err = "no sidecar at " + store_path;
    return false;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(Header)) {
    ::close(fd);
    err = "sidecar truncated: " + store_path;
    return false;
  }
  size_t size = (size_t)st.st_size;
  const uint8_t* base = (const uint8_t*)mmap(nullptr, size, PROT_READ,
                                              MAP_PRIVATE, fd, 0);
  if (base == MAP_FAILED) {
    ::close(fd);
    err = "mmap failed on " + store_path;
    return false;
  }
  auto bad = [&](const std::string& e) {
    err = e;
    munmap((void*)base, size);
    ::close(fd);
    return false;
  };
  Header hdr;
  std::memcpy(&hdr, base, sizeof(hdr));
  if (std::memcmp(hdr.magic, "FLUXRPK1", 8) != 0 || hdr.version != 2)
    return bad("sidecar bad magic/version: " + store_path);
  if (hdr.src_size != fp.size || hdr.src_mtime_sec != fp.mtime_sec ||
      hdr.src_mtime_nsec != fp.mtime_nsec ||
      hdr.src_head_hash != fp.head_hash)
    return bad("sidecar fingerprint mismatch (source changed): " + store_path);
  if (hdr.total_bytes != size)
    return bad("sidecar size mismatch (truncated?): " + store_path);
  if (hdr.n_entries != expected.size())
    return bad("sidecar entry count mismatch: " + store_path);
  size_t table_bytes = (size_t)hdr.n_entries * sizeof(DiskEntry);
  if (sizeof(Header) + table_bytes > size)
    return bad("sidecar entry table out of bounds: " + store_path);
  entries_.resize(hdr.n_entries);
  for (uint32_t i = 0; i < hdr.n_entries; ++i) {
    DiskEntry de;
    std::memcpy(&de, base + sizeof(Header) + (size_t)i * sizeof(DiskEntry),
                sizeof(de));
    if ((int)de.rows != expected[i].rows || (int)de.cols != expected[i].cols ||
        (expected[i].rows > 0 && de.type != (uint32_t)expected[i].type))
      return bad("sidecar entry shape mismatch at " + std::to_string(i));
    if (de.offset % 64 != 0 ||
        de.offset + entry_bytes_for((GgufType)de.type, de.rows, de.cols) >
            size)
      return bad("sidecar entry out of bounds at " + std::to_string(i));
    entries_[i] = {de.offset, (int)de.rows, (int)de.cols,
                   (GgufType)de.type};
  }
  fd_ = fd;
  base_ = base;
  size_ = size;
  stats_.file_bytes = size;
  stats_.entries = (int)entries_.size();
  return true;
}

bool RepackStore::open(const std::string& store_path,
                       const std::string& src_path,
                       const std::vector<RepackStoreInput>& expected,
                       std::string& err) {
  stats_.built = false;
  stats_.build_s = 0;
  return open_mmap(store_path, src_path, expected, err);
}

bool RepackStore::open_or_build(const std::string& store_path,
                                const std::string& src_path,
                                const std::vector<RepackStoreInput>& inputs,
                                std::string& err) {
  std::string open_err;
  if (open(store_path, src_path, inputs, open_err)) return true;
  std::fprintf(stderr, "[fluxcore] repack store: %s; rebuilding\n",
               open_err.c_str());
  return build(store_path, src_path, inputs, err);
}

CompactView RepackStore::view(int idx) const {
  const Entry& e = entries_[idx];
  const uint8_t* p = base_ + e.offset;
  CompactView v;
  v.type = e.type;
  v.rows = e.rows;
  v.cols = e.cols;
  v.w = p;
  v.hi = v.hi_bytes() ? p + v.w_bytes() : nullptr;
  v.meta = p + v.w_bytes() + v.hi_bytes();
  return v;
}

const uint8_t* RepackStore::entry_ptr(int idx) const {
  return base_ + entries_[idx].offset;
}
size_t RepackStore::entry_bytes(int idx) const {
  return entry_bytes_for(entries_[idx].type, entries_[idx].rows,
                         entries_[idx].cols);
}

}  // namespace fluxcore
