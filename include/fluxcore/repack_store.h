#pragma once
// Persistent repacked-expert store ("sidecar"): all MoE expert
// gate/up/down matrices converted once to the compact layout and written
// to <model>.fluxrepack next to the GGUF. Later runs mmap the sidecar
// and compute repacked experts zero-copy in place, so the ~6 ms/expert
// repack cost is paid once per model instead of once per process
// (runtime lazy repacking measured negative on short generations).
//
// Trade-off: the compact layout is 0.578 (Q4_K) / 0.820 (Q6_K)
// B/weight, so the sidecar is roughly the expert bytes of the source
// GGUF (~1.02x), vs ~1.9x for the v1 R16 sidecar. It is a cache, not
// a replacement: delete it any time and it rebuilds;
// --no-repack-store ignores it entirely. Format v2; v1 (R16)
// sidecars fail the version check and rebuild automatically.
//
// Validity: the header carries a source fingerprint (file size,
// mtime sec/nsec, FNV-1a64 of the first 64 KiB). Any mismatch, size
// inconsistency or truncation invalidates the store and triggers a
// rebuild. Writes go to a temp file + fsync + atomic rename, so a
// crashed build never leaves a half-valid sidecar.
#include <cstdint>
#include <string>
#include <vector>

#include "fluxcore/gguf.h"

namespace fluxcore {

struct RepackStoreInput {
  GgufType type;
  const uint8_t* data;  // native GGUF slice, rows x cols
  int rows, cols;
};

struct RepackStoreStats {
  uint64_t file_bytes = 0;
  int entries = 0;
  double build_s = 0;  // 0 when an existing valid store was opened
  bool built = false;  // true if this call (re)built the file
};

class RepackStore {
 public:
  RepackStore() = default;
  ~RepackStore();
  RepackStore(const RepackStore&) = delete;
  RepackStore& operator=(const RepackStore&) = delete;

  // Open the sidecar at `store_path` if it exists and its fingerprint
  // matches `src_path` and its entry table matches `expected`
  // (rows/cols per entry); otherwise build it from `inputs`
  // (data pointers into the source mmap) and then open it.
  // Entry order is caller-defined (Model uses
  // ((layer*n_expert)+expert)*3 + {gate,up,down}).
  bool open_or_build(const std::string& store_path,
                     const std::string& src_path,
                     const std::vector<RepackStoreInput>& inputs,
                     std::string& err);
  // Build unconditionally (fluxcore repack subcommand).
  bool build(const std::string& store_path, const std::string& src_path,
             const std::vector<RepackStoreInput>& inputs, std::string& err);
  // Open only; false (with err) if missing/invalid/fingerprint mismatch.
  bool open(const std::string& store_path, const std::string& src_path,
            const std::vector<RepackStoreInput>& expected, std::string& err);

  bool active() const { return base_ != nullptr; }
  int entries() const { return (int)entries_.size(); }
  CompactView view(int idx) const;
  // Whole-entry byte range in the mmap (for residency accounting).
  const uint8_t* entry_ptr(int idx) const;
  size_t entry_bytes(int idx) const;
  const RepackStoreStats& stats() const { return stats_; }

  static std::string sidecar_path(const std::string& model_path) {
    return model_path + ".fluxrepack";
  }

 private:
  struct Entry {
    uint64_t offset = 0;  // from file start, 64-byte aligned
    int rows = 0, cols = 0;
    GgufType type = GgufType::Q4_K;
  };
  bool open_mmap(const std::string& store_path, const std::string& src_path,
                 const std::vector<RepackStoreInput>& expected,
                 std::string& err);
  void close();

  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  std::vector<Entry> entries_;
  RepackStoreStats stats_;
};

}  // namespace fluxcore
