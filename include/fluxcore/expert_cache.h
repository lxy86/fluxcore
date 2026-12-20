#pragma once
// MoE expert streaming: expert blobs live in one file, read with O_DIRECT
// pread (bypasses the page cache, so measurements reflect storage, not RAM).
// A bounded RAM cache holds resident experts under LRU; a Markov predictor
// over router history issues asynchronous prefetches so storage latency
// overlaps compute.
#include <atomic>
#include <condition_variable>
#include <functional>
#include <cstdint>
#include <list>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fluxcore {

struct CacheStats {
  uint64_t demand_accesses = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t demand_bytes = 0;    // bytes read on the demand path
  uint64_t prefetch_bytes = 0;  // bytes read by prefetch workers
  uint64_t prefetch_issued = 0;
  uint64_t prefetch_useful = 0;  // prefetched, then demand-hit before eviction
  uint64_t evictions = 0;
  double hit_rate() const {
    return demand_accesses ? (double)hits / (double)demand_accesses : 0.0;
  }
};

class ExpertCache {
 public:
  // capacity_slots == 0 disables caching (every access reads from file
  // into a scratch buffer; only valid until the next acquire).
  ExpertCache(const std::string& path, size_t blob_bytes, int total_experts,
              int capacity_slots, int prefetch_workers = 2);
  // Loader mode: blobs are produced by a callback (e.g. copying expert
  // slices out of a mmap'd GGUF; page faults do the storage read, so
  // the OS page cache helps when RAM allows). Same LRU/pin/prefetch
  // machinery and stats; demand_bytes counts blob bytes loaded.
  using Loader = std::function<bool(int expert_id, uint8_t* dst)>;
  ExpertCache(Loader loader, size_t blob_bytes, int total_experts,
              int capacity_slots, int prefetch_workers = 2);
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  // Pin an expert and return its blob. Caller must release() after use.
  const uint8_t* acquire(int expert_id);
  // Acquire several experts, loading misses concurrently (storage latency
  // is per-request; sequential demand reads underuse bandwidth).
  // Not supported with capacity 0 (shared scratch buffer).
  std::vector<const uint8_t*> acquire_many(const std::vector<int>& expert_ids);
  void release(int expert_id);

  // Queue an asynchronous load (no-op if resident/queued/cache disabled).
  void prefetch(int expert_id);
  // Block until the prefetch queue drains (for clean stats at shutdown).
  void drain_prefetch();

  CacheStats stats() const;
  size_t blob_bytes() const { return blob_bytes_; }

 private:
  struct Slot {
    int expert = -1;
    int pins = 0;
    bool prefetched_unused = false;
    bool loading = false;
    std::list<int>::iterator lru_it;
  };
  bool read_blob(int expert_id, uint8_t* dst);  // O_DIRECT pread, full blob
  int alloc_slot_locked(int expert_id);         // evict LRU unpinned if needed
  void touch_locked(int slot_idx);
  void prefetch_worker();

  int fd_ = -1;
  Loader loader_;
  size_t blob_bytes_;
  size_t read_bytes_;  // blob rounded up to 4096 for O_DIRECT
  int total_experts_;
  int capacity_;
  uint8_t* arena_ = nullptr;  // capacity_ * read_bytes_, 4096-aligned
  uint8_t* scratch_ = nullptr;
  std::vector<Slot> slots_;
  std::unordered_map<int, int> resident_;  // expert -> slot
  std::list<int> lru_;                     // slot indices, front = MRU
  std::vector<int> free_slots_;
  mutable std::mutex mu_;
  CacheStats stats_;

  std::queue<int> pf_queue_;
  std::unordered_map<int, bool> pf_queued_;
  std::condition_variable pf_cv_;
  std::condition_variable pf_done_cv_;
  std::condition_variable load_cv_;
  int pf_inflight_ = 0;
  bool stop_ = false;
  std::vector<std::thread> workers_;
};

// First-order Markov predictor over router choices.
// Two transition families are learned online:
//   layer l experts -> layer l+1 experts (same token)
//   layer l experts -> layer l experts (next token), used for layer 0.
class MarkovPredictor {
 public:
  MarkovPredictor(int layers, int experts_per_layer);
  void observe_layer_transition(int layer, const std::vector<int>& cur,
                                const std::vector<int>& next);
  void observe_token_transition(int layer, const std::vector<int>& prev,
                                const std::vector<int>& cur);
  // Top-k predicted experts for layer+1 given current layer's chosen set.
  std::vector<int> predict_next_layer(int layer, const std::vector<int>& cur, int k) const;
  // Top-k predicted experts for `layer` on the next token.
  std::vector<int> predict_next_token(int layer, const std::vector<int>& cur, int k) const;

 private:
  std::vector<int> topk(const std::vector<int>& counts_base, int layer,
                        const std::vector<int>& cur, int k, bool token_family) const;
  int layers_, experts_;
  // [layer][from][to] counts, dense (small: layers*experts^2)
  std::vector<int> layer_trans_;
  std::vector<int> token_trans_;
};

// ---- Zero-copy expert residency (mmap + madvise) ----
// Experts are computed in place on their GGUF mmap slices; nothing is
// copied into an arena. This class only manages which experts the
// kernel is asked to keep resident: an LRU "hot set" bounded by a byte
// budget. On a hot-set miss it issues MADV_WILLNEED (async readahead)
// for the expert's slices; eviction from the hot set is bookkeeping
// only in the default soft mode -- cold pages stay in the page cache
// for the kernel to reclaim under pressure, exactly like llama.cpp.
// In strict mode eviction also issues MADV_DONTNEED, which for a
// PROT_READ MAP_PRIVATE file mapping drops the pages (later access
// re-faults from the file; data is never lost because the mapping is
// read-only and file-backed). Strict mode enforces a hard page-cache
// budget at the cost of re-reads when RAM was actually available.
// On macOS MADV_DONTNEED is advisory only, so strict mode there is a
// stronger hint to the kernel rather than a hard budget.
// Stats reuse CacheStats: hits = hot-set hits, demand_bytes = logical
// bytes of hot-set misses (not necessarily disk reads in soft mode).
struct ExpertSlices {
  const uint8_t* ptr[3] = {nullptr, nullptr, nullptr};  // gate, up, down
  size_t bytes[3] = {0, 0, 0};
  size_t total() const { return bytes[0] + bytes[1] + bytes[2]; }
};

class ExpertResidency {
 public:
  ExpertResidency(size_t budget_bytes, bool strict);
  // Register demand access to a batch of experts (one layer's top-k):
  // WILLNEED is issued for all misses up front so readahead for the
  // whole batch overlaps, then the caller computes in place.
  void access_many(const std::vector<int>& ids,
                   const std::vector<ExpertSlices>& slices);
  // Async readahead for predicted experts; counted in prefetch stats,
  // admitted to the hot set (evicting colder entries).
  void prefetch(int id, const ExpertSlices& slices);
  CacheStats stats() const { return stats_; }
  size_t hot_bytes() const { return hot_bytes_; }
  size_t budget_bytes() const { return budget_; }
  bool strict() const { return strict_; }
  bool is_hot(int id) const { return hot_.count(id) != 0; }

 private:
  struct Entry {
    ExpertSlices slices;
    bool prefetched_unused = false;
    std::list<int>::iterator lru_it;
  };
  void admit(int id, const ExpertSlices& slices, bool prefetched);
  void evict_overflow(const std::vector<int>& protect);
  static void advise(const ExpertSlices& s, int advice);

  size_t budget_;
  bool strict_;
  size_t hot_bytes_ = 0;
  std::unordered_map<int, Entry> hot_;
  std::list<int> lru_;  // front = MRU
  CacheStats stats_;
};

}  // namespace fluxcore
