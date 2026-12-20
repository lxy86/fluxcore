#include "fluxcore/expert_cache.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <future>

namespace fluxcore {

static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

ExpertCache::ExpertCache(const std::string& path, size_t blob_bytes, int total_experts,
                         int capacity_slots, int prefetch_workers)
    : blob_bytes_(blob_bytes),
      read_bytes_(round_up(blob_bytes, 4096)),
      total_experts_(total_experts),
      capacity_(capacity_slots) {
  #ifdef O_DIRECT
  fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#else
  fd_ = ::open(path.c_str(), O_RDONLY);  // macOS: no O_DIRECT (F_NOCACHE
                                         // would be the equivalent)
#endif
  if (fd_ < 0) throw std::runtime_error("open expert file failed: " + path);
  // Best effort: drop guest page cache so reads reflect storage. (A host
  // cache outside the VM can still serve reads; see README limitations.)
#if defined(__linux__)
  ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
  scratch_ = (uint8_t*)std::aligned_alloc(4096, read_bytes_);
  if (capacity_ > 0) {
    arena_ = (uint8_t*)std::aligned_alloc(4096, read_bytes_ * capacity_);
    if (!arena_) throw std::runtime_error("expert cache arena allocation failed");
    slots_.resize(capacity_);
    for (int i = capacity_ - 1; i >= 0; --i) free_slots_.push_back(i);
    for (int i = 0; i < prefetch_workers; ++i)
      workers_.emplace_back([this] { prefetch_worker(); });
  }
}

ExpertCache::~ExpertCache() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  pf_cv_.notify_all();
  for (auto& t : workers_) t.join();
  if (fd_ >= 0) ::close(fd_);
  std::free(arena_);
  std::free(scratch_);
}

ExpertCache::ExpertCache(Loader loader, size_t blob_bytes, int total_experts,
                         int capacity_slots, int prefetch_workers)
    : blob_bytes_(blob_bytes),
      read_bytes_(round_up(blob_bytes, 4096)),
      total_experts_(total_experts),
      capacity_(capacity_slots),
      loader_(std::move(loader)) {
  scratch_ = (uint8_t*)std::aligned_alloc(4096, read_bytes_);
  if (capacity_ > 0) {
    arena_ = (uint8_t*)std::aligned_alloc(4096, read_bytes_ * capacity_);
    if (!arena_) throw std::runtime_error("expert cache arena allocation failed");
    slots_.resize(capacity_);
    for (int i = capacity_ - 1; i >= 0; --i) free_slots_.push_back(i);
    for (int i = 0; i < prefetch_workers; ++i)
      workers_.emplace_back([this] { prefetch_worker(); });
  }
}

bool ExpertCache::read_blob(int expert_id, uint8_t* dst) {
  if (loader_) return loader_(expert_id, dst);
  off_t off = (off_t)expert_id * (off_t)read_bytes_;
  size_t got = 0;
  while (got < read_bytes_) {
    ssize_t n = ::pread(fd_, dst + got, read_bytes_ - got, off + (off_t)got);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    got += (size_t)n;
  }
  return true;
}

void ExpertCache::touch_locked(int slot_idx) {
  lru_.erase(slots_[slot_idx].lru_it);
  lru_.push_front(slot_idx);
  slots_[slot_idx].lru_it = lru_.begin();
}

// Returns slot index reserved for expert_id (not yet loaded), or -1 if all
// slots are pinned. Caller loads the blob, then publishes under lock.
int ExpertCache::alloc_slot_locked(int expert_id) {
  int idx;
  if (!free_slots_.empty()) {
    idx = free_slots_.back();
    free_slots_.pop_back();
  } else {
    idx = -1;
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
      if (slots_[*it].pins == 0) { idx = *it; break; }
    }
    if (idx < 0) return -1;
    resident_.erase(slots_[idx].expert);
    lru_.erase(slots_[idx].lru_it);
    stats_.evictions++;
  }
  slots_[idx].expert = expert_id;
  slots_[idx].pins = 0;
  slots_[idx].prefetched_unused = false;
  slots_[idx].loading = true;
  lru_.push_front(idx);
  slots_[idx].lru_it = lru_.begin();
  resident_[expert_id] = idx;
  return idx;
}

const uint8_t* ExpertCache::acquire(int expert_id) {
  if (capacity_ == 0) {
    if (!read_blob(expert_id, scratch_)) throw std::runtime_error("expert read failed");
    std::lock_guard<std::mutex> lk(mu_);
    stats_.demand_accesses++;
    stats_.misses++;
    stats_.demand_bytes += blob_bytes_;
    return scratch_;
  }
  int slot;
  {
    std::unique_lock<std::mutex> lk(mu_);
    stats_.demand_accesses++;
    auto it = resident_.find(expert_id);
    if (it != resident_.end() && slots_[it->second].loading) {
      // Prefetch (or a demand load) is in flight: wait for it instead of
      // issuing a duplicate read. Counts as a hit (bytes charged to the
      // loader), which is exactly the latency prefetch is meant to hide.
      load_cv_.wait(lk, [&] {
        auto i2 = resident_.find(expert_id);
        return i2 == resident_.end() || !slots_[i2->second].loading;
      });
      it = resident_.find(expert_id);
    }
    if (it != resident_.end()) {
      slot = it->second;
      stats_.hits++;
      if (slots_[slot].prefetched_unused) {
        slots_[slot].prefetched_unused = false;
        stats_.prefetch_useful++;
      }
      slots_[slot].pins++;
      touch_locked(slot);
      return arena_ + (size_t)slot * read_bytes_;
    }
    stats_.misses++;
    slot = alloc_slot_locked(expert_id);
    if (slot < 0) throw std::runtime_error("all expert cache slots pinned");
    slots_[slot].pins = 1;  // pin before releasing lock for the load
  }
  // Load outside the lock; concurrent acquirers wait on load_cv_.
  if (!read_blob(expert_id, arena_ + (size_t)slot * read_bytes_))
    throw std::runtime_error("expert read failed");
  {
    std::lock_guard<std::mutex> lk(mu_);
    stats_.demand_bytes += blob_bytes_;
    slots_[slot].loading = false;
  }
  load_cv_.notify_all();
  return arena_ + (size_t)slot * read_bytes_;
}

std::vector<const uint8_t*> ExpertCache::acquire_many(
    const std::vector<int>& expert_ids) {
  std::vector<const uint8_t*> out(expert_ids.size());
  // OpenMP threads are already warm; spawning std::async threads per
  // layer per token cost more than the loads it parallelized.
#pragma omp parallel for schedule(dynamic, 1)
  for (size_t i = 0; i < expert_ids.size(); ++i)
    out[i] = acquire(expert_ids[i]);
  return out;
}

void ExpertCache::release(int expert_id) {
  if (capacity_ == 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = resident_.find(expert_id);
  if (it != resident_.end() && slots_[it->second].pins > 0) slots_[it->second].pins--;
}

void ExpertCache::prefetch(int expert_id) {
  if (capacity_ == 0) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (resident_.count(expert_id) || pf_queued_.count(expert_id)) return;
    pf_queued_[expert_id] = true;
    pf_queue_.push(expert_id);
    stats_.prefetch_issued++;
  }
  pf_cv_.notify_one();
}

void ExpertCache::prefetch_worker() {
  for (;;) {
    int expert_id;
    {
      std::unique_lock<std::mutex> lk(mu_);
      pf_cv_.wait(lk, [&] { return stop_ || !pf_queue_.empty(); });
      if (stop_ && pf_queue_.empty()) return;
      expert_id = pf_queue_.front();
      pf_queue_.pop();
      pf_inflight_++;
    }
    int slot = -1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!resident_.count(expert_id)) {
        slot = alloc_slot_locked(expert_id);
        if (slot >= 0) {
          slots_[slot].pins = 1;
          slots_[slot].prefetched_unused = true;
        }
      }
    }
    if (slot >= 0) {
      bool ok = read_blob(expert_id, arena_ + (size_t)slot * read_bytes_);
      std::lock_guard<std::mutex> lk(mu_);
      if (ok) stats_.prefetch_bytes += blob_bytes_;
      slots_[slot].pins = 0;
      slots_[slot].loading = false;
    }
    load_cv_.notify_all();
    {
      std::lock_guard<std::mutex> lk(mu_);
      pf_queued_.erase(expert_id);
      pf_inflight_--;
      if (pf_queue_.empty() && pf_inflight_ == 0) pf_done_cv_.notify_all();
    }
  }
}

void ExpertCache::drain_prefetch() {
  std::unique_lock<std::mutex> lk(mu_);
  pf_done_cv_.wait(lk, [&] { return pf_queue_.empty() && pf_inflight_ == 0; });
}

CacheStats ExpertCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

// ---------------- Markov predictor ----------------

MarkovPredictor::MarkovPredictor(int layers, int experts_per_layer)
    : layers_(layers),
      experts_(experts_per_layer),
      layer_trans_((size_t)layers * experts_per_layer * experts_per_layer, 0),
      token_trans_((size_t)layers * experts_per_layer * experts_per_layer, 0) {}

void MarkovPredictor::observe_layer_transition(int layer, const std::vector<int>& cur,
                                               const std::vector<int>& next) {
  if (layer + 1 >= layers_) return;
  int* base = layer_trans_.data() + (size_t)layer * experts_ * experts_;
  for (int c : cur)
    for (int n : next) base[c * experts_ + n]++;
}

void MarkovPredictor::observe_token_transition(int layer, const std::vector<int>& prev,
                                               const std::vector<int>& cur) {
  int* base = token_trans_.data() + (size_t)layer * experts_ * experts_;
  for (int p : prev)
    for (int c : cur) base[p * experts_ + c]++;
}

std::vector<int> MarkovPredictor::topk(const std::vector<int>&, int layer,
                                       const std::vector<int>& cur, int k,
                                       bool token_family) const {
  const int* base = (token_family ? token_trans_ : layer_trans_).data() +
                    (size_t)layer * experts_ * experts_;
  std::vector<int> score(experts_, 0);
  for (int c : cur)
    for (int n = 0; n < experts_; ++n) score[n] += base[c * experts_ + n];
  std::vector<int> idx(experts_);
  for (int i = 0; i < experts_; ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + std::min(k, experts_), idx.end(),
                    [&](int a, int b) { return score[a] > score[b]; });
  idx.resize(std::min(k, experts_));
  idx.erase(std::remove_if(idx.begin(), idx.end(), [&](int i) { return score[i] == 0; }),
            idx.end());
  return idx;
}

std::vector<int> MarkovPredictor::predict_next_layer(int layer,
                                                     const std::vector<int>& cur, int k) const {
  if (layer + 1 >= layers_) return {};
  return topk(layer_trans_, layer, cur, k, false);
}

std::vector<int> MarkovPredictor::predict_next_token(int layer,
                                                     const std::vector<int>& cur, int k) const {
  return topk(token_trans_, layer, cur, k, true);
}

namespace {

// madvise needs page-aligned addresses; widen the range to whole pages.
// Adjacent experts share boundary pages, so DONTNEED can drop a page
// that also holds a neighbour's tail -- safe (re-faults from file),
// at most a small extra re-read.
void advise_range(const uint8_t* p, size_t bytes, int advice) {
  if (!p || bytes == 0) return;
  static const size_t page = (size_t)sysconf(_SC_PAGESIZE);
  uintptr_t start = (uintptr_t)p & ~(page - 1);
  uintptr_t end = ((uintptr_t)p + bytes + page - 1) & ~(page - 1);
  ::madvise((void*)start, end - start, advice);
}

}  // namespace

ExpertResidency::ExpertResidency(size_t budget_bytes, bool strict)
    : budget_(budget_bytes), strict_(strict) {}

void ExpertResidency::advise(const ExpertSlices& s, int advice) {
  for (int i = 0; i < 3; ++i) advise_range(s.ptr[i], s.bytes[i], advice);
}

void ExpertResidency::admit(int id, const ExpertSlices& slices,
                            bool prefetched) {
  auto it = hot_.find(id);
  if (it != hot_.end()) {
    lru_.erase(it->second.lru_it);
    lru_.push_front(id);
    it->second.lru_it = lru_.begin();
    return;
  }
  lru_.push_front(id);
  Entry e;
  e.slices = slices;
  e.prefetched_unused = prefetched;
  e.lru_it = lru_.begin();
  hot_.emplace(id, e);
  hot_bytes_ += slices.total();
}

void ExpertResidency::evict_overflow(const std::vector<int>& protect) {
  while (hot_bytes_ > budget_ && lru_.size() > protect.size()) {
    // Evict LRU entry that is not in the current demand batch.
    auto it = std::prev(lru_.end());
    while (it != lru_.begin() &&
           std::find(protect.begin(), protect.end(), *it) != protect.end())
      --it;
    if (std::find(protect.begin(), protect.end(), *it) != protect.end())
      break;
    int victim = *it;
    auto hit = hot_.find(victim);
    if (strict_) advise(hit->second.slices, MADV_DONTNEED);
    hot_bytes_ -= hit->second.slices.total();
    hot_.erase(hit);
    lru_.erase(it);
    stats_.evictions++;
  }
}

void ExpertResidency::access_many(const std::vector<int>& ids,
                                  const std::vector<ExpertSlices>& slices) {
  // Issue readahead for every miss before any compute, so the top-k
  // experts' page faults overlap instead of serializing per expert.
  for (size_t j = 0; j < ids.size(); ++j) {
    stats_.demand_accesses++;
    auto it = hot_.find(ids[j]);
    if (it != hot_.end()) {
      stats_.hits++;
      if (it->second.prefetched_unused) {
        it->second.prefetched_unused = false;
        stats_.prefetch_useful++;
      }
    } else {
      stats_.misses++;
      stats_.demand_bytes += slices[j].total();
      advise(slices[j], MADV_WILLNEED);
    }
  }
  for (size_t j = 0; j < ids.size(); ++j) admit(ids[j], slices[j], false);
  evict_overflow(ids);
}

void ExpertResidency::prefetch(int id, const ExpertSlices& slices) {
  if (hot_.count(id)) return;
  stats_.prefetch_issued++;
  stats_.prefetch_bytes += slices.total();
  advise(slices, MADV_WILLNEED);
  admit(id, slices, true);
  evict_overflow({});
}

}  // namespace fluxcore
