// fluxcore CLI: run / serve / info / bench / doctor / pull / list / repack
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#ifdef _OPENMP
#ifdef _OPENMP
#include <omp.h>
#endif
#endif

#include "fluxcore/chat.h"
#include "fluxcore/model.h"
#include "fluxcore/registry.h"
#include "fluxcore/repack_store.h"
#include "fluxcore/server.h"

using namespace fluxcore;

static void usage() {
  std::cout <<
      "fluxcore — CPU-first LLM inference\n\n"
      "  fluxcore run <model.gguf> -p \"prompt\" [--max-tokens N]\n"
      "                            [--temp T] [--top-p P] [--top-k K] [--seed S] [--raw]\n"
      "                            [--no-batch-prefill] [--threads N]\n"
      "                            [--expert-cache-mb MB] [--expert-strict] [--prefetch K]\n"
      "                            [--no-repack] [--repack-experts-mb MB] [--no-fused] [--no-grouped-gemm]\n"
      "                            [--no-repack-store] [--repack-store-force]\n"
      "                            [--speculative] [--draft-len K] [--spec-ngram N] [--draft model.gguf]\n"
      "  fluxcore repack <model.gguf>   build/refresh the .fluxrepack sidecar\n"
      "  fluxcore serve <model.gguf> [--host 127.0.0.1] [--port 8080]\n"
      "                            [--expert-cache-mb MB] [--expert-strict] [--prefetch K]\n"
      "                            [--speculative] [--draft-len K] [--spec-ngram N] [--draft model.gguf]\n"
      "  fluxcore info <model.gguf>\n"
      "  fluxcore bench <model> [--repeats N] [--max-tokens N] [-p \"prompt\"]\n"
      "                            [--threads N] [--raw] [--json]\n"
      "                            one-command prefill/decode benchmark\n"
      "                            (1 warmup + N greedy repeats, median reported)\n"
      "  fluxcore doctor           version / kernel dispatch / machine report\n"
      "  fluxcore pull <name>       download a registry model (see list)\n"
      "  fluxcore list              registry + locally downloaded models\n"
      "  fluxcore --version\n\n"
      "<model> may be a .gguf path or a registry name (fluxcore list).\n"
      "run applies the model's chat template unless --raw is given.\n";
}

static std::string arg_val(int argc, char** argv, const char* name,
                           const std::string& dflt) {
  for (int i = 0; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return dflt;
}
static bool arg_flag(int argc, char** argv, const char* name) {
  for (int i = 0; i < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return true;
  return false;
}


// Single source of truth: CMakeLists.txt project(VERSION ...), passed
// in as FLUXCORE_VERSION. The fallback only covers ad-hoc compiles
// outside CMake; it must never silently claim a release number.
#ifndef FLUXCORE_VERSION
#define FLUXCORE_VERSION "dev"
#endif
static const char* kVersion = FLUXCORE_VERSION;

static std::string model_dir() {
  const char* home = std::getenv("FLUXCORE_HOME");
  std::string base = home ? home : (std::getenv("HOME") ? std::string(std::getenv("HOME")) + "/.fluxcore" : ".fluxcore");
  return base + "/models";
}
static bool file_exists(const std::string& p) { struct stat st; return ::stat(p.c_str(), &st) == 0; }
static long long file_size(const std::string& p) {
  struct stat st; return ::stat(p.c_str(), &st) == 0 ? (long long)st.st_size : -1;
}
static std::string shell_quote(const std::string& s) {
  std::string out = "'";
  for (char c : s) { if (c == '\'') out += "'\\''"; else out += c; }
  return out + "'";
}
static std::string sha256_of(const std::string& path) {
  for (const char* tool : {"sha256sum ", "shasum -a 256 "}) {
    std::string cmd = std::string(tool) + shell_quote(path) + " 2>/dev/null";
    FILE* f = popen(cmd.c_str(), "r");
    if (!f) continue;
    char buf[256] = {};
    std::string out;
    while (std::fgets(buf, sizeof buf, f)) out += buf;
    if (pclose(f) == 0 && out.size() >= 64) return out.substr(0, 64);
  }
  return "";
}
// Resolve a registry name to a local path (model dir, then ./models).
static std::string resolve_model(const std::string& arg) {
  if (file_exists(arg)) return arg;
  if (const RegistryModel* m = registry_find(arg)) {
    std::string p = model_dir() + "/" + m->file;
    if (file_exists(p)) return p;
    std::string local = std::string("models/") + m->file;
    if (file_exists(local)) return local;
    std::cerr << "error: model '" << arg << "' not downloaded; run: fluxcore pull "
              << arg << "\n";
    std::exit(1);
  }
  return arg;
}
static int cmd_list() {
  std::string dir = model_dir();
  std::cout << "registry models (fluxcore pull <name>):\n";
  for (auto& m : model_registry()) {
    std::string p = dir + "/" + m.file;
    std::string local = std::string("models/") + m.file;
    bool have = file_size(p) == m.size || file_size(local) == m.size;
    std::cout << "  " << m.name << (have ? "  [downloaded]" : "") << "\n      "
              << m.desc << "\n";
  }
  std::cout << "model dir: " << dir << "\nlocal .gguf files:\n";
  for (const std::string& d : {dir, std::string("models")}) {
    DIR* dp = opendir(d.c_str());
    if (!dp) continue;
    while (auto* e = readdir(dp)) {
      std::string n = e->d_name;
      if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf")
        std::cout << "  " << d << "/" << n << "  ("
                  << file_size(d + "/" + n) / 1073741824.0 << " GiB)\n";
    }
    closedir(dp);
  }
  return 0;
}
static int cmd_pull(const std::string& name) {
  const RegistryModel* m = registry_find(name);
  if (!m) {
    std::cerr << "error: unknown model '" << name << "'; see: fluxcore list\n";
    return 1;
  }
  std::string dir = model_dir();
  std::string mk = "mkdir -p " + shell_quote(dir);
  if (std::system(mk.c_str()) != 0) { std::cerr << "error: cannot create " << dir << "\n"; return 1; }
  std::string dest = dir + "/" + m->file;
  if (m->size > 0 && file_size(dest) == m->size && sha256_of(dest) == m->sha256) {
    std::cout << name << " already downloaded and verified: " << dest << "\n";
    return 0;
  }
  std::cout << "pulling " << m->desc << "\n  " << m->url << "\n  -> " << dest
            << " (" << m->size / 1073741824.0 << " GiB, resumable)\n";
  // curl with resume; fall back to wget -c.
  std::string cmd = "curl -L --fail -C - --progress-bar -o " + shell_quote(dest) +
                    " " + shell_quote(m->url);
  int rc = std::system(cmd.c_str());
  if (rc != 0) {
    cmd = "wget -c -O " + shell_quote(dest) + " " + shell_quote(m->url);
    rc = std::system(cmd.c_str());
  }
  if (rc != 0) {
    std::cerr << "error: download failed (partial file kept; rerun to resume)\n";
    return 1;
  }
  std::string got = sha256_of(dest);
  if (got.empty()) {
    std::cerr << "warning: no sha256sum/shasum found, skipping verification\n";
  } else if (m->sha256[0] == '\0') {
    std::cout << "warning: registry has no sha256 for this model; "
                 "download not verified (sha256 "
              << got << ")\n";
  } else if (got != m->sha256) {
    std::cerr << "error: sha256 mismatch\n  expected " << m->sha256
              << "\n  got      " << got << "\n";
    return 1;
  } else {
    std::cout << "sha256 verified\n";
  }
  std::cout << "done. try: fluxcore run " << name << " -p \"Hello\"\n";
  return 0;
}

// Machine / build report for bug reports and "is my install sane?"
// checks. No model needed; everything here is detected, not assumed.
static int cmd_doctor() {
  struct utsname un {};
  uname(&un);
  long cores = sysconf(_SC_NPROCESSORS_ONLN);
  long pages = sysconf(_SC_PHYS_PAGES);
  long page_size = sysconf(_SC_PAGESIZE);
  double ram_gib = (pages > 0 && page_size > 0)
                       ? (double)pages * (double)page_size / 1073741824.0
                       : 0;
  std::cout << "fluxcore doctor\n"
            << "  version:         " << kVersion << "\n"
            << "  os/arch:         " << un.sysname << " " << un.machine
            << " (" << un.release << ")\n"
            << "  kernel dispatch: " << kernel_name(best_kernel()) << "\n";
#ifdef _OPENMP
  const char* omp_env = std::getenv("OMP_NUM_THREADS");
  std::cout << "  openmp:          yes (default threads 2"
            << (omp_env ? std::string(", OMP_NUM_THREADS=") + omp_env
                        : std::string(", OMP_NUM_THREADS unset"))
            << "; override with --threads N)\n";
#else
  std::cout << "  openmp:          no (single-threaded build)\n";
#endif
  std::cout << "  cpu cores online: " << cores << "\n";
  if (ram_gib > 0) std::cout << "  ram total:       " << ram_gib << " GiB\n";
  std::string dir = model_dir();
  int local = 0;
  for (const std::string& d : {dir, std::string("models")}) {
    DIR* dp = opendir(d.c_str());
    if (!dp) continue;
    while (auto* e = readdir(dp)) {
      std::string n = e->d_name;
      if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf") ++local;
    }
    closedir(dp);
  }
  std::cout << "  model dir:       " << dir << " (" << local
            << " .gguf file(s) in model dir + ./models)\n"
            << "  registry models:";
  for (auto& m : model_registry()) {
    bool have = file_size(dir + "/" + m.file) == m.size ||
                file_size(std::string("models/") + m.file) == m.size;
    std::cout << " " << m.name << (have ? "[downloaded]" : "");
  }
  std::cout << "\n  try: fluxcore pull qwen2.5-0.5b && "
               "fluxcore bench qwen2.5-0.5b\n";
  return 0;
}

static double median_of(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    if ((unsigned char)c >= 0x20) out += c;
  }
  return out;
}

int main(int argc, char** argv) {
  if (argc >= 2 && (std::strcmp(argv[1], "--version") == 0 ||
                    std::strcmp(argv[1], "version") == 0)) {
    std::cout << "fluxcore " << kVersion << "\n";
    return 0;
  }
  if (argc >= 2 && (std::strcmp(argv[1], "--help") == 0 ||
                    std::strcmp(argv[1], "-h") == 0 ||
                    std::strcmp(argv[1], "help") == 0)) {
    usage();
    return 0;
  }
  if (argc >= 2 && std::strcmp(argv[1], "doctor") == 0) return cmd_doctor();
  if (argc >= 2 && std::strcmp(argv[1], "list") == 0) return cmd_list();
  if (argc >= 3 && std::strcmp(argv[1], "pull") == 0) return cmd_pull(argv[2]);
  if (argc < 3) { usage(); return argc < 2 ? 0 : 1; }
  std::string cmd = argv[1], path = resolve_model(argv[2]);

  if (cmd == "info") {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) { std::cerr << "error: " << err << "\n"; return 1; }
    std::cout << "GGUF v" << g.version() << "  arch="
              << g.meta_string("general.architecture")
              << "  name=" << g.meta_string("general.name") << "\n";
    std::cout << g.tensors().size() << " tensors, " << g.meta().size()
              << " metadata entries\n";
    {
      std::string a = g.meta_string("general.architecture");
      int64_t ne = g.meta_int(a + ".expert_count", 0);
      int64_t eff = g.meta_int(a + ".expert_feed_forward_length", 0);
      if (eff == 0) {
        const GgufTensor* ge = g.find("blk.0.ffn_gate_exps.weight");
        if (ge && ge->dims.size() == 3) eff = ge->dims[1];
      }
      if (ne > 0)
        std::cout << "MoE: " << ne << " experts/layer, top-"
                  << g.meta_int(a + ".expert_used_count", 0)
                  << ", expert_ff "
                  << eff
                  << " (experts computed zero-copy on the mmap; "
                     "--expert-cache-mb = residency hot-set budget, "
                     "--expert-strict = hard cap)\n";
    }
    for (auto& t : g.tensors()) {
      std::cout << "  " << t.name << " [";
      for (size_t i = 0; i < t.dims.size(); ++i)
        std::cout << (i ? ", " : "") << t.dims[i];
      std::cout << "] " << gguf_type_name(t.type) << "\n";
    }
    return 0;
  }

  if (cmd == "repack") {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) { std::cerr << "error: " << err << "\n"; return 1; }
    std::string a = g.meta_string("general.architecture");
    int n_layer = (int)g.meta_int(a + ".block_count", 0);
    int n_embd = (int)g.meta_int(a + ".embedding_length", 0);
    int n_expert = (int)g.meta_int(a + ".expert_count", 0);
    if (!n_layer || !n_expert) {
      std::cerr << "error: not an MoE model (no experts to repack)\n";
      return 1;
    }
    std::vector<RepackStoreInput> inputs;
    for (int li = 0; li < n_layer; ++li) {
      std::string p = "blk." + std::to_string(li) + ".";
      const GgufTensor* ge = g.find(p + "ffn_gate_exps.weight");
      const GgufTensor* ue = g.find(p + "ffn_up_exps.weight");
      const GgufTensor* de = g.find(p + "ffn_down_exps.weight");
      if (!ge || !ue || !de) {
        std::cerr << "error: " << p << "missing expert tensors\n";
        return 1;
      }
      int eff = (int)ge->dims[1];
      size_t gb = (size_t)ge->nbytes() / n_expert;
      size_t ub = (size_t)ue->nbytes() / n_expert;
      size_t db = (size_t)de->nbytes() / n_expert;
      for (int ex = 0; ex < n_expert; ++ex) {
        inputs.push_back({ge->type, g.tensor_data(*ge) + (size_t)ex * gb,
                          eff, n_embd});
        inputs.push_back({ue->type, g.tensor_data(*ue) + (size_t)ex * ub,
                          eff, n_embd});
        inputs.push_back({de->type, g.tensor_data(*de) + (size_t)ex * db,
                          n_embd, eff});
      }
    }
    RepackStore store;
    std::string store_path = RepackStore::sidecar_path(path);
    if (!store.build(store_path, path, inputs, err)) {
      std::cerr << "error: " << err << "\n";
      return 1;
    }
    auto ss = store.stats();
    std::cout << "wrote " << store_path << ": " << ss.file_bytes
              << " bytes (" << ss.file_bytes / 1073741824.0 << " GiB), "
              << ss.entries << " expert matrices, built in " << ss.build_s
              << " s\n";
    return 0;
  }

#ifdef _OPENMP
  // Small GEMVs + shared vCPUs: more threads than 2 hurt (measured).
  int threads = std::stoi(arg_val(argc, argv, "--threads", "0"));
  if (threads > 0) omp_set_num_threads(threads);
  else if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(2);
#endif
  Model model;
  std::string err;
  LoadOptions lopts;
  lopts.expert_cache_mb =
      std::stoi(arg_val(argc, argv, "--expert-cache-mb", "1024"));
  lopts.prefetch_k = std::stoi(arg_val(argc, argv, "--prefetch", "0"));
  lopts.expert_strict = arg_flag(argc, argv, "--expert-strict");
  lopts.repack = !arg_flag(argc, argv, "--no-repack");
  lopts.fused = !arg_flag(argc, argv, "--no-fused");
  lopts.grouped_gemm = !arg_flag(argc, argv, "--no-grouped-gemm");
  lopts.repack_experts_mb =
      std::stoi(arg_val(argc, argv, "--repack-experts-mb", "0"));
  lopts.repack_store = !arg_flag(argc, argv, "--no-repack-store");
  lopts.repack_store_force = arg_flag(argc, argv, "--repack-store-force");
  auto t0 = std::chrono::steady_clock::now();
  if (!model.load(path, err, lopts)) { std::cerr << "error: " << err << "\n"; return 1; }
  double load_s = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  const auto& c = model.config();
  std::cerr << "loaded " << model.name() << " (" << c.arch << ", " << c.n_layer
            << " layers, hidden " << c.n_embd << ", vocab " << c.n_vocab;
  if (c.is_moe())
    std::cerr << ", MoE " << c.n_expert << " experts top-" << c.n_expert_used
              << " expert_ff " << c.expert_ff << ", residency ~"
              << model.expert_cache_slots() << " hot experts";
  std::cerr << ", kernel " << kernel_name(best_kernel()) << ") in " << load_s
            << " s\n";

  // Optional draft model for speculative decoding.
  Model draft_model;
  bool have_draft = false;
  std::string draft_path = arg_val(argc, argv, "--draft", "");
  if (!draft_path.empty()) {
    draft_path = resolve_model(draft_path);
    std::string derr;
    if (!draft_model.load(draft_path, derr, lopts)) {
      std::cerr << "error: draft model: " << derr << "\n";
      return 1;
    }
    if (!model.check_draft(draft_model, derr)) {
      std::cerr << "error: " << derr << "\n";
      return 1;
    }
    have_draft = true;
    std::cerr << "draft model " << draft_model.name() << " ("
              << draft_model.config().arch << ") loaded\n";
  }
  bool speculative = arg_flag(argc, argv, "--speculative") || have_draft;
  int draft_len = std::stoi(arg_val(argc, argv, "--draft-len", "4"));

  if (cmd == "bench") {
    // One-command, reproducible prefill/decode benchmark, built into
    // the shipped binary (the source-only fluxcore-bench microbench
    // is not in the prebuilt tarballs). Fixed default prompt, greedy
    // decoding, one warmup run excluded (page-in / repack), then
    // --repeats measured runs; median is the headline number.
    int repeats = std::stoi(arg_val(argc, argv, "--repeats", "3"));
    int max_tokens = std::stoi(arg_val(argc, argv, "--max-tokens", "64"));
    if (repeats < 1 || repeats > 100 || max_tokens < 1) {
      std::cerr << "error: --repeats must be 1..100 and --max-tokens >= 1\n";
      return 1;
    }
    std::string prompt = arg_val(argc, argv, "-p", "");
    if (prompt.empty()) prompt = arg_val(argc, argv, "--prompt", "");
    if (prompt.empty())
      prompt = "Write a short paragraph about the history of the steam engine.";
    bool json = arg_flag(argc, argv, "--json");
    bool raw = arg_flag(argc, argv, "--raw");
    std::string full = raw ? prompt
                           : build_chat_prompt(c.arch, {{"user", prompt}});
    auto ids = model.tokenizer().encode(full);
    GenParams p;
    p.max_tokens = max_tokens;
    p.temperature = 0;  // greedy: identical work every repeat
    p.batched_prefill = !arg_flag(argc, argv, "--no-batch-prefill");
    for (const char* stop :
         {"<|im_end|>", "<|eot_id|>", "<|eot|>", "<|end_of_text|>"}) {
      auto sids = model.tokenizer().encode(stop, false);
      if (sids.size() == 1) p.stop_ids.push_back(sids[0]);
    }
    int threads_eff = 1;
#ifdef _OPENMP
    threads_eff = omp_get_max_threads();
#endif
    GenParams warm = p;
    warm.max_tokens = std::min(8, max_tokens);
    model.generate(ids, warm, nullptr);  // warmup, excluded
    std::vector<double> pre, dec;
    std::vector<int> gen;
    for (int i = 0; i < repeats; ++i) {
      GenResult r = model.generate(ids, p, nullptr);
      pre.push_back(r.prefill_s > 0 ? (double)ids.size() / r.prefill_s : 0);
      dec.push_back(r.decode_s > 0
                        ? (double)r.output_ids.size() / r.decode_s
                        : 0);
      gen.push_back((int)r.output_ids.size());
    }
    double pre_med = median_of(pre), dec_med = median_of(dec);
    auto mm = [](const std::vector<double>& v) {
      return std::pair<double, double>(
          *std::min_element(v.begin(), v.end()),
          *std::max_element(v.begin(), v.end()));
    };
    auto pre_mm = mm(pre), dec_mm = mm(dec);
    long long fsize = file_size(path);
    if (json) {
      std::cout << "{\"fluxcore_version\":\"" << kVersion
                << "\",\"model\":\"" << json_escape(model.name())
                << "\",\"model_file\":\"" << json_escape(path)
                << "\",\"arch\":\"" << json_escape(c.arch)
                << "\",\"kernel\":\"" << kernel_name(best_kernel())
                << "\",\"threads\":" << threads_eff
                << ",\"prompt_tokens\":" << ids.size()
                << ",\"max_tokens\":" << max_tokens
                << ",\"repeats\":" << repeats
                << ",\"warmup_runs\":1"
                << ",\"load_s\":" << load_s
                << ",\"prefill_tok_s_median\":" << pre_med
                << ",\"decode_tok_s_median\":" << dec_med
                << ",\"prefill_tok_s_min\":" << pre_mm.first
                << ",\"prefill_tok_s_max\":" << pre_mm.second
                << ",\"decode_tok_s_min\":" << dec_mm.first
                << ",\"decode_tok_s_max\":" << dec_mm.second
                << ",\"generated_tokens\":[";
      for (size_t i = 0; i < gen.size(); ++i)
        std::cout << (i ? "," : "") << gen[i];
      std::cout << "]}\n";
      return 0;
    }
    std::cout << "fluxcore bench " << kVersion << " — " << model.name()
              << " (" << c.arch << ", kernel " << kernel_name(best_kernel())
              << ", threads " << threads_eff << ")\n"
              << "model file: " << path;
    if (fsize > 0) std::cout << " (" << fsize / 1073741824.0 << " GiB)";
    std::cout << ", load " << load_s << " s (excluded below)\n"
              << "prompt: " << ids.size() << " tok ("
              << (raw ? "raw" : "chat template") << "), decode up to "
              << max_tokens << " tok, greedy, 1 warmup + " << repeats
              << " repeats\n";
    for (int i = 0; i < repeats; ++i)
      std::cout << "  run " << (i + 1) << ": prefill " << pre[i]
                << " tok/s, decode " << dec[i] << " tok/s (" << gen[i]
                << " tok generated)\n";
    std::cout << "median: prefill " << pre_med << " tok/s ("
              << pre_mm.first << "-" << pre_mm.second << "), decode "
              << dec_med << " tok/s (" << dec_mm.first << "-"
              << dec_mm.second << ")\n";
    if (gen[0] < max_tokens)
      std::cout << "note: generation stopped at " << gen[0]
                << " tok (EOS/stop token) before --max-tokens "
                << max_tokens << "\n";
    std::cout << "note: warm page cache after warmup; the first run "
                 "after pull can be disk-bound. Compare engines on the "
                 "same model file, threads and token counts "
                 "(bench/compare.sh).\n";
    return 0;
  }
  if (cmd == "serve") {
    std::string host = arg_val(argc, argv, "--host", "127.0.0.1");
    int port = std::stoi(arg_val(argc, argv, "--port", "8080"));
    ServeOptions sopts;
    sopts.speculative = speculative;
    sopts.spec_draft_len = draft_len;
    sopts.spec_ngram = std::stoi(arg_val(argc, argv, "--spec-ngram", "3"));
    sopts.draft_model = have_draft ? &draft_model : nullptr;
    if (!serve(model, host, port, err, sopts)) {
      std::cerr << "error: " << err << "\n";
      return 1;
    }
    return 0;
  }
  if (cmd == "run") {
    std::string prompt = arg_val(argc, argv, "-p", "");
    if (prompt.empty()) prompt = arg_val(argc, argv, "--prompt", "");
    if (prompt.empty()) { std::cerr << "error: -p prompt required\n"; return 1; }
    GenParams p;
    p.max_tokens = std::stoi(arg_val(argc, argv, "--max-tokens", "256"));
    p.temperature = std::stof(arg_val(argc, argv, "--temp", "0.7"));
    p.top_p = std::stof(arg_val(argc, argv, "--top-p", "0.9"));
    p.top_k = std::stoi(arg_val(argc, argv, "--top-k", "0"));
    p.seed = std::stoull(arg_val(argc, argv, "--seed", "42"));
    p.batched_prefill = !arg_flag(argc, argv, "--no-batch-prefill");
    p.speculative = speculative;
    p.spec_draft_len = draft_len;
    p.spec_ngram = std::stoi(arg_val(argc, argv, "--spec-ngram", "3"));
    p.draft_model = have_draft ? &draft_model : nullptr;
    std::string full = arg_flag(argc, argv, "--raw")
                           ? prompt
                           : build_chat_prompt(c.arch, {{"user", prompt}});
    auto ids = model.tokenizer().encode(full);
    if (std::getenv("FLUXCORE_DEBUG_TOKENS")) {
      std::cerr << "[tokens]";
      for (int id : ids) std::cerr << " " << id;
      std::cerr << "\n";
    }
    for (const char* stop : {"<|im_end|>", "<|eot_id|>", "<|eot|>", "<|end_of_text|>"}) {
      auto ids = model.tokenizer().encode(stop, false);
      if (ids.size() == 1) p.stop_ids.push_back(ids[0]);
    }
    std::string pending;  // hold back incomplete UTF-8 tails (byte BPE)
    GenResult r = model.generate(ids, p, [&](int tok) {
      pending += model.tokenizer().decode_one(tok);
      size_t n = pending.size(), cut = n;
      for (size_t i = 1; i <= 3 && i <= n; ++i) {
        unsigned char ch = pending[n - i];
        if ((ch & 0x80) == 0) break;
        if ((ch & 0xC0) == 0xC0) {
          int need = (ch & 0xE0) == 0xC0 ? 2 : (ch & 0xF0) == 0xE0 ? 3 : 4;
          if ((int)i < need) cut = n - i;
          break;
        }
      }
      std::fwrite(pending.data(), 1, cut, stdout);
      std::fflush(stdout);
      pending.erase(0, cut);
      return true;
    });
    std::fwrite(pending.data(), 1, pending.size(), stdout);
    std::cout << "\n";
    double pre_tps = r.prefill_s > 0 ? r.prompt_ids.size() / r.prefill_s : 0;
    double dec_tps = r.decode_s > 0 ? r.output_ids.size() / r.decode_s : 0;
    if (r.spec_rounds > 0)
      std::cerr << "[fluxcore] speculative: " << r.spec_rounds << " rounds, "
                << r.spec_accepted << "/" << r.spec_drafted
                << " draft tokens accepted ("
                << (r.spec_drafted ? 100.0 * r.spec_accepted / r.spec_drafted : 0)
                << "%), " << (double)r.output_ids.size() / r.spec_rounds
                << " tok/round\n";
    std::cerr << "[fluxcore] prompt " << r.prompt_ids.size() << " tok, prefill "
              << pre_tps << " tok/s; generated " << r.output_ids.size()
              << " tok, decode " << dec_tps << " tok/s\n";
    if (!c.is_moe()) {
      auto rp = model.repack_stats();
      if (rp.resident_bytes)
        std::cerr << "[fluxcore] compact repack resident "
                  << rp.resident_bytes / 1048576.0 << " MiB in "
                  << rp.resident_s << " s\n";
    }
    if (c.is_moe()) {
      CacheStats st = model.expert_stats();
      std::cerr << "[fluxcore] experts: " << st.demand_accesses
                << " accesses, hot-set hit " << st.hit_rate() * 100
                << "%, demand-miss "
                << st.demand_bytes / 1048576.0 << " MiB read, prefetch "
                << st.prefetch_bytes / 1048576.0 << " MiB ("
                << st.prefetch_useful << "/" << st.prefetch_issued
                << " useful), evictions " << st.evictions << "\n";
      auto rp = model.repack_stats();
      if (rp.resident_bytes || rp.expert_hits || rp.expert_misses)
        std::cerr << "[fluxcore] repack: resident "
                  << rp.resident_bytes / 1048576.0 << " MiB in "
                  << rp.resident_s << " s; expert cache hits "
                  << rp.expert_hits << " misses " << rp.expert_misses
                  << " (" << rp.expert_bytes / 1048576.0
                  << " MiB, repack " << rp.expert_repack_s << " s)\n";
    }
    return 0;
  }
  usage();
  return 1;
}
