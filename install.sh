#!/bin/sh
# fluxcore installer — CPU-first LLM inference, one binary, no runtime deps.
#
#   curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh -s -- --uninstall
#
# What it does:
#   1. Detects OS/arch and CPU features (AVX-512 VNNI / AVX2 / NEON).
#   2. Downloads the prebuilt tarball from GitHub Releases
#      (fluxcore-<linux|macos>-<x86_64|arm64>.tar.gz).
#   3. If that fails (no release yet, unsupported platform, binary will not
#      run on this machine), falls back to building from source with CMake.
#   4. Installs to ${FLUXCORE_INSTALL_DIR:-~/.local/bin}/fluxcore.
#
# Environment variables:
#   FLUXCORE_VERSION       Release to install, e.g. v0.1.0 or 0.1.0
#                          (default: latest).
#   FLUXCORE_INSTALL_DIR   Install directory (default: ~/.local/bin).
#   FLUXCORE_TARBALL_URL   Override the tarball source: an http(s):// or
#                          file:// URL, or a local path. When set, a failed
#                          download/extract/run is a hard error (no silent
#                          source-build fallback).
#   FLUXCORE_TARBALL       Alias for FLUXCORE_TARBALL_URL.
#   FLUXCORE_SRC           Local source tree to build from instead of
#                          cloning (must contain CMakeLists.txt).
#   FLUXCORE_FROM_SOURCE   Set to 1 to skip the prebuilt download.
#   FLUXCORE_NATIVE        Source builds only: 1 (default) builds with
#                          -march=native for this machine, 0 for a generic
#                          baseline. Kernel TUs always carry their own ISA
#                          flags and are picked by runtime CPUID dispatch.
#   FLUXCORE_SHA256        Expected SHA-256 of the tarball; verified when set.
#   FLUXCORE_UNINSTALL     Set to 1 to remove the installed binary
#                          (same as --uninstall).
#
# POSIX sh only; needs curl or wget (or neither for a local tarball), tar,
# and — only for the source fallback — git (optional) and CMake + a C++17
# compiler.

set -eu

REPO="lxy86/fluxcore"
INSTALL_DIR="${FLUXCORE_INSTALL_DIR:-${HOME:-}/.local/bin}"
VERSION="${FLUXCORE_VERSION:-latest}"
TARBALL_OVERRIDE="${FLUXCORE_TARBALL_URL:-${FLUXCORE_TARBALL:-}}"
UNINSTALL="${FLUXCORE_UNINSTALL:-0}"

log() { printf '%s\n' "fluxcore install: $*"; }
warn() { printf '%s\n' "fluxcore install: warning: $*" >&2; }
die() { printf '%s\n' "fluxcore install: error: $*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: install.sh [--uninstall] [--help]

  (no args)      Install fluxcore to ${FLUXCORE_INSTALL_DIR:-~/.local/bin}
  --uninstall    Remove the installed fluxcore binary
  --help         Show this help

Via curl:  curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh
Uninstall: curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh -s -- --uninstall

Environment: FLUXCORE_VERSION, FLUXCORE_INSTALL_DIR, FLUXCORE_TARBALL_URL,
FLUXCORE_SRC, FLUXCORE_FROM_SOURCE, FLUXCORE_NATIVE, FLUXCORE_SHA256,
FLUXCORE_UNINSTALL. See the header of this script for details.
EOF
}

for arg in "$@"; do
  case "$arg" in
    --uninstall) UNINSTALL=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $arg (try --help)" ;;
  esac
done

[ -n "$INSTALL_DIR" ] && [ "$INSTALL_DIR" != "/.local/bin" ] \
  || die "HOME is not set; set FLUXCORE_INSTALL_DIR explicitly"
BIN="$INSTALL_DIR/fluxcore"

# ---------------------------------------------------------------- uninstall
if [ "$UNINSTALL" = "1" ]; then
  removed=0
  if [ -e "$BIN" ]; then rm -f "$BIN"; log "removed $BIN"; removed=1; fi
  # Bundled OpenMP runtime shipped next to the macOS binary, if any.
  if [ -e "$INSTALL_DIR/libomp.dylib" ]; then
    rm -f "$INSTALL_DIR/libomp.dylib"; log "removed $INSTALL_DIR/libomp.dylib"
    removed=1
  fi
  [ "$removed" = "1" ] || log "nothing to remove: $BIN does not exist"
  log "models and config (if any) were left untouched"
  exit 0
fi

# ------------------------------------------------------------- detect platform
os_raw="$(uname -s)"
case "$os_raw" in
  Linux)  OS="linux" ;;
  Darwin) OS="macos" ;;  # tarball token; uname says Darwin
  *) die "unsupported OS: $os_raw (prebuilt binaries exist for Linux and macOS; build from source: https://github.com/$REPO)" ;;
esac

arch_raw="$(uname -m)"
case "$arch_raw" in
  x86_64|amd64)  ARCH="x86_64" ;;
  arm64|aarch64) ARCH="arm64" ;;
  *) die "unsupported architecture: $arch_raw (prebuilt binaries exist for x86_64 and arm64)" ;;
esac

# CPU features, for the report and to tell the user which kernel will run.
cpu_report() {
  if [ "$OS" = "linux" ]; then
    flags=""
    if [ -r /proc/cpuinfo ]; then
      flags="$(grep -m1 -E '^(flags|Features)' /proc/cpuinfo 2>/dev/null || true)"
    fi
    if [ "$ARCH" = "x86_64" ]; then
      vnni=no; avx2=no
      case " $flags " in *" avx512_vnni "*) vnni=yes ;; esac
      case " $flags " in *" avx2 "*) avx2=yes ;; esac
      if [ "$vnni" = yes ]; then kernel="avx512-vnni"
      elif [ "$avx2" = yes ]; then kernel="avx2"
      else kernel="scalar"; fi
      log "CPU: AVX-512 VNNI=$vnni AVX2=$avx2 -> kernel: $kernel"
    else
      neon=no; dotprod=no; i8mm=no
      case " $flags " in *" asimd "*) neon=yes ;; esac
      case " $flags " in *" asimddp "*) dotprod=yes ;; esac
      case " $flags " in *" i8mm "*) i8mm=yes ;; esac
      if [ "$dotprod" = yes ]; then kernel="neon-dotprod"; else kernel="scalar"; fi
      log "CPU: NEON=$neon DotProd=$dotprod I8MM=$i8mm -> kernel: $kernel"
    fi
  else
    brand="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    if [ "$ARCH" = "x86_64" ]; then
      feats="$(sysctl -n machdep.cpu.features 2>/dev/null || true) $(sysctl -n machdep.cpu.leaf7_features 2>/dev/null || true)"
      vnni=no; avx2=no
      case " $feats " in *" AVX512VNNI "*) vnni=yes ;; esac
      case " $feats " in *" AVX2 "*) avx2=yes ;; esac
      if [ "$vnni" = yes ]; then kernel="avx512-vnni"
      elif [ "$avx2" = yes ]; then kernel="avx2"
      else kernel="scalar"; fi
      log "CPU: ${brand:-unknown} AVX-512 VNNI=$vnni AVX2=$avx2 -> kernel: $kernel"
    else
      dotprod="$(sysctl -n hw.optional.arm.FEAT_DotProd 2>/dev/null || echo 1)"
      i8mm="$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)"
      if [ "$dotprod" = "1" ]; then kernel="neon-dotprod"; else kernel="scalar"; fi
      log "CPU: ${brand:-Apple Silicon} DotProd=$dotprod I8MM=$i8mm -> kernel: $kernel"
    fi
  fi
}

log "platform: $OS/$ARCH"
cpu_report

# ------------------------------------------------------------------ helpers
WORK="$(mktemp -d "${TMPDIR:-/tmp}/fluxcore-install.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT INT TERM

# download <url-or-path> <dest>
download() {
  _src="$1"; _dest="$2"
  case "$_src" in
    file://*)
      _path="${_src#file://}"
      # file:///abs/path -> /abs/path ; file://relative -> relative
      cp "$_path" "$_dest" ;;
    http://*|https://*)
      if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 -o "$_dest" "$_src"
      elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$_dest" "$_src"
      else
        warn "neither curl nor wget found"
        return 1
      fi ;;
    *)
      # Plain local path.
      cp "$_src" "$_dest" ;;
  esac
}

verify_sha256() {
  [ -n "${FLUXCORE_SHA256:-}" ] || return 0
  _file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    _actual="$(sha256sum "$_file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    _actual="$(shasum -a 256 "$_file" | awk '{print $1}')"
  else
    warn "FLUXCORE_SHA256 set but no sha256sum/shasum available; skipping check"
    return 0
  fi
  [ "$_actual" = "$FLUXCORE_SHA256" ] \
    || die "SHA-256 mismatch for $_file: got $_actual, expected $FLUXCORE_SHA256"
  log "SHA-256 verified"
}

# A binary is usable if `--version` (newer builds) or a bare invocation
# (usage text, exit 0) succeeds. Guards against e.g. a prebuilt binary
# needing a newer glibc than this machine has.
binary_runs() {
  "$1" --version >/dev/null 2>&1 && return 0
  "$1" >/dev/null 2>&1 && return 0
  return 1
}

print_version() {
  _out=""
  if _out="$("$BIN" --version 2>/dev/null)" && [ -n "$_out" ]; then
    printf '%s\n' "$_out" | sed -n '1p'
  elif _out="$("$BIN" 2>/dev/null)" && [ -n "$_out" ]; then
    # Older builds have no --version; first usage line identifies the binary.
    printf '%s\n' "$_out" | sed -n '1p'
  else
    warn "installed binary did not run; try a source build: FLUXCORE_FROM_SOURCE=1"
  fi
}

# install_binary <path-to-fluxcore> [dir-containing-optional-libomp.dylib]
install_binary() {
  _src="$1"; _srcdir="${2:-}"
  mkdir -p "$INSTALL_DIR"
  _tmp="$INSTALL_DIR/.fluxcore.tmp.$$"
  cp "$_src" "$_tmp"
  chmod 0755 "$_tmp"
  mv -f "$_tmp" "$BIN"
  if [ -n "$_srcdir" ] && [ -f "$_srcdir/libomp.dylib" ]; then
    cp "$_srcdir/libomp.dylib" "$INSTALL_DIR/libomp.dylib"
    chmod 0755 "$INSTALL_DIR/libomp.dylib"
    log "installed bundled OpenMP runtime: $INSTALL_DIR/libomp.dylib"
  fi
  log "installed $BIN"
}

# ------------------------------------------------------------- prebuilt path
# Returns 0 on success, 1 if the caller should fall back to a source build.
try_prebuilt() {
  if [ -n "$TARBALL_OVERRIDE" ]; then
    url="$TARBALL_OVERRIDE"
    strict=1
  else
    strict=0
    asset="fluxcore-$OS-$ARCH.tar.gz"
    case "$VERSION" in
      latest)
        url="https://github.com/$REPO/releases/latest/download/$asset" ;;
      v*)
        url="https://github.com/$REPO/releases/download/$VERSION/$asset" ;;
      *)
        url="https://github.com/$REPO/releases/download/v$VERSION/$asset" ;;
    esac
  fi

  log "downloading $url"
  tarball="$WORK/fluxcore.tar.gz"
  if ! download "$url" "$tarball"; then
    [ "$strict" = "1" ] && die "download failed: $url"
    warn "prebuilt download failed (no release for $OS/$ARCH yet, or offline)"
    return 1
  fi
  verify_sha256 "$tarball"

  extract="$WORK/extract"
  mkdir -p "$extract"
  if ! tar -xzf "$tarball" -C "$extract"; then
    [ "$strict" = "1" ] && die "could not extract tarball: $url"
    warn "could not extract downloaded tarball"
    return 1
  fi

  found=""
  if [ -f "$extract/fluxcore" ]; then
    found="$extract/fluxcore"
  else
    found="$(find "$extract" -type f -name fluxcore 2>/dev/null | sed -n '1p')"
  fi
  if [ -z "$found" ]; then
    [ "$strict" = "1" ] && die "tarball contains no fluxcore binary: $url"
    warn "tarball contains no fluxcore binary"
    return 1
  fi
  chmod 0755 "$found" 2>/dev/null || true

  if ! binary_runs "$found"; then
    [ "$strict" = "1" ] && die "binary from $url does not run on this machine"
    warn "prebuilt binary does not run on this machine (glibc too old?)"
    return 1
  fi

  install_binary "$found" "$(dirname "$found")"
  return 0
}

# --------------------------------------------------------------- source path
build_from_source() {
  command -v cmake >/dev/null 2>&1 \
    || die "source build needs CMake (https://cmake.org) and a C++17 compiler; install them and re-run"
  if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1 \
     && ! command -v clang++ >/dev/null 2>&1; then
    die "source build needs a C++17 compiler (g++ or clang++); install one and re-run"
  fi

  if [ -n "${FLUXCORE_SRC:-}" ]; then
    src="$FLUXCORE_SRC"
    [ -f "$src/CMakeLists.txt" ] \
      || die "FLUXCORE_SRC=$src does not contain CMakeLists.txt"
    log "building from local source: $src"
  else
    src="$WORK/src"
    if command -v git >/dev/null 2>&1; then
      log "cloning https://github.com/$REPO.git"
      if [ "$VERSION" = "latest" ]; then
        git clone --depth 1 "https://github.com/$REPO.git" "$src" \
          || die "git clone failed"
      else
        case "$VERSION" in v*) tag="$VERSION" ;; *) tag="v$VERSION" ;; esac
        git clone --depth 1 --branch "$tag" "https://github.com/$REPO.git" "$src" \
          || die "git clone of $tag failed"
      fi
    else
      log "git not found; downloading source tarball"
      if [ "$VERSION" = "latest" ]; then
        surl="https://github.com/$REPO/archive/refs/heads/main.tar.gz"
      else
        case "$VERSION" in v*) tag="$VERSION" ;; *) tag="v$VERSION" ;; esac
        surl="https://github.com/$REPO/archive/refs/tags/$tag.tar.gz"
      fi
      download "$surl" "$WORK/source.tar.gz" || die "source download failed: $surl"
      mkdir -p "$WORK/source-extract"
      tar -xzf "$WORK/source.tar.gz" -C "$WORK/source-extract" \
        || die "could not extract source tarball"
      src="$(find "$WORK/source-extract" -maxdepth 2 -name CMakeLists.txt 2>/dev/null | sed -n '1p')"
      [ -n "$src" ] || die "source tarball contains no CMakeLists.txt"
      src="$(dirname "$src")"
    fi
  fi

  native="ON"
  case "${FLUXCORE_NATIVE:-1}" in 0|OFF|off|false) native="OFF" ;; esac
  jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)"
  build="$WORK/build"
  log "configuring (Release, FLUXCORE_NATIVE=$native, FLUXCORE_STATIC=ON)"
  cmake -S "$src" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DFLUXCORE_NATIVE="$native" \
    -DFLUXCORE_STATIC=ON \
    || die "cmake configure failed"
  log "building fluxcore-cli with $jobs jobs"
  cmake --build "$build" --target fluxcore-cli -j "$jobs" \
    || die "build failed"
  [ -f "$build/fluxcore" ] || die "build produced no fluxcore binary"
  binary_runs "$build/fluxcore" \
    || die "freshly built binary does not run; please report this"
  install_binary "$build/fluxcore" "$build"
}

# ---------------------------------------------------------------------- main
if [ "${FLUXCORE_FROM_SOURCE:-0}" = "1" ]; then
  log "FLUXCORE_FROM_SOURCE=1: skipping prebuilt download"
  build_from_source
elif ! try_prebuilt; then
  log "falling back to building from source"
  build_from_source
fi

print_version

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    log "note: $INSTALL_DIR is not on your PATH; add it with:"
    printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
    log "(append that line to ~/.bashrc or ~/.zshrc to make it permanent)"
    ;;
esac

cat <<'EOF'

Quick start:
  fluxcore pull qwen2.5-0.5b && fluxcore run qwen2.5-0.5b -p "Hello, fluxcore!"
EOF
