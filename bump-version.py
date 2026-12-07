from pathlib import Path

os_root = Path("H:/Strata/inkling2-os")
cu_root = Path("H:/Strata/inkling2-cuda-engine")

# Version bump across build inputs and scripts.
for path, old, new in [
    (os_root / "Cargo.toml", 'version = "1.5.3"', 'version = "1.5.4"'),
    (os_root / "scripts/package-windows-console.ps1", "v1.5.3", "v1.5.4"),
    (os_root / "os-image/build-iso.ps1", "v1.5.3", "v1.5.4"),
    (os_root / "scripts/qualify-native-pair.ps1", "v1.5.3", "v1.5.4"),
    (cu_root / "CMakeLists.txt", "VERSION 1.5.3", "VERSION 1.5.4"),
]:
    text = path.read_text(encoding="utf8")
    if old not in text:
        raise SystemExit(f"missing {old!r} in {path}")
    path.write_text(text.replace(old, new), encoding="utf8")

# OS README: version, links and a new performance section.
p = os_root / "README.md"
t = p.read_text(encoding="utf8")
t = t.replace("# Inkling2 Desktop 1.5.3", "# Inkling2 Desktop 1.5.4", 1)
t = t.replace("releases/tag/v1.5.3", "releases/tag/v1.5.4")
t = t.replace("Both binaries should report `1.5.3`.", "Both binaries should report `1.5.4`.", 1)
t = t.replace("-Tag v1.5.3", "-Tag v1.5.4", 1)
anchor = "## One conversation across the browser and Strata"
section = """## Performance in 1.5.4

The task scheduler now uses the task map itself as the deduplication set instead of a second hash
set, and caches its sorted order between reads. Its three new unit tests cover deduplication after
cancellation, ordering after mutation and global stop/resume; the whole workspace test suite passes.
Microbenchmark timing on the build PC was inconclusive under background load, so no speedup is
claimed for the scheduler from timing alone.

The paired CUDA engine widens its sm_86 shared-memory padding. On an RTX 3080 companion with
M=N=1024, K=2048, the promoted FP16 Tensor Core GEMM rose from 73,662 to 109,056 GFLOP/s (+48%)
with identical maximum absolute error (0.013450). All CUDA 13.5 sm_120a tests and the Ampere GEMM
accuracy test pass. [Engine notes](https://github.com/zapabob/inkling2-cuda-engine/blob/v1.5.4/README.md#performance-in-154)

"""
if anchor not in t:
    raise SystemExit("README anchor missing")
t = t.replace(anchor, section + anchor, 1)
p.write_text(t, encoding="utf8")

# CUDA README: version, links and a matching performance section.
p = cu_root / "README.md"
t = p.read_text(encoding="utf8")
t = t.replace("# Inkling2 CUDA Engine 1.5.3", "# Inkling2 CUDA Engine 1.5.4", 1)
t = t.replace("releases/tag/v1.5.3", "releases/tag/v1.5.4")
t = t.replace("releases/tag/v1.5.2", "releases/tag/v1.5.4")
t = t.replace("`--version` prints `1.5.3`", "`--version` prints `1.5.4`", 1)
anchor = "## What changed"
if anchor not in t:
    # find a suitable early heading
    anchor = next(line for line in t.splitlines() if line.startswith("## "))
section = """## Performance in 1.5.4

The sm_86 promoted FP16 Tensor Core GEMM now uses 16 half words of shared-memory padding rather
than 8. On an RTX 3080 companion (M=N=1024, K=2048) the measured rate rose from 73,662 to
109,056 GFLOP/s (+48%) with the same maximum absolute error (0.013450). The change keeps the
accumulation order and model numerics unchanged. All sm_120a CUDA tests and the Ampere GEMM accuracy
test pass; the sm_120a Tensor Core benchmark remains finite.

"""
t = t.replace(anchor, section + anchor, 1)
p.write_text(t, encoding="utf8")

# Changelog / release notes.
p = os_root / "CHANGELOG.md"
t = p.read_text(encoding="utf8")
t = "## 1.5.4 - scheduler and paired engine performance\r\n\r\n- Remove the redundant scheduler dedupe set and cache sorted task order.\r\n- Pair with CUDA engine 1.5.4, whose sm_86 GEMM padding raises measured throughput by 48%.\r\n\r\n" + t
p.write_text(t, encoding="utf8")

p = os_root / "RELEASE_NOTES.md"
t = p.read_text(encoding="utf8")
t = "## 1.5.4 - scheduler and paired engine performance\r\n\r\nThis release pairs console 1.5.4 with CUDA engine 1.5.4. The scheduler removes a redundant hash set and caches sorted order; the engine widens sm_86 GEMM shared-memory padding for a measured 48% throughput gain with unchanged numerics. All workspace tests and the CUDA test suite pass.\r\n\r\n" + t
p.write_text(t, encoding="utf8")

print("version bumped to 1.5.4 and READMEs rewritten")
