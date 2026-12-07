# Inkling2-OS scheduler optimization (2026-11-30)

## Overview
Reduced redundant work in `inkling2-agent::scheduler::TaskScheduler` and added behaviour tests.

## Changes
- Removed the separate `seen_ids: HashSet<String>`. The task map retains every record for audit and
  is never pruned, so the map key is already the deduplication set. `submit` now uses one `entry()`
  lookup and one `id` clone instead of two hash insertions and three clones.
- Cached the sorted key order (`order_cache` + `order_dirty`) so repeated `list()` calls do not
  re-sort the registry. `submit` invalidates the cache; status changes do not affect ordering.
- `neon_api` now locks the scheduler mutably for the status endpoint to match the `list(&mut self)`
  signature.
- Added `crates/inkling2-agent/examples/scheduler_bench.rs` and three unit tests covering dedupe
  after cancellation, sorted listing after mutation, and global stop/resume.

## Verification
- `cargo test -p inkling2-agent`: 6 passed, 0 failed.
- Full workspace `cargo test`: 21 passed, 0 failed, 1 ignored.
- Microbenchmark (`cargo run -p inkling2-agent --release --example scheduler_bench`) was taken before
  and after the change, but the workstation CPU stayed near 98-99% under unrelated Hermes services,
  so timing differences are not treated as reliable evidence of speedup. The structural reduction in
  hashes/clones and the passing behaviour tests are the claims made here.
- `cargo clippy` could not run in this shell (`cargo.exe requires -Zscript`); recorded as unverified.

## Residual risks
- `list()` now takes `&mut self`, an API change for callers; the only in-repo caller was updated.
- No Linux appliance boot test was possible on this Windows host.

## Controlled A/B re-run (18:37, CPU 37-44%)
Three runs per variant with the same release example: before submit median 125.39 ms / list 15.79 ms; after submit median 141.18 ms / list 16.97 ms. The differences are not stable enough to claim a timing improvement; the structural reduction of two clones and one HashSet per submit remains, and all six unit tests pass. No speedup claim is made for Inkling2-OS from this benchmark.
