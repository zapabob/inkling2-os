## 1.5.5 - native reasoning and VRAM release

- Accept all SC117 `reasoning_effort` levels and separate `reasoning_content` from the visible reply.
- Show the thinking block in the console and add `high` to the reasoning selector.
- Make `/v1/engine/unload` idempotent, add an idle unload watchdog and clear resident VRAM before `bench-tc`.
- Attach the Windows engine child to a Job Object with `KILL_ON_JOB_CLOSE` and shut it down gracefully.
- Merge the 1.5.4 scheduler and paired-engine work.

## 1.5.4 - scheduler and paired engine performance

- Remove the redundant scheduler dedupe set and cache sorted task order.
- Pair with CUDA engine 1.5.4, whose sm_86 GEMM padding raises measured throughput by 48%.

# Changelog

## 1.5.3 — conversation sharing

The bridge keeps one bounded local history for the browser console and Strata. Chat turns are stored under a thread key derived from the model and the first user message, or from an explicit `conversation_id` when a client sends one. The console can list, open and delete threads. An opt-in checkbox writes the latest user text to Memory45 only after a successful reply. See `docs/CONVERSATION_SHARING.md`.

## 1.5.2 for Windows

Sign-in starts an idle loopback bridge for Strata. The desktop remains on the desktop and Start menu shortcuts. The Windows launcher activates an external USB scratch location only when explicitly requested.

## 1.5.1 for Windows

The resident launcher accepts a startup context through `INKLING2_PRELOAD_CONTEXT`. Long native replies receive a decode budget and desktop keepalive. Windows SBOM entries for workspace crates use stable package references.

CHiPS can reuse the previous prompt prefix in a resident desktop session. The median of three matching short requests fell from 47.80 s to 3.13 s on an RTX 5060 Ti and RTX 3080. Windows launches background GPU probes and inference workers without opening helper consoles. Pair with CUDA engine 1.5.1.

## 1.5.0 for Windows

Pair with CUDA engine 1.5.0 for first-use CHiPS expert loading and optional RTX 3080 vocabulary projection. The installed 131K desktop reached ready in 22.42 s and returned the first correct answer in 82.25 s on the measured two-GPU host.

## 1.4.0 for Windows

Discover and preload 16 KiB SQv2 CHiPS alongside classic SC117 models. The Windows resident profile places routed weights across GPU and host memory and uses CUDA projection graphs and compensated BF16 Tensor Core kernels. Pair with engine 1.4.0.

## 1.3.0 for Windows

Add NEON perception, voice, typed inspection tasks, persistent neural memory and learning status. Pair with the 1.3.0 CUDA engine for native resident LoRA management.

## 1.2.0 for Windows

SC117 models advertise a default of 512 and a maximum of 1,024 output tokens. The bridge sends keepalives during long prefill. The resident desktop applies the SQ-15 cache profile and uses the matching 1.2.0 CUDA engine.

## 1.1.0 for Windows

Inkling2 Desktop and the CUDA engine now share a release version. Both executables report it with `--version`. The Windows bridge also reports it at `/health`. This release includes the SC117 tokenizer, up to 131,072 tokens of context and native function selection for local Hermes Agent conversations.

## v0.1.1 development candidate

The Windows console has scoped authentication, protected file previews and a public HTTPS text browser. The standalone Windows Inkling2 CUDA Engine has a dedicated, authenticated local provider for Strata. Admission rejects requests when the GPU measurement is absent or its free memory falls below the conservative model budget. Chat no longer stores prompts implicitly or returns synthetic assistant replies when inference fails.

The Linux image now builds a Casper initramfs and a userspace root with its runtime libraries. PID 1 runs the loopback bridge under an unprivileged account and checks its health. The build recipe and QEMU verifier are subject to [the validation record](docs/V0.1.1_VALIDATION.md).

## v0.1.0

Initial release with a Rust console, companion utilities, a Linux runtime library, and ISO packaging. See the [baseline audit](docs/V0.1.0_AUDIT.md).
