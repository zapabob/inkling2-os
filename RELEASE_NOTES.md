## 1.5.5 - native reasoning and VRAM release

This release merges the 1.5.4 scheduler and engine work with the native reasoning and GPU-release fixes. `reasoning_effort` accepts `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`; thinking content is returned separately from the answer. `POST /v1/engine/unload` is idempotent, `bench-tc` releases resident VRAM first, and an idle watchdog unloads after 300 seconds by default (`INKLING2_IDLE_UNLOAD_SECS=0` disables it). A Windows Job Object with `KILL_ON_JOB_CLOSE` prevents orphaned engine processes after a bridge crash. The workspace test suite and the release build pass.

## 1.5.4 - scheduler and paired engine performance

This release pairs console 1.5.4 with CUDA engine 1.5.4. The scheduler removes a redundant hash set and caches sorted order; the engine widens sm_86 GEMM shared-memory padding for a measured 48% throughput gain with unchanged numerics. All workspace tests and the CUDA test suite pass.

# Inkling2 Desktop — release notes

## 1.5.3 — conversation sharing

The bridge now records chat turns in a bounded local history shared by the browser console and Strata. A thread started in either client can be opened in the other. The console adds a thread picker, ID field, Open and Delete controls, and an opt-in `Memory45 に保存` checkbox. Chat text is still never written to Memory45 without that explicit choice. The design, endpoints and limits are documented in `docs/CONVERSATION_SHARING.md`.

This console package reports version 1.5.2 from `/health` and in the desktop title. The CUDA engine on this PC is separately released as 1.5.3 and is not changed by this package. `GET /v1/engine/status` does not expose an engine version field; verify the engine with `inkling2-engine.exe --version`.

## 1.5.2 for Windows

At sign-in, the registered shortcut starts a loopback bridge with the model unloaded. Open Inkling2 Desktop from its shortcut or send a model request from Strata. The first request to an idle bridge loads the selected model. USB scratch caching is opt-in with `-UseUsbCache`.

The local API advertises on-demand support. Strata can ask the idle bridge to load a model while preventing replacement of any worker that became active in the meantime.

Install the matching [CUDA engine 1.5.2](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.5.2) and verify each archive checksum. [Windows installation and Strata setup](https://github.com/zapabob/inkling2-os/blob/v1.5.2/README.md#windows-console)
