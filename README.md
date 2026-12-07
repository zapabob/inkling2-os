# Inkling2 Desktop 1.5.5

Inkling2 Desktop runs a resident SC117 model on your Windows GPU. Open chat, documents, web search and applications from the desktop, or connect Hermes and Strata to the same model. NEON adds console APIs for system inspection, explicit memory, camera status and queued speech. The local bridge now also keeps one conversation history for the browser console and Strata, with opt-in export of a turn into Memory45.

[Windows console ZIP and checksums](https://github.com/zapabob/inkling2-os/releases/tag/v1.5.5) · [CUDA engine and runtime DLLs](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.5.4) · [Conversation-sharing console update](https://github.com/zapabob/inkling2-os/releases/tag/v1.5.2-conversations) · [Linux diagnostic releases](https://github.com/zapabob/inkling2-os/releases?q=linux)

## What changed in 1.5.5

This release merges the 1.5.4 line with the native reasoning and GPU-release fixes. A native SC117 request may now set `reasoning_effort` to `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Thinking tokens are returned as `reasoning_content` and the visible reply as `content`, so a completed thinking block no longer stops generation before the answer. The console displays the thinking block immediately and offers `high` in the reasoning selector.

`POST /v1/engine/unload` is idempotent and works outside resident mode. Starting `bench-tc` first clears the resident worker and waits up to two seconds for WDDM to reclaim VRAM. An idle watchdog releases the resident model after 300 seconds by default; set `INKLING2_IDLE_UNLOAD_SECS=0` to disable it. On Windows the shell places its engine child in a Job Object with `KILL_ON_JOB_CLOSE` and asks it to `quit` before forced termination, so an abruptly closed bridge no longer leaves several gigabytes of VRAM orphaned. The paired CUDA engine now builds both `sm_120a` and `sm_86`, with a software NVFP4 path on the RTX 3080.

## Performance in 1.5.4

The task scheduler now uses the task map itself as the deduplication set instead of a second hash
set, and caches its sorted order between reads. Its three new unit tests cover deduplication after
cancellation, ordering after mutation and global stop/resume; the whole workspace test suite passes.
Microbenchmark timing on the build PC was inconclusive under background load, so no speedup is
claimed for the scheduler from timing alone.

The paired CUDA engine widens its sm_86 shared-memory padding. On an RTX 3080 companion with
M=N=1024, K=2048, the promoted FP16 Tensor Core GEMM rose from 73,662 to 109,056 GFLOP/s (+48%)
with identical maximum absolute error (0.013450). All CUDA 13.5 sm_120a tests and the Ampere GEMM
accuracy test pass. [Engine notes](https://github.com/zapabob/inkling2-cuda-engine/blob/v1.5.4/README.md#performance-in-154)

## One conversation across the browser and Strata

The bridge records each chat turn under a thread ID, so a conversation started in Strata can be opened in the browser console and the other way around. No Strata setting is needed: its normal requests already carry the full history, which the bridge recognises. In the console, use the thread picker above the composer or paste a `conv-...` ID into the ID field and choose **開く**. **新しい会話** starts a fresh thread. The `Memory45 に保存` checkbox writes the latest user text to Memory45 after a successful reply; it is off by default.

The four loopback endpoints are `GET/POST /v1/conversations` and `GET/DELETE /v1/conversations/{id}`. See [conversation sharing](docs/CONVERSATION_SHARING.md) for the request contract, the research behind the design, and the local-only security limits. Memory45 itself remains explicit: chat text is never written there without the opt-in.

![Windows desktop with the model and context selectors](docs/media/inkling2-desktop-131k.png)

## Repeating a question on the Windows desktop

With CHiPS already loaded at a context capacity of 131,072, the median time to answer the same question fell from **47.80 s to 3.13 s** on the measured PC. The RTX 5060 Ti ran the transformer and the RTX 3080 handled the BF16 output projection. Each build used one resident worker for its three repeats.

| Time from sending the request to receiving the answer | Repeat 1 | Repeat 2 | Repeat 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| 1.5.0 | 48.75 s | 47.80 s | 47.61 s | 47.80 s |
| Resident prefix update in 1.5.1 | 3.13 s | 3.19 s | 3.09 s | 3.13 s |

Both runs used the same 29-token arithmetic prompt, temperature zero, an eight-token output limit and identical expert placement. Every repeat returned `4` in one generated token and stopped normally. The update reused 28 input tokens. Changing the question to `3 + 5` returned `8` and took 47.79 s on the old build and 47.86 s on the updated build. The repeat measurement covers a short matching prompt on this PC. [Engine timings and cache conditions](https://github.com/zapabob/inkling2-cuda-engine/blob/v1.5.1/README.md#resident-chips-prompt-processing)

The Windows launcher, GPU status checks and inference workers now run without a separate console window. Ten GPU status refreshes on the installed desktop produced zero visible helper consoles.

For a resident model on a dedicated NVMe, point both the console and the desktop launcher at the directory containing that model. For example, pass `-ModelsDir C:\Inkling2-Models\Kujira\Inkling-2-Mini-Strata-CHiPS-Abliterated -PreloadModel Inkling-2-Mini-SQv2-20-CHiPS` and enable `-Resident` on the console. Register each model ID from a single directory. The Windows paired installer accepts the same directory through `-ResidentModelsDir` while it checks the SQ-10 qualification file separately. To verify which copy the running worker opened, use the PID from `/v1/engine/status` and inspect its Windows command line.

## CHiPS on Windows with two GPUs

The RTX 5060 Ti 16 GB runs the transformer. When an RTX 3080 10 GB has room, the engine places the 883.4 MiB BF16 vocabulary projection on it. The engine allocates expert-cache slots at startup and reads an expert from the original model file when a token first routes to it.

| Installed desktop at 131,072 context capacity | Previous engine | First-use loading and two GPUs |
| --- | ---: | ---: |
| HTTP request to engine ready | 93.71 s | 22.42 s |
| HTTP request to the first correct answer | 121.11 s | 82.25 s |

Each column is one fresh worker on the same Windows PC with CUDA 13.5, the same 18.04 GiB CHiPS pack on SATA SSD, and the same question, *What is 2 + 2? Reply only with the digit.* Both returned **4** with a stop token (29 prompt tokens, output limit 8). Repeating the question on the new resident worker took 22.96 s.

At 4,096 context capacity, two isolated cold trials per build gave median engine-ready times of 128.23 s and 21.22 s. The old startup spent 62.18 s loading experts into VRAM and 31.80 s loading experts into pinned RAM (medians). The new loader fetched 1,690 experts on the first question and zero additional experts on the repeat. A single-GPU control reached ready in 18.37 s on the new loader. The main startup saving came from deferred reads. [Engine benchmark, controls and settings](https://github.com/zapabob/inkling2-cuda-engine/blob/v1.5.0/README.md#windows-chips-cold-start-on-two-gpus)

## Use NEON from a local client

With the desktop running, inspect the available task executors and ask for the host OS, architecture and logical CPU count. Each submitted task needs a fresh ID. Windows listens on loopback and requires no key by default.

```powershell
$api = 'http://127.0.0.1:18083/v1'
Invoke-RestMethod "$api/agent/status"
$task = @{ task_id = (New-Guid).ToString(); skill = 'sys.info' } | ConvertTo-Json
Invoke-RestMethod "$api/agent/tasks" -Method Post -ContentType 'application/json' -Body $task
```

The task service also runs `perception.status`. Camera capture is opt-in through the operator's launch environment and discards the temporary image. The observation describes the capture. SC117 image understanding is outside the supplied model path. Speech stops between sentences. Explicit memory feedback persists as an unverified observation and can be recalled with its source after restart. Learning evaluation is advisory. The CUDA engine supports manually activated native adapters, while the HTTP learning routes operate on separate companion state.

See the [NEON architecture](docs/NEON_ARCHITECTURE.md), [Hermes API and examples](docs/HERMES_INTEGRATION.md) and [Neural Memory45 storage limits](docs/NEURAL_MEMORY45.md).

## Windows console

In resident mode the Windows launcher enables CUDA 13.5 projection graphs and BF16 Tensor Cores for 16 KiB SQ-20 models. It gives routed weights a separate GPU and host memory budget. First use of an expert includes its storage read. Set `INKLING2_SQV2_20_EAGER_PRELOAD=1` to populate resident expert slots before readiness, or `INKLING2_AMPERE_HEAD=0` to keep the output projection on the primary GPU. The engine log reports the actual placement, per-request storage wait, graph launches and BF16 kernel launches. Set `INKLING2_SQV2_20_CUDA_GRAPHS` or `INKLING2_SQV2_20_BF16_TENSOR_CORES` to `0` before starting the console to compare the paths independently.

The desktop also recognises the 16 KiB SQv2 layout used by [Kujira’s CHiPS SQ-20 pack](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated). Keep the downloaded `.strata` in place. Pass its directory through `-AdditionalModelsDirs` on `start-windows-console.ps1`, or add the directory to the per-user `INKLING2_ADDITIONAL_MODEL_DIRS` environment variable for desktop launches (separate Windows paths with semicolons). Restart the console and select `Inkling-2-Mini-SQv2-20-CHiPS` from the model menu. The same ID is returned by `/v1/models` and accepted by `/v1/chat/completions`. The pack supplies its chat template and can use the embedded SC117 tokenizer.

Use an RTX 5060 Ti 16 GB or a compatible Blackwell `sm_120a` system with a CUDA 13.5-capable driver, PowerShell 7.4 or newer and original SC117 SQ-10, SQ-15 or SQ-20 `.strata` weights. The desktop embeds the SC117 tokenizer and reads the chat template from the model. The two Windows archives include the shell, CUDA executable and its runtime libraries. Supply the weights separately.

1. Compare each downloaded ZIP to the SHA-256 file in its own release. Extract the desktop ZIP into an empty directory and the engine ZIP into its `bin` subdirectory.
2. From the desktop directory, check both versions. Then open the desktop using your model directory.

```powershell
./bin/inkling2-shell.exe --version
./bin/inkling2-engine.exe --version
./scripts/start-windows-desktop.ps1 -ModelsDir 'C:/Models/SC117'
```

Both binaries should report `1.5.5`. To install the desktop and Start menu shortcuts and register the local Strata bridge at sign-in, run the desktop launcher with `-RegisterAtLogon`. The sign-in shortcut opens a headless loopback bridge with zero model workers. Open **Inkling2 Desktop** or send an inference request from Strata to use the model. The bridge has one resident worker after the first model request and reuses it for compatible requests.

For a CHiPS installation, pass the directory on C: with `-ModelsDir` and set `-PreloadModel Inkling-2-Mini-SQv2-20-CHiPS` for the desktop shortcut. That setting applies when the desktop starts a new local bridge. A desktop connected to an already-running sign-in bridge sends its first request to the idle bridge. The sign-in shortcut always starts idle.

The Windows launcher uses internal storage for scratch caching by default. To opt in to removable scratch storage, start a new console with `-UseUsbCache` and set `INKLING2_EXPERT_USB_DIR` to the desired writable directory if the drive is not discovered automatically. The model can stay on the internal NVMe. An existing qualified installation can be upgraded in place using the install stage below.

## Chat, files and web

Set `INKLING2_PRELOAD_CONTEXT=131072` before launching a resident console to allocate that context on startup. The default is 4,096 and the model's manifest caps the requested value. Long desktop requests keep the connection alive and allocate time for the requested output as well as the input.

Open **Inkling2 に話す**, select a model and send a message. **Context → Auto** selects a worker capacity for the conversation. **131,072 tokens** includes the prompt, history and reserved reply. The three SC117 tiers default to 512 output tokens and accept up to 1,024, within that context. The hardware qualification uses short prompts at the maximum capacity. Full-window recall and throughput are separate measurements.

Finder previews files inside the configured directory. The HTTPS reader fetches public pages and removes scripts. For web search, build the pinned RustXNG v0.32.0 revision from the [GitLab mirror](https://gitlab.com/sahenjp/rustxng-mirror) and run `./scripts/start-rustxng-full.ps1 -Binary 'C:/Tools/rustxng.exe'`. The launcher validates the full search profile and accepts a local configuration through `-Config`. Search queries go to enabled providers. The native Tor launcher opens the signed [Tor Browser](https://www.torproject.org/download/) installed under `%LOCALAPPDATA%/Programs/Tor Browser`.

## Hermes and Strata

Choose a custom Chat Completions provider with base URL `http://127.0.0.1:18083/v1`. Select the exact model ID from `GET /v1/models`, for example `Inkling-2-Mini-SQ-15-abliterated`. The key-free desktop listens on loopback. The native adapter accepts `reasoning_effort` from `none` through `max`; the reply separates `reasoning_content` from `content`. For a shared machine or forwarded port, the console launcher supports `-UseTokens` and `-CopyToken Inference`.

Strata can use the idle bridge on its first request. Set the connection name to **Inkling2 CUDA Engine (local)** to use its guarded local adapter. Compatible clients can read `allow_idle_load` and `context_preference` from `/v1/engine/status` and set `preserve_resident: true`. The bridge checks that flag under the same lock it uses to activate a model. It declines requests that would replace or resize another live worker.

The model list advertises context and output limits. Each tool turn can select one declared function. Hermes validates and executes it under its own permissions and sends the result back with its call ID. During longer input processing the streaming endpoint sends keepalives, then delivers the completed response as buffered events.

The desktop preloads SQ-15 by default. One model stays resident. A local CHiPS worker can reuse a matching input prefix for the next request. Other model paths start each request with fresh sequence state. The SQ-15 desktop profile caps expert placement at 6,144 MiB VRAM and 2,048 MiB pinned RAM and uses the Windows file cache for remaining expert reads. Actual allocations depend on available memory. Classic SQ-10 and SQ-20 retain the 2,048/512 MiB desktop caps. The launcher discovers installed Strata weights and can also use `-AdditionalModelsDirs`. The [engine README](https://github.com/zapabob/inkling2-cuda-engine/blob/v1.5.1/README.md) lists cache controls.

```powershell
Invoke-RestMethod http://127.0.0.1:18083/health
Invoke-RestMethod http://127.0.0.1:18083/v1/engine/status
```

The standalone web console starts on port 18081 with `./scripts/start-windows-console.ps1 -ModelsDir 'C:/Models/SC117' -PreviewDir ./docs -Open`. To unload an idle desktop worker, POST an empty JSON object to `/v1/engine/unload`; the endpoint is idempotent. The idle watchdog also unloads after `INKLING2_IDLE_UNLOAD_SECS` seconds (default 300, `0` disables it).

## Publishing a Windows pair

Build the Rust workspace with `cargo build --release --locked --workspace`. To qualify an upgrade, run the following in an x64 Visual Studio Developer PowerShell with the CUDA 13.5 toolkit. Set the variables to the engine checkout, three original model paths and a new qualification directory.

```powershell
./scripts/qualify-native-pair.ps1 -WindowsOnly -EngineRepo $engine -Model $sq10 -AdditionalModel @($sq15,$sq20) -CudaRoot $env:CUDA_PATH -OutputDir $qualification
$pair = @{ QualificationDir = $qualification; EngineRepo = $engine; Port = 18083 }
./scripts/promote-native-pair.ps1 @pair -Stage Install -ModelPath $sq10 -Resident -SkipUsbCache
```

Qualification tests CUDA, the tokenizer, one-shot generation and 131,072-context resident generation on all three weights. The receipt binds the sources, binaries and archives by SHA-256. Installation keeps rollback copies and preserves the original directory and desktop shortcuts. Verify the versions, installed chat reply and resident state.

Push the qualified revisions to both main branches and dispatch the OS `release.yml` workflow on main. After OS validation, OS staging and engine CI pass on those revisions, publish with `./scripts/promote-native-pair.ps1 @pair -Stage Publish -Tag v1.5.5`. Each repository publishes checksums for its own assets.

## Linux diagnostic ISO

Run `./os-image/build-iso.ps1` on an amd64 build host. The live ISO boots directly on the target machine without Docker. It uses memory-backed state and provides a terminal with the diagnostic console service. NVIDIA binaries and SC117 weights are supplied separately for private installations.

## Private Linux USB

The appliance signs in the local console account on tty1 once the bridge is ready. The Inkling2 desktop shows the engine state, network route and time in the top bar. The Dock opens Chat, Finder, Web, Tor Browser, Terminal and System Information.

Chat, Finder and Web share the local console at `http://127.0.0.1:8080/` and require no API key. The private build verifies Mozilla's signature and the Firefox ESR archive checksum before installing the console browser. Review Mozilla's terms when Firefox opens for the first time. The console account reaches the local bridge through loopback. Web uses the broker for public HTTPS documents and RustXNG Full for search. Finder previews approved files under `/var/lib/inkling2/files` through the same broker. The AI bridge keeps running when the browser window closes.

The **Tor Browser** launcher opens the native [Tor Project release](https://blog.torproject.org/new-release-tor-browser-1603/) in its own Linux account and uses the upstream default profile. The build verifies the Linux archive against the pinned [Tor Browser Developers key](https://support.torproject.org/tor-browser/getting-started/verifying-tor-browser/). Tor Browser operates independently of Inkling2 Browser and Finder.

On the build host, `os-image/Dockerfile.cuda-builder` builds the Linux engine for CUDA 13.5 `sm_120a` and the NVIDIA modules for the appliance kernel. The `private-disk-tools` target stages the driver and graphical session. The disk bundle uses the target's exact byte capacity and contains a UEFI system partition, a persistent ext4 root and a 48 GiB model partition. The Windows writer requests the matching disk identity and verified bundle hashes before replacing the partition table, and reads back its written regions.

The writer streams the original SQ-10, SQ-15, SQ-20 and their shared `tokenizer.json` directly from other physical drives, then verifies all four files on the USB. The appliance mounts the model partition read-only with the Linux NTFS3 driver and grants read access to the inference account. `-CheckOnly` performs the source checks without administrator access. Use the machine's UEFI boot menu to launch the installed USB.

### RTX 3080 gpu-unlock from the appliance

The private USB stages `inkling2-gpu-unlock`, which checks out the matching
`zapabob/rtx3080-cuda135-kernels` revision and delegates to its full automatic
flow (dependency install, before measurement, DKMS install, kernel command line,
initramfs rebuild, reboot and after measurement). Run it from the Inkling2
terminal on the booted USB:

```bash
sudo inkling2-gpu-unlock            # dry run: check out the kernel suite only
sudo inkling2-gpu-unlock --apply    # install, reboot and verify automatically
```

For a USB written before this wrapper was staged into the image, bootstrap it
from the repository in one line from the Inkling2 terminal, then the same
automatic flow starts:

```bash
sudo bash -c 'curl -fsSL https://raw.githubusercontent.com/zapabob/inkling2-os/main/os-image/inkling2-gpu-unlock -o /usr/local/bin/inkling2-gpu-unlock && chmod +x /usr/local/bin/inkling2-gpu-unlock && exec /usr/local/bin/inkling2-gpu-unlock --apply'
```

The after-measurement JSON is written to
`/var/lib/rtx3080-gpu-unlock/after.json` and to `rtx3080-unlock-after.json` on
the `INKLING_MODELS` NTFS partition. The Windows-side verification task
`RTX3080-GpuUnlock-Verify` reads that file, records the evidence and pushes it
to `zapabob/rtx3080-cuda135-kernels` on the next Windows sign-in. Requires the
CUDA 13.5 toolkit or equivalent build dependencies inside the appliance for the
benchmark stage.

The private appliance enables resident inference. When the GPU and bundled SQ-10 are present, the bridge starts loading SQ-10 in the background while the desktop opens. Selecting another model switches the resident model.

Both Linux images include Wine for 64-bit Windows command-line programs. At the physical console use Ctrl+Alt+F2 to open the unprivileged Inkling2 terminal. Stage approved executables in `/var/lib/inkling2/wine-apps`, then run `wine-inkling2 run PROGRAM.exe` from the terminal. Wine uses a separate display, an isolated network namespace and its own prefix. The installed disk persists the prefix and service state in `/var/lib/inkling2`.

See the [architecture](docs/ARCHITECTURE.md), [boot process](docs/BOOT_PROCESS.md), [security model](docs/SECURITY.md) and [hardware support](docs/HARDWARE_COMPATIBILITY.md). Distributed under the [MIT licence](LICENSE).
