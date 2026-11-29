# Inkling2 Desktop 1.5.1 for Windows

The resident CHiPS worker can reuse a matching prompt prefix. On the measured RTX 5060 Ti and RTX 3080, three repeats of the same 29-token question had a median response time of 3.13 s, compared with 47.80 s on 1.5.0. Each returned `4` in one generated token. A changed arithmetic question returned `8` in 47.86 s. [Measurement conditions and samples](https://github.com/zapabob/inkling2-os/blob/v1.5.1/README.md#repeating-a-question-on-the-windows-desktop)

GPU polling, desktop startup and inference workers run without opening helper consoles. The installed desktop completed ten GPU status updates with zero visible helper consoles.

Install the matching [CUDA engine 1.5.1](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.5.1) and verify both archive checksums. [Windows installation](https://github.com/zapabob/inkling2-os/blob/v1.5.1/README.md#windows-console)
