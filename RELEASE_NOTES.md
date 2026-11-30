# Inkling2 Desktop — release notes

## Unreleased — conversation sharing

The bridge now records chat turns in a bounded local history shared by the browser console and Strata. A thread started in either client can be opened in the other. The console adds a thread picker, ID field, Open and Delete controls, and an opt-in `Memory45 に保存` checkbox. Chat text is still never written to Memory45 without that explicit choice. The design, endpoints and limits are documented in `docs/CONVERSATION_SHARING.md`.

## 1.5.2 for Windows

At sign-in, the registered shortcut starts a loopback bridge with the model unloaded. Open Inkling2 Desktop from its shortcut or send a model request from Strata. The first request to an idle bridge loads the selected model. USB scratch caching is opt-in with `-UseUsbCache`.

The local API advertises on-demand support. Strata can ask the idle bridge to load a model while preventing replacement of any worker that became active in the meantime.

Install the matching [CUDA engine 1.5.2](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.5.2) and verify each archive checksum. [Windows installation and Strata setup](https://github.com/zapabob/inkling2-os/blob/v1.5.2/README.md#windows-console)
