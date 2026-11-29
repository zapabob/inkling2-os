# Inkling2 Desktop 1.5.2 for Windows

At sign-in, the registered shortcut starts a loopback bridge with the model unloaded. Open Inkling2 Desktop from its shortcut or send a model request from Strata. The first request to an idle bridge loads the selected model. USB scratch caching is opt-in with `-UseUsbCache`.

The local API advertises on-demand support. Strata can ask the idle bridge to load a model while preventing replacement of any worker that became active in the meantime.

Install the matching [CUDA engine 1.5.2](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.5.2) and verify each archive checksum. [Windows installation and Strata setup](https://github.com/zapabob/inkling2-os/blob/v1.5.2/README.md#windows-console)
