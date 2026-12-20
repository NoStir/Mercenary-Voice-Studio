# How the app works

## Process and file ownership

The [launcher](native/launcher.cpp) resolves paths from its own executable, sets Tcl/Tk paths and waits for the private Python process. The runtime uses [Python path isolation](https://docs.python.org/3.14/library/sys_path_init.html#pth-files). The Tk window sends one synthesis job at a time to a background thread. The optional GPU subprocess uses private pipes. The app has no server, account, updater or runtime download step.

The [builder](build.py) reads only the inputs listed in `build-support`, native sources, the project license and the developer’s toolchain. New application files must be added to [files.json](build-support/files.json). The [Visual C++ redistributables](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files) come from the developer prompt. Keep deployment files and recordings separate so replacing the app preserves takes.

## Voice data

The fitted assets use 5,866 distinct English recordings after filtering and deduplication, roughly 3 hours and 20 minutes of trimmed audio. The repository contains the fitted profiles and synthetic previews. The original recordings, training workspace and training scripts are outside this app distribution. Building the app uses existing checkpoints and requires no retraining.

- [character.py](src/Studio/character.py) verifies the reference and class model, then applies voice and delivery settings. Eight speaking classes use learned attention prefixes, style information and rank-eight updates to query and value projections. [voices.json](src/Studio/characters/voices.json) records fit counts and reference hashes.
- Pyro uses 164 recordings for a bank of 5,603 masked sound positions. Mumbles follows generated timing and energy while obscuring the words. Wording checks are disabled in that mode.
- [speech.py](src/Studio/speech.py) splits the script, predicts speech tokens and renders audio with the locally adapted Chatterbox Turbo graphs. The frozen base weights are shared across voices. [wording.py](src/Studio/wording.py) uses Whisper Base English to compare a take with the script. A second take can improve a mismatch. Both the synthesizer and recognizer can make mistakes.

## Acceleration

[accelerator.py](src/Studio/accelerator.py) manages the optional worker. [cl_device.py](src/Studio/cl_device.py) selects a compatible OpenCL GPU. [speech.cl](src/Studio/speech.cl) and [render.cl](src/Studio/render.cl) handle token prediction, parts of the spectrogram and vocoder, and part of the wording encoder. Prompt processing, other graph sections, word decoding and ambiguous word confirmation use CPU. A worker failure returns the affected work to CPU.

The split ONNX graphs, byte offsets and kernels depend on the exact [pinned weights](build-support/downloads.json). Changing a model version requires checking those layouts and testing both paths. See the [upstream revisions and notices](src/Notices/Credits.txt).

## Optional game library

[collection.py](src/Studio/collection.py) reads the user's local English VPK through [library.py](src/Studio/library.py). The duration lookup contains metadata only. Playback decodes a selected entry into a temporary WAV. Synthesis does not depend on the archives.
