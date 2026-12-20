# Build on Windows x64

The packaged app needs no development tools. These instructions are for building your own copy. You can use **Code → Download ZIP** on GitHub and extract it first, or clone with Git.

## Tools

- Standard [CPython 3.14 x64](https://www.python.org/downloads/windows/) with Tcl/Tk, the standard library and the Python launcher. The reference build used 3.14.5. Use the regular build with the GIL enabled.
- [Visual Studio 2022 Build Tools or Community](https://visualstudio.microsoft.com/downloads/) with **Desktop development with C++**, x64 MSVC v143, the matching VC redistributable files and a Windows SDK. The reference compiler was 14.43 with SDK 10.0.26100.0.
- A short local path and around 4 GB free for the checkout, dependency cache, output and optional ZIP, excluding your tools.

## Build

Open **x64 Native Tools Command Prompt for VS 2022**. If you downloaded the source archive, skip the clone and change to the folder containing `build.py`.

```bat
git clone https://github.com/NoStir/Mercenary-Voice-Studio.git
cd Mercenary-Voice-Studio
py -3.14 -I -B build.py
```

The app is in `dist\Mercenary Voice Studio\Voice Studio.exe`. Keep its entire directory together. The build never launches it automatically.

To produce a folder **and** a portable ZIP in one pass, use this build command on a fresh checkout or move your previous `dist` folder aside first.

```bat
py -3.14 -I -B build.py --zip
```

The ZIP is `dist\Mercenary Voice Studio - Windows x64.zip`. The builder checks the ZIP and prints its SHA-256. Tool versions, file timestamps and the included MIT notice can change the digest relative to a published build.

## Dependencies and offline builds

On the first build, about 885 MB are downloaded sequentially from Hugging Face and PyPI. The exact URLs, sizes, versions and SHA-256 hashes are in [downloads.json](build-support/downloads.json). Each wheel is read as a ZIP. Only the [listed files](build-support/runtime.json) enter the private runtime. No system packages are installed.

To prepare a cache without compiling, run the first command on a connected machine. Copy the resulting `.cache` directory to the same location in the offline checkout and run the second command there.

```bat
py -3.14 -I -B build.py --fetch-only
py -3.14 -I -B build.py --offline
```

A missing or corrupt input stops the build. Remove only the named corrupt cache file and repeat the online fetch. If the compiler or redistributable is missing, check `where cl`, `where link`, `where rc` and `echo %VCToolsRedistDir%` in the x64 prompt.

## Test a build

```bat
py -3.14 -B test_cache.py
start "" /wait "dist\Mercenary Voice Studio\Voice Studio.exe" --check
type "%LOCALAPPDATA%\Mercenary Voice Studio\diagnostic.json"
```

The hidden diagnostic loads all nine profiles, synthesizes one Engineer line, checks wording and compares an exported WAV. It uses temporary audio and writes the latest result to the path above. Check the exit code before relying on an existing report. On failure see `startup-error.log` in that folder. Repeat with `--check-gpu` on a suitable machine. Verify `device` is `GPU` and `gpu_stages` is true to distinguish acceleration from fallback.

## Release checklist

1. Build with `--zip`. Extract the Windows ZIP into a clean folder and run the checks against the extracted executable. Keep the notices with the app.
2. In [GitHub Releases](https://github.com/NoStir/Mercenary-Voice-Studio/releases/new), create a tag at the tested commit. Attach the Windows ZIP and include its SHA-256 in the notes. The automatically generated source archives are separate.
3. Review the release before publishing. Neither pushing commits nor running the builder publishes a binary.
