# Mercenary Voice Studio

Generate English dialogue in nine synthetic voices inspired by the Team Fortress 2 mercenaries. Pick a class, type a line, and click **Generate speech**. Each finished take is saved as a 24 kHz mono WAV.

**[Windows releases](https://github.com/NoStir/Mercenary-Voice-Studio/releases)** · **[Build from source](BUILDING.md)** · **[How the voices work](DESIGN.md)**

## Run the portable app

1. On the Releases page, choose the **Windows x64** ZIP under Assets. GitHub’s automatic source archives are for developers. If there’s no Windows asset yet, use the build guide.
2. Use **Extract All** and keep the folder together. Open **Voice Studio.exe**.
3. Choose Scout, Soldier, Pyro, Demoman, Heavy, Engineer, Medic, Sniper or Spy. Try *“Who put a door here? That was a perfectly good wall.”*
4. Press **Ctrl + Enter** to generate, then **Play** to listen. **Recordings** opens your saved WAVs. **Save as** exports a copy.

The Windows download includes the models and runtime. No Python installation, account, internet connection or TF2 installation is required for generation. The unsigned 1.0 build takes about 1.15 GB extracted. Files are saved under `%LOCALAPPDATA%\Mercenary Voice Studio\Recordings`.

## Controls

| Control | What it does |
| --- | --- |
| Use GPU | Speeds up parts of speech prediction, rendering and wording checks. CPU is the default and automatic fallback. |
| Game delivery | Uses the fitted performance for the selected class. Choose Auto, Regular, Quiet or Shout. |
| Check wording | Transcribes locally and can try a second take. Review flagged phrases by ear. |
| Mumbles | Obscures Pyro’s speech. Turn it off for intelligible English. |
| Original voice lines | Reads your own installed English TF2 archive. If prompted, select `tf2_sound_vo_english_dir.vpk` in the game's `tf` folder. |

Use Windows 10 or 11 x64. GPU acceleration needs a compatible OpenCL driver and at least 2 GiB of reported device memory. The tested GPU was a Radeon RX 6750 XT. Generation varies between takes, and the checker can mishear accents.

## Build or browse

The [build guide](BUILDING.md) starts from a Git clone or a downloaded source archive. It works independently of the Windows release. The [desktop UI](src/Studio/studio.py), [synthesis pipeline](src/Studio/speech.py), [OpenCL worker](src/Studio/cl_predict.py) and [Windows launcher](native/launcher.cpp) are all here.

## Credits and scope

This is an unofficial fan project. Valve and the performers have not endorsed it. Keep generated clips clearly identified as synthetic. The app adds a comment to each WAV.

The [MIT license](LICENSE) covers the original application and build code. The fitted data, synthetic samples, models, third-party components and TF2 names and characters are separate from that grant. See [credits and notices](src/Notices/Credits.txt). Original TF2 recordings are excluded.
