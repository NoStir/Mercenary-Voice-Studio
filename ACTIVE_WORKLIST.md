# ACTIVE WORKLIST

## Current Active Task
Maintain the Windows x64 source build. The first binary release is pending.

## Current Status
The application builds from a checkout and the pinned upstream dependencies. The nine fitted profiles and synthetic previews are included. No previous release is needed.

## Completed Tasks
- [x] Portable Windows app with nine classes, optional GPU and CPU fallback.
- [x] Added a standalone builder, scoped dependency manifests, source build guide and design notes. Verified the pinned downloads with a mix of fresh and cached inputs. A clean local clone built offline using the cache.

## In Progress Tasks
No active implementation changes.

## Pending Tasks
- [ ] The maintainer can attach the tested Windows ZIP separately using the release checklist in BUILDING.md.

## Deferred Tasks
- [ ] Additional GPU vendors require separate hardware.
- [ ] Training scripts and training data are outside the app build. Revisit if the project expands to retraining.

## Bugs / Issues Found
- Word checking can miss words or flag accents.
- The native launcher is unsigned. The private runtime depends on the developer's Python and VC toolchain versions.

## Design / Implementation Notes
See DESIGN.md. Keep original game files, local recordings, toolchains and the distribution ZIP out of Git.

## Testing Notes
- Cache tests rejected missing and corrupt files. The clean build passed CPU diagnostics, all nine profiles, speech, wording and WAV export. Application code and voice assets matched the reference portable build.
- The reference portable ZIP passed both CPU and GPU diagnostics on a Radeon RX 6750 XT and a simulated GPU failure. Other PCs and the source builder's optional ZIP command still need verification.

## Resume Instructions
Start with BUILDING.md. Check changes to build-support against the actual files in the output. Use a new output folder for each validation.
