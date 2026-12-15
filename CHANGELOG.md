# Changelog

## 0.3.0.dev1 — CPU development build

- Add two bounded three-frame luminance refiners with tiled inference, explicit opt-in and verified checkpoint receipts.
- Add a contrast-gated detail mode for v2 weights and fixed Sintel validation clips with active-picture scoring.
- Add resumable training, fixed development crops, controlled texture augmentation and source-group isolation checks.
- Detect decoder errors that return a successful process status, reject truncated results, and check input identity before publication.
- Validate per-frame timing and enforce data collection limits. Cycle through requested missing categories when generating additional synthetic samples.
- Exercise installed-wheel training and inference in CI. Record test successes, failures and skips separately.

## 0.2.0 — research preview, 2026-12-10

- Connect actual SHA256-pinned FSRCNN x2, Real-ESRGAN x2plus and BasicVSR weights to video
  restoration, with explicit fetch commands, lazy optional PyTorch and bounded
  tiled inference. BasicVSR uses at most five shot-isolated frames and explicit
  native4x-to2x conversion. Model selection remains explicit; bicubic remains default.
- Add installable CPU package and `restore`, `doctor`, `profile`, `models` and
  `fetch-model` commands, plus a provisional 32 GiB GPU profiling preset.
- Add lossless RGB FFV1/FLAC MKV export, all/first/no audio policy, explicit source
  audio clock alignment, frame-rate normalization, streaming progress, robust
  cancellation and verified immutable video/report/trace publication.
- Add independent paired-output video evaluation, motion-compensated reference
  errors, source-group bootstrap intervals and explicit real/synthetic scope.
- Add actual pretrained synthetic comparisons and openly licensed footage
  validation. Preserve failed experiments and the historical research ledger.
- Pin OpenCV below 5 to retain the TensorFlow importer required by the verified
  FSRCNN graph; keep CPU dependencies separate from optional PyTorch.
- Build/install wheels in CI; exercise CPU media tests and actual pretrained
  model exports. Include third-party notices in the wheel.

This increment does not train a custom CinemaRestore temporal network, complete
T01–T32, validate authentic missing detail, or claim a measured GPU result.
