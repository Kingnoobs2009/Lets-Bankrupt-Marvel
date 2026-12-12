# CinemaRestore Data Forge / v3 experimental integration

A bounded, **rights-aware** public video discovery and restoration data-prep pipeline.
This is a source patch to overlay onto the existing CinemaRestore repository,
not a model-weight release or a claim that the complete web has been crawled.

## What the crawler does

1. `discover`: search video catalog metadata using **Wikimedia Commons MediaWiki
   API** and **Internet Archive Advanced Search + Item Metadata API**. No
   downloading by default. Keep the original URL, author, license URL, catalog
   ID, original group ID and declared file size.
2. `forge`: reject unknown/mismatching licenses, disallowed URLs, excessively
   large assets, corrupt/low-resolution/weak reference footage, duplicates and
   samples without **separate human license and people/voice reviews**. A
   source is not auto-licensed because its uploader wrote "CC0".
3. Normalize reviewed, quality-eligible real sources to FFV1 high-resolution
   references and create aligned, degraded 2x-low-resolution H.264 inputs.
   These are synthetic degradations of real imagery, not true camera-specific
   before/after restoration captures.
4. Identify gaps and generate original procedural scenes with deterministic
   moving objects, cut boundaries, low light, texture, legible text and mouth
   movement. Never present synthetic mouth motion as real speech.
5. Save a manifest with SHA256 digests, multi-frame visual duplicate hashes,
   license provenance, quality/value scores, stable group splits, a separate
   review queue, an attribution ledger and an audit report.
6. Optionally add weak Whisper ASR and EasyOCR labels **only to approved media**.
   Confidence proxies are not calibrated and require review for supervised use.
7. Optionally train a small three-frame temporal residual CNN. This is a
   deliberately constrained experimental baseline; it does not replace
   SeedVR2/FlashVSR+/FastVR or the current bicubic default.
8. Gate restored output versus bicubic with paired PSNR, luma SSIM, naive temporal
   difference, reference-optical-flow-warped temporal error and flicker error.
   Metrics on synthetic training footage **cannot** authorize a production
   model promotion. Human inspection of long real shots, lip sync, text and
   faces is still required.

## Installation

Install with `python -m pip install .` from the project root using Python 3.11+
and provide FFmpeg and ffprobe on PATH. The optional training command needs
PyTorch. Both real and synthetic pairs honor the requested reference width
and height. Choose dimensions of at least 128 divisible by four so the half-size
H.264 frames have even dimensions.

`dataset_forge` works **without PyTorch** or OCR/ASR packages. The experimental
trainer optionally requires `pip install torch`. Weak labelling additionally
requires `pip install faster-whisper easyocr` and model weights which may need
separate downloads. Review those model licenses, including dependencies.

## Basic workflow

```bash
# A bounded metadata-only search, with robots and rate limits:
python -m cinemarestore.dataset_forge discover \
  --query 'landscape' --providers commons,archive --limit 8 \
  --out candidates.jsonl

# Inspect candidates.jsonl AND each file's rights/consent before approval.
# Write approved.json separately; do not generate approvals automatically.
python -m cinemarestore.dataset_forge forge \
  --candidates candidates.jsonl --approvals approved.json --download \
  --output ./cinema_dataset --synthetic-fill 7

# No public data needed: generate original procedural training pairs:
python -m cinemarestore.dataset_forge forge \
  --output ./synthetic_only_dataset --synthetic-fill 7

# Your own video samples, only with explicit ownership/consent attestation:
python -m cinemarestore.dataset_forge forge \
  --output ./owned_dataset --owned-media-dir /path/to/owned_clips \
  --assert-ownership --synthetic-fill 5

# Validate hashes, media frame geometry and train/eval separation:
python -m cinemarestore.dataset_forge audit \
  --output ./cinema_dataset --check-media
```

Approved-file schema, populated only AFTER manual reviews:

```json
{
  "approvals": [{
    "source_id": "commons:YOUR_REAL_FILE_PAGE_ID",
    "license_id": "CC0-1.0",
    "reviewer": "your_reviewed_by_id",
    "rights_checked": true,
    "people_voice_checked": true,
    "training_use_ok": true
  }]
}
```

Recognized auto-parsed license *identifiers* are `CC0-1.0`, `PDM-1.0`,
`CC-BY-4.0`, `CC-BY-3.0`. Recognition does NOT mean verified ownership or
consent, and BY licenses entail credit requirements. Licenses not in the
conservative allowlist are rejected, not silently relicensed. Models/derived
works can carry additional legal obligations. `review_queue.jsonl` captures
unapproved candidates. Real footage with too little reliable reference detail
is rejected instead of being assigned an invented clean target.

Optional ASR/OCR enrichment (may download third-party weights):

```bash
python -m cinemarestore.dataset_forge forge \
  --output ./with_labels --owned-media-dir /path/to/reviewed_clips \
  --assert-ownership --annotate-approved --asr-language fa
```

Labels in `pairs/<ID>/weak_labels.json` are **not** included as supervised
truth automatically; you must manually verify timestamps, transcription,
faces and any personally identifying speech. An ASR transcript never rewrites
source dialogue, and energy-only delivery cues do not establish emotion.

## Experimental neural-training baseline

```bash
python -m cinemarestore.dataset_train train \
  --dataset ./cinema_dataset --output ./checkpoints/temporal_refiner.pt \
  --epochs 1 --steps 12 --patch 64 --device cpu

# Requires explicit acknowledgement when no independent real-video validation:
python -m cinemarestore.dataset_train infer input_360p.mp4 output_720p.mp4 \
  --checkpoint ./checkpoints/temporal_refiner.pt --device cuda \
  --tile 160 --allow-unvalidated

python -m cinemarestore.dataset_evaluate \
  --reference /path/to/reference_720p.mkv \
  --low-res /path/to/degraded_360p.mp4 \
  --restored output_720p.mp4 --out qa_report.json
```

To claim `heldout_real`, provide `--origin heldout_real --dataset PATH
--source-id ID`; the evaluation checks the audited manifest, file paths,
SHA256 digests and val/test split. The evaluator checks the full catalog for
reused sources and duplicate media across splits. Python callers must pass
`dataset` and `source_id` for `origin='heldout_real'`. The previous boolean
override is removed. A passing gate still requires human review
and GPU testing. Do not select `heldout_real` for procedurally generated data.

For **scene routing** an optional experimental engine is available:

```json
{
  "temporal_refiner": {
    "checkpoint": "/absolute/path/temporal_refiner.pt",
    "device": "cuda",
    "tile": 160,
    "allow_unvalidated": true
  }
}
```

Opt into `--engines bicubic,temporal_refiner --prefer temporal_refiner`
using `cinemarestore.adaptive_restoration`. Fast speech and onscreen OCR
still fall back to bicubic under its protective policies.

## Safety and scope

- API allowlist, HTTPS-only URLs, public DNS checks, no credentials/cookies,
  redirects revalidated, robots.txt (RFC 9309), per-host delays, small API
  request budgets and bounded video download sizes. No bypass of paywalls,
  site protections or gated media. Large-scale arbitrary Internet crawling is
  intentionally unsupported. Always verify provider API terms separately.
- License metadata can be erroneous. Copyright, voice/performance/privacy and
  depiction rights are independent issues; review them before training.
- All synthetic scenes, OCR text and training reference geometry are generated
  from original code. Synthetic *silent* mouth motion is **not** speech
  training data or proof of synchronized lip reconstruction.
- Holdout never receives synthetic-only samples. Stable splits are assigned by
  source group to reduce leakage. Image hashes are approximate, not a fully
  reliable deep video-duplicate detector.
- No web or pretrained model weights are needed for the offline unit tests.
- Model training runs only when explicitly invoked. Checkpoints trained on
  synthetic footage must not become the default model on training loss alone.
- Output timestamps/audio lip sync are still only partially validated by the
  pre-existing scene assembler and external engine adapters.

## Files produced

`catalog.jsonl`, `review_queue.jsonl`, `train_pairs.jsonl`,
`ATTRIBUTIONS.txt`, `audit.json`, `pairs/<id>/{reference.mkv,degraded.mp4}`
for accepted real sources, and
`synthetic/<id>/{reference.mkv,degraded.mp4,record.json}` for generated pairs.

## Limitations verified in this environment

- Source/API parsers tested using deterministic HTTP fixtures and metadata.
  **Live Internet discovery was unavailable because DNS lookup failed** in
  this runtime; no real media were collected from those sites here.
- FFmpeg/FFprobe synthetic pairs, 2x neural refiner inference and tests run on
  CPU. The model was not trained on the user's actual video.
- In a small synthetic-training smoke evaluation the two-step trained refiner
  was **worse than bicubic** on PSNR/SSIM; quality gates correctly rejected it.
  This is evidence for a safer release gate, not evidence that the baseline is
  superior or inferior on all footage.
- No RTX 6000 / provisional 32 GB CUDA training, production fine-tuning or
  large-scale legal vetting took place.

## Official source references

- MediaWiki API Imageinfo: https://www.mediawiki.org/wiki/API:Imageinfo
- MediaWiki API Search: https://www.mediawiki.org/wiki/API:Search
- Internet Archive Metadata API: https://archive.org/developers
- Internet Archive metadata license notes: https://internetarchive.readthedocs.io/en/stable/metadata.html
- Wikimedia Commons reuse requirements: https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia
- Robots Exclusion Protocol: https://www.rfc-editor.org/rfc/rfc9309.html
