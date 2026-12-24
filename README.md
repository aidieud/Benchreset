# BenchReset

**Is the bench reset?** Photograph a workbench or tool kit after use;
BenchReset compares it against a reference photo/inventory and reports what
is **missing, extra, or misplaced** — with uncertain items flagged for a
one-tap human confirmation instead of silently guessed.

Built for the VisionPsy Hackathon (Everyday apps track): QVAC VisionPsy2 is
the eyes, deterministic code does the diffing, the user corrects the rest.
Runs locally — bench photos never leave the machine.

## Run it

```bash
python3 -m benchreset.dataset data     # generate synthetic scenes + ground truth
python3 -m unittest discover -s tests  # diff-logic tests
python3 -m benchreset.evaluate data    # mock precision/recall on the synthetic set
python3 -m benchreset.evaluate_real data  # real VisionPsy2 run v1 vs ground truth
python3 -m benchreset.evaluate_v3 data    # v1/v2/v3 comparison (v3 = submission prompt)
python3 server.py                      # UI at http://127.0.0.1:8765
```

Requirements: Python 3.10+, Pillow. No other dependencies, no build step.

## Architecture

```
photo ──► VisionAdapter.analyze() ──► Inventory(items, raw_answer)
                                            │
reference inventory ──► diff.diff_inventories() ──► matched / missing /
                                            │       extra / misplaced / uncertain
                                            ▼
                              web UI: confirm/correct ──► final report
                              (original model answer kept next to corrections)
```

- `benchreset/model_adapter.py` — adapter interface + prompt. `MockAdapter`
  replays recorded answers from `data/recorded/`; `TransformersAdapter` and
  `LlamaCppAdapter` are documented stubs for the real model.
- `benchreset/diff.py` — the verifier. Pure deterministic logic, unit-tested,
  deliberately separate from any model code.
- `benchreset/dataset.py` — synthetic top-down bench scenes (Pillow, seed 42):
  reference, clean match, missing, extra, misplaced swap, and a difficult
  occluded + blurry + dark case. Tools are shapes/colors with no text labels,
  so the task is vision, not OCR. Ground truth JSON sits next to each PNG.
- `benchreset/evaluate.py` — missing/extra/misplaced precision & recall vs
  ground truth.
- `server.py` + `web/index.html` — local UI: reference vs current photo,
  model inventory, color-coded diff, confirm/correct buttons, JSON/CSV export.

## What is mock vs real (honest status)

- **Real:** dataset generator, diff/verifier, correction workflow, UI, tests,
  evaluation harness — and three real VisionPsy2-850M runs on Kaggle
  (Tesla T4 x2) over all 6 synthetic scenes: v1 (2026-12-20,
  `data/results_real.json`), v2 improved prompt (strict JSON parse only
  3/6, salvaged; `data/results_real_v2.json`), v3 = v2 minus `empty_zones`,
  256 tokens restored, salvage parser embedded (strict parse 6/6;
  `data/results_real_v3.json`). Metrics/error analysis in RESULTS.md.
  Headline (v3, recommended for submission): every planted change caught
  (missing/extra recall 1.00; misplaced 0.50 only because the swapped
  wrench at conf 0.3 routes to uncertain/ask-user), item accuracy
  26/30 = 0.867, missing precision 0.20, extra precision 0.333,
  ~22.7 s/image. Remaining errors: utility-knife false positives at
  conf 0.3 (uncertain), duplicate-zone scissors in clean_match,
  pliers→scissors in one scene, screwdriver omitted when sharing a zone.
- **Mock:** recorded answers in `data/recorded/` still drive the local UI
  demo and pipeline tests. Mock metrics in RESULTS.md are kept in a separate,
  clearly labelled section.

## Next steps: real VisionPsy2 integration

1. **Transformers path (official example):** `qvac/VisionPsy2-850M`
   (Apache 2.0, stock architecture, no `trust_remote_code`). Put the image
   **before** the question, keep `enable_thinking=False`, prompt from
   `model_adapter.build_prompt()`, parse JSON into `Inventory`, keep the raw
   answer verbatim for RESULTS.md.
2. **llama.cpp GGUF path (likely faster on CPU):** official GGUF + mmproj
   projector via `llama-mtmd-cli` or llama-cpp-python, same prompt.
3. ~~Re-run with the real model~~ Done three times on Kaggle GPU
   (v1 2026-12-20; v2/v3 2026-12-21; see RESULTS.md). Prompt v2 added
   closed vocabulary, pliers/scissors + wrench/key descriptors, confidence
   example 0.85 in (0,1), zone-by-zone enumeration — but its `empty_zones`
   field caused truncated JSON (strict parse 3/6, salvaged by
   `benchreset/salvage.py`). Prompt v3 removes `empty_zones`, restores
   `max_new_tokens=256`, embeds the salvage parser: strict parse 6/6,
   item accuracy 0.867 vs v2-salvaged 0.900 (within noise on 5 scenes).
   **Use v3 for submission.** Verifier same-zone missing/extra
   reconciliation done 2026-12-21: `rename_suggestions` pairs a missing
   item with an extra/uncertain item in the same zone ("same tool,
   misnamed?") and one `confirm_rename` correction clears both sides;
   verified against the real v1/v3 runs (pliers→scissors, wrench→key,
   multimeter→utility knife all suggested; a planted extra with no
   missing partner correctly gets no suggestion). Still next:
   duplicate-zone reconciliation, utility-knife vs multimeter prompt
   descriptor, and capture the 3 required examples with original model
   answers and marked corrections.
4. Add a few real bench photos (own tools, fictional/no personal data) next
   to the synthetic set; report both separately.

VM notes: 4 CPU, ~7.8 GB RAM, no GPU. The 850M model in GGUF Q8 (~1.2 GB)
should run on CPU at seconds-per-image; Transformers fp32 on CPU will be
much slower and heavier — prefer GGUF or quantized Transformers, measure
latency per image and report it.

## Demo video script (≤ 2 minutes)

- 0:00–0:15 Problem: shared bench after a shift — "is everything back?"
- 0:15–0:40 Reference photo → clean bench → all matched, green.
- 0:40–1:05 Missing screwdriver + extra scissors scenes → diff highlights.
- 1:05–1:35 Difficult case: blurry photo, pliers under a cloth. Model
  misses it, flags multimeter uncertain → one-tap correction → final report
  shows original answer vs corrected result.
- 1:35–2:00 Metrics table + "VisionPsy2 sees, code diffs, you confirm.
  Local and private."

## Real photos

`data/real/` holds four real household photos (reference / missing keys /
extra lighter / charger occluded by a calendar page) shot 2026-12-24 for the
demo. VisionPsy2 prompt v3 was run on them on Kaggle T4
(`data/results_real_photos_v3.json`): reference 6/6 found; missing keys
reported only at confidence 0.3, routed to user confirmation; occluded
charger still found (0.75); the out-of-catalog lighter was missed — a stated
limitation of the closed catalog. Detail in the "Real household photos"
section of RESULTS.md.
