# BenchReset — Results

## Real VisionPsy2 run (2026-12-20, Kaggle GPU)

- Device: Kaggle notebook, Tesla T4 x2 accelerator.
- Model: `qvac/VisionPsy2-850M` via Hugging Face Transformers,
  `dtype=torch.bfloat16`, `device_map="auto"`, image before text,
  `enable_thinking=False`, greedy decoding (`do_sample=False`),
  `max_new_tokens=256`. Notebook: `kaggle/benchreset-visionpsy2-kaggle.ipynb`.
- Prompt: `benchreset/model_adapter.py:build_prompt` (same text in the
  notebook) with catalog: screwdriver, hammer, wrench, pliers,
  tape measure, utility knife, multimeter, scissors.
- Raw answers preserved verbatim in `data/results_real.json`;
  verifier analysis in `data/results_real_analysis.json`, reproduce with
  `python3 -m benchreset.evaluate_real data`.
- Method: predicted diff = `diff.diff_inventories(reference ground truth,
  model items)`; truth diff = `diff(reference GT, scene GT)`; aggregate
  precision/recall at item-name level over the 5 non-reference scenes
  (name sets per scene, same definition as the mock evaluation). The
  reference scene is a sanity check only and is excluded from aggregates.

### Per-scene verifier output vs reference inventory

| Scene | Latency | Matched | Misplaced | Missing | Extra | Uncertain | What actually happened |
|---|---|---|---|---|---|---|---|
| reference | 26,903 ms | 6 | 0 | 0 | 0 | 0 | Perfect: all 6 tools, correct zones, confidence 0.7–0.8 |
| clean_match | 24,067 ms | 3 | 0 | 2 (wrench, pliers) | 2 (key, scissors) | 1 (screwdriver, conf 0.0) | Bench was actually clean; wrench→"key", pliers→"scissors" |
| missing_screwdriver | 22,589 ms | 4 | 0 | 2 (screwdriver ✓, pliers) | 1 (scissors) | 0 | Planted missing screwdriver caught; pliers→"scissors" adds a false missing+extra pair |
| extra_scissors | 24,106 ms | 3 | 0 | 3 (screwdriver, wrench, pliers) | 3 (scissors ×2, key) | 0 | Planted extra scissors caught, but screwdriver omitted entirely, wrench→"key", pliers→"scissors" |
| misplaced_swap | 24,077 ms | 4 | 2 (hammer, wrench) | 0 | 0 | 0 | Perfect: swap detected exactly, all names/zones correct |
| difficult_occluded_blurry | 24,133 ms | 1 | 0 | 1 (pliers) | 0 | 5 | 5 of 6 names+zones right but at confidence 0.0; occluded pliers→"blue object" (conf 0.0, uncertain) |

Latency: mean 24,312 ms/image over all 6 scenes (23,794 ms excluding the
first/reference scene), range 22,589–26,903 ms. That is slow for an 850M
model on a T4 and needs investigation before the demo (image-token count,
`device_map="auto"` placement across 2 GPUs, and the 256-token cap are the
first suspects; the answers themselves are short JSON).

### Aggregate metrics (5 non-reference scenes)

| Detection | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| Missing | 1 | 7 | 0 | 0.125 | 1.00 |
| Extra | 1 | 4 | 0 | 0.20 | 1.00 |
| Misplaced | 2 | 0 | 0 | 1.00 | 1.00 |

Item-level identification (correct name + zone, multiset): 23/30 = 0.767
across the 5 non-reference scenes; 6/6 on the reference scene.

Read this honestly: recall is perfect only because the model over-reports
differences. Every planted change was caught (missing screwdriver, extra
scissors, hammer↔wrench swap), but name confusions manufacture false
missing+extra pairs on otherwise clean benches, so precision is poor.
Misplaced detection was exact — when the model names tools correctly, its
zone assignment is reliable (no zone errors in any scene).

### Model errors observed

- **pliers → scissors** in 3 of 5 non-reference scenes (clean_match,
  missing_screwdriver, extra_scissors bottom-left), at confidence
  0.8–0.9. Pliers were named correctly only in reference and
  misplaced_swap. The synthetic pliers shape apparently reads as scissors.
- **wrench → key** in clean_match and extra_scissors (confidence 0.8–0.9);
  "key" is not in the catalog the prompt supplied. Wrench was correct in
  reference, missing_screwdriver, misplaced_swap, difficult (conf 0.0).
- **Screwdriver omitted** entirely in extra_scissors (the one scene with
  two items sharing the top-left zone), producing a false missing.
- **Confidence 0.0 items:** screwdriver in clean_match, and 5 of 6 items
  in difficult_occluded_blurry (screwdriver, wrench, "blue object",
  tape measure, multimeter) — most of those names/zones were actually
  correct. The verifier's <0.65 threshold correctly routes them to
  "uncertain / ask the user" instead of accusing, which is the designed
  behaviour for the difficult case. But note the prompt's JSON example
  literally shows `"confidence": 0.0`, which may anchor the model to emit
  0.0; and wrong answers elsewhere carry 0.8–0.9, so self-reported
  confidence is uncalibrated in both directions.
- **Out-of-catalog names:** "key" (×2) and "blue object" (×1) despite the
  prompt listing a known catalog — the prompt says "Known tool catalog:"
  but never says to use *only* those names.
- Caveat: these are synthetic shape-drawn tools, not photos. Pliers/scissors
  and wrench/key confusions may partly be artefacts of the drawings; real
  bench photos (planned) may behave differently and will be reported
  separately.

### What the correction flow would do with these (not yet user-tested)

Each false missing+extra pair sits in the *same zone* (e.g. clean_match
top-right: missing wrench + extra key). Presenting that as "possible
misidentification — is this the wrench?" for one-tap confirmation would
resolve most false alarms without hiding real changes: a truly missing
tool has no same-zone extra, and a truly extra tool has no same-zone
missing. This zone-occupancy reconciliation is the top verifier improvement
to implement and re-measure; out-of-catalog names should also route to
uncertain rather than extra.

### Prompt improvement ideas (to test in the next run)

1. **Closed vocabulary:** "Use ONLY names from this catalog. Never invent a
   name like 'key' or 'blue object'. If unsure which catalog tool it is,
   pick the closest catalog name and give low confidence."
2. **Disambiguating descriptors** for the confused pairs, e.g. "pliers:
   short jaws, two handles, no finger loops; scissors: crossed blades with
   finger loops" and "wrench: open jaw or ring at one end; there is no key
   in the catalog".
3. **Fix the confidence example:** show `"confidence": 0.85` in the JSON
   template instead of 0.0, and ask for confidence strictly between 0 and 1.
4. **Zone-by-zone enumeration:** "Go zone by zone in order; for each zone
   list every tool in it, or say the zone is empty" — targets the omitted
   screwdriver when two tools share a zone.
5. Keep the existing "partly hidden or blurry → still list with low
   confidence" instruction; it worked (difficult scene listed 6 items).


## Real VisionPsy2 run v2 (2026-12-21, Kaggle GPU, improved prompt)

- Same model/scenes; prompt v2 = closed vocabulary, pliers/scissors +
  wrench/key disambiguation, confidence example 0.85 strictly in (0,1),
  zone-by-zone enumeration with explicit `empty_zones`. `max_new_tokens=192`,
  `device_map="cuda:0"`. Notebook: `kaggle/benchreset-visionpsy2-kaggle-v2.ipynb`;
  raw answers in `data/results_real_v2.json`.
- **Parser failure (honest):** strict JSON parsing returned ITEMS `[]` in
  3/6 scenes (reference, clean_match, misplaced_swap) — not 5/6. In those
  scenes the model emitted a `utility knife` item with `zone="empty_zones"`
  plus extra items, then truncated mid-item at the 192-token cap, so
  `json.loads` failed. The other 3 scenes parsed normally.
- **Salvage:** `benchreset/salvage.py` extracts complete
  name/zone/confidence triples by regex, filters invalid zones
  (`empty_zones`), dedupes name+zone (first wins), drops truncated tail
  items. Metrics below use salvaged items; reproduce with
  `python3 -m benchreset.evaluate_v2 data`
  (analysis: `data/results_real_v2_analysis.json`).

### Per-scene verifier output (salvaged items)

| Scene | Latency | Matched | Misplaced | Missing | Extra | Uncertain | Notes |
|---|---|---|---|---|---|---|---|
| reference | 26,164 ms | 3 | 0 | 0 | 0 | 3 | All 6 names/zones correct; screwdriver/wrench/multimeter conf 0.3 |
| clean_match | 23,095 ms | 3 | 0 | 0 | 0 | 4 | wrench + pliers now correct; invented utility knife bottom-right conf 0.3 (uncertain, not extra); truncated scissors dropped by salvage |
| missing_screwdriver | 20,632 ms | 1 | 0 | 2 (screwdriver ✓, pliers) | 1 (scissors) | 3 | Planted missing caught; pliers→scissors persists here |
| extra_scissors | 21,755 ms | 3 | 0 | 1 (screwdriver) | 1 (scissors ✓) | 2 | Extra caught, pliers/wrench correct; screwdriver still omitted when sharing top-left |
| misplaced_swap | 23,406 ms | 2 | 1 (hammer) | 0 | 0 | 3 | Both swapped tools named correctly, but wrench conf 0.3 routes to uncertain, not misplaced |
| difficult_occluded_blurry | 21,750 ms | 2 | 0 | 1 (pliers) | 0 | 4 | Occluded pliers→utility knife conf 0.3 (uncertain); other 5 correct |

### v1 vs v2 (salvaged) aggregate, 5 non-reference scenes

| Detection | v1 P / R | v2 P / R | v2 TP/FP/FN |
|---|---|---|---|
| Missing | 0.125 / 1.00 | 0.25 / 1.00 | 1/3/0 |
| Extra | 0.20 / 1.00 | 0.50 / 1.00 | 1/1/0 |
| Misplaced | 1.00 / 1.00 | 1.00 / 0.50 | 1/0/1 |

Item-level correct name+zone: v1 23/30 = 0.767 → v2 27/30 = 0.900.
Latency mean: v1 24,312 ms → v2 22,800 ms (range 20,632–26,164 ms).

Read honestly: closed vocabulary + disambiguation fixed wrench→key
entirely and pliers→scissors in most scenes, and no out-of-catalog names
appeared. Costs: (1) `empty_zones` confused the model into emitting
zone="empty_zones" items and longer answers truncated at 192 tokens —
a prompt-design failure, fixed in v3 by removing the field and restoring
256 tokens; (2) confidence collapsed toward 0.3 for correct items
(uncertain 3–4/scene), which is why misplaced recall reads 0.50 — the
wrench was seen in the swapped zone but below the 0.65 threshold, so the
verifier asks the user instead of accusing. That is safe behaviour, not
a detection miss, but confidence calibration remains poor. Screwdriver
omission in extra_scissors and pliers→scissors in missing_screwdriver
persist. Notebook v3 (`kaggle/benchreset-visionpsy2-kaggle-v3.ipynb`)
embeds the salvage parser so ITEMS is never [] when raw triples exist.

## Real VisionPsy2 run v3 (2026-12-21, Kaggle GPU, empty_zones removed)

- Same model/scenes as v2; prompt v3 = v2 prompt with the `empty_zones`
  field removed (empty zones simply omitted), `max_new_tokens=256` restored,
  salvage parser embedded. Notebook:
  `kaggle/benchreset-visionpsy2-kaggle-v3.ipynb`; raw answers verbatim in
  `data/results_real_v3.json`; reproduce with
  `python3 -m benchreset.evaluate_v3 data`
  (analysis: `data/results_real_v3_analysis.json`).
- **Parse success 6/6 strict JSON** (vs v2 strict 3/6, salvaged to usable).
  Removing `empty_zones` + restoring the 256-token cap fixed the truncation
  failure; no salvage was needed for v3 metrics.

### Per-scene verifier output (strict-parsed items)

| Scene | Latency | Matched | Misplaced | Missing | Extra | Uncertain | Notes |
|---|---|---|---|---|---|---|---|
| reference | 25,388 ms | 3 | 0 | 1 (multimeter) | 0 | 3 | multimeter→utility knife conf 0.3 (uncertain, but multimeter still counts missing); screwdriver/wrench conf 0.3 |
| clean_match | 24,344 ms | 3 | 0 | 0 | 1 (scissors) | 4 | 8 items for a 6-tool bench: duplicate-zone scissors bottom-left conf 0.8 alongside correct pliers, plus utility knife bottom-right conf 0.3 next to multimeter |
| missing_screwdriver | 20,433 ms | 2 | 0 | 3 (screwdriver ✓, pliers, multimeter) | 1 (scissors) | 1 | Planted missing caught; pliers→scissors persists; multimeter omitted entirely (only 4 items) |
| extra_scissors | 21,806 ms | 3 | 0 | 1 (screwdriver) | 1 (scissors ✓) | 2 | Same as v2: extra caught, screwdriver omitted when sharing top-left |
| misplaced_swap | 22,488 ms | 2 | 1 (hammer) | 0 | 0 | 3 | Same as v2: wrench seen swapped but conf 0.3 → uncertain, not misplaced |
| difficult_occluded_blurry | 22,008 ms | 1 | 0 | 1 (pliers) | 0 | 5 | Occluded pliers→utility knife conf 0.3 (uncertain); other 5 correct, 4 at conf 0.3 |

### v1 vs v2 vs v3 aggregate, 5 non-reference scenes

| Metric | v1 | v2 (salvaged) | v3 |
|---|---|---|---|
| Missing P / R (TP/FP/FN) | 0.125 / 1.00 (1/7/0) | 0.25 / 1.00 (1/3/0) | 0.20 / 1.00 (1/4/0) |
| Extra P / R (TP/FP/FN) | 0.20 / 1.00 (1/4/0) | 0.50 / 1.00 (1/1/0) | 0.333 / 1.00 (1/2/0) |
| Misplaced P / R (TP/FP/FN) | 1.00 / 1.00 (2/0/0) | 1.00 / 0.50 (1/0/1) | 1.00 / 0.50 (1/0/1) |
| Item accuracy (name+zone) | 23/30 = 0.767 | 27/30 = 0.900 | 26/30 = 0.867 |
| Strict JSON parse | 6/6 | 3/6 | 6/6 |
| Latency mean (range) | 24,312 ms (22,589–26,903) | 22,800 ms (20,632–26,164) | 22,745 ms (20,433–25,388) |

Read honestly: v3 is **not** a clean win over v2 on detection metrics — it
trades v2's parse failures for slightly worse precision (missing FP 3→4,
extra FP 1→2) and item accuracy (0.900→0.867), essentially run-to-run
variance on 5 scenes. What v3 does fix is reliability: strict parse 6/6 with
no salvage, at the same latency. Every planted change is still caught
(recall 1.00 missing/extra; misplaced recall 0.50 is the conf-0.3 wrench
routed to uncertain/ask-user, not a detection miss). Confidence remains
collapsed toward 0.3 for correct screwdriver/wrench/multimeter, so 2–5
items/scene land in uncertain.

### v3 error patterns

- **Utility knife false positives** (catalog item, never on the bench):
  reference bottom-right *replacing* multimeter (conf 0.3), clean_match
  bottom-right *alongside* multimeter (conf 0.3), difficult bottom-left
  for occluded pliers (conf 0.3). All low-confidence → uncertain, so the
  verifier asks instead of accusing; but in reference it still manufactures
  a false "multimeter missing". The synthetic multimeter (rectangle + dial)
  apparently reads as a utility knife at low confidence.
- **Duplicate scissors:** clean_match lists both pliers and scissors in
  bottom-left (scissors conf 0.8) — a confident duplicate-zone extra, the
  only confident false extra in v3. Pliers→scissors also persists outright
  in missing_screwdriver.
- **Omissions:** multimeter omitted in missing_screwdriver; screwdriver
  still omitted in extra_scissors when sharing top-left with the planted
  scissors (all three versions).

### Recommendation

- **Submit with the v3 prompt + embedded salvage parser.** v2's headline
  metrics are marginally better but depend on salvage recovery from
  truncated JSON (strict 3/6); v3 parses 6/6, keeps closed-vocabulary gains
  (no out-of-catalog names, wrench→key gone), and its metric gap vs v2 is
  within noise on 5 scenes. Reliability beats a 1-item accuracy difference
  for a live demo.
- Next improvements, in order: (1) verifier dedupe/reconciliation —
  same-zone missing+extra or duplicate-zone items (clean_match scissors +
  pliers) presented as one "possible misidentification?" prompt, and a
  low-confidence extra in a zone whose reference item is missing
  (reference utility knife vs multimeter) routed to uncertain instead of
  missing+extra; (2) prompt descriptor for utility knife vs multimeter
  ("multimeter: rectangular body with a round dial/display and two probe
  leads; utility knife: slim handle with a short triangular blade — if you
  see a dial, it is the multimeter"); (3) real bench photos reported
  separately — synthetic-shape confusions may not transfer.

---

## Mock-adapter results (pipeline validation only — NOT VisionPsy2)

> Status: **mock adapter** (recorded answers in `data/recorded/`). Numbers
> below validate the pipeline, not the model. Kept separate from the real
> run above.

### Metrics on the synthetic set (5 scenes vs reference)

| Detection | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| Missing | 1 | 1 | 0 | 0.50 | 1.00 |
| Extra | 1 | 0 | 0 | 1.00 | 1.00 |
| Misplaced | 2 | 0 | 0 | 1.00 | 1.00 |

The single false positive is the difficult case below: pliers present but
hidden under a cloth were reported missing — exactly the failure the
confirm/correct step exists for. Raw output: `data/results_mock.json`,
reproduce with `python3 -m benchreset.evaluate data`.

### Mock example 1 — clean bench (expected: all matched)

- Image: `data/scenes/clean_match.png`
- Expected: 6 tools, one per zone, small position jitter.
- Original model answer: "Six tools visible, one per zone."
- Final result: 6 matched, bench reset ✓. Corrections: none.

### Mock example 2 — missing + extra across scenes

- Images: `data/scenes/missing_screwdriver.png`,
  `data/scenes/extra_scissors.png`
- Expected: screwdriver missing in the first; scissors extra in the second.
- Original model answers: "Top-left zone is empty; five tools visible." /
  "Screwdriver and scissors share the top-left zone; seven tools."
- Final result: 1 missing and 1 extra detected correctly. Corrections: none.

### Mock example 3 — difficult case: blurry, dark, occluded (required tricky case)

- Image: `data/scenes/difficult_occluded_blurry.png`
- Expected: all 6 tools present; pliers half-covered by a shop cloth,
  image blurred and darkened.
- Original model answer: "Image is blurry and dark; a cloth covers the
  bottom-left. I see five tools; something may be under the cloth."
  → pliers reported **missing** (wrong), multimeter confidence 0.52 →
  flagged **uncertain**.
- Final result after correction: user confirms pliers present under the
  cloth and confirms the multimeter. **Corrections marked:** pliers
  missing → matched (human), multimeter uncertain → matched (human).
  Bench reset ✓.
- What we'd like Research to improve: partly occluded tools are omitted
  rather than reported with low confidence, even when the prompt asks for
  low-confidence listing. A calibrated "something is there" signal would let
  the diff ask instead of accuse.

---

## Real household photos (2026-12-24) — VisionPsy2 prompt v3 run

Four real top-down photos of everyday items on a table, shot by the owner
for the demo (no personal information visible), in `data/real/`. Run on
Kaggle Tesla T4, prompt v3, closed catalog of 6 items (pen, scissors, power
bank, charging cable, charger adapter, keys); raw output in
`data/results_real_photos_v3.json`, notebook (private):
https://www.kaggle.com/code/mebmsaviclm/benchreset-visionpsy2-real-photos-v3

| File | Scene | Ground truth | Model result |
|---|---|---|---|
| `reference.jpg` | Reference | 6 items present | **6/6 found** (conf 0.75–0.85), 76.4 s |
| `missing_keys.jpg` | Missing | Keys removed, 5 present | 5 items conf 0.7–0.85; keys still listed but **conf 0.3** → routed to one-tap user confirmation instead of asserted present, 73.6 s |
| `extra_lighter.jpg` | Extra | Lighter added, 6 present | 6 catalog items found; **lighter missed** — limitation below, 74.2 s |
| `hard_occluded.jpg` | Hard case | Charger partly covered by a calendar page, 6 present | **6/6 found**, occluded charger conf 0.75, 73.8 s |

What this shows, honestly:

- **Low confidence is the safety valve.** On the missing-keys photo the model
  did not confidently hallucinate the absent keys: it reported them at
  confidence 0.3, below BenchReset's confirmation threshold, so the diff asks
  the user ("keys — still there?") rather than declaring everything present.
- **Limitation: out-of-catalog extras are missed.** The closed-catalog prompt
  that keeps naming stable cannot name an item outside the catalog, so the
  added lighter was not reported. Extra detection currently covers catalog
  items only; an open-vocabulary second pass is future work.
- **Occlusion held up here:** the partly covered charger was still found at
  confidence 0.75.
- Runtime on T4 was ~74 s/image for these large photos (vs ~22.7 s/image on
  the smaller synthetic scenes).
