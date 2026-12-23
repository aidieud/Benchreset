"""Model adapters: VisionPsy2 is the eyes. Nothing in here diffs inventories.

Interface contract for every adapter:
    analyze(image_path, catalog) -> Inventory
where Inventory.items is a list of DetectedItem(name, zone, confidence)
and Inventory.raw_answer is the model's verbatim answer (kept for RESULTS.md
so judges can see the original model output next to the corrected result).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class DetectedItem:
    name: str
    zone: str  # one of ZONES
    confidence: float = 1.0  # 0..1, model's own certainty if available

    def to_dict(self):
        return asdict(self)


@dataclass
class Inventory:
    items: list
    raw_answer: str = ""
    model: str = "unknown"
    latency_ms: float = 0.0
    image: str = ""

    def to_dict(self):
        return {
            "image": self.image,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 1),
            "raw_answer": self.raw_answer,
            "items": [i.to_dict() for i in self.items],
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            items=[DetectedItem(**i) for i in d.get("items", [])],
            raw_answer=d.get("raw_answer", ""),
            model=d.get("model", "unknown"),
            latency_ms=d.get("latency_ms", 0.0),
            image=d.get("image", ""),
        )


ZONES = ["top-left", "top-center", "top-right",
         "bottom-left", "bottom-center", "bottom-right"]

# Prompt v3 (2026-12-21): v2 closed vocabulary + disambiguation + confidence
# 0.85, but empty_zones field REMOVED (v2 model emitted zone="empty_zones"
# items / truncated JSON; strict parser returned [] in 3/6 scenes). Empty
# zones are simply omitted. Same text as kaggle/benchreset-visionpsy2-kaggle-v3.ipynb.
# Parsing: benchreset.salvage.parse_items (strict JSON, salvage fallback).
PROMPT_TEMPLATE = (
    "This is a top-down photo of a workbench divided into 6 zones: "
    "top-left, top-center, top-right, bottom-left, bottom-center, bottom-right. "
    "Work zone by zone in that order. For each zone, list every tool in that "
    "zone; a zone may contain more than one tool. If a zone contains no tool, "
    "simply omit that zone; do not add an item for an empty zone. "
    "Use ONLY names from this catalog: {catalog}. Never invent a "
    "name outside the catalog (for example, never answer 'key' or 'blue "
    "object'). If you are unsure which catalog tool something is, pick the "
    "closest catalog name and give it low confidence. Distinguishing notes: "
    "pliers have short gripping jaws and two handles with no finger loops; "
    "scissors have two crossed blades and finger loops. A wrench has an open "
    "jaw or ring at one end; there is no key in the catalog, so a tool that "
    "looks like a key is most likely a wrench. If a tool is partly hidden or "
    "blurry, still list it with low confidence instead of omitting it. "
    "For each tool give its catalog name, its zone, and your confidence as a "
    "number strictly between 0 and 1 (never 0 and never 1; use a low value "
    "such as 0.3 when unsure). Answer as JSON only: "
    '{{"items": [{{"name": "...", "zone": "...", "confidence": 0.85}}]}}.'
)


def build_prompt(catalog):
    return PROMPT_TEMPLATE.format(catalog=", ".join(catalog))


class VisionAdapter:
    name = "base"

    def analyze(self, image_path, catalog):
        raise NotImplementedError


class MockAdapter(VisionAdapter):
    """Recorded-response adapter for offline development and tests.

    Reads <recorded_dir>/<image_stem>.json, shaped like Inventory.to_dict().
    The recorded answers in data/recorded/ deliberately include realistic
    model mistakes (an occluded tool missed, one low-confidence item) so the
    diff + correction workflow can be exercised before the real model runs.
    """

    name = "mock-recorded"

    def __init__(self, recorded_dir):
        self.recorded_dir = Path(recorded_dir)

    def analyze(self, image_path, catalog):
        start = time.time()
        stem = Path(image_path).stem
        path = self.recorded_dir / f"{stem}.json"
        if not path.exists():
            raise FileNotFoundError(f"No recorded response for {stem}: {path}")
        inv = Inventory.from_dict(json.loads(path.read_text()))
        inv.image = str(image_path)
        inv.model = self.name
        inv.latency_ms = (time.time() - start) * 1000
        return inv


class TransformersAdapter(VisionAdapter):
    """Real VisionPsy2-850M via Hugging Face Transformers (not yet wired).

    Integration notes (from the hackathon page):
      - model: qvac/VisionPsy2-850M, stock Qwen3_5ForConditionalGeneration,
        Apache 2.0, no trust_remote_code needed.
      - Put the image BEFORE the question in the chat template.
      - Keep enable_thinking=False as in the official example.
      - Parse the JSON answer into DetectedItem list; keep raw text verbatim.
    Blocked in this pass by design: no weight download / pip installs yet.
    """

    name = "visionpsy2-850m-transformers"

    def __init__(self, model_id="qvac/VisionPsy2-850M", device="cpu"):
        self.model_id = model_id
        self.device = device

    def analyze(self, image_path, catalog):
        raise NotImplementedError(
            "Wire Transformers here: load processor+model once, build messages "
            "[{image}, {text: build_prompt(catalog)}], generate with "
            "enable_thinking=False, parse JSON into Inventory.")


class LlamaCppAdapter(VisionAdapter):
    """Real VisionPsy2 via llama.cpp GGUF (alternative, likely faster on CPU).

    Integration notes: use the official GGUF build + mmproj projector with
    llama-mtmd-cli or llama-cpp-python; same prompt as build_prompt().
    """

    name = "visionpsy2-gguf-llamacpp"

    def __init__(self, model_path=None, mmproj_path=None):
        self.model_path = model_path
        self.mmproj_path = mmproj_path

    def analyze(self, image_path, catalog):
        raise NotImplementedError(
            "Wire llama.cpp here: run the GGUF VLM with the mmproj projector, "
            "same prompt, parse JSON into Inventory.")
