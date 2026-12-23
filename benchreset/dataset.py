"""Synthetic top-down workbench scenes rendered with Pillow.

Tools are distinct shapes/colors with NO text labels, so the task is vision,
not OCR. Deterministic: same seed -> same images and ground truth.
Zones form a 3x2 grid over a 960x640 bench.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

W, H = 960, 640
ZONES = ["top-left", "top-center", "top-right",
         "bottom-left", "bottom-center", "bottom-right"]
ZONE_CENTERS = {z: (160 + 320 * (i % 3), 160 + 320 * (i // 3))
                for i, z in enumerate(ZONES)}

CATALOG = ["screwdriver", "hammer", "wrench", "pliers",
           "tape measure", "utility knife", "multimeter", "scissors"]

REFERENCE = [  # (tool, zone)
    ("screwdriver", "top-left"), ("hammer", "top-center"),
    ("wrench", "top-right"), ("pliers", "bottom-left"),
    ("tape measure", "bottom-center"), ("multimeter", "bottom-right"),
]


def _rot(points, cx, cy, deg):
    r = math.radians(deg)
    return [(cx + x * math.cos(r) - y * math.sin(r),
             cy + x * math.sin(r) + y * math.cos(r)) for x, y in points]


def draw_tool(d, name, cx, cy, angle=0, scale=1.0):
    s = scale
    if name == "screwdriver":
        d.polygon(_rot([(-70*s, -6*s), (30*s, -6*s), (30*s, 6*s), (-70*s, 6*s)], cx, cy, angle), fill=(180, 180, 190))
        d.rounded_rectangle([cx+28*s, cy-16*s, cx+95*s, cy+16*s], 12*s, fill=(200, 40, 40))
    elif name == "hammer":
        d.polygon(_rot([(-80*s, -9*s), (45*s, -9*s), (45*s, 9*s), (-80*s, 9*s)], cx, cy, angle), fill=(160, 110, 60))
        d.rounded_rectangle([cx+35*s, cy-42*s, cx+85*s, cy+42*s], 8*s, fill=(90, 90, 100))
    elif name == "wrench":
        d.polygon(_rot([(-75*s, -10*s), (40*s, -10*s), (40*s, 10*s), (-75*s, 10*s)], cx, cy, angle), fill=(150, 155, 165))
        d.ellipse([cx+35*s, cy-38*s, cx+105*s, cy+38*s], outline=(150, 155, 165), width=int(16*s))
    elif name == "pliers":
        for sign in (-1, 1):
            d.polygon(_rot([(-85*s, sign*26*s), (10*s, sign*4*s), (70*s, sign*10*s),
                            (70*s, sign*22*s), (0, sign*14*s), (-85*s, sign*40*s)], cx, cy, angle),
                      fill=(40, 90, 180) if sign < 0 else (60, 120, 210))
        d.ellipse([cx-8*s, cy-8*s, cx+8*s, cy+8*s], fill=(70, 70, 80))
    elif name == "tape measure":
        d.rounded_rectangle([cx-55*s, cy-50*s, cx+55*s, cy+50*s], 18*s, fill=(240, 190, 30))
        d.ellipse([cx-30*s, cy-30*s, cx+30*s, cy+30*s], fill=(50, 50, 55))
        d.rectangle([cx+50*s, cy-8*s, cx+95*s, cy+8*s], fill=(220, 220, 210))
    elif name == "utility knife":
        d.polygon(_rot([(-80*s, -14*s), (40*s, -14*s), (95*s, 0), (40*s, 14*s), (-80*s, 14*s)], cx, cy, angle), fill=(30, 160, 90))
        d.rectangle([cx-70*s, cy-6*s, cx+30*s, cy+6*s], fill=(20, 110, 60))
    elif name == "multimeter":
        d.rounded_rectangle([cx-50*s, cy-75*s, cx+50*s, cy+75*s], 14*s, fill=(235, 120, 25))
        d.rectangle([cx-35*s, cy-60*s, cx+35*s, cy-25*s], fill=(200, 225, 200))
        d.ellipse([cx-28*s, cy-5*s, cx+28*s, cy+51*s], fill=(45, 45, 50))
    elif name == "scissors":
        for sign in (-1, 1):
            d.polygon(_rot([(0, 0), (95*s, sign*30*s), (95*s, sign*16*s)], cx, cy, angle), fill=(190, 195, 205))
            d.ellipse([cx-75*s, cy+sign*38*s-20*s, cx-35*s, cy+sign*38*s+20*s],
                      outline=(130, 40, 160), width=int(9*s))
    else:
        raise ValueError(name)


def render_scene(items, seed=42, jitter=0, occlude=None, blur=0, darken=1.0):
    rng = random.Random(seed)
    img = Image.new("RGB", (W, H), (105, 82, 58))  # bench wood
    d = ImageDraw.Draw(img)
    for x in range(0, W, 80):  # planks
        d.line([(x, 0), (x, H)], fill=(95, 74, 52), width=2)
    for i in range(1, 3):  # zone grid, faint
        d.line([(320*i, 0), (320*i, H)], fill=(125, 100, 72), width=3)
    d.line([(0, 320), (W, 320)], fill=(125, 100, 72), width=3)
    for name, zone in items:
        cx, cy = ZONE_CENTERS[zone]
        if jitter:
            cx += rng.randint(-jitter, jitter)
            cy += rng.randint(-jitter, jitter)
        draw_tool(d, name, cx, cy, angle=rng.choice([-12, -6, 0, 6, 12]))
    if occlude:  # shop cloth covering part of a zone
        cx, cy = ZONE_CENTERS[occlude]
        d.rounded_rectangle([cx-110, cy-20, cx+60, cy+120], 20, fill=(70, 105, 140))
        for i in range(-100, 60, 18):
            d.line([(cx+i, cy-15), (cx+i, cy+115)], fill=(60, 92, 125), width=3)
    if darken != 1.0:
        img = img.point(lambda v: int(v * darken))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    return img


def scene_specs():
    ref = list(REFERENCE)
    swap = [(n, {"top-center": "top-right", "top-right": "top-center"}.get(z, z))
            for n, z in ref]
    return {
        "reference": dict(items=ref, note="Reference bench, 6 tools."),
        "clean_match": dict(items=ref, jitter=18,
                            note="Same tools, small position jitter. Expect: all matched."),
        "missing_screwdriver": dict(
            items=[i for i in ref if i[0] != "screwdriver"],
            note="Screwdriver gone. Expect: 1 missing."),
        "extra_scissors": dict(
            items=ref + [("scissors", "top-left")],
            note="Scissors added next to screwdriver. Expect: 1 extra."),
        "misplaced_swap": dict(
            items=swap, note="Hammer and wrench swapped zones. Expect: 2 misplaced."),
        "difficult_occluded_blurry": dict(
            items=ref, occlude="bottom-left", blur=2.2, darken=0.78,
            note="Difficult case: pliers half-covered by a shop cloth, image "
                 "blurry and dark. Expect: pliers hard to see."),
    }


# Recorded mock model answers. Mostly correct; the difficult scene includes
# realistic mistakes: pliers missed entirely, multimeter low confidence.
def recorded_answers():
    def inv(items, raw):
        return {"model": "mock-recorded", "raw_answer": raw,
                "items": [{"name": n, "zone": z, "confidence": c}
                          for n, z, c in items]}
    base = [(n, z, 0.93) for n, z in REFERENCE]
    answers = {}
    for scene in ("reference", "clean_match"):
        answers[scene] = inv(base, "Six tools visible, one per zone.")
    answers["missing_screwdriver"] = inv(
        [i for i in base if i[0] != "screwdriver"],
        "Top-left zone is empty; five tools visible.")
    answers["extra_scissors"] = inv(
        base + [("scissors", "top-left", 0.88)],
        "Screwdriver and scissors share the top-left zone; seven tools.")
    answers["misplaced_swap"] = inv(
        [(n, {"top-center": "top-right", "top-right": "top-center"}.get(z, z), c)
         for n, z, c in base],
        "Hammer is top-right, wrench is top-center.")
    answers["difficult_occluded_blurry"] = inv(
        [(n, z, 0.52 if n == "multimeter" else 0.81)
         for n, z, c in base if n != "pliers"],
        "Image is blurry and dark; a cloth covers the bottom-left. "
        "I see five tools; something may be under the cloth.")
    return answers


def generate(out_dir, seed=42):
    out = Path(out_dir)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    (out / "recorded").mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "catalog": CATALOG, "scenes": {}}
    answers = recorded_answers()
    for name, spec in scene_specs().items():
        img = render_scene(spec["items"], seed=seed,
                           jitter=spec.get("jitter", 0),
                           occlude=spec.get("occlude"),
                           blur=spec.get("blur", 0),
                           darken=spec.get("darken", 1.0))
        img.save(out / "scenes" / f"{name}.png")
        gt = {"scene": name, "note": spec["note"],
              "items": [{"name": n, "zone": z} for n, z in spec["items"]]}
        (out / "scenes" / f"{name}.json").write_text(json.dumps(gt, indent=2))
        (out / "recorded" / f"{name}.json").write_text(
            json.dumps(answers[name], indent=2))
        manifest["scenes"][name] = gt
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "data"
    m = generate(target)
    print(f"Generated {len(m['scenes'])} scenes in {target}")
