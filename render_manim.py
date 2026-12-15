"""Render selected CreditFlow scenes to manim/m1.mp4 ... manim/m5.mp4."""

from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SCENES = {
    "m1": "M1ResidualsGD",
    "m2": "M2PolynomialRidge",
    "m3": "M3SigmoidLoss",
    "m4": "M4NonlinearBoundary",
    "m5": "M5Neighbors",
}


def render(key: str) -> None:
    scene = SCENES[key]
    media = ROOT / "manim" / "media"
    subprocess.run(
        [sys.executable, "-m", "manim", "-qm", "--media_dir", str(media),
         str(ROOT / "manim" / f"{key}.py"), scene],
        cwd=ROOT,
        check=True,
    )
    matches = list((media / "videos" / key).rglob(f"{scene}.mp4"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one rendered MP4 for {scene}, found {len(matches)}")
    destination = ROOT / "manim" / f"{key}.mp4"
    shutil.copy2(matches[0], destination)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    keys = sys.argv[1:] or list(SCENES)
    unknown = set(keys) - SCENES.keys()
    if unknown:
        raise SystemExit(f"Unknown scene(s): {', '.join(sorted(unknown))}")
    for key in keys:
        render(key)
