"""Decode all final MP4 frames and save contact sheets for visual review."""

from pathlib import Path

import cv2
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent / "manim"
REVIEW = ROOT / "review"
REVIEW.mkdir(exist_ok=True)

for key in ("m1", "m2", "m3", "m4", "m5"):
    video = ROOT / f"{key}.mp4"
    if not video.exists():
        continue
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indexes = {round((expected - 1) * fraction) for fraction in (0.15, 0.40, 0.70, 0.95)}
    selected = []
    count = 0
    while True:
        okay, frame = capture.read()
        if not okay:
            break
        if count in indexes:
            selected.append((count / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        count += 1
    capture.release()
    if count != expected or count == 0 or len(selected) != 4:
        raise RuntimeError(f"Decode failed for {video}: {count}/{expected} frames")
    sheet = Image.new("RGB", (width * 2, (height + 30) * 2), "#111111")
    draw = ImageDraw.Draw(sheet)
    for slot, (second, frame) in enumerate(selected):
        x = (slot % 2) * width
        y = (slot // 2) * (height + 30)
        sheet.paste(frame, (x, y + 30))
        draw.text((x + 8, y + 7), f"{key.upper()}  {second:.1f} s", fill="white")
    sheet.save(REVIEW / f"{key}_contact.png")
    print(f"{key}: {count} frames, {fps:.2f} fps, {count / fps:.2f} s, "
          f"{width}x{height}, {width / height:.5f}:1, full decode OK")
