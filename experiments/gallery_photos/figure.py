"""Draw docs/finding.png: searches that were right with one photo and wrong with all photos."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

IMAGES = Path("data/abo/images/small")
# Query photo, photo that wins with all photos in the index, main photo of the right product.
# Chosen by hand for readability from the 478 such searches that diagnose.py counts.
CASES = [
    ("4c/4c497c7f.jpg", "8a/8a03f8b0.jpg", "33/3359ced6.jpg"),
    ("8f/8f095f87.jpg", "e9/e9e24429.jpg", "0c/0c3f3bb6.jpg"),
    ("d6/d60369d9.jpg", "8e/8ec783df.jpg", "c5/c5349085.jpg"),
    ("e5/e574e6a9.jpg", "af/af7907df.jpg", "47/476efa84.jpg"),
    ("a9/a9dc27b3.jpg", "d6/d618689f.jpg", "73/7310915d.jpg"),
]
ROWS = [("Search photo", "black"), ("Ranked first", "#b3261e"), ("Right product", "#17693a")]
SIDE, GAP, LEFT = 200, 16, 190

size = (LEFT + len(CASES) * (SIDE + GAP), GAP + len(ROWS) * (SIDE + GAP))
sheet = Image.new("RGB", size, "white")
draw = ImageDraw.Draw(sheet)
for row, (label, color) in enumerate(ROWS):
    top = GAP + row * (SIDE + GAP)
    draw.text((GAP, top + SIDE // 2), label, color, ImageFont.load_default(24), anchor="lm")
    for column, case in enumerate(CASES):
        photo = Image.open(IMAGES / case[row]).convert("RGB")
        left = LEFT + column * (SIDE + GAP)
        sheet.paste(ImageOps.pad(photo, (SIDE, SIDE), color="white"), (left, top))
        draw.rectangle((left - 2, top - 2, left + SIDE + 1, top + SIDE + 1), outline=color, width=2)
sheet.save(sys.argv[1], optimize=True)
