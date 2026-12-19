"""Count Egyptian coins in a photo.

    python run.py photo.jpg                     # prints the count and total, saves photo_counted.jpg
    python run.py photos/*.jpg -o results/      # many photos
    python run.py photo.jpg --no-card           # ignore any card, calibrate from the coins
    python run.py photo.jpg --px-per-mm 7.4     # scale known from your camera set-up

Put a bank card, student ID or any ID-1 card (85.6 x 54 mm) flat in the
photo for the most reliable scale. Take the photo from straight above.
"""
import argparse
import json
from pathlib import Path

import cv2

from coins.count import count, draw
from coins.spec import COINS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+")
    ap.add_argument("-o", "--outdir", default=None, help="where to save the annotated photos")
    ap.add_argument("--no-card", action="store_true", help="do not look for a reference card")
    ap.add_argument("--no-colour", action="store_true", help="size only (no gold/silver check)")
    ap.add_argument("--px-per-mm", type=float, default=None, help="known scale, skips calibration")
    ap.add_argument("--json", action="store_true", help="also save the result as JSON")
    a = ap.parse_args()

    for p in a.photos:
        img = cv2.imread(p)
        if img is None:
            print(f"{p}: cannot read")
            continue
        res = count(img, use_card=not a.no_card, use_colour=not a.no_colour, px_per_mm=a.px_per_mm)
        parts = ", ".join(f"{res.counts[c.name]} x {c.name}" for c in COINS if c.name in res.counts)
        print(f"{p}: {len(res.coins)} coins = {res.total:.2f} EGP  ({parts or 'none'})  "
              f"[scale from {res.scale_source}]")
        out = Path(a.outdir) if a.outdir else Path(p).parent
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(p).stem
        cv2.imwrite(str(out / f"{stem}_counted.jpg"), draw(img, res))
        if a.json:
            (out / f"{stem}_counted.json").write_text(json.dumps({
                "total_egp": res.total, "counts": res.counts, "scale_source": res.scale_source,
                "px_per_mm": res.px_per_mm,
                "coins": [{"x": f.x, "y": f.y, "diameter_mm": round(f.diameter_mm, 2), "coin": f.coin.name}
                          for f in res.coins]}, indent=2))


if __name__ == "__main__":
    main()
