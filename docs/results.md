# Results

## Test data

`make_photos.py` renders overhead photos with a known answer for every coin: position, size and denomination.

- **Tables:** wood, white paper, coloured cloth and stone.
- **Scale:** 5.5–9 px per mm, a phone held about 25–45 cm above the table.
- **Coins:** 4–15 per photo, at their true relative sizes. Each has metal shading, a raised rim lit on one side, embossed relief and a soft shadow. A quarter of the coins are placed touching or nearly touching.
- **Reference card:** an ID-1 card at a random angle in 3 of every 4 photos, in one of four colours, with printed lines.
- **Light and camera:** a warm, neutral or cool colour cast, uneven brightness, slight blur, sensor noise and JPEG compression.

Three separate sets were used, so the final numbers are not tuned to the photos they are measured on:

1. **Development set** (seeds 0–39, 40 photos): all thresholds were tuned here.
2. **First test set** (seeds 1000–1059): run once. It gave 58/60 exact totals and showed two kinds of mistake (below), which were then fixed.
3. **Final test set** (seeds 2000–2059, 60 photos, 595 coins): generated after the last change and run once. **These are the numbers reported.**

```bash
python make_photos.py -o test --seed 2000 -n 60
python evaluate.py test/
```

## Main table (final test set)

| Setting | Precision | Recall | Median diameter error (mm) | Median scale error | Denomination correct | Exact total | Mean total error (EGP) |
|---|---|---|---|---|---|---|---|
| Full pipeline | 100.0% | 100.0% | 0.06 | 0.34% | 100.0% | 60/60 | 0.00 |
| No radius refinement | 100.0% | 100.0% | 0.53 | 0.46% | 97.1% | 57/60 | 0.06 |
| No colour check | 99.8% | 100.0% | 0.06 | 0.34% | 84.0% | 26/60 | 0.51 |
| No card (self-calibrating) | 100.0% | 100.0% | 0.06 | 0.19% | 100.0% | 60/60 | 0.00 |

All 595 coins were found and named correctly: 171 × 1 EGP, 190 × 25 pt, 213 × 50 pt and 21 × 50 pt (2005).

## What each part is worth

- **Colour check (the stretch goal):** the largest effect. Without it, a 25 mm coin is always called a pound, so every old 50 pt coin is wrong. Exact totals drop from 60 to 26 of 60. With size alone there is also no two-metal coin to calibrate from, so photos without a card fall back to the weaker size-ratio search.
- **Radius refinement:** cuts the size error about 9×, from 0.53 to 0.06 mm, and lifts exact totals from 57 to 60. The coins differ by 2 mm and the raw Hough radius is usually within about 0.6 mm, so refinement is what turns "usually right" into "right".
- **The card:** on these photos the coins calibrate themselves as well as the card does. A two-metal pound appears in most photos, and its 25 mm diameter fixes the scale. The card still matters when no pound is in the photo: then only the size-ratio search is left, which an unusual mix of coins can fool.

## Scale source used (full pipeline, final test set)

| Source | Photos |
|---|---|
| Reference card | 39 |
| Two-metal pound coin | 20 |
| Size-ratio search | 1 |

The card was found in 39 of the 45 photos that had one, with no false cards. The 6 misses were mostly low-contrast pairs: a white card on light-grey paper, two cream cards on peach paper, a blue card and a black card on navy cloth, and an orange card on wood. All 6 photos were then calibrated from the coins and still gave the exact total. **Tip:** use a card that stands out from the table.

## Mistakes found on the first test set, and the fixes

| Mistake | Cause | Fix |
|---|---|---|
| 4 × 50 pt read as 50 pt (2005), all in one photo | the scale came from one pound coin that was measured slightly small, so every coin in the photo looked 7 % too big | the scale from a pound coin is now only a starting point: a search within ±12 % lets every coin in the photo vote |
| 2 × 1 EGP read as 25 pt | the outline was measured at the inner edge of the rim (21.7 mm), and a size error of 3 mm outweighed one colour mismatch | a colour mismatch now costs 4 (more than the 2 mm between sizes), so a clearly two-metal coin is not overruled by size |

After the fixes, the first test set also scores 60/60 exact totals.

## My own photos

*To be added: coins on a desk at home, with and without my student ID card as the reference.*
