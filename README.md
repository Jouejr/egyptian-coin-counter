# Egyptian Coin Counter & Sorter

Put Egyptian coins on a table, take one photo from above, and this tool finds every coin, tells you which denomination each one is, and adds up the total in EGP. It sorts coins **by size**, so it first works out how many pixels make one millimetre. It does that from any bank or ID card in the photo, or, with no card, from the coins themselves. A **colour check** (gold vs silver) then tells apart the two coins that are both 25 mm: the 1-pound coin and the old 2005 50-piastre coin.

![demo](docs/demo.webp)
*13 coins on a test photo, counted as 6.75 EGP (correct). The pink outline is the reference card used for the scale.*

## Key results

**My own photos** (10 phone photos on a wooden desk, 26 coins, taken by hand and slightly tilted):

![real photo](docs/real_demo.webp)
*One of my photos: 3 coins counted as 2.50 EGP (correct).*

| Test | Result |
|------|--------|
| Coins found | **26 / 26**, no false coins |
| Total in EGP | **exactly right in 10 / 10 photos** |
| Denomination | all 18 pound coins right; the 50 pt coin was named "50 pt" in 6 of 8 photos and "50 pt (2005)" in 2 (same value) |

**Synthetic photos with known answers** (60 test photos made after the last code change and run once, 524 coins, 4 denominations, 4 table types, warm/cool/neutral light, touching coins, a card in 3 of 4 photos):

| Test | Result |
|------|--------|
| Coins found | **99.6 %** precision, **100 %** recall |
| Coin size measured | **0.07 mm** median error |
| Denomination | **99.8 %** of coins correct |
| Total in EGP | **exactly right in 59 / 60 photos** |
| Without a card (self-calibrating) | 57 / 60 exact, scale within 0.12 % |
| Without the colour check | only 26 / 60 exact: size alone cannot split the two 25 mm coins |
| Without radius refinement | 43 / 60 exact, size error 0.53 mm |

About 1–3 s per photo on 2 CPU cores. Full tables and ablations: [`docs/results.md`](docs/results.md).

## Run it

```bash
pip install -r requirements.txt
python run.py my_coins/photo.jpg                 # prints the total, saves photo_counted.jpg
python run.py my_coins/*.jpg -o output/ --json   # many photos, plus a JSON per photo
python run.py photo.jpg --no-card                # calibrate from the coins only
python make_photos.py -o synthetic -n 40         # synthetic photos with known answers
python evaluate.py synthetic/                    # score it, with ablations
python -m pytest -q                              # 16 tests
```

**Taking photos:** shoot from **straight above**, about 30–40 cm high, on a plain table. Keep the coins apart if you can (touching is fine, stacked is not). For the most reliable scale, lay a **bank card, student ID or any ID-1 card** (85.6 × 54 mm) flat in the photo, ideally one that stands out from the table, with no glare on it and not touching a coin.

## The coins

| Coin | Diameter | Metal | How it is told apart |
|------|----------|-------|----------------------|
| 25 piastres | 21 mm | silver (nickel) | smallest |
| 50 piastres | 23 mm | gold (brass) | middle size |
| 1 pound | 25 mm | gold centre, silver ring | size **and** the two-metal look |
| 50 piastres (2005) | 25 mm | gold all over | same size as the pound, so **colour only** |

## Pipeline

| # | Stage | Technique | File |
|---|-------|-----------|------|
| 1 | Card + tilt correction | Candidate outlines from regions whose colour differs from the table, and from edges in L, a and b. A 4-sided convex outline with roughly the card's proportions and near-right corners is kept; each side is snapped to the sharpest edge and fitted as a line. The **homography** that turns the card back into an exact 85.6 × 54 mm rectangle also undoes the phone's tilt for every coin on the table, so coins are measured in that corrected view. If that view loses coins, the card is not trusted | `coins/detect.py`, `coins/count.py` |
| 2 | Candidate coins | **Gaussian blur → HoughCircles** (gradient variant). With a known scale, the radius search is limited to 18–28 mm coins | `coins/detect.py` |
| 3 | Exact size | 90 rays from each centre; only the edge strength **across** the circle counts. The **median over rays** at each radius keeps full circles (the coin's outline) and drops wood grain, a card edge or a neighbour, which hit only some rays. A pound whose brass centre Hough locked onto is caught by a second circle further out with grey nickel between. Then per-ray sub-pixel edges and a least-squares circle with outlier rejection | `coins/detect.py` |
| 4 | Gold or silver | Yellowness (b* in CIE Lab) of each coin's centre and ring. A coin whose centre is clearly yellower than its own ring is a 1-pound coin. The other coins are compared with each other, not with a fixed number, so a warm lamp does not turn silver into gold | `coins/classify.py` |
| 5 | Scale with no card | A two-metal coin can only be the 25 mm pound, so it gives the scale. Failing that, a 1-D search for the scale that best fits all coins to the known sizes | `coins/classify.py` |
| 6 | Denomination | Nearest known diameter, plus a penalty for each colour mismatch | `coins/classify.py` |
| 7 | Total | Sum of values, plus an annotated photo | `coins/count.py` |

## Project layout

```
coins/spec.py       coin sizes and metals, card size
coins/detect.py     card, Hough circles, radius refinement
coins/classify.py   colour, gold/silver, scale without a card, denomination
coins/count.py      the full pipeline + drawing
run.py              command-line tool       make_photos.py   synthetic photos with ground truth
evaluate.py         metrics + ablations     tests/
```

## Known limits

- **Camera tilt** makes near coins look bigger than far ones. On my photos the same coin measured anywhere from 25 to 30 mm across the frame when no card corrected it. The totals were still right because the colour check (two-metal / gold / silver) decides the value; size only separates the two 50 pt versions, which are worth the same. A card fixes the tilt, but the card was usable in only 2 of the 7 photos that had one (glare, a black card on dark wood grain, a coin touching the card).
- **The new 2026 1-pound coin** (21 mm, brass-plated steel, single metal) is not in the table. Telling it from the 23 mm 50 pt needs size within about 0.5 mm, which tilted hand-held photos do not give. It needs a straight-down photo and a card.
- **Stacked or overlapping coins** are not handled. Touching coins are fine.
- **Very worn or dirty coins** can lose the gold/silver difference.
- **Four coin types only:** 25 pt, 50 pt, 1 EGP (all designs, including commemoratives) and the old 2005 50 pt. Others can be added in `coins/spec.py`.

## License

MIT
