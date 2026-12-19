# Egyptian Coin Counter & Sorter

Put Egyptian coins on a table, take one photo from above, and this tool finds every coin, tells you which denomination each one is, and adds up the total in EGP. It sorts coins **by size**, so it first works out how many pixels make one millimetre. It does that from any bank or ID card in the photo, or, with no card, from the coins themselves. A **colour check** (gold vs silver) then tells apart the two coins that are both 25 mm: the 1-pound coin and the old 2005 50-piastre coin.

![demo](docs/demo.webp)
*13 coins on a test photo, counted as 6.75 EGP (correct). The pink outline is the reference card used for the scale.*

## Key results

Measured on 60 test photos with known answers, made after the last code change and run once (595 coins, 4 denominations, 4 table types, warm/cool/neutral light, touching coins, a card in 3 of 4 photos):

| Test | Result |
|------|--------|
| Coins found | **100 %** precision, **100 %** recall |
| Coin size measured | **0.06 mm** median error |
| Denomination | **100 %** of coins correct (595 / 595) |
| Total in EGP | **exactly right in 60 / 60 photos** |
| Without a card (self-calibrating) | still 60 / 60 exact, scale within 0.2 % |
| Without the colour check | only 26 / 60 exact: size alone cannot split the two 25 mm coins |
| Without radius refinement | 57 / 60 exact, size error 0.53 mm |

About 0.4 s per photo on 2 CPU cores. Full tables and ablations: [`docs/results.md`](docs/results.md).

## Run it

```bash
pip install -r requirements.txt
python run.py my_coins/photo.jpg                 # prints the total, saves photo_counted.jpg
python run.py my_coins/*.jpg -o output/ --json   # many photos, plus a JSON per photo
python run.py photo.jpg --no-card                # calibrate from the coins only
python make_photos.py -o synthetic -n 40         # synthetic photos with known answers
python evaluate.py synthetic/                    # score it, with ablations
python -m pytest -q                              # 15 tests
```

**Taking photos:** shoot from **straight above**, about 30–40 cm high, on a plain table. Keep the coins apart if you can (touching is fine, stacked is not). For the most reliable scale, lay a **bank card, student ID or any ID-1 card** (85.6 × 54 mm) flat in the photo, ideally one that stands out from the table.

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
| 1 | Scale from a card | Edges from L, a and b separately (a card can match the table's brightness but not its colour), then contours. An outline is kept if it has the ID-1 aspect ratio (1.586) and fills its rectangle. Each side is then snapped to the strongest gradient and fitted as a line, which gives the scale to ~0.3 % | `coins/detect.py` |
| 2 | Candidate coins | **Gaussian blur → HoughCircles** (gradient variant). With a known scale, the radius search is limited to 18–28 mm coins | `coins/detect.py` |
| 3 | Exact size | 72 rays from each centre. On each ray it takes the **outermost** strong edge, so the coin's outline wins over the rim, the relief or the line between the two metals. Then a sub-pixel peak, a least-squares re-centre and the median over rays | `coins/detect.py` |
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

- **Only synthetic photos are measured so far.** They have real-looking shading, relief, shadows, lighting casts, noise and JPEG compression, but real coins are worn, dirty and shiny in ways a generator does not capture. Results on my own photos will be added to `docs/results.md`.
- **Camera tilt** turns coins into ellipses and changes their size across the photo. Shoot from straight above.
- **Stacked or overlapping coins** are not handled. Touching coins are fine.
- **Very worn or dirty coins** can lose the gold/silver difference, which matters for the two 25 mm coins.
- **Four coin types only:** 25 pt, 50 pt, 1 EGP and the old 2005 50 pt. Other coins (older piastres, commemorative pounds) can be added in `coins/spec.py`.

## License

MIT
