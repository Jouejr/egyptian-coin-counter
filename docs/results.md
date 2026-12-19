# Results

## 1. My own photos

10 phone photos of coins on a wooden desk at home, taken by hand (so slightly tilted), with and without a card. 26 coins in total: 18 × 1 EGP (Tutankhamun and commemorative designs) and 8 × the current 50 pt (Nefertiti, 23 mm). The true totals were read from the photos by eye (every coin is clearly visible).

| Photo | True total | Counted | Coins found | Scale from |
|---|---|---|---|---|
| 1 | 1.50 | 1.50 | 2 / 2 | pound coin (card missed) |
| 2 | 2.50 | 2.50 | 3 / 3 | pound coin |
| 3 | 3.50 | 3.50 | 4 / 4 | pound coin |
| 4 | 2.50 | 2.50 | 3 / 3 | pound coin (card missed) |
| 5 | 1.50 | 1.50 | 2 / 2 | pound coin |
| 6 | 3.50 | 3.50 | 4 / 4 | pound coin (card found but rejected) |
| 7 | 1.00 | 1.00 | 1 / 1 | pound coin (card missed) |
| 8 | 1.50 | 1.50 | 2 / 2 | pound coin (card missed) |
| 9 | 2.00 | 2.00 | 2 / 2 | **card** |
| 10 | 2.50 | 2.50 | 3 / 3 | **card** |

**Totals exactly right in 10 / 10 photos. All 26 coins found, no false coins.** All 18 pound coins were named correctly. The 50 pt coin was named "50 pt" in 6 photos and "50 pt (2005)" in 2; both are worth 0.50 EGP, so the totals were not affected.

### What the real photos showed

The first run on these photos (with the code that scored 60/60 on synthetic photos) got only 8 of 10 totals right, and it exposed three problems that the synthetic photos had hidden:

| Problem | What happened | Fix |
|---|---|---|
| **Wood grain** | The old size step took the outermost strong edge on each ray. Real wood grain has strong edges everywhere, so circles were drawn too big, and in two photos a gold 50 pt coin was read as two-metal or as 25 pt. | Only edge strength **across** the circle counts, and the **median over 90 rays** is taken at each radius. A coin's outline is strong on every ray; grain is strong on only some. Then a least-squares circle with outlier rejection. |
| **Lost coins after calibration** | Once a scale was taken from a pound coin, coins were searched again in an 18–28 mm window. Tilt changes apparent size by up to ~18 % across a photo, so a coin fell outside the window and disappeared. | The second search uses a wider 15–32 mm window. |
| **Phone tilt** | Near coins look bigger. The same bright Tutankhamun pound measured 25–30 mm in different photos when nothing corrected the tilt. | If a card is found, the homography that turns it back into an exact rectangle is applied to the whole photo, which undoes the tilt for every coin on the table. If that corrected view finds fewer coins than calibrating from the coins alone, the card is not trusted. |

After the fixes, all 10 totals were right.

### Honest limits seen here

- **The card was usable in only 2 of the 7 photos that had one.** It was missed because of glare on a white card, a black card whose edges merge with dark wood grain, and a coin touching the card. In one photo a card outline was found but was wrong, and the safety check rejected it.
- **Sizes are not reliable without the card.** The totals came out right because the value is decided by the colour check: two metals means 1 EGP, gold means 50 pt, silver means 25 pt. Size only separates the two 50 pt versions, which are worth the same. With these photos, the new 2026 21 mm brass pound could **not** be told from a 23 mm 50 pt, so it is not supported.

## 2. Synthetic photos with known answers

`make_photos.py` renders overhead photos with a known answer for every coin: position, size and denomination.

- **Tables:** wood, white paper, coloured cloth and stone.
- **Scale:** 5.5–9 px per mm, a phone held about 25–45 cm above the table.
- **Coins:** 4–15 per photo, at their true relative sizes. Each has metal shading, a raised rim lit on one side, embossed relief and a soft shadow. A quarter of the coins are placed touching or nearly touching.
- **Reference card:** an ID-1 card at a random angle in 3 of every 4 photos, in one of four colours, with printed lines.
- **Light and camera:** a warm, neutral or cool colour cast, uneven brightness, slight blur, sensor noise and JPEG compression.

The generator does **not** model camera tilt or strong wood grain, which is why the real photos found problems it missed.

To keep the numbers honest, each test set was run only once before being retired. Seeds 0–39 were used for development. Test sets 1000, 2000, 3000 and 4000 were each run once; each run either confirmed the code or revealed a bug that was then fixed. The numbers below come from a **new set (seeds 5000–5059, 60 photos, 524 coins)**, made after the last code change and run once.

```bash
python make_photos.py -o test --seed 5000 -n 60
python evaluate.py test/
```

| Setting | Precision | Recall | Median diameter error (mm) | Median scale error | Denomination correct | Exact total | Mean total error (EGP) |
|---|---|---|---|---|---|---|---|
| Full pipeline | 99.6% | 100.0% | 0.07 | 0.31% | 99.8% | 59/60 | 0.01 |
| No radius refinement | 99.6% | 100.0% | 0.53 | 0.51% | 90.6% | 43/60 | 0.28 |
| No colour check | 96.3% | 100.0% | 0.08 | 0.34% | 86.8% | 26/60 | 0.52 |
| No card (self-calibrating) | 99.6% | 100.0% | 0.04 | 0.12% | 99.4% | 57/60 | 0.03 |

The only naming mistake was one old 50 pt (2005) read as the current 50 pt. Both are worth 0.50 EGP. The one photo with a wrong total had two false coins.

Scale source (full pipeline): card 37, two-metal pound coin 20, size-ratio search 3. The card was found in 37 of the 45 photos that had one, with no false cards.

### What each part is worth

- **Colour check (the stretch goal):** the largest effect, on both data sets. Without it, a 25 mm coin is always called a pound, so every old 50 pt is wrong, and photos without a card lose the two-metal coin they calibrate from. Exact totals drop from 59 to 26 of 60.
- **Radius refinement:** cuts the size error 7×, from 0.53 to 0.07 mm, and lifts exact totals from 43 to 59. On the real photos the new median-over-rays version was what fixed the wood-grain mistakes.
- **The card:** on synthetic photos the coins calibrate themselves about as well as the card does. On real, tilted photos the card is the only thing that can correct the tilt, so the card detector is the part most worth improving next.

### Earlier mistakes found on retired test sets

| Test set | Mistake | Cause | Fix |
|---|---|---|---|
| 1000 | 4 × 50 pt read as 50 pt (2005) in one photo | the scale came from one pound coin that was measured slightly small | the pound's scale is only a starting point; a ±12 % search lets every coin vote |
| 1000 | 2 × 1 EGP read as 25 pt | the rim's inner edge was taken as the outline, and size outweighed one colour mismatch | a colour mismatch now costs 4, more than the 2 mm between sizes |
| 3000 | 26 × 1 EGP read as 50 pt | after the wood-grain fix, Hough sometimes locked onto a pound's brass centre and the outline further out was too weak to be accepted | a second circle further out is accepted when the disc is brass and the band around it is grey nickel |
