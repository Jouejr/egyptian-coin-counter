# Capstone Proposal: Egyptian Currency Coin Counter & Sorter

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #4 (Tier 1, solo)** · **Student:** Youssef

## 1. Problem
Count and classify scattered Egyptian coins from a single overhead photo, by size, and report the total value. Counting change by hand is slow and error-prone. The project is a compact use of classical vision: smoothing, edges, the Hough transform and measurement in real units.

## 2. Pipeline
1. Gaussian blur
2. HoughCircles to find coin candidates
3. Radius refinement to sub-pixel accuracy (coins differ by only 2 mm)
4. Calibration against a known reference object in the frame (an ID-1 card, 85.6 × 54 mm), or from the coins themselves when there is no card
5. Radius-based denomination binning
6. Total value

## 3. Data
- My own overhead photos of coins on different tables, with and without a card.
- Synthetic photos with exact ground truth (generator in `make_photos.py`), for measurement and ablations.

## 4. Difficulty
Tier 1, solo, about 2 weeks.
- **Done already:** the full pipeline, card calibration with tilt correction, self-calibration, the colour check, evaluation, tests, and a first set of 10 real photos (10/10 totals right).
- **Week 1:** make the card detector robust to glare and dark backgrounds, and shoot more real photos (other tables, more coin types).
- **Week 2:** report and live demo.

## 5. Best as
A short, well-measured Tier 1 project. It is quick to demo live: drop coins on a table, take a photo, read the total.

## 6. Stretch goal
A colour/texture check to tell apart similarly sized denominations. **Done:** a gold/silver check in CIE Lab separates the 25 mm 1-pound coin (gold centre, silver ring) from the 25 mm 2005 50-piastre coin (all gold). Each coin's centre is compared with its own ring, and the coins are compared with each other, so the room light's colour cancels out. On synthetic test photos it raises exactly right totals from 26/60 to 59/60, and it is what made all 10 of my own (tilted) photos come out right.

## Evaluation
- Detection precision and recall.
- Diameter error in mm and scale error in %.
- Denomination accuracy, with a confusion table.
- Share of photos with an exactly correct total.
- Ablations: no radius refinement, no colour check, no card.
