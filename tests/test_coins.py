import cv2
import numpy as np
import pytest

from coins.classify import classify, is_bimetal, metal_labels, scale_from_bimetal
from coins.count import count
from coins.detect import colour_gradients, find_card, find_coins, fit_circle, outline_radius
from coins.spec import COINS
from evaluate import match
from make_photos import make_photo

BY = {c.name: c for c in COINS}


def ring_image(r=60.0, size=200):
    img = np.full((size, size, 3), 220, np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(r), (90, 160, 200), -1, cv2.LINE_AA)
    return img


def test_specs_are_distinct_sizes():
    sizes = sorted({c.diameter for c in COINS})
    assert sizes == [21.0, 23.0, 25.0]


def test_classify_by_size_alone():
    assert classify(21.1, use_colour=False)[0].name == "25 pt"
    assert classify(22.8, use_colour=False)[0].name == "50 pt"
    assert classify(25.2, use_colour=False)[0].name == "1 EGP"


def test_colour_separates_the_two_25mm_coins():
    assert classify(25.0, True, False)[0].name == "1 EGP"           # brass centre, nickel ring
    assert classify(25.0, True, True)[0].name == "50 pt (2005)"     # brass all over


def test_bimetal_is_judged_within_one_coin():
    assert is_bimetal(40.0, 5.0)
    assert not is_bimetal(40.0, 38.0)


def test_metal_labels_survive_a_warm_light():
    # every coin 20 points yellower than normal: still one silver group and one gold group
    feats = [(25.0, 24.0), (26.0, 25.0), (62.0, 61.0), (60.0, 60.0)]
    labels = metal_labels(feats, bg_b=30.0)
    assert [g for g, _ in labels] == [False, False, True, True]


def test_scale_from_bimetal_uses_25mm():
    circles = [(0, 0, 50.0, 1.0)]
    assert scale_from_bimetal(circles, [(True, False)]) == pytest.approx(4.0)
    assert scale_from_bimetal(circles, [(True, True)]) is None


def test_radius_is_subpixel():
    img = ring_image(r=60.3)
    grad = colour_gradients(img)
    r = outline_radius(grad, 100.0, 100.0, 55.0)
    cx, cy, r, support = fit_circle(grad, 101.0, 99.0, r)
    assert abs(r - 60.3) < 0.5 and abs(cx - 100) < 0.5 and support > 0.8


def test_radius_ignores_wood_grain():
    # strong dark stripes on the table, like the wood in real photos, must not pull the
    # measured outline outwards
    img = np.full((240, 240, 3), (40, 90, 160), np.uint8)
    for y in range(0, 240, 9):
        cv2.line(img, (0, y), (239, y + 15), (15, 40, 80), 2)
    cv2.circle(img, (120, 120), 60, (90, 160, 200), -1, cv2.LINE_AA)
    grad = colour_gradients(img)
    r = outline_radius(grad, 120.0, 120.0, 57.0)
    _, _, r, _ = fit_circle(grad, 120.0, 120.0, r)
    assert abs(r - 60.0) < 1.0


def test_finds_card_and_scale():
    img, gt = make_photo(3, with_card=True)
    box, ppm = find_card(img)
    assert box is not None
    assert abs(ppm / gt["px_per_mm"] - 1) < 0.02


def test_no_card_means_none():
    img, gt = make_photo(4, with_card=False)
    assert find_card(img) == (None, None)


def test_printing_on_card_is_not_a_coin():
    img, gt = make_photo(3, with_card=True)
    box, ppm = find_card(img)
    coins = find_coins(img, ppm=ppm, card=box)
    assert len(coins) == len(gt["coins"])


@pytest.mark.parametrize("seed", [2, 5, 6])
def test_total_is_right(seed):
    img, gt = make_photo(seed)
    res = count(img)
    assert len(match(res.coins, gt["coins"])) == len(gt["coins"]) == len(res.coins)
    assert res.total == pytest.approx(gt["total"])


def test_self_calibration_without_card():
    img, gt = make_photo(2, with_card=True)
    res = count(img, use_card=False)
    assert res.scale_source in ("bimetal coin", "size ratios")
    assert abs(res.px_per_mm / gt["px_per_mm"] - 1) < 0.03


def test_empty_table():
    img = np.full((600, 800, 3), 200, np.uint8)
    res = count(img)
    assert res.coins == [] and res.total == 0
