import math

import cv2
import numpy as np
import pytest

from fishsize.measure import (
    box_length_px,
    ellipse_length_px,
    fit_length_weight,
    fulton_k,
    mask_length_px,
    scale_cm_per_px,
    weight_from_length,
)


def fish_mask(length=300, angle_deg=0.0, size=600):
    """A fish-like silhouette: tapered body plus a forked tail, rotated."""
    body_x = np.linspace(-0.5, 0.35, 200) * length
    half_height = 0.12 * length * np.sin(np.pi * (body_x / length + 0.5) / 0.85) ** 0.8
    top = np.stack([body_x, half_height], axis=1)
    bottom = np.stack([body_x[::-1], -half_height[::-1]], axis=1)
    tail = np.array([[0.35, 0.0], [0.5, 0.12], [0.44, 0.0], [0.5, -0.12]]) * length
    outline = np.vstack([top, tail[1:2], tail[2:3], tail[3:4], bottom])
    theta = math.radians(angle_deg)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    pts = (outline @ rot.T + size / 2).round().astype(np.int32)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask


@pytest.mark.parametrize("angle", [0, 23, 45, 90, 137])
def test_mask_length_is_rotation_independent(angle):
    assert mask_length_px(fish_mask(300, angle)) == pytest.approx(300, rel=0.02)


def test_ellipse_length_is_close_but_not_exact():
    length = ellipse_length_px(fish_mask(300, 30))
    assert length == pytest.approx(300, rel=0.1)


def test_empty_mask():
    assert mask_length_px(np.zeros((10, 10), np.uint8)) is None


def test_box_length():
    assert box_length_px(120, 40) == 120
    assert box_length_px(30, 40, "diagonal") == pytest.approx(50)
    with pytest.raises(ValueError):
        box_length_px(1, 1, "sideways")


def test_scale_and_weight():
    cm_per_px = scale_cm_per_px(reference_length_px=400, reference_length_cm=20)
    length_cm = 600 * cm_per_px
    assert length_cm == pytest.approx(30)
    assert weight_from_length(length_cm) == pytest.approx(270)
    assert fulton_k(30, 270) == pytest.approx(1.0)


def test_fit_length_weight_recovers_parameters():
    lengths = np.array([15, 20, 25, 30, 35.0])
    weights = 0.0112 * lengths ** 3.05
    a, b = fit_length_weight(lengths, weights)
    assert a == pytest.approx(0.0112, rel=1e-6)
    assert b == pytest.approx(3.05, rel=1e-6)
