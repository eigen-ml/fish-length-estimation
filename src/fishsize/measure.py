"""Length of a fish from a segmentation mask or a bounding box, and weight from length.

All lengths are in pixels until they are multiplied by a scale in cm/pixel.
The scale has to come from something of known size in the same image plane
(a ruler, a marker on the tank wall) or from a calibrated camera; nothing here
guesses it.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np


def _largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def mask_length_px(mask: np.ndarray) -> Optional[float]:
    """Extent of the mask along its principal axis, in pixels.

    The largest blob is projected onto its first principal component and the
    spread of the projection is taken as length. For a straight fish seen
    from the side this is the snout-to-tail-tip distance. It underestimates
    a bent fish (the chord, not the arc, is measured).
    """
    contour = _largest_contour(mask)
    if contour is None or len(contour) < 3:
        return None
    points = contour.reshape(-1, 2).astype(np.float64)
    centred = points - points.mean(axis=0)
    # principal axis of the outline points
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    projection = centred @ vt[0]
    return float(projection.max() - projection.min()) + 1.0  # +1: pixel centres to pixel edges


def ellipse_length_px(mask: np.ndarray) -> Optional[float]:
    """Major axis of an ellipse fitted to the outline (the original project's method).

    Kept for comparison. The fitted ellipse is a least-squares fit to the
    outline, so its major axis is not the snout-to-tail distance; how far it
    is off depends on the body and tail shape.
    """
    contour = _largest_contour(mask)
    if contour is None or len(contour) < 5:
        return None
    (_, _), (a, b), _ = cv2.fitEllipse(contour)
    return float(max(a, b))


def box_length_px(width: float, height: float, orientation: str = "horizontal") -> float:
    """Length from an axis-aligned box.

    With ``orientation="horizontal"`` the longer side is used, which is only
    right when the fish is parallel to an image axis. ``"diagonal"`` gives the
    upper bound for an unknown angle. Masks should be preferred when available.
    """
    if orientation == "horizontal":
        return float(max(width, height))
    if orientation == "diagonal":
        return float(math.hypot(width, height))
    raise ValueError("orientation must be 'horizontal' or 'diagonal'")


def scale_cm_per_px(reference_length_px: float, reference_length_cm: float) -> float:
    """cm per pixel from an object of known length lying in the same plane as the fish."""
    if reference_length_px <= 0 or reference_length_cm <= 0:
        raise ValueError("lengths must be positive")
    return reference_length_cm / reference_length_px


def weight_from_length(length_cm: float, a: float = 0.01, b: float = 3.0) -> float:
    """Weight in grams from total length in cm: W = a * L**b.

    The defaults correspond to Fulton's condition factor K = 100 W / L^3 = 1.0,
    a round value in the usual range for farmed rainbow trout. Real a and b
    depend on species, stock and season and should be fitted to weighed fish
    from the same farm.
    """
    if length_cm <= 0:
        raise ValueError("length must be positive")
    return a * length_cm ** b


def fit_length_weight(lengths_cm, weights_g) -> Tuple[float, float]:
    """Fit a and b of W = a L^b by linear regression in log-log space."""
    L = np.log(np.asarray(lengths_cm, dtype=float))
    W = np.log(np.asarray(weights_g, dtype=float))
    if L.size < 2:
        raise ValueError("need at least two fish")
    b, log_a = np.polyfit(L, W, 1)
    return float(math.exp(log_a)), float(b)


def fulton_k(length_cm: float, weight_g: float) -> float:
    """Fulton's condition factor K = 100 W / L^3 (W in g, L in cm)."""
    return 100.0 * weight_g / length_cm ** 3
