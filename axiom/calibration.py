"""Rectify the camera with two surveyed workspace marks visible in the RGB image."""

import math

import numpy as np

from .workspace import APERTURE_TO_FOCAL, CAMERA_X, CAMERA_Z, TABLE_Z

MARKERS = ((.350, -.128), (.350, .128))
MARKER_COLORS = ((.85, .018, .84), (.018, .74, .78))


def marker_pixel(xy, shape):
    height, width = shape[:2]
    span = (CAMERA_Z-TABLE_Z) * APERTURE_TO_FOCAL
    return (width-1)/2 + (xy[0]-CAMERA_X)*width/span, (height-1)/2 - xy[1]*height/span


def similarity(source, destination):
    start, end = (complex(*xy) for xy in source)
    target_start, target_end = (complex(*xy) for xy in destination)
    if abs(end-start) < 10:
        raise ValueError("Calibration marks are too close to estimate camera rotation")
    scale = (target_end-target_start) / (end-start)
    shift = target_start - scale * start
    if not .92 <= abs(scale) <= 1.08 or abs(math.atan2(scale.imag, scale.real)) > math.radians(8):
        raise ValueError("Calibration marks imply an unexpected camera pose")
    return np.array([[scale.real, -scale.imag, shift.real], [scale.imag, scale.real, shift.imag]])


def rectify(rgb, *, faint=False):
    import cv2

    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    hue_masks = ((r-g > 42) & (b-g > 42), (g-r > 43) & (b-r > 43) & (abs(g-b) < 32))
    expected = [marker_pixel(marker, rgb.shape) for marker in MARKERS]
    detected = []
    artifact_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    scores = (np.minimum(r,b)-g, np.minimum(g,b)-r)
    for mask, (u, v), score in zip(hue_masks, expected, scores):
        count, components, info, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        candidates = [i for i in range(1, count) if info[i, cv2.CC_STAT_AREA] >= 8
                      and math.dist(centers[i], (u, v)) < .13 * rgb.shape[1]]
        if not candidates and faint:
            # Require a marker-sized chromatic peak above its immediate surroundings.
            radius = max(2, round(.016*rgb.shape[1]/((CAMERA_Z-TABLE_Z)*APERTURE_TO_FOCAL)/2))
            side = 2*radius-1
            inner = cv2.blur(score.astype(np.float32), (side,side))
            outer = cv2.blur(score.astype(np.float32), (4*radius+1,4*radius+1))
            y,x = np.indices(score.shape)
            response = inner - outer
            response[(x-u)**2+(y-v)**2 > (.13*rgb.shape[1])**2] = -np.inf
            j,i = np.unravel_index(response.argmax(), response.shape)
            if response[j,i] >= 10 and inner[j,i] >= 13:
                detected.append((int(i), int(j)))
                artifact_mask[j-radius:j+radius+1,i-radius:i+radius+1] = 255
                continue
        if not candidates:
            raise ValueError("A surveyed calibration mark is missing from its image region")
        index = min(candidates, key=lambda i: math.dist(centers[i], (u, v)))
        detected.append(centers[index])
        artifact_mask[components == index] = 255
    transform = similarity(detected, expected)
    artifact_mask = cv2.dilate(artifact_mask, np.ones((5, 5), dtype=np.uint8))
    clean = cv2.inpaint(rgb, artifact_mask, 3, cv2.INPAINT_TELEA)
    height, width = rgb.shape[:2]
    return cv2.warpAffine(clean, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
