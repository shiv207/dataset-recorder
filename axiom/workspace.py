"""Geometry shared by the simulated tabletop and its nominal camera calibration."""

TABLE_Z = -.130
CAMERA_X = .230
CAMERA_Z = .570
APERTURE_TO_FOCAL = 20.955 / 38.0
NOMINAL_BLOCK_SIZE = .038
HEIGHT_SCALE = .010
DROP_REGIONS = {"left": (.239, .108), "right": (.239, -.108)}
DROP_REGION_WIDTH = .056
DESTINATIONS = (None, *DROP_REGIONS)


def goal_training_label(scene):
    """Project a privileged top centre into the nominal calibrated image plane."""
    top = TABLE_Z + scene["size"]
    half_span = .5 * (CAMERA_Z - top) * APERTURE_TO_FOCAL
    return ((scene["x"] - CAMERA_X) / half_span, -scene["y"] / half_span,
            (scene["size"] - NOMINAL_BLOCK_SIZE) / HEIGHT_SCALE)


def goal_from_image(column, row, normalized_height):
    top = TABLE_Z + NOMINAL_BLOCK_SIZE + normalized_height * HEIGHT_SCALE
    half_span = .5 * (CAMERA_Z - top) * APERTURE_TO_FOCAL
    return CAMERA_X + column * half_span, -row * half_span, top
