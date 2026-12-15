"""Fit a surveyed camera-to-robot transform and rectify a saved physical RGB frame."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .workspace import APERTURE_TO_FOCAL, CAMERA_X, CAMERA_Z, TABLE_Z


@dataclass(frozen=True)
class CameraProjection:
    image_size: tuple[int, int]
    camera_matrix: list
    distortion: list
    rotation_vector: list
    translation_m: list
    table_z_m: float
    rms_reprojection_px: float

    @classmethod
    def fit(cls, image_size, camera_matrix, distortion, image_points_px, robot_points_m, table_z_m):
        size = tuple(image_size)
        matrix = np.asarray(camera_matrix, dtype=np.float64)
        coefficients = np.asarray(distortion, dtype=np.float64)
        pixels = np.asarray(image_points_px, dtype=np.float64)
        world = np.asarray(robot_points_m, dtype=np.float64)
        if (len(size) != 2 or min(size) <= 0 or matrix.shape != (3, 3) or world.ndim != 2
                or world.shape[1] != 3 or len(world) < 6 or pixels.shape != (len(world), 2)
                or not all(np.isfinite(value).all() for value in (matrix, coefficients, pixels, world, table_z_m))
                or np.linalg.matrix_rank(world - world.mean(0)) < 2):
            raise ValueError("Camera calibration needs known intrinsics and at least six non-collinear point pairs")
        solved, rotation, translation = cv2.solvePnP(world, pixels, matrix, coefficients)
        if not solved:
            raise ValueError("Could not estimate the camera pose")
        world_to_camera, _ = cv2.Rodrigues(rotation)
        camera_center = -world_to_camera.T @ translation
        if float(camera_center[2, 0]) <= table_z_m or np.any((world @ world_to_camera.T + translation.T)[:, 2] <= 0):
            raise ValueError("Calibrated camera lies below its surveyed tabletop or looks away from the points")
        projection = cv2.projectPoints(world, rotation, translation, matrix, coefficients)[0].reshape(-1, 2)
        residual = projection - pixels
        rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        return cls(size, matrix.tolist(), coefficients.ravel().tolist(), rotation.ravel().tolist(),
                   translation.ravel().tolist(), float(table_z_m), rms)

    def rectify(self, rgb, size, plane_height_m=0.):
        """Warp one calibrated height plane into AXIOM's nominal overhead view."""
        if rgb.shape != (self.image_size[1], self.image_size[0], 3):
            raise ValueError("RGB dimensions differ from the calibrated camera crop")
        matrix = np.asarray(self.camera_matrix)
        distortion = np.asarray(self.distortion)
        virtual_distance = CAMERA_Z - TABLE_Z - plane_height_m
        if size <= 0 or not np.isfinite(virtual_distance) or virtual_distance <= 0:
            raise ValueError("Invalid overhead image size or plane height")
        extent = .5 * virtual_distance * APERTURE_TO_FOCAL
        z = self.table_z_m + plane_height_m
        corners = np.array([[CAMERA_X-extent, extent, z], [CAMERA_X+extent, extent, z],
                            [CAMERA_X+extent, -extent, z], [CAMERA_X-extent, -extent, z]])
        source = cv2.projectPoints(corners, np.asarray(self.rotation_vector), np.asarray(self.translation_m),
                                   matrix, None)[0].reshape(-1, 2).astype(np.float32)
        target = np.array([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]], dtype=np.float32)
        homography = cv2.getPerspectiveTransform(source, target)
        undistorted = cv2.undistort(rgb, matrix, distortion)
        return cv2.warpPerspective(undistorted, homography, (size, size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True, help="Camera intrinsics and surveyed point pairs in JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = CameraProjection.fit(**json.loads(args.points.read_bytes()))
    serialized = json.dumps(asdict(result), indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
