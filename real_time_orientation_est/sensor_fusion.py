"""Task 5. Scalar covariance intersection in the local tilt plane."""
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation


class FusionResult(NamedTuple):
    rotation: Rotation
    variance: float
    weight_acc: float
    weight_gyro: float
    disagreement: float  # radians between the two estimates of vertical
    fallback: bool


def covariance_intersection(alpha, var_acc, var_gyro):
    """Return effective tilt weights and variance in rad²."""
    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1")
    if not (0 < var_acc < np.inf and 0 < var_gyro < np.inf):
        raise ValueError("CI requires finite positive angular variances")

    var_fused = 1 / (alpha / var_acc + (1 - alpha) / var_gyro)
    weight_acc = var_fused * alpha / var_acc
    weight_gyro = var_fused * (1 - alpha) / var_gyro
    return weight_acc, weight_gyro, var_fused


def fuse_orientation(acc, R_gyro, alpha, var_acc, var_gyro):
    """Correct gyro tilt about a horizontal axis. Heading has no absolute reference."""
    e3 = np.array([0.0, 0.0, 1.0])
    magnitude = np.linalg.norm(acc)
    if magnitude < 1e-9:
        return FusionResult(R_gyro, var_gyro, 0., 1., np.nan, True)

    u = R_gyro.apply(acc / magnitude)
    axis = np.cross(u, e3)
    sine = np.linalg.norm(axis)
    cosine = np.clip(u @ e3, -1., 1.)
    angle = np.arctan2(sine, cosine)

    # At opposite directions there is no unique correction axis.
    if sine < 1e-10 and cosine < 0:
        return FusionResult(R_gyro, var_gyro, 0., 1., angle, True)

    wa, wg, variance = covariance_intersection(alpha, var_acc, var_gyro)
    R_fused = R_gyro
    if sine >= 1e-10:
        correction = Rotation.from_rotvec(wa * angle * (axis / sine))
        R_fused = correction * R_gyro

    return FusionResult(R_fused, variance, wa, wg, angle, False)
