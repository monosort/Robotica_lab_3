import argparse
import csv
import time
import numpy as np

from collections import deque
from pathlib import Path
from scipy.spatial.transform import Rotation

from typing import NamedTuple
from Covariance_prop import accelerometer_variance, gyroscope_variance
from sensor_fusion import fuse_orientation
from visualization import live_display, plot_run

ROOT = Path(__file__).resolve().parent.parent
INITIAL_STD_DEG = 0.2
BIAS_STD_DPS = 0.03


class Estimate(NamedTuple):
    t: float
    values: np.ndarray
    rotation: Rotation


###################################################################################################
# Argument parsing
###################################################################################################

def parse_arguments(argv=None):

    parser = argparse.ArgumentParser(
        description="Replay IMU measurements live or export an offline fusion experiment"
    )

    parser.add_argument(
        "--file",
        type=str,
        required=True,
        help="CSV file containing the IMU measurements"
    )

    parser.add_argument(
        "--M",
        type=int,
        default=3,
        help="Causal moving average window size"
    )

    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Simulation playback speed"
    )

    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Number of initial measurements to skip"
    )

    parser.add_argument(
        "--initial",
        type=float,
        nargs=3,
        default=[0, 0, 0],
        help="Initial roll, pitch and yaw in degrees"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Covariance Intersection parameter"
    )

    parser.add_argument("--offline", action="store_true",
                        help="Process the entire CSV without playback delays and save results")
    parser.add_argument("--no-show", action="store_true",
                        help="Save offline figures without opening windows")
    parser.add_argument("--output", type=Path, default=ROOT / "fusion experiments",
                        help="Parent directory for offline runs")
    parser.add_argument(
        "--acc-model", choices=("vector", "magnitude"), default="vector",
        help="Accelerometer variance penalty based on gravity vector (default) or magnitude"
    )
    args = parser.parse_args(argv)
    if args.no_show and not args.offline:
        parser.error("--no-show requires --offline")
    if not np.isfinite(args.initial).all():
        parser.error("Initial angles must be finite")

    if args.M < 1:
        parser.error("M must be positive")

    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("Playback speed must be positive")

    if args.skip < 0:
        parser.error("Skip must be non-negative")

    if not 0 <= args.alpha <= 1:
        parser.error("Alpha must be between 0 and 1")

    return args


###################################################################################################
# Loading estimated parameters
###################################################################################################

def load_parameters():

    with np.load(ROOT / "acc_parameters.npz") as data:

        acc_bias = data["arr_0"][0]
        acc_cov = data["covariance"]

    with np.load(ROOT / "gyro_parameters.npz") as data:

        gyro_bias = data["arr_0"][0]
        gyro_cov = data["covariance"]

    # Convert gyroscope covariance to (rad/s)^2
    gyro_cov = gyro_cov * (np.pi / 180)**2

    return acc_bias, gyro_bias, acc_cov, gyro_cov


###################################################################################################
# Real-time CSV simulation
###################################################################################################

def replay_csv(filename, speed=1.0, skip=0):

    with open(filename, newline="", encoding="utf-8-sig") as file:

        reader = csv.reader(file)

        # Skip CSV header
        next(reader, None)

        first_us = None
        previous_us = None

        for row in reader:

            if not row:
                continue

            # Skip initial measurements
            if skip > 0:

                skip -= 1
                continue

            # Read a single measurement
            values = np.asarray(row, dtype=float)

            if len(values) != 7 or not np.isfinite(values).all():

                raise ValueError(
                    f"Invalid measurement on line {reader.line_num}"
                )

            time_us = values[0]

            acc = values[1:4]
            gyro = values[4:7]

            if previous_us is not None and time_us <= previous_us:

                raise ValueError(
                    f"Invalid timestamp on line {reader.line_num}"
                )

            previous_us = time_us

            # Initialize simulation clock
            if first_us is None:

                first_us = time_us
                start = time.perf_counter()

            # Measurement timestamp in seconds
            t = (time_us - first_us) / 1e6

            # Synchronize simulation with recorded timestamps
            if speed is not None:
                remaining = start + t / speed - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)

            # Release one measurement
            yield t, acc, gyro

        if first_us is None:
            raise ValueError("No samples to replay")


###################################################################################################
# Real-time measurement processing
###################################################################################################

def process(samples, M=3, initial=(0, 0, 0), alpha=0.5, acc_model="vector"):

    # Load calibration parameters and covariance matrices
    acc_bias, gyro_bias, acc_cov, gyro_cov = load_parameters()

    # Initialize causal filtering window
    window = deque(maxlen=M)

    # Initialize gyroscope orientation
    R = Rotation.from_euler(
        "xyz",
        initial,
        degrees=True
    )

    # Initialize orientation covariance
    P_gyro = np.zeros((3, 3))

    # Initial angular uncertainty
    initial_var = np.deg2rad(INITIAL_STD_DEG)**2

    # Previous states
    prev_t = None
    prev_omega = None
    prev_angles = None
    prev_fused_angles = None

    for t, acc, gyro in samples:

        dt = 0.0

        #######################################################################
        # Bias compensation
        #######################################################################

        acc_unbiased = acc - acc_bias
        gyro_unbiased = gyro - gyro_bias

        #######################################################################
        # Causal SMA filtering
        #######################################################################

        window.append(
            np.concatenate((acc_unbiased, gyro_unbiased))
        )

        filtered = np.mean(window, axis=0)

        acc_filtered = filtered[:3]
        gyro_filtered = filtered[3:]

        #######################################################################
        # Accelerometer-based inclinometer
        #######################################################################

        ax, ay, az = acc_filtered

        roll_acc = np.arctan2(ay, az)

        pitch_acc = np.arctan2(
            -ax,
            np.sqrt(ay**2 + az**2)
        )

        #######################################################################
        # Gyroscope-based orientation
        #######################################################################

        omega = np.deg2rad(gyro_filtered)

        if prev_t is not None:

            # Sampling interval
            dt = t - prev_t

            if dt <= 0:
                raise ValueError("Timestamps must increase")

            # Average angular velocity
            omega_avg = (omega + prev_omega) / 2

            # Incremental rotation
            rotation_vector = omega_avg * dt

            delta_R = Rotation.from_rotvec(rotation_vector)

            # Update orientation
            R = R * delta_R

        # Update previous states
        prev_t = t
        prev_omega = omega

        # Extract Euler angles
        roll_gyro, pitch_gyro, yaw_gyro = R.as_euler("xyz")

        #######################################################################
        # Angular unwrapping
        #######################################################################

        angles = np.array([
            roll_acc,
            pitch_acc,
            roll_gyro,
            pitch_gyro,
            yaw_gyro
        ])

        if prev_angles is not None:

            angles = np.unwrap(
                [prev_angles, angles],
                axis=0
            )[1]

        prev_angles = angles


        #######################################################################
        # Sensor fusion - Task 5
        #######################################################################

        # Accelerometer angular variance
        var_acc = accelerometer_variance(
            acc_filtered,
            acc_cov,
            len(window), model=acc_model, R_gyro=R
        )

        # Gyroscope angular variance
        P_gyro, var_gyro = gyroscope_variance(
            P_gyro,
            gyro_cov,
            R,
            dt
        )

        # Residual gyroscope bias uncertainty
        bias_std = np.deg2rad(BIAS_STD_DPS)

        var_gyro += initial_var + (bias_std * t)**2

        # Covariance Intersection
        ci = fuse_orientation(
            acc_filtered,
            R,
            alpha,
            var_acc,
            var_gyro
        )

        # Extract fused Euler angles
        fused_angles = ci.rotation.as_euler("xyz")

        # Angular unwrapping
        if prev_fused_angles is not None:

            fused_angles = np.unwrap(
                [prev_fused_angles, fused_angles],
                axis=0
            )[1]

        prev_fused_angles = fused_angles

        #######################################################################
        # Release current estimates
        #######################################################################

        values = np.concatenate((
            np.rad2deg(angles), np.rad2deg(fused_angles),
            [ci.weight_acc, ci.weight_gyro, np.linalg.norm(acc_filtered) / 1000,
             np.rad2deg(ci.disagreement), var_acc, var_gyro, ci.variance, ci.fallback]
        ))
        yield Estimate(t, values, ci.rotation)


def main(argv=None):
    args = parse_arguments(argv)
    speed = None if args.offline else args.speed
    samples = replay_csv(args.file, speed, args.skip)
    estimates = process(samples, args.M, args.initial, args.alpha, args.acc_model)
    print(f"{args.file} | SMA {args.M} | CI alpha = {args.alpha} | {args.acc_model}")
    if not args.offline:
        live_display(estimates)
        return

    from experiment_results import save_run
    times, data, prefix = save_run(estimates, args, INITIAL_STD_DEG, BIAS_STD_DPS)
    print(f"{len(times)} samples, {times[-1]:.3f} s | {prefix.parent}")
    description = (f"{prefix.name}    |    SMA {args.M}    |    CI alpha = {args.alpha}    |    {args.acc_model}"
                   f"    |    {times[-1]:.2f} s")
    plot_run(times, data, description, prefix, show=not args.no_show)


if __name__ == "__main__":
    main()
