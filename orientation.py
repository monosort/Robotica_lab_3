import numpy as np
import matplotlib.pyplot as plt
import argparse

from collections import deque
from scipy.spatial.transform import Rotation


###################################################################################################
# Argument parsing
###################################################################################################

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Gyroscope-based orientation estimation"
    )

    parser.add_argument(
        "--file",
        type=str,
        default="tests_data/henrique/optimized_aquisition_rest_2.csv",
        help="CSV file containing the measurements"
    )

    parser.add_argument(
        "--M",
        type=int,
        default=3,
        help="Causal moving average window size"
    )

    parser.add_argument(
        "--roll",
        type=float,
        default=0,
        help="Initial roll angle in degrees"
    )

    parser.add_argument(
        "--pitch",
        type=float,
        default=0,
        help="Initial pitch angle in degrees"
    )

    parser.add_argument(
        "--yaw",
        type=float,
        default=0,
        help="Initial yaw angle in degrees"
    )

    args = parser.parse_args()

    if args.M < 1:
        parser.error("M must be positive")

    return args


###################################################################################################
# Loading gyroscope parameters
###################################################################################################

def load_parameters():

    with np.load("gyro_parameters.npz") as data:

        gyro_parameters = data["arr_0"]

    gyro_bias = gyro_parameters[0, :]

    return gyro_bias


###################################################################################################
# Loading gyroscope measurements
###################################################################################################

def load_data(filename):

    Data = np.loadtxt(
        filename,
        delimiter=",",
        skiprows=1,
        ndmin=2
    )

    time_us = Data[3:, 0]

    time_s = (time_us - time_us[0]) / 1e6

    gyro_raw = Data[3:, 4:7]

    return time_s, gyro_raw


###################################################################################################
# Causal Simple Moving Average
###################################################################################################

def sma(data, M):

    filtered = np.empty_like(data, dtype=float)

    window = deque(maxlen=M)

    for k in range(len(data)):

        window.append(data[k])

        filtered[k] = np.mean(window, axis=0)

    return filtered


###################################################################################################
# Gyroscope-based orientation estimation
###################################################################################################

def orientation(time_s, gyro_data, initial_angles):

    # Convert angular velocities from deg/s to rad/s
    omega = np.deg2rad(gyro_data)

    # Sampling intervals
    dt = np.diff(time_s)

    if np.any(dt <= 0):
        raise ValueError("Timestamps must be strictly increasing")

    # Initial orientation
    R = Rotation.from_euler(
        "xyz",
        initial_angles,
        degrees=True
    )

    # Store orientation at each sampling instant
    quaternions = np.empty((len(time_s), 4))

    quaternions[0] = R.as_quat()

    # Orientation integration
    for k in range(1, len(time_s)):

        # Average angular velocity over the sampling interval
        omega_avg = (omega[k] + omega[k-1]) / 2

        # Incremental rotation vector
        rotation_vector = omega_avg * dt[k-1]

        # Incremental rotation
        delta_R = Rotation.from_rotvec(rotation_vector)

        # Update orientation
        R = R * delta_R

        # Store current orientation
        quaternions[k] = R.as_quat()

    # Reconstruct orientation history
    rotations = Rotation.from_quat(quaternions)

    # Extract Euler angles
    angles = rotations.as_euler("xyz")

    roll = angles[:, 0]
    pitch = angles[:, 1]
    yaw = angles[:, 2]

    # Angular unwrapping
    roll = np.unwrap(roll)
    yaw = np.unwrap(yaw)

    return (roll, pitch, yaw), rotations


###################################################################################################
# Analysis of Euler-ZYX singularities
###################################################################################################

def analyse_results(time_s, angles, rotations):

    roll = np.rad2deg(angles[0])
    pitch = np.rad2deg(angles[1])
    yaw = np.rad2deg(angles[2])

    experiments = [
        ("Negative pitch", [16, 17, 17.5, 18, 18.5, 19, 19.357, 19.5, 20], 18.5, 19.357),
        ("Positive pitch", [23, 24, 24.75, 25, 25.2, 25.4, 25.6, 25.929, 27], 25.2, 25.6)
    ]

    for name, samples, t1, t2 in experiments:

        print(f"\n{name.upper()}")
        print("Time (s) | Roll (deg) | Pitch (deg) | Yaw (deg)")

        # Display the selected measurements
        for t in samples:

            k = np.argmin(np.abs(time_s - t))

            print(
                f"{time_s[k]:8.3f} | "
                f"{roll[k]:10.3f} | "
                f"{pitch[k]:11.3f} | "
                f"{yaw[k]:9.3f}"
            )

        # Identify the extreme pitch within the interval
        indices = np.where(
            (time_s >= samples[0]) &
            (time_s <= samples[-1])
        )[0]

        if name == "Negative pitch":
            k = indices[np.argmin(pitch[indices])]
        else:
            k = indices[np.argmax(pitch[indices])]

        distance = 90 - abs(pitch[k])

        print(f"\nExtreme pitch: {pitch[k]:.4f} deg")
        print(f"Time: {time_s[k]:.4f} s")
        print(f"Distance to singularity: {distance:.4f} deg")

        # Compare two orientations
        k1 = np.argmin(np.abs(time_s - t1))
        k2 = np.argmin(np.abs(time_s - t2))

        delta_roll = roll[k2] - roll[k1]
        delta_pitch = pitch[k2] - pitch[k1]
        delta_yaw = yaw[k2] - yaw[k1]

        # Relative rotation calculated from the quaternions
        delta_R = rotations[k1].inv() * rotations[k2]
        rotation_angle = np.rad2deg(delta_R.magnitude())

        print(f"\nOrientation change ({time_s[k1]:.3f} - {time_s[k2]:.3f} s)")
        print(f"Roll variation: {delta_roll:.4f} deg")
        print(f"Pitch variation: {delta_pitch:.4f} deg")
        print(f"Yaw variation: {delta_yaw:.4f} deg")
        print(f"Quaternion-based rotation: {rotation_angle:.4f} deg")

###################################################################################################
# Orientation statistics
###################################################################################################

def orientation_statistics(roll, pitch, yaw):

    roll_deg = np.rad2deg(roll)
    pitch_deg = np.rad2deg(pitch)
    yaw_deg = np.rad2deg(yaw)

    print("\n" + "=" * 50)

    print("Final orientation")

    print(f"Roll:  {roll_deg[-1]:.4f} deg")
    print(f"Pitch: {pitch_deg[-1]:.4f} deg")
    print(f"Yaw:   {yaw_deg[-1]:.4f} deg")

    print("\nChange in Euler angles")

    print(f"Roll:  {roll_deg[-1] - roll_deg[0]:.4f} deg")
    print(f"Pitch: {pitch_deg[-1] - pitch_deg[0]:.4f} deg")
    print(f"Yaw:   {yaw_deg[-1] - yaw_deg[0]:.4f} deg")

    print("=" * 50)


###################################################################################################
# Plotting
###################################################################################################

def plot_data(time_s, raw_angles, filtered_angles, M):

    labels = ["Roll", "Pitch", "Yaw"]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9),
        sharex=True
    )

    fig.suptitle(
        f"Gyroscope-based Orientation Estimation (SMA, M = {M})",
        fontsize=15
    )

    for i in range(3):

        axes[i].plot(
            time_s,
            np.rad2deg(raw_angles[i]),
            label="Unfiltered",
            linewidth=0.8,
            alpha=0.7
        )

        axes[i].plot(
            time_s,
            np.rad2deg(filtered_angles[i]),
            label="Filtered",
            linewidth=1.1
        )

        axes[i].set_ylabel(f"{labels[i]} (deg)")

        axes[i].set_title(f"{labels[i]} angle")

        axes[i].grid(True)

        axes[i].legend()

    axes[2].set_xlabel("Time (s)")

    plt.tight_layout()

    plt.show()


###################################################################################################
# Main
###################################################################################################

def main():

    args = parse_arguments()

    # Initial Euler angles in degrees
    initial_angles = [args.roll, args.pitch, args.yaw]

    # Load estimated gyroscope biases
    gyro_bias = load_parameters()

    # Load gyroscope measurements
    time_s, gyro_raw = load_data(args.file)

    # Bias compensation
    gyro_unbiased = gyro_raw - gyro_bias

    # Causal filtering
    gyro_filtered = sma(gyro_unbiased, args.M)

    # Calculate orientation without filtering
    raw_angles, raw_rotations = orientation(
        time_s,
        gyro_unbiased,
        initial_angles
    )

    # Calculate orientation with filtering
    filtered_angles, filtered_rotations = orientation(
        time_s,
        gyro_filtered,
        initial_angles
    )

    # Display statistics
    print("\nUNFILTERED MEASUREMENTS")

    orientation_statistics(*raw_angles)

    print("\nFILTERED MEASUREMENTS")

    orientation_statistics(*filtered_angles)

    # Analyse the filtered orientation
    analyse_results(time_s, filtered_angles, filtered_rotations)

    # Plot results
    plot_data(time_s, raw_angles, filtered_angles, args.M)


###################################################################################################

if __name__ == "__main__":

    main()