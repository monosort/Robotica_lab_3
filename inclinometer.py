import numpy as np
import matplotlib.pyplot as plt
import argparse

from collections import deque


###################################################################################################
# Argument parsing
###################################################################################################

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Accelerometer-based inclinometer"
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

    args = parser.parse_args()

    if args.M < 1:
        parser.error("M must be positive")

    return args


###################################################################################################
# Loading accelerometer parameters
###################################################################################################

def load_parameters():

    with np.load("acc_parameters.npz") as data:

        acc_parameters = data["arr_0"]

    acc_bias = acc_parameters[0, :]

    return acc_bias


###################################################################################################
# Loading accelerometer measurements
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

    acc_raw = Data[3:, 1:4]

    return time_s, acc_raw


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
# Accelerometer-based inclinometer
###################################################################################################

def inclinometer(acc_data):

    ax, ay, az = acc_data.T

    # Roll
    roll = np.arctan2(ay, az)

    # Pitch
    pitch = np.arctan2(
        -ax,
        np.sqrt(ay**2 + az**2)
    )

    # Angular unwrapping
    roll = np.unwrap(roll)

    # Acceleration magnitude
    magnitude = np.sqrt(ax**2 + ay**2 + az**2)

    return roll, pitch, magnitude


###################################################################################################
# Inclination statistics
###################################################################################################

def inclination_statistics(roll, pitch, magnitude):

    roll_deg = np.rad2deg(roll)
    pitch_deg = np.rad2deg(pitch)

    print("\n" + "=" * 50)

    print("Roll")

    print(f"Mean: {np.mean(roll_deg):.4f} deg")
    print(f"STD:  {np.std(roll_deg):.4f} deg")

    print("\nPitch")

    print(f"Mean: {np.mean(pitch_deg):.4f} deg")
    print(f"STD:  {np.std(pitch_deg):.4f} deg")

    print("\nAcceleration magnitude")

    print(f"Mean: {np.mean(magnitude):.4f} mg")
    print(f"STD:  {np.std(magnitude):.4f} mg")

    print("=" * 50)


###################################################################################################
# Plotting
###################################################################################################

def plot_data(time_s, raw_angles, filtered_angles, M):

    roll_raw, pitch_raw, magnitude_raw = raw_angles

    roll_filtered, pitch_filtered, magnitude_filtered = filtered_angles

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9),
        sharex=True
    )

    fig.suptitle(
        f"Accelerometer-based Inclinometer (SMA, M = {M})",
        fontsize=15
    )

    # Roll
    axes[0].plot(
        time_s,
        np.rad2deg(roll_raw),
        label="Unfiltered",
        linewidth=0.8,
        alpha=0.6
    )

    axes[0].plot(
        time_s,
        np.rad2deg(roll_filtered),
        label="Filtered",
        linewidth=1.1
    )

    axes[0].set_ylabel("Roll (deg)")
    axes[0].set_title("Roll angle")
    axes[0].grid(True)
    axes[0].legend()

    # Pitch
    axes[1].plot(
        time_s,
        np.rad2deg(pitch_raw),
        label="Unfiltered",
        linewidth=0.8,
        alpha=0.6
    )

    axes[1].plot(
        time_s,
        np.rad2deg(pitch_filtered),
        label="Filtered",
        linewidth=1.1
    )

    axes[1].set_ylabel("Pitch (deg)")
    axes[1].set_title("Pitch angle")
    axes[1].grid(True)
    axes[1].legend()

    # Acceleration magnitude
    axes[2].plot(
        time_s,
        magnitude_raw,
        label="Unfiltered",
        linewidth=0.8,
        alpha=0.6
    )

    axes[2].plot(
        time_s,
        magnitude_filtered,
        label="Filtered",
        linewidth=1.1
    )

    axes[2].axhline(
        1000,
        color="black",
        linestyle="--",
        linewidth=1,
        label="1g"
    )

    axes[2].set_ylabel("Acceleration (mg)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Acceleration magnitude")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()

    plt.show()


###################################################################################################
# Main
###################################################################################################

def main():

    args = parse_arguments()

    # Load estimated accelerometer biases
    acc_bias = load_parameters()

    # Load accelerometer measurements
    time_s, acc_raw = load_data(args.file)

    # Bias compensation
    acc_unbiased = acc_raw - acc_bias

    # Causal filtering
    acc_filtered = sma(acc_unbiased, args.M)

    # Calculate inclination without filtering
    raw_angles = inclinometer(acc_unbiased)

    # Calculate inclination with filtering
    filtered_angles = inclinometer(acc_filtered)

    # Display statistics
    print("\nUNFILTERED MEASUREMENTS")

    inclination_statistics(*raw_angles)

    print("\nFILTERED MEASUREMENTS")

    inclination_statistics(*filtered_angles)

    # Plot results
    plot_data(time_s, raw_angles, filtered_angles, args.M)


###################################################################################################

if __name__ == "__main__":

    main()