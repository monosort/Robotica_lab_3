import numpy as np
import matplotlib.pyplot as plt
import argparse
import json
from pathlib import Path

from scipy.ndimage import median_filter, uniform_filter1d


###################################################################################################
# Argument parsing
###################################################################################################

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="IMU filtering tests"
    )

    parser.add_argument(
        "--filter",
        type=str,
        choices=["median", "sma", "ema"],
        default="median",
        help="Filtering method"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--M",
        type=int,
        default=None,
        help="Filter window size (default: 3)"
    )

    group.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="EMA smoothing factor"
    )

    parser.add_argument(
        "--file",
        type=str,
        default="tests_data/henrique/optimized_aquisition_rest_2.csv",
        help="CSV file containing the measurements"
    )

    args = parser.parse_args()

    if args.alpha is not None:

        if args.filter != "ema":
            parser.error("--alpha is only available for EMA")

        if not 0 < args.alpha <= 1:
            parser.error("Alpha must satisfy 0 < alpha <= 1")

    else:

        if args.M is None:
            args.M = 3

        if args.M < 1:
            parser.error("M must be positive")

        if args.filter in ["median", "sma"] and args.M % 2 == 0:
            parser.error("M must be odd for centred filters")

    return args


###################################################################################################
# Loading estimated parameters
###################################################################################################

def load_parameters():

    with np.load("acc_parameters.npz") as data:

        acc_parameters = data["arr_0"]

    with np.load("gyro_parameters.npz") as data:

        gyro_parameters = data["arr_0"]

    acc_bias = acc_parameters[0, :]
    gyro_bias = gyro_parameters[0, :]

    return acc_bias, gyro_bias


###################################################################################################
# Loading measurements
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

    raw = Data[3:, 1:7]

    return time_s, raw


###################################################################################################
# Bias compensation
###################################################################################################

def remove_bias(raw, acc_bias, gyro_bias):

    bias = np.concatenate((acc_bias, gyro_bias))

    unbiased = raw - bias

    return unbiased


###################################################################################################
# Median filter
###################################################################################################

def median(data, M):

    filtered = median_filter(
        data,
        size=(M, 1),
        mode="nearest",
        origin=(M // 2,0)
    )

    return filtered


###################################################################################################
# Simple Moving Average
###################################################################################################

def sma(data, M):

    filtered = uniform_filter1d(
        data,
        size=M,
        axis=0,
        mode="nearest",
        origin=M // 2
    )

    return filtered


###################################################################################################
# Exponential Moving Average
###################################################################################################

def ema(data, alpha):

    filtered = np.empty_like(data, dtype=float)

    # Initial condition
    filtered[0] = data[0]

    for k in range(1, len(data)):

        filtered[k] = (
            alpha * data[k]
            + (1 - alpha) * filtered[k - 1]
        )

    return filtered


###################################################################################################
# Filter selection
###################################################################################################

def apply_filter(data, args):

    if args.filter == "median":

        filtered = median(data, args.M)

        title = f"Median Filter (M = {args.M})"

    elif args.filter == "sma":

        filtered = sma(data, args.M)

        title = f"Simple Moving Average (M = {args.M})"

    elif args.filter == "ema":

        if args.alpha is None:

            alpha = 2 / (args.M + 1)

            title = (
                f"Exponential Moving Average "
                f"(M = {args.M}, alpha = {alpha:.3f})"
            )

        else:

            alpha = args.alpha

            title = (
                f"Exponential Moving Average "
                f"(alpha = {alpha:.3f})"
            )

        filtered = ema(data, alpha)

    return filtered, title


###################################################################################################
# Filtering performance
###################################################################################################

def filtering_performance(unbiased, filtered):

    labels = ["X", "Y", "Z", "wx", "wy", "wz"]

    original_std = np.std(unbiased, axis=0)

    filtered_std = np.std(filtered, axis=0)

    reduction = np.divide(
        original_std - filtered_std,
        original_std,
        out=np.full_like(original_std, np.nan),
        where=original_std != 0
    ) * 100

    print("\n" + "=" * 60)

    print(
        f"{'Axis':<10}"
        f"{'Original STD':>15}"
        f"{'Filtered STD':>15}"
        f"{'Reduction':>15}"
    )

    print("-" * 60)

    for i in range(6):

        print(
            f"{labels[i]:<10}"
            f"{original_std[i]:>15.4f}"
            f"{filtered_std[i]:>15.4f}"
            f"{reduction[i]:>14.2f}%"
        )

    print("=" * 60)
    return original_std, filtered_std, reduction


###################################################################################################
# Plotting
###################################################################################################

def plot_data(time_s, unbiased, filtered, title):

    labels = ["X", "Y", "Z", "wx", "wy", "wz"]

    units = ["mg", "mg", "mg", "deg/s", "deg/s", "deg/s"]

    fig, axes = plt.subplots(
        3, 2,
        figsize=(12, 8),
        sharex=True
    )

    axes = axes.flatten(order="F")

    fig.suptitle(title, fontsize=15)

    for i in range(6):

        axes[i].plot(
            time_s,
            unbiased[:, i],
            label="Unfiltered",
            color="tab:blue",
            linewidth=0.8,
            alpha=0.7
        )

        axes[i].plot(
            time_s,
            filtered[:, i],
            label="Filtered",
            color="tab:orange",
            linewidth=1.1
        )

        axes[i].set_title(labels[i])

        axes[i].set_xlabel("Time (s)")

        axes[i].set_ylabel(
            f"{labels[i]} ({units[i]})"
        )

        axes[i].grid(True, alpha=0.4)

    handles, legend_labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2
    )

    plt.tight_layout(rect=[0, 0.05, 1, 0.97])

    return fig

###################################################################################################
# Saving filtering experiment
###################################################################################################

def save_experiment(args, fig, original_std, filtered_std, reduction):

    # Experiment configuration
    method = args.filter
    M = args.M
    alpha = args.alpha

    # Determine experiment folder name
    if method == "ema":

        if alpha is None:
            alpha = 2 / (M + 1)

        else:
            M = round(2 / alpha - 1, 4)

        folder_name = f"{method}_{M:g}_{round(alpha, 4)}"

    else:

        folder_name = f"{method}_{M}"

    # Create experiment directory
    experiment_folder = (
        Path(__file__).resolve().parent
        / "filtering experiments"
        / folder_name
    )

    experiment_folder.mkdir(parents=True, exist_ok=True)

    # Original experiment filename without extension
    filename = Path(args.file).stem

    # Save figure
    fig.savefig(
        experiment_folder / f"{filename}_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Experiment conditions
    configuration = {
        "filename": args.file,
        "filter": method,
        "M": M
    }

    if method == "ema":
        configuration["alpha"] = alpha

    # Filtering results
    labels = ["X", "Y", "Z", "wx", "wy", "wz"]

    results = {}

    for i, label in enumerate(labels):

        results[label] = {
            "unit": "mg" if i < 3 else "deg/s",
            "original_std": float(original_std[i]),
            "filtered_std": float(filtered_std[i]),
            "reduction_percentage": (
                float(reduction[i])
                if np.isfinite(reduction[i])
                else None
            )
        }

    # Combine configuration and results
    experiment = {
        "configuration": configuration,
        "results": results
    }

    # Save JSON file
    with open(
        experiment_folder / f"{filename}_results.json",
        "w"
    ) as file:

        json.dump(experiment, file, indent=4)

    print(f"\nExperiment saved to: {experiment_folder}")

###################################################################################################
# Main
###################################################################################################

def main():

    args = parse_arguments()

    # Load calibration parameters
    acc_bias, gyro_bias = load_parameters()

    # Load measurements
    time_s, raw = load_data(args.file)

    # Remove sensor biases
    unbiased = remove_bias(raw, acc_bias, gyro_bias)

    # Apply selected filter
    filtered, title = apply_filter(unbiased, args)

    print("\n" + title)

    print(f"Experiment: {args.file}")

    # Evaluate filtering performance
    original_std, filtered_std, reduction = filtering_performance(
        unbiased, filtered
    )

    # Plot measurements
    fig = plot_data(time_s, unbiased, filtered, title)

    # Save experiment
    save_experiment(
        args, fig, original_std, filtered_std, reduction
    )

    plt.show()


###################################################################################################

if __name__ == "__main__":

    main()