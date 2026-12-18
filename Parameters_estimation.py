import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


###################################################################################################
# Outlier rejection
###################################################################################################

def stationary_mask(samples, threshold=3.5):

    median = np.median(samples, axis=0)

    deviation = np.abs(samples - median)

    mad = np.median(deviation, axis=0)

    robust_std = 1.4826 * mad

    # Decision boundaries
    upper_bound = median + threshold * robust_std
    lower_bound = median - threshold * robust_std

    outliers = (robust_std > 0) & (
        deviation > threshold * robust_std
    )

    keep = ~np.any(outliers, axis=1)

    return keep, lower_bound, upper_bound, outliers


###################################################################################################
# Plotting the data
###################################################################################################

def plot_data(time_s, raw, keep_acc=None, keep_gyro=None,
              lower_bound=None, upper_bound=None, outliers=None,
              filename="still"):

    X, Y, Z, wx, wy, wz = raw.T

    signals = [X, Y, Z, wx, wy, wz]

    labels = ["X", "Y", "Z", "wx", "wy", "wz"]

    units = ["mg", "mg", "mg", "deg/s", "deg/s", "deg/s"]

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)

    axes = axes.flatten(order="F")

    for i in range(6):

        # Raw measurements
        axes[i].plot(
            time_s, signals[i],
            linewidth=0.8,
            label="Raw measurements"
        )

        # Select the corresponding sensor mask
        if i < 3:
            keep = keep_acc
        else:
            keep = keep_gyro

        if keep is not None:

            # Upper and lower decision boundaries
            if upper_bound[i] > lower_bound[i]:

                axes[i].axhline(
                    upper_bound[i],
                    color="black",
                    linestyle="--",
                    linewidth=1,
                    label="Decision boundaries"
                )

                axes[i].axhline(
                    lower_bound[i],
                    color="black",
                    linestyle="--",
                    linewidth=1
                )

            # Measurements rejected because of another axis
            indirect_rejection = (~keep) & (~outliers[:, i])

            axes[i].scatter(
                time_s[indirect_rejection],
                signals[i][indirect_rejection],
                color="darkorange",
                s=10,
                linewidths=0,
                zorder=3,
                label="Rejected due to another axis"
            )

            # Measurements exceeding their own boundaries
            axes[i].scatter(
                time_s[outliers[:, i]],
                signals[i][outliers[:, i]],
                color="red",
                s=18,
                linewidths=0,
                zorder=4,
                label="Outliers"
            )

        axes[i].set_title(labels[i])
        axes[i].set_xlabel("Time (s)")
        axes[i].set_ylabel(f"{labels[i]} ({units[i]})")
        axes[i].grid(True)

    # Shared legend
    if keep_acc is not None:

        handles, legend_labels = axes[0].get_legend_handles_labels()

        fig.legend(
            handles,
            legend_labels,
            loc="lower center",
            ncol=4
        )

        plt.tight_layout(rect=[0, 0.05, 1, 1])

    else:

        plt.tight_layout()

    plt.show()

    output_dir = Path(__file__).parent / "parameter_estimation_results"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(output_dir / f"{filename}_plot.png",
                dpi=300, bbox_inches="tight")

    
###################################################################################################
# Parameter estimation
###################################################################################################

def estimate_parameters(acc_data, gyro_data):

    X, Y, Z = acc_data.T

    wx, wy, wz = gyro_data.T

    # Mean of the measurements of the accelerometer
    X_bias = np.mean(X)
    Y_bias = np.mean(Y)
    Z_bias = np.mean(Z-1000)  # 1g = 1000 mg

    print(f"X_bias: {X_bias:.4f}")
    print(f"Y_bias: {Y_bias:.4f}")
    print(f"Z_bias: {Z_bias:.4f}")

    # Standard deviation for the accelerometer
    X_std = np.std(X-X_bias)
    Y_std = np.std(Y-Y_bias)
    Z_std = np.std(Z-Z_bias)

    print(f"X_std: {X_std:.4f}")
    print(f"Y_std: {Y_std:.4f}")
    print(f"Z_std: {Z_std:.4f}")

    # Mean of the measurements of the rate-gyro
    wx_bias = np.mean(wx)
    wy_bias = np.mean(wy)
    wz_bias = np.mean(wz)

    print(f"wx_bias: {wx_bias:.4f}")
    print(f"wy_bias: {wy_bias:.4f}")
    print(f"wz_bias: {wz_bias:.4f}")

    # Standard deviation for the rate-gyro
    wx_std = np.std(wx-wx_bias)
    wy_std = np.std(wy-wy_bias)
    wz_std = np.std(wz-wz_bias)

    print(f"wx_std: {wx_std:.4f}")
    print(f"wy_std: {wy_std:.4f}")
    print(f"wz_std: {wz_std:.4f}")

    # Accelerometer noise covariance matrix
    acc_cov = np.cov(acc_data, rowvar=False, ddof=0)

    # Gyroscope noise covariance matrix
    gyro_cov = np.cov(gyro_data, rowvar=False, ddof=0)

    print("\nAccelerometer covariance matrix:")
    print(acc_cov)

    print("\nGyroscope covariance matrix:")
    print(gyro_cov)

    # Accelerometer and gyroscope parameters
    acc_parameters = np.array([
        [X_bias, Y_bias, Z_bias],
        [X_std, Y_std, Z_std]
    ])

    gyro_parameters = np.array([
        [wx_bias, wy_bias, wz_bias],
        [wx_std, wy_std, wz_std]
    ])

    return acc_parameters, gyro_parameters, acc_cov, gyro_cov


###################################################################################################
# Saving parameters
###################################################################################################

def save_parameters(acc_parameters, gyro_parameters, acc_cov, gyro_cov):

    np.savez(
        "acc_parameters.npz",
        acc_parameters,
        covariance=acc_cov
    )

    np.savez(
        "gyro_parameters.npz",
        gyro_parameters,
        covariance=gyro_cov
    )



###################################################################################################
# Main
###################################################################################################

def main(outlier_rejection=True):

    # Read the previously saved data
    #filename = "tests_data/henrique/other_IMU/still_1.csv"
    filename = "tests_data/henrique/other_IMU/still_2.csv"
    #filename = "tests_data/henrique/optimized_aquisition_rest_2.csv"

    Noise_data = np.loadtxt(
        filename, delimiter=",", skiprows=1, ndmin=2
    )

    time_us = Noise_data[:, 0]

    time_s = (time_us - time_us[0]) / 1e6

    raw = Noise_data[:, 1:7]

    acc_raw = raw[:, :3]
    gyro_raw = raw[:, 3:]

    # Outlier rejection
    if outlier_rejection:

        keep_acc, lower_acc, upper_acc, outliers_acc = stationary_mask(acc_raw)

        keep_gyro, lower_gyro, upper_gyro, outliers_gyro = stationary_mask(gyro_raw)

        acc_clean = acc_raw[keep_acc]
        gyro_clean = gyro_raw[keep_gyro]

        print(f"Accelerometer: Rejected {len(raw) - len(acc_clean)}/{len(raw)} samples")
        print(f"Gyroscope: Rejected {len(raw) - len(gyro_clean)}/{len(raw)} samples")

        # Combine decision boundaries and outliers for plotting
        lower_bound = np.concatenate((lower_acc, lower_gyro))
        upper_bound = np.concatenate((upper_acc, upper_gyro))

        outliers = np.hstack((outliers_acc, outliers_gyro))

        plot_data(time_s, raw, keep_acc, keep_gyro,
            lower_bound, upper_bound, outliers,
            filename=Path(filename).stem)

    else:

        acc_clean = acc_raw
        gyro_clean = gyro_raw

        plot_data(time_s, raw, filename=Path(filename).stem + "_no_rejection")

    # Parameter estimation
    acc_parameters, gyro_parameters, acc_cov, gyro_cov = estimate_parameters(
        acc_clean, gyro_clean
    )

    # Saving parameters
    #save_parameters(acc_parameters, gyro_parameters, acc_cov, gyro_cov)


###################################################################################################

if __name__ == "__main__":

    main(outlier_rejection=True)