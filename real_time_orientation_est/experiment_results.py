"""Store the full replay and a compact report summary, without assuming ground truth."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from Covariance_prop import K_ACC_DEG


COLUMNS = [
    "acc_roll_deg", "acc_pitch_deg", "gyro_roll_deg", "gyro_pitch_deg",
    "gyro_yaw_deg", "ci_roll_deg", "ci_pitch_deg", "ci_yaw_deg",
    "weight_acc", "weight_gyro", "specific_force_g", "tilt_disagreement_deg",
    "acc_variance_rad2", "gyro_variance_rad2", "ci_variance_rad2", "fallback"
]


def summary(values):
    valid = values[np.isfinite(values)]
    if not valid.size:
        return None
    return dict(mean=float(valid.mean()), std=float(valid.std()),
                min=float(valid.min()), max=float(valid.max()),
                median=float(np.median(valid)), p95=float(np.percentile(valid, 95)))


def number(value):
    return str(float(value)).removesuffix(".0")


def save_run(estimates, args, initial_std, bias_std):
    rows = [(s.t, s.values) for s in estimates]
    if not rows:
        raise ValueError("No estimates to save")
    times = np.array([t for t, _ in rows])
    data = np.stack([v for _, v in rows])
    initial = "_".join(map(number, args.initial))
    folder = args.output / (f"CI_{args.acc_model}_M{args.M}_alpha{number(args.alpha)}"
                            f"_init_{initial}_skip{args.skip}")
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder / Path(args.file).stem
    np.savetxt(f"{prefix}_samples.csv", np.column_stack((times, data)),
               header="time_s," + ",".join(COLUMNS), comments="",
               delimiter=",", fmt="%.12g")

    duration = float(times[-1] - times[0])
    # Relative 3D rotations avoid spurious jumps at Euler angle wraps.
    rotations = Rotation.from_euler("xyz", data[:, 5:8], degrees=True)
    steps = (np.rad2deg((rotations[:-1].inv() * rotations[1:]).magnitude())
             if len(times) > 1 else np.empty(0))
    report = {
        "rotation_per_sample_deg": summary(steps),
        "steps_over_5_deg": int(np.count_nonzero(steps > 5)),
        "steps_over_10_deg": int(np.count_nonzero(steps > 10)),
        "configuration": {
            "filename": Path(args.file).name, "filter": "causal SMA", "M": args.M,
            "acc_model": args.acc_model, "K_acc_deg": K_ACC_DEG,
            "alpha": args.alpha, "initial_roll_pitch_yaw_deg": list(args.initial),
            "skip": args.skip, "initial_std_deg": initial_std,
            "residual_bias_std_dps": bias_std,
            "ci_model": "local isotropic tilt, independent gyro integration",
        },
        "samples": len(times), "duration_s": duration,
        "mean_rate_hz": (len(times)-1) / duration if duration else None,
        "gyro_fallback_count": int(data[:, 15].sum()),
        "specific_force_outside_0.9_to_1.1_g_pct":
            float(100 * np.mean((data[:, 10] < .9) | (data[:, 10] > 1.1))),
        "final_unwrapped_angles_deg": {
            "accelerometer_roll_pitch": data[-1, :2].tolist(),
            "gyroscope_roll_pitch_yaw": data[-1, 2:5].tolist(),
            "ci_roll_pitch_yaw": data[-1, 5:8].tolist(),
        },
        "tilt_correction_from_gyro_deg": summary(np.where(
            data[:, 15] > 0, 0.0, data[:, 8] * data[:, 11])),
        "statistics": {name: summary(data[:, i])
                       for i, name in enumerate(COLUMNS[8:15], 8)},
        "notes": [
            "The weights apply to tilt only. Gravity gives no absolute heading.",
            "Tilt disagreement is the angle between the two predicted up directions.",
            "Statistics exclude non-finite values. Disagreement is undefined at zero force.",
            "These are model variances and differences between estimates, not measured errors."
        ]
    }
    with open(f"{prefix}_results.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)
    return times, data, prefix
