import sys
from itertools import chain, islice
from pathlib import Path

import numpy as np
import serial

sys.path.append(str(Path(__file__).resolve().parents[1]))
from professor_files.lab3_pyserial_comm_arduino import PORT, BAUD_RATE, convert_raw_imu
from inclinometer import inclinometer
from simulation import load_parameters, process
from visualization import live_display

import csv
from datetime import datetime

def get_readings():
    filename = datetime.now().strftime("experiment_%Y%m%d_%H%M%S.csv")

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_us", "ax_mg", "ay_mg", "az_mg",
                         "gx_dps", "gy_dps", "gz_dps"])

        for fields in lines:
            if len(fields) == 7:
                t = float(fields[0])
                values = np.array(convert_raw_imu(*map(float, fields[1:])))

                writer.writerow([t, *values])
                file.flush()

                yield t, values


def initial_orientation(readings):
    acc_bias, _, _, _ = load_parameters()
    acc = [values[:3] for _, values in islice(readings, 175)]
    mean_acc = np.mean(acc, axis=0, keepdims=True) - acc_bias
    roll, pitch, _ = inclinometer(mean_acc)
    return np.degrees([roll[0], pitch[0], 0])


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else PORT
    with serial.Serial(port, BAUD_RATE) as ser:
        lines = (line.split() for line in iter(ser.readline, b""))
        readings = get_readings()

        print("Hold still for initial alignment.")
        initial = initial_orientation(readings)
        first = next(readings)
        samples = (((t - first[0]) / 1e6, v[:3], v[3:]) for t, v in chain([first], readings))
        live_display(process(samples, M=5, initial=initial, alpha=0.5, acc_model="vector"))
