import csv
from pathlib import Path

import serial


PORT = "COM6"
BAUD_RATE = 115200 # must match with aquisition script
CSV_PATH = Path(__file__).resolve().with_name("data.csv")
COLUMNS = ("time_us", "ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps")

# IMU measurement ranges
ACC_RANGE = 4       # g
GYRO_RANGE = 2000   # deg/s

# Conversion factors
ACC_SCALE = ACC_RANGE * 1000 / 32768
GYRO_SCALE = GYRO_RANGE / 32768

def convert_raw_imu(aX, aY, aZ, wx, wy, wz):

     # Accelerometer: raw -> mg
    aX = aX * ACC_SCALE
    aY = aY * ACC_SCALE
    aZ = aZ * ACC_SCALE

    # Gyroscope: raw -> deg/s
    wx = wx * GYRO_SCALE
    wy = wy * GYRO_SCALE
    wz = wz * GYRO_SCALE

    return aX, aY, aZ, wx, wy, wz


def read_and_wait(ser, writer):
    pending = bytearray()

    while True:
        # A timeout can split one sample across two reads.
        pending.extend(ser.readline())
        if not pending.endswith(b"\n"):
            continue

        line = pending.decode("ascii", errors="replace").strip()
        pending.clear()
        fields = line.split()

        if len(fields) != len(COLUMNS):
            print("Skipped:", line)
            continue

        try:
            time_us, aX, aY, aZ, wx, wy, wz = map(float, fields)

        except ValueError:
            print("Skipped:", line)
            continue

        # Convert raw measurements into mg and deg/s
        aX, aY, aZ, wx, wy, wz = convert_raw_imu(
            aX, aY, aZ, wx, wy, wz
        )
        
        writer.writerow([time_us,aX, aY, aZ, wx, wy, wz])
        print(time_us, aX, aY, aZ, wx, wy, wz)


def main():
    with serial.Serial(PORT, BAUD_RATE, timeout=1) as ser:
        with CSV_PATH.open("a", newline="", encoding="utf-8", buffering=1) as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(COLUMNS)

            print(f"Recording from {ser.name} to {CSV_PATH}")
            print("Press Ctrl+C to stop.")
            try:
                read_and_wait(ser, writer)
            except KeyboardInterrupt:
                print("Recording stopped.")


if __name__ == "__main__":
    main()