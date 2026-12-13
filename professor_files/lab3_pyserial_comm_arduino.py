import csv
from pathlib import Path

import serial


PORT = "COM3"
BAUD_RATE = 115200 # must match with aquisition script
CSV_PATH = Path(__file__).resolve().with_name("data.csv")
COLUMNS = ("time_us", "ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps")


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
            for field in fields:
                float(field)
        except ValueError:
            print("Skipped:", line)
            continue

        writer.writerow(fields)
        print(line)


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