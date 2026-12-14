import numpy as np
import matplotlib.pyplot as plt

###################################################################################################
# Static sensor Experiment
###################################################################################################

# Read the previously saved data
Noise_data = np.loadtxt("tests_data/henrique/optimized_aquisition_rest_2.csv", delimiter=",", skiprows=1, ndmin=2)

time_us = Noise_data[:, 0]
X = Noise_data[:, 1]
Y = Noise_data[:, 2]
Z = Noise_data[:, 3]
wx = Noise_data[:, 4]
wy = Noise_data[:, 5]
wz = Noise_data[:, 6]

# Plotting the data
time_s = (time_us - time_us[0]) / 1e6
signals = [X, Y, Z, wx, wy, wz]
labels = ["X", "Y", "Z", "wx", "wy", "wz"]
units = ["mg", "mg", "mg", "deg/s", "deg/s", "deg/s"]

fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
axes = axes.flatten(order="F")

for i in range(6):
    axes[i].plot(time_s, signals[i], linewidth=0.8)
    axes[i].set_title(labels[i])
    axes[i].set_xlabel("Time (s)")
    axes[i].set_ylabel(f"{labels[i]} ({units[i]})")
    axes[i].grid(True)

plt.tight_layout()
plt.show()

# Mean of the measurements of the accelerometer
X_bias = np.mean(X)
Y_bias = np.mean(Y)
Z_bias = np.mean(Z-1000) # 9.80655 is 1g, in mg is 1000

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

# Standard deviation 
wx_std = np.std(wx-wx_bias)
wy_std = np.std(wy-wy_bias)
wz_std = np.std(wz-wz_bias)

print(f"wx_std: {wx_std:.4f}")
print(f"wy_std: {wy_std:.4f}")
print(f"wz_std: {wz_std:.4f}")

# Saving accelerometer and gyroscope parameters
acc_parameters = np.array([[X_bias, Y_bias, Z_bias], [X_std, Y_std, Z_std]])
gyro_parameters = np.array([[wx_bias, wy_bias, wz_bias], [wx_std, wy_std, wz_std]])

np.savez("acc_parameters.npz", acc_parameters)
np.savez("gyro_parameters.npz", gyro_parameters)

#################################################################################################

