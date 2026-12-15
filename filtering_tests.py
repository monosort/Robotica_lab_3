import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import medfilt

#################################################################################################
# Data from the static sensor experience
#################################################################################################

acc_parameters = np.load("acc_parameters.npz")["arr_0"]
gyro_parameters = np.load("gyro_parameters.npz")["arr_0"]

X_bias = acc_parameters[0, 0]
Y_bias = acc_parameters[0, 1]
Z_bias = acc_parameters[0, 2]

X_std = acc_parameters[1, 0]
Y_std = acc_parameters[1, 1]
Z_std = acc_parameters[1, 2]

wx_bias = gyro_parameters[0, 0]
wy_bias = gyro_parameters[0, 1]
wz_bias = gyro_parameters[0, 2]

wx_std = gyro_parameters[1, 0]
wy_std = gyro_parameters[1, 1]
wz_std = gyro_parameters[1, 2]

#################################################################################################


#################################################################################################
# First approach - Removing bias + median filter
#################################################################################################

filename = input("Enter the CSV filename: ")
Data = np.loadtxt(filename, delimiter=",", skiprows=1, ndmin=2)

time_punch_us = Data[3:, 0]
X_Data = Data[3:, 1]
Y_Data = Data[3:, 2]
Z_Data = Data[3:, 3]
wx_Data = Data[3:, 4]
wy_Data = Data[3:, 5]
wz_Data = Data[3:, 6]

# Removing bias on both sensors
X_unbiased = X_Data - X_bias
Y_unbiased = Y_Data - Y_bias
Z_unbiased = Z_Data - Z_bias
wx_unbiased = wx_Data - wx_bias
wy_unbiased = wy_Data - wy_bias
wz_unbiased = wz_Data - wz_bias

# Applying a median filter
Kernel = 3

X_filtered = medfilt(X_unbiased, kernel_size=Kernel)
Y_filtered = medfilt(Y_unbiased, kernel_size=Kernel)
Z_filtered = medfilt(Z_unbiased, kernel_size=Kernel)

wx_filtered = medfilt(wx_unbiased, kernel_size=Kernel)
wy_filtered = medfilt(wy_unbiased, kernel_size=Kernel)
wz_filtered = medfilt(wz_unbiased, kernel_size=Kernel)

# Plotting 
time_s = (time_punch_us - time_punch_us[0]) / 1e6

raw = [X_Data, Y_Data, Z_Data, wx_Data, wy_Data, wz_Data]
filtered = [X_filtered, Y_filtered, Z_filtered,
            wx_filtered, wy_filtered, wz_filtered]

labels = ["X", "Y", "Z", "wx", "wy", "wz"]
units = ["mg", "mg", "mg", "deg/s", "deg/s", "deg/s"]

fig, axes = plt.subplots(3, 2, figsize=(12, 8))
axes = axes.flatten()

for i in range(6):
    axes[i].plot(time_s, raw[i], label="Original")
    axes[i].plot(time_s, filtered[i], label="Filtered")
    axes[i].set_title(labels[i])
    axes[i].set_ylabel(units[i])
    axes[i].set_xlabel("Time (s)")
    axes[i].legend()
    axes[i].grid()

plt.tight_layout()
plt.show()

#############################################################################################
