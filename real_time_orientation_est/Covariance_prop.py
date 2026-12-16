import numpy as np

###################################################################################################
# Accelerometer angular uncertainty
###################################################################################################

def accelerometer_variance(acc, acc_cov, M):

    # Acceleration magnitude
    magnitude = np.linalg.norm(acc)

    if magnitude < 1e-9:
        return np.inf

    # Normalized acceleration vector
    u = acc / magnitude

    # Covariance after SMA filtering
    filtered_cov = acc_cov / M

    # Jacobian of vector normalization
    J = (np.eye(3) - np.outer(u, u)) / magnitude

    # Propagate measurement covariance
    P_acc = J @ filtered_cov @ J.T

    # Equivalent angular variance
    var_acc = np.trace(P_acc) / 2

    # Deviation from the expected gravitational acceleration
    deviation = abs(magnitude - 1000) / 1000

    # Penalty for linear acceleration disturbances
    K_acc = np.deg2rad(10)

    var_acc += (K_acc * deviation)**2

    return var_acc

###################################################################################################
# Gyroscope orientation uncertainty
###################################################################################################

def gyroscope_variance(P_gyro, gyro_cov, R, dt):

    # Current rotation matrix
    rotation_matrix = R.as_matrix()

    # Rotate angular velocity covariance into inertial frame
    gyro_cov_inertial = (
        rotation_matrix @ gyro_cov @ rotation_matrix.T
    )

    # Propagate orientation covariance
    P_gyro = P_gyro + gyro_cov_inertial * dt**2

    # Equivalent tilt variance
    var_gyro = np.trace(P_gyro[:2, :2]) / 2

    return P_gyro, var_gyro