import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("datos.csv", delimiter=",")
error = [
    np.linalg.norm(data[:, 1] - data[:, 2]),
    np.linalg.norm(data[:, 1] - data[:, 3]),
    np.linalg.norm(data[:, 1] - data[:, 4]),
    np.linalg.norm(data[:, 1] - data[:, 5])
]

plt.plot(data[:, 0], data[:, 1], label="x³ - x² + 1")
plt.plot(data[:, 0], data[:, 2], label="10^2, E=" + str(error[0]))
plt.plot(data[:, 0], data[:, 3], label="10^3, E=" + str(error[1]))
plt.plot(data[:, 0], data[:, 4], label="10^4, E=" + str(error[2]))
plt.plot(data[:, 0], data[:, 5], label="10^5, E=" + str(error[3]))
plt.legend()
plt.show()


data = np.loadtxt("datos2.csv", delimiter=",")
error = [
    np.linalg.norm(data[:, 1] - data[:, 2]),
    np.linalg.norm(data[:, 1] - data[:, 3]),
    np.linalg.norm(data[:, 1] - data[:, 4]),
    np.linalg.norm(data[:, 1] - data[:, 5])
]

print("1 - x^2 - y^2")
print("Error 10^2 = " + str(error[0]))
print("Error 10^3 = " + str(error[1]))
print("Error 10^4 = " + str(error[2]))
print("Error 10^5 = " + str(error[3]))
