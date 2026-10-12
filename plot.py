import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("datos.csv", delimiter=",")
plt.plot(data[:, 0], data[:, 1], label="x³ - x² + 1")
plt.plot(data[:, 0], data[:, 2], label="10^2")
plt.plot(data[:, 0], data[:, 3], label="10^3")
plt.plot(data[:, 0], data[:, 4], label="10^4")
plt.plot(data[:, 0], data[:, 5], label="10^5")
plt.legend()
plt.show()
