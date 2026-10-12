import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("datos.csv", delimiter=",")
plt.plot(data[:, 0], data[:, 1])
plt.plot(data[:, 0], data[:, 2])
plt.show()
