import csv
import gzip
import os
import struct
import urllib.request

BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"

def bajar(nombre):
    if not os.path.exists(nombre):
        urllib.request.urlretrieve(BASE + nombre, nombre)
    return nombre

def leer_imagenes(nombre):
    with gzip.open(bajar(nombre), "rb") as f:
        _, n, filas, cols = struct.unpack(">IIII", f.read(16))
        imagenes = []
        for _ in range(n):
            img = f.read(filas * cols)
            # relleno de 28x28 a 32x32
            grilla = [[0] * 32 for _ in range(2)]
            grilla += [[0, 0, *img[i*cols:(i+1)*cols], 0, 0] for i in range(filas)]
            grilla += [[0] * 32 for _ in range(2)]
            imagenes.append(grilla)
        return imagenes

def leer_etiquetas(nombre):
    with gzip.open(bajar(nombre), "rb") as f:
        f.read(8)   # cabecera
        return list(f.read())

def guardar_csv(nombre, X, y):
    with open(nombre, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"] + [f"p{i}" for i in range(32 * 32)])
        for img, etiqueta in zip(X, y):
            w.writerow([etiqueta] + [p for fila in img for p in fila])

X_train = leer_imagenes("train-images-idx3-ubyte.gz")
y_train = leer_etiquetas("train-labels-idx1-ubyte.gz")
X_test  = leer_imagenes("t10k-images-idx3-ubyte.gz")
y_test  = leer_etiquetas("t10k-labels-idx1-ubyte.gz")

# vista rápida en la terminal
print(y_train[0])
for fila in X_train[0]:
    print("".join("#" if p > 127 else "." for p in fila))

guardar_csv("mnist_train.csv", X_train, y_train)
guardar_csv("mnist_test.csv", X_test, y_test)
