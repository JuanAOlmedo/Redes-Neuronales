# Redes neuronales
Implementación de una biblioteca para crear y entrenar redes neuronales, escrita en C++ para CPUs sin usar código externo.
Incluye una biblioteca simple para hacer operaciones con matrices y la implementación del algoritmo de Backpropagation.

Soporta crear redes neuronales arbitrarias, con cualquier cantidad de capas y neuronas, especificar su función
de activación (para toda la red, no por capa), usar una capa de convolución al principio (con un filtro 3x3)
y elegir si aplicar softmax con pérdida de entropía cruzada en la última capa o mínimos cuadrados sin activación.

## Interfaz
Incluye como ejemplo una interfaz en Python que reconoce el dígito escrito en la pantalla, a partir del dataset
de MNIST.

<img width="612" height="836" alt="Aplicación reconociendo el dígito 3" src="https://github.com/user-attachments/assets/8ce216a0-7ce7-441c-a54d-94fcdc4d8a5c" />

Para ejecutar esta interfaz, compilar primero la aplicación con `make`. Es necesario tener instalada la librería
tkinter de python. Si ya están descargados los pesos (en el archivo `weights`), correr `python3 show.py` para abrir
la aplicación. Si no, se puede entrenar la red desde cero con el código de ejemplo en `main.cpp` y descargando el
dataset como CSV (ejecutando `download-dataset.py`). La red con los pesos preentrenados tiene accuracy de 0.98 sobre el conjunto de test.

## Ejemplo de uso
```c++
NeuralNetwork<true, false, ReLU> net({20, 128, 128, 10}); // clasificador con dos capas ocultas y ReLU
net.train(X, Y, 30, 0.01f); // 30 épocas, learning rate de 0.01
Matrix probs = net.eval(x); // evaluación de una instancia
```

## Referencias

- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.
- LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. En *Neural Networks: Tricks of the Trade* (pp. 9–50). Springer.
- jmlb (2017). [Derivation of the Gradient of the cross-entropy Loss](https://jmlb.github.io/ml/2017/12/26/Calculate_Gradient_Softmax/).
- Heiland-Allen, C. (2017). [Approximating hyperbolic tangent](https://mathr.co.uk/blog/2017-09-06_approximating_hyperbolic_tangent.html). mathr.
- Wikipedia. [Softmax function: Numerical algorithms](https://en.wikipedia.org/wiki/Softmax_function#Numerical_algorithms).

## Uso de IA
Los archivos `show.py` y `download-dataset.py` (que definen la interfaz visual y cómo descargar el dataset de ejemplo, respectivamente) están totalmente escritos con GPT de OpenAI y Claude de Anthropic. Durante el proceso consulté Claude de Anthropic en ciertos puntos teóricos y de optimización particulares, tomando código en algunos puntos de `matrix.hpp`
(en particular, en la función mul y las que hacen operaciones análogas a multiplicaciones).
El diseño y el resto de implementación son míos.
