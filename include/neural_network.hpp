#pragma once

#include "function.hpp"
#include "matrix.hpp"

#include <ctime>
#include <random>
#include <vector>
#include <fstream>

#define SHUFFLE_WAIT 10

using namespace std;

template <bool classifier, bool convolution_layer = false, typename Activation = TanH>
requires Function<Activation>
class NeuralNetwork {
private:
	struct eval_type {
		vector<Matrix> layer_output;
		vector<Matrix> layer_input;
	};
	int layers;
	vector<int> network_dimensions;

	vector<Matrix> w;
	vector<Matrix> b;
	Matrix c;
	int conv_rows, conv_cols;

	default_random_engine generator;
public:
	explicit NeuralNetwork(vector<int> network_dimensions, unsigned seed = 1)
	  : network_dimensions(network_dimensions), c(3, 3), generator(seed) {
	  layers = network_dimensions.size();
		assert(layers >= 2);

	  w.reserve(layers);
	  b.reserve(layers);

		// Las primeras matrices de los vectores de pesos y sesgos son matrices vacías
		w.push_back(Matrix(0, 0));
		b.push_back(Matrix(0, 0));

		for (int layer = 1; layer < layers; layer++) {
		  w.push_back(Matrix(network_dimensions[layer], network_dimensions[layer - 1]));
			b.push_back(Matrix(network_dimensions[layer], 1));
		}
	}

	void set_weights(const vector<Matrix> &new_w, const vector<Matrix> &new_b) {
		w = new_w;
		b = new_b;
	}

	void set_convolution_params(int rows, int cols) {
	  conv_rows = rows;
		conv_cols = cols;
	}

	// Devuelve el resultado que predice la red para un conjunto de entradas
	vector<Matrix> eval(const vector<Matrix> &input) const {
		vector<Matrix> output;
		output.reserve(input.size());

		vector<Matrix> layer_output = b;
   	vector<Matrix> layer_input = b;

		for (const auto &i: input) {
      eval_with_layers(i, layer_output, layer_input);

			output.push_back(layer_output[layers - 1]);
		}

		return output;
	}

	// Devuelve el resultado que predice la red para una entrada
	Matrix eval(const Matrix &input) const {
  	vector<Matrix> layer_output = b;
  	vector<Matrix> layer_input = b;

    eval_with_layers(input, layer_output, layer_input);

		return layer_output[layers - 1];
	}

	// Idéntico a eval, solo que devuelve valores de la capa oculta.
	// layer_output contiene la salida de cada capa, mientras que layer_input contiene
	// la salida de cada capa antes de aplicar la función de activación.
	// Se asume que layer_input y layer_output están inicializados y tienen tamaños
	// idénticos a los de b.
	void eval_with_layers(const Matrix &input, vector<Matrix> &layer_output, vector<Matrix> &layer_input) const {
	  if (convolution_layer) {
			Matrix conv_input((conv_rows - 2) * (conv_cols - 2), 1);

			for (int i = 0; i < conv_rows - 2; i++) {
			  for (int j = 0; j < conv_cols - 2; j++) {
					float acc = 0;

					for (int k = 0; k < 3; k++)
					  for (int l = 0; l < 3; l++)
							acc += input((i + k) * conv_rows + j + l, 0) * c(k, l);

					conv_input(i * (conv_rows - 2) + j, 0) = acc;
				}
			}

			layer_output[0] = layer_input[0] = conv_input;
			for (int j = 0; j < network_dimensions[0]; j++)
        layer_output[0](j, 0) = Activation{}(layer_input[0](j, 0));
		} else {
  		layer_output[0] = layer_input[0] = input;
		}

		for (int layer = 1; layer < layers; layer++) {
			layer_input[layer] = w[layer] * layer_output[layer - 1] + b[layer];

      if (layer < layers - 1) {
    		for (int j = 0; j < network_dimensions[layer]; j++)
          layer_output[layer](j, 0) = Activation{}(layer_input[layer](j, 0));
      } else if (classifier) {
        // Si la red es de clasificación, aplicamos softmax en la última capa

        // Restamos a cada valor el máximo de entre todos para mejorar la estabilidad numérica
        // https://en.wikipedia.org/wiki/Softmax_function#Numerical_algorithms
        float max = layer_input[layer].max();

    		for (int j = 0; j < network_dimensions[layer]; j++)
          layer_output[layer](j, 0) = exp(layer_input[layer](j, 0) - max);

        layer_output[layer].normalize();
      } else
        layer_output[layer] = layer_input[layer];
		}
	}

	// Inicializa todos los pesos en valores aleatorios de forma que su distribución
	// sea uniforme, tenga media 0 y desviación estándar igual a m^(-1/2), donde m
	// es el número de conexiones entrantes al nodo
	void random_init() {
		for (int layer = 1; layer < layers; layer++) {
		  // Obtenemos el largo d del intervalo para que la distribución tenga la
			// varianza que queremos.
  		float var = 1.0 / (network_dimensions[layer - 1] + 1),
            d = sqrt(12 * var);

  		uniform_real_distribution<float> u(-d * 0.5, d * 0.5);

  		for (int i = 0; i < network_dimensions[layer]; i++)
  			for (int j = 0; j < network_dimensions[layer - 1]; j++)
  				w[layer](i, j) = u(generator);

      for (int i = 0; i < network_dimensions[layer]; i++)
  			b[layer](i, 0) = u(generator);

		}

		uniform_real_distribution<float> u(-0.5, 0.5);

		for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
   			c(i, j) = u(generator);
 	}

	// Entrena la red en base a un conjunto de datos con el valor esperado
	// y con un máximo de iteraciones.
	void train(const vector<Matrix> &X, const vector<Matrix> &Y, unsigned max_it, float nabla) {
		if (X.size() != Y.size())
			return;

		vector<unsigned> indices(X.size());

		std::iota(indices.begin(), indices.end(), 0);

		random_init();

		// Matrices de derivadas de cada peso (deltas), para cada capa.
		vector<Matrix> delta;
		delta.reserve(layers);

		for (int layer = 0; layer < layers; layer++)
		  delta.push_back(Matrix(1, network_dimensions[layer]));

		// Hacemos que los vectores de salida y entrada tengan en un principio la misma
		// dimensión que b.
		vector<Matrix> layer_output = b; // La salida de cada capa después de un forward pass
  	vector<Matrix> layer_input = b; // La salida de cada capa después de un forward pass, sin aplicar la activación

		// Algoritmo de Backpropagation con descenso por gradiente estocástico.
		// Basado en el libro Machine Learning de Mitchell.
		for (unsigned n = 0; n < max_it; n++) {
		  // Reordenamos las entradas cada SHUFFLE_WAIT iteraciones
		  if (n % SHUFFLE_WAIT == 0)
				shuffle(indices.begin(), indices.end(), generator);

			for (auto m : indices) {
				const auto &x = X[m];

				// Resultado calculado por la red actual
				eval_with_layers(x, layer_output, layer_input);

				// Cómputo de derivadas
				for (int i = 0; i < network_dimensions[layers - 1]; i++)
  				delta[layers - 1](0, i) = layer_output[layers - 1](i, 0) - Y[m](i, 0);

				// No es necesario calcular los deltas de la primera capa a no ser que
				// haya una capa de convolución más atrás.
				int limit = convolution_layer ? 0 : 1;

				for (int layer = layers - 2; layer >= limit; layer--) {
  				delta[layer] = delta[layer + 1] * w[layer + 1];

					for (int i = 0; i < network_dimensions[layer]; i++)
   					delta[layer](0, i) *= Activation{}.derivative(layer_input[layer](i, 0), layer_output[layer](i, 0));
				}

				// Actualización de todos los pesos de la red
				for (int layer = 1; layer < layers; layer++) {
  				for (int i = 0; i < network_dimensions[layer]; i++)
    				for (int j = 0; j < network_dimensions[layer - 1]; j++)
  						w[layer](i, j) -= nabla * delta[layer](0, i) * layer_output[layer - 1](j, 0);

  				for (int i = 0; i < network_dimensions[layer]; i++)
            b[layer](i, 0) -= nabla * delta[layer](0, i);
				}

				if (convolution_layer) {
				  Matrix conv_delta(3, 3);

					for (int i = 0; i < conv_rows - 2; i++) {
  					for (int j = 0; j < conv_cols - 2; j++) {
              double d = delta[0](0, i * (conv_cols - 2) + j);

              for (int k = 0; k < 3; k++)
                for (int l = 0; l < 3; l++)
                 	conv_delta(k, l) += x((i + k) * conv_cols + j + l, 0) * d;
            }
          }

					c -= nabla * conv_delta;
				}
			}
		}
	}

	void save_weights(ofstream &out) {
	  out << c << endl;

		for (int layer = 1; layer < layers; layer++) {
		  out << b[layer] << endl;
			out << w[layer] << endl;
		}
	}

	void load_weights(ifstream &in) {
    in >> c;

    for (int layer = 1; layer < layers; layer++) {
      in >> b[layer];
     	in >> w[layer];
    }
	}
};
