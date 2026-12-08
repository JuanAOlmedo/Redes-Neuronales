#pragma once

#include "function.hpp"
#include "uniform_distribution.hpp"
#include "matrix.hpp"

#include <ctime>
#include <random>
#include <vector>

#define SHUFFLE_WAIT 50

using namespace std;

template <bool classifier, typename Activation = TanH>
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

	default_random_engine generator;
public:
	explicit NeuralNetwork(vector<int> network_dimensions, unsigned seed = 1)
	  : network_dimensions(network_dimensions), generator(seed) {
	  layers = network_dimensions.size();
		assert(layers >= 2);

	  w.reserve(layers);
	  b.reserve(layers);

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

	// Idéntico a eval, solo que devuelve valores de la capa oculta
	void eval_with_layers(const Matrix &input, vector<Matrix> &layer_output, vector<Matrix> &layer_input) const {
	  if (layer_input[0].rows() > 0) {
  	  for (int i = 0; i < network_dimensions[0]; i++) {
  			layer_input[0](i, 0) = input(i, 0);
  			layer_output[0](i, 0) = input(i, 0);
  		}
		} else {
  		layer_input[0] = input;
  		layer_output[0] = input;
		}

		for (int layer = 1; layer < layers; layer++) {
		  for (int i = 0; i < network_dimensions[layer]; i++) {
				float acc = b[layer](i, 0);

  		  for (int j = 0; j < network_dimensions[layer - 1]; j++)
          acc += w[layer](i, j) * layer_output[layer - 1](j, 0);

        layer_input[layer](i, 0) = layer_output[layer](i, 0) = acc;
			}

      if (layer < layers - 1) {
    		for (int j = 0; j < network_dimensions[layer]; j++)
          layer_output[layer](j, 0) = Activation{}(layer_output[layer](j, 0));
      } else if (classifier) {
        // Si la red es de clasificación, aplicamos softmax en la última capa
        float max = layer_output[layer](0, 0);
    		for (int j = 1; j < network_dimensions[layer]; j++)
          if (layer_output[layer](j, 0) > max)
            max = layer_output[layer](j, 0);

    		for (int j = 0; j < network_dimensions[layer]; j++)
          layer_output[layer](j, 0) = exp(layer_output[layer](j, 0) - max);

        layer_output[layer].normalize();
      }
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
		// La primera capa no tiene matriz así que la inicializamos como una matriz vacía.
		delta.push_back(Matrix(0, 0));

		for (int layer = 1; layer < layers; layer++)
		  delta.push_back(Matrix(network_dimensions[layer], 1));

		// Hacemos que los vectores de salida y entrada tengan en un principio la misma
		// dimensión que b.
		vector<Matrix> layer_output = b; // La salida de cada capa después de un forward pass
  	vector<Matrix> layer_input = b;  // La entrada de cada capa después de un forward pass

		// Algoritmo de Backpropagation con descenso por gradiente estocástico.
		// Basado en el libro Machine Learning de Mitchell.
		for (unsigned n = 0; n < max_it; n++) {
		  if (n % SHUFFLE_WAIT == 0)
				shuffle(indices.begin(), indices.end(), generator);

			for (auto m : indices) {
				const auto &x = X[m];

				// Resultado calculado por la red actual
				eval_with_layers(x, layer_output, layer_input);

				// Cómputo de derivadas
				for (int i = 0; i < network_dimensions[layers - 1]; i++)
  				delta[layers - 1](i, 0) = layer_output[layers - 1](i, 0) - Y[m](i, 0);

				for (int layer = layers - 2; layer > 0; layer--) {
  				for (int i = 0; i < network_dimensions[layer]; i++) {
            float acc = 0;

    				for (int j = 0; j < network_dimensions[layer + 1]; j++)
    				  acc += w[layer + 1](j, i) * delta[layer + 1](j, 0);

            delta[layer](i, 0) = acc;
          }

					for (int i = 0; i < network_dimensions[layer]; i++)
   					delta[layer](i, 0) *= Activation{}.derivative(layer_input[layer](i, 0), layer_output[layer](i, 0));
				}

				// Actualización de todos los pesos de la red
				for (int j = 0; j < network_dimensions[1]; j++)
  				for (int i = 0; i < network_dimensions[0]; i++)
						w[1](j, i) -= nabla * delta[1](j, 0) * x(i, 0);

				for (int i = 0; i < network_dimensions[1]; i++)
					b[1](i, 0) -= nabla * delta[1](i, 0);

				for (int layer = 2; layer < layers; layer++) {
  				for (int j = 0; j < network_dimensions[layer]; j++)
    				for (int i = 0; i < network_dimensions[layer - 1]; i++)
  						w[layer](j, i) -= nabla * delta[layer](j, 0) * layer_output[layer - 1](i, 0);

          for (int i = 0; i < network_dimensions[layer]; i++)
   					b[layer](i, 0) -= nabla * delta[layer](i, 0);
				}
			}
		}
	}
};
