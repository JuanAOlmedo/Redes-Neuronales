#pragma once

#include "function.hpp"
#include "uniform_distribution.hpp"

#include <ctime>
#include <array>
#include <vector>

using namespace std;

template <unsigned inputs, unsigned hidden_neurons, unsigned outputs, typename Sigmoid = TanH>
requires Function<Sigmoid>
class NeuralNetwork {
private:
	struct eval_type {
		array<float, hidden_neurons> hidden_layer;
		array<float, outputs> output;
	};
	array<array<float, hidden_neurons>, inputs> w0;
	array<array<float, outputs>, hidden_neurons> w1;
	array<float, hidden_neurons> b0;
	array<float, outputs> b1;
	bool classifier;
public:
	explicit NeuralNetwork(bool classifier)
	  : b0({0}), b1({0}), classifier(classifier) {}

	void set_weights(
			const array<array<float, hidden_neurons>, inputs> &new_w0,
			const array<array<float, outputs>, hidden_neurons> &new_w1,
			const array<float, hidden_neurons> &new_b0,
			const array<float, outputs> &new_b1
		) {
		w0 = new_w0;
		w1 = new_w1;
		b0 = new_b0;
		b1 = new_b1;
	}

	// Devuelve el resultado que predice la red para un conjunto de entradas
	vector<array<float, outputs>> eval(const vector<array<float, inputs>> &input) const {
		vector<array<float, outputs>> output;
		output.reserve(input.size());

		for (const auto &i: input)
			output.push_back(eval(i));

		return output;
	}

	// Devuelve el resultado que predice la red para una entrada
	array<float, outputs> eval(const array<float, inputs> &input) const {
		return eval_with_layers(input).output;
	}

	// Idéntico a eval, solo que devuelve valores de la capa oculta
	eval_type eval_with_layers(const array<float, inputs> &input) const {
		array<float, hidden_neurons> hidden_layer({0});
		array<float, outputs> output({0});

		for (unsigned i = 0; i < inputs; i++)
			for (unsigned j = 0; j < hidden_neurons; j++)
				hidden_layer[j] += w0[i][j] * input[i];

		for (unsigned i = 0; i < hidden_neurons; i++)
			hidden_layer[i] = Sigmoid{}(hidden_layer[i] + b0[i]);

		for (unsigned i = 0; i < hidden_neurons; i++)
			for (unsigned j = 0; j < outputs; j++)
				output[j] += w1[i][j] * hidden_layer[i];

		for (unsigned i = 0; i < outputs; i++) {
			output[i] += b1[i];

			if (classifier)
				output[i] = Sigmoid{}(output[i]);
		}

		return {hidden_layer, output};
	}

	// Inicializa todos los pesos en valores aleatorios de forma que su distribución
	// sea uniforme, tenga media 0 y desviación estándar igual a m^(-1/2), donde m
	// es el número de conexiones entrantes al nodo
	void random_init() {
		std::srand(std::time({}));

		for (unsigned i = 0; i < inputs; i++) {
			for (unsigned j = 0; j < hidden_neurons; j++) {
     	  UniformDistribution u(1.0 / (inputs + 1));

				w0[i][j] = u.pick();
			}
		}
		for (unsigned i = 0; i < hidden_neurons; i++) {
			for (unsigned j = 0; j < outputs; j++) {
     	  UniformDistribution u(1.0 / (hidden_neurons + 1));

        w1[i][j] = u.pick();
			}
		}

		for (unsigned i = 0; i < hidden_neurons; i++) {
   	  UniformDistribution u(1.0 / (inputs + 1));

			b0[i] = u.pick();
		}
		for (unsigned i = 0; i < outputs; i++) {
   	  UniformDistribution u(1.0 / (hidden_neurons + 1));

			b1[i] = u.pick();
		}
 	}

	// Entrena la red en base a un conjunto de datos con el valor esperado
	// y con un máximo de iteraciones.
	void train(
			const vector<array<float, inputs>> &X,
			const vector<array<float, outputs>> &Y,
			unsigned max_it
		) {
		if (X.size() != Y.size())
			return;

		float nabla = 0.01;

		array<float, hidden_neurons> delta_hidden;
		array<float, outputs> delta_outputs;

		vector<unsigned> indices(X.size());

		std::iota(indices.begin(), indices.end(), 0);
		auto rng = default_random_engine {};
		shuffle(indices.begin(), indices.end(), rng);

		random_init();

		// Algoritmo de Backpropagation
		// Basado en el libro Machine Learning de Mitchell
		for (unsigned n = 0; n < max_it; n++) {
			for (auto m : indices) {
				const auto &x = X[m];

				// Cómputo del resultado calculado por la red actual
				auto layers = eval_with_layers(x);

				// Cómputo de derivadas
				for (unsigned j = 0; j < outputs; j++) {
					delta_outputs[j] = layers.output[j] - Y[m][j];

					if (classifier) {
  					float unit_input = b1[j];
  					for (unsigned i = 0; i < hidden_neurons; i++)
  						unit_input += w1[i][j] * layers.hidden_layer[i];

  					delta_outputs[j] *= Sigmoid{}.derivative(unit_input, layers.output[j]);
					}
				}

				for (unsigned j = 0; j < hidden_neurons; j++) {
					delta_hidden[j] = 0;

					for (unsigned k = 0; k < outputs; k++)
						delta_hidden[j] += w1[j][k] * delta_outputs[k];

					float unit_input = b0[j];
 					for (unsigned i = 0; i < inputs; i++)
						unit_input += w0[i][j] * X[m][i];

					delta_hidden[j] *= Sigmoid{}.derivative(unit_input, layers.hidden_layer[j]);
				}

				// Actualización de pesos de primera capa
				for (unsigned i = 0; i < inputs; i++)
					for (unsigned j = 0; j < hidden_neurons; j++)
						w0[i][j] -= nabla * delta_hidden[j] * x[i];

				for (unsigned i = 0; i < hidden_neurons; i++)
					b0[i] -= nabla * delta_hidden[i];

				// Actualización de pesos de segunda capa
				for (unsigned i = 0; i < hidden_neurons; i++)
					for (unsigned j = 0; j < outputs; j++)
						w1[i][j] -= nabla * delta_outputs[j] * layers.hidden_layer[i];

				for (unsigned i = 0; i < outputs; i++)
					b1[i] -= nabla * delta_outputs[i];
			}
		}
	}
};
