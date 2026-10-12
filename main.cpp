#include <vector>
#include <array>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <ctime>
#include <fstream>

using namespace std;

template <unsigned inputs, unsigned hidden_neurons, unsigned outputs>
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

	static float sigmoid(float x) {
		return 1 / (1 + exp(-x));
	}

public:
	explicit NeuralNetwork(bool classifier): b0({0}), b1({0}), classifier(classifier) {}
	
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
			hidden_layer[i] = sigmoid(hidden_layer[i] + b0[i]);

		for (unsigned i = 0; i < hidden_neurons; i++)
			for (unsigned j = 0; j < outputs; j++)
				output[j] += w1[i][j] * hidden_layer[i];

		for (unsigned i = 0; i < outputs; i++) {
			output[i] += b1[i];

			if (classifier)
				output[i] = sigmoid(output[i]);
		}

		return {hidden_layer, output};
	}

	// Inicializa todos los pesos en valores aleatorios en el rango [-0.05, 0.05]
	void random_init() {
		std::srand(std::time({}));
		
		for (unsigned i = 0; i < inputs; i++)
			for (unsigned j = 0; j < hidden_neurons; j++)
				w0[i][j] = (double) std::rand() / RAND_MAX / 10.0 - 0.05;
		for (unsigned i = 0; i < hidden_neurons; i++)
			for (unsigned j = 0; j < outputs; j++)
				w1[i][j] = (double) std::rand() / RAND_MAX / 10.0 - 0.05;

		for (unsigned i = 0; i < hidden_neurons; i++)
			b0[i] = (double) std::rand() / RAND_MAX / 10.0 - 0.05;

		for (unsigned i = 0; i < outputs; i++)
			b1[i] = (double) std::rand() / RAND_MAX / 10.0 - 0.05;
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
		
		random_init();

		// Algoritmo de Backpropagation
		// Basado en el libro Machine Learning de Mitchell
		for (unsigned n = 0; n < max_it; n++) {
			for (unsigned m = 0; m < X.size(); m++) {
				const auto &x = X[m];

				// Cómputo del resultado calculado por la red actual
				auto layers = eval_with_layers(x);
				
				// Cómputo de derivadas
				for (unsigned j = 0; j < outputs; j++) {
					delta_outputs[j] = layers.output[j] - Y[m][j];
					if (classifier)
						delta_outputs[j] *= layers.output[j] * (1 - layers.output[j]);
				}
				
				for (unsigned j = 0; j < hidden_neurons; j++) {
					delta_hidden[j] = 0;

					for (unsigned k = 0; k < outputs; k++)
						delta_hidden[j] += w1[j][k] * delta_outputs[k];
					
					delta_hidden[j] *= layers.hidden_layer[j] * (1 - layers.hidden_layer[j]);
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


int main() {
	/* Implementación de una red neuronal que calcula la operación XOR
		NeuralNetwork<2, 2, 1> n(true);
		array<float, 2> weights1({10, 10});
		array<float, 1> weights2({10});
		array<float, 1> weights3({-10});

		n.set_weights({weights1, weights1}, {weights2, weights3}, {-5, -15}, {-5});
		auto res = n.eval({0, 0});

		cout << res[0] << endl;
	*/

	float min = -1,
		  max = 1,
		  points = 40;

	NeuralNetwork<1, 3, 1> n(false);

	vector<array<float, 1>> X;
	vector<array<float, 1>> Y;

	float step = (max - min) / points;
	for (float x = min; x <= max; x += step) {
		X.push_back({x});
		Y.push_back({x * x * x - x * x + 1});
	}

	std::ofstream out("datos.csv");

	vector<vector<array<float, 1>>> res;

	for (unsigned its = 100; its < 100001; its *= 10) {
		n.train(X, Y, its);

		res.push_back(n.eval(X));
	}

	unsigned i = 0;
	for (double x = min; x <= max; x += step, i++) {
		out << x << "," << x * x * x - x * x + 1;

		for (const auto &r: res) {
			out << "," << r[i][0];
		}

		out << endl;
	}
}
