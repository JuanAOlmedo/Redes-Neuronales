#include <vector>
#include <array>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <algorithm>
#include <random>
#include <concepts>

using namespace std;

template <typename S>
concept Function = requires(const S &s, float x) {
    { s(x) } -> std::convertible_to<float>;
    { s.derivative(x, x) } -> std::convertible_to<float>;
};

// La función logísitca usual
struct Logistic {
  float operator()(float x) const {
    return 1 / (1 + exp(-x));
  }

  float derivative(float x, float eval_x) const {
    return eval_x * (1 - eval_x);
  }
};

// La función 1.7159 * tanh(x * 2/3)
struct TanH {
  float operator()(float x) const {
    double x_x = x * x;

    return
      x * (1.14393 + (
        x_x * (-0.169472 + (
          x_x * (0.0301283 + (
            x_x * (-0.0054199 + (
              x_x * (0.000976134 + (
                -0.000175825 * x_x
              ))
            ))
          ))
        ))
      ));
  }

  float derivative(float x, float eval_x) const {
    double x_x = x * x;

    return 1.14393 + (
      x_x * (-0.508415 + (
        x_x * (0.150641 + (
          x_x * (-0.0379393 + (
            x_x * (0.0087852 + (
              x_x * -0.00193407
            ))
          ))
        ))
      ))
    );
  }
};

// Genera números distribuidos uniformemente en el intervalo [-d/2, d/2]
class UniformDistribution {
private:
  float d;
public:
  // Calcula el largo que debería tener el intervalo de forma de que su varianza sea var
  explicit UniformDistribution(float var) {
    d = sqrt(12 * var);
  }

  double pick() {
    return ((double) std::rand() / RAND_MAX - 0.5) * d;
  }
};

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

	vector<vector<array<float, 1>>> res;

	for (unsigned its = 100; its <= 100000; its *= 10) {
		n.train(X, Y, its);

		res.push_back(n.eval(X));
	}

	std::ofstream out("datos.csv");

	unsigned i = 0;
	for (double x = min; x <= max; x += step, i++) {
		out << x << "," << x * x * x - x * x + 1;

		for (const auto &r: res) {
			out << "," << r[i][0];
		}

		out << endl;
	}

	NeuralNetwork<2, 4, 1> n2(false);

	vector<array<float, 2>> X2;
	vector<array<float, 1>> Y2;

	for (float x = min; x <= max; x += step) {
		for (float y = min; y <= max; y += step) {
			X2.push_back({x, y});
			Y2.push_back({1 - x * x - y * y});
		}
	}

	std::ofstream out2("datos2.csv");

	vector<vector<array<float, 1>>> res2;

	for (unsigned its = 100; its <= 1000; its *= 10) {
		n2.train(X2, Y2, its);

		res2.push_back(n2.eval(X2));
	}

	i = 0;
	for (double x = min; x <= max; x += step) {
		for (float y = min; y <= max; y += step, i++) {
			out2 << x << "," << y << "," << 1 - x * x - y * y;
			for (const auto &r: res2) {
				out2 << "," << r[i][0];
			}

			out2 << endl;
		}
	}
}
