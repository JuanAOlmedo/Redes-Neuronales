#include <array>
#include <cmath>
#include <iostream>

using namespace std;

template <unsigned inputs, unsigned hidden_neurons, unsigned outputs>
class NeuralNetwork {
private:
	array<array<float, hidden_neurons>, inputs> w0;
	array<array<float, outputs>, hidden_neurons> w1;
	array<float, hidden_neurons> b0;
	array<float, outputs> b1;

	static float sigmoid(float x) {
		return 1 / (1 + exp(-x));
	}

public:
	explicit NeuralNetwork(): b0({0}), b1({0}) {}
	
	void set_weights(
			const array<array<float, hidden_neurons>, inputs> &new_w0,
			const array<array<float, outputs>, hidden_neurons> &new_w1,
			array<float, hidden_neurons> new_b0,
			array<float, outputs> new_b1
		) {
		w0 = new_w0;
		w1 = new_w1;
		b0 = new_b0;
		b1 = new_b1;
	}

	array<float, outputs> eval(array<float, inputs> input) {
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

		for (unsigned i = 0; i < outputs; i++)
			output[i] = sigmoid(output[i] + b1[i]);

		return output;
	}
};


int main() {
	NeuralNetwork<2, 2, 1> n;
	array<float, 2> weights1({10, 10});
	array<float, 1> weights2({10});
	array<float, 1> weights3({-10});

	n.set_weights({weights1, weights1}, {weights2, weights3}, {-5, -15}, {-5});
	auto res = n.eval({0, 0});

	cout << res[0] << endl;
}
