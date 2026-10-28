#include "neural_network.hpp"

#include <vector>
#include <array>
#include <iostream>
#include <cstdlib>
#include <fstream>
#include <random>

using namespace std;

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
		n.train(X, Y, its, 0.1);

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

	NeuralNetwork<2, 10, 1> n2(false);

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

	for (unsigned its = 100; its <= 100000; its *= 10) {
		n2.train(X2, Y2, its, 0.01);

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
