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

	NeuralNetwork<false> n({1, 3, 1});

	vector<Matrix> X;
	vector<Matrix> Y;

	float step = (max - min) / points;
	for (float x = min; x <= max; x += step) {
	  Matrix in(1, 1);
		in(0, 0) = x;

    Matrix out(1, 1);
  	out(0, 0) = x * x * x - x * x + 1;
		X.push_back(in);
		Y.push_back(out);
	}

	vector<vector<Matrix>> res;

	for (unsigned its = 100; its <= 100000; its *= 10) {
		n.train(X, Y, its, 0.1);

		res.push_back(n.eval(X));
	}

	std::ofstream out("datos.csv");

	unsigned i = 0;
	for (double x = min; x <= max; x += step, i++) {
		out << x << "," << x * x * x - x * x + 1;

		for (const auto &r: res) {
			out << "," << r[i].at(0, 0);
		}

		out << endl;
	}

	NeuralNetwork<false> n2({2, 10, 1});

	vector<Matrix> X2;
	vector<Matrix> Y2;

	for (float x = min; x <= max; x += step) {
		for (float y = min; y <= max; y += step) {
      Matrix in(2, 1);
    	in(0, 0) = x;
    	in(1, 0) = y;

      Matrix out(1, 1);
    	out(0, 0) = 1 - x * x - y * y;

			X2.push_back(in);
			Y2.push_back(out);
		}
	}

	std::ofstream out2("datos2.csv");

	vector<vector<Matrix>> res2;

	for (unsigned its = 100; its <= 100000; its *= 10) {
		n2.train(X2, Y2, its, 0.01);

		res2.push_back(n2.eval(X2));
	}

	i = 0;
	for (double x = min; x <= max; x += step) {
		for (float y = min; y <= max; y += step, i++) {
			out2 << x << "," << y << "," << 1 - x * x - y * y;
			for (const auto &r: res2) {
				out2 << "," << r[i].at(0, 0);
			}

			out2 << endl;
		}
	}
}
