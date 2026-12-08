#include "neural_network.hpp"

#include <vector>
#include <iostream>
#include <cstdlib>
#include <fstream>

using namespace std;

// Ejemplo de aprendizaje por representaciones.
// Pasar números del 0 al 7 a una representación con 3 valores.
void representations() {
  NeuralNetwork<true> n({8, 3, 8});

  vector<Matrix> X;
	vector<Matrix> Y;

	for (int i = 0; i < 8; i++) {
	  Matrix in(8, 1);
		for (int j = 0; j < 8; j ++)
  		in(j, 0) = j == i ? 1 : 0;

		X.push_back(in);
		Y.push_back(in);
	}

	n.train(X, Y, 1000, 0.2);
	auto res = n.eval(X);
	for (const auto &r : res)
  	cout << r << endl;
}

int main() {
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
