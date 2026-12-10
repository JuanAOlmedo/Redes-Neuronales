#include "neural_network.hpp"

#include <vector>
#include <iostream>
#include <cstdlib>
#include <fstream>
#include <sstream>

using namespace std;

// Ejemplo de aprendizaje de representaciones.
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

// Aprender una función real en una variable
void real_function() {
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
}

// Aprender una función real en dos variables
void real_2d_function() {
 	float min = -1,
		  max = 1,
		  points = 40;
 	NeuralNetwork<false> n2({2, 10, 1});

	vector<Matrix> X2;
	vector<Matrix> Y2;

	float step = (max - min) / points;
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

	unsigned i = 0;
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

void train_digits(NeuralNetwork<true, true> &n) {
  vector<Matrix> X, Y;

  std::ifstream train("mnist_train.csv");

  std::string linea;

  while (std::getline(train, linea)) {
    Matrix x(1024, 1), y(10, 1);
    std::stringstream ss(linea);
    std::string campo;
    std::getline(ss, campo, ',');
    int label = std::stoi(campo);
    y(label, 0) = 1;

    int i = 0;
    while (std::getline(ss, campo, ',')) {
      x(i, 0) = std::stoi(campo) / 255.0 - 0.5;
      i++;
    }

    X.push_back(x);
    Y.push_back(y);
  }

  n.train(X, Y, 25, 0.005);

  std::ofstream weights("weights");
  n.save_weights(weights);
}

void test_digits(NeuralNetwork<true, true> &n) {
  vector<Matrix> Xt, Yt;

  std::ifstream test("mnist_test.csv");

  std::string linea;
  while (std::getline(test, linea)) {
    Matrix x(1024, 1), y(10, 1);
    std::stringstream ss(linea);
    std::string campo;
    std::getline(ss, campo, ',');
    int label = std::stoi(campo);
    y(label, 0) = 1;

    int i = 0;
    while (std::getline(ss, campo, ',')) {
      x(i, 0) = std::stoi(campo) / 255.0 - 0.5;
      i++;
    }

    Xt.push_back(x);
    Yt.push_back(y);
  }

  auto res = n.eval(Xt);
  // std::ofstream out("datos3.csv");

  int aciertos = 0;

  for (size_t i = 0; i < res.size(); i++) {
    int pred = 0;

    for (int j = 1; j < 10; j++)
      if (res[i](j, 0) > res[i](pred, 0))
        pred = j;

    int real = 0;

    for (int j = 1; j < 10; j++)
      if (Yt[i](j, 0) > Yt[i](real, 0))
        real = j;

    if (real == pred)
      aciertos++;

    /*out << real;
    for (int j = 0; j < 10; j++)
      out << "," << res[i](j, 0);
      out << endl;*/
  }
  cout << "Accuracy = " << aciertos / (double) Yt.size() << endl;
}

void predict_digits(NeuralNetwork<true, true> &n) {
  vector<Matrix> Xt;

  std::ifstream test("predict.csv");

  std::string linea;
  while (std::getline(test, linea)) {
    Matrix x(1024, 1);
    std::stringstream ss(linea);
    std::string campo;

    int i = 0;
    while (std::getline(ss, campo, ',')) {
      x(i, 0) = std::stoi(campo) / 255.0 - 0.5;
      i++;
    }

    Xt.push_back(x);
  }

  auto res = n.eval(Xt);
  std::ofstream out("res.csv");

  for (size_t i = 0; i < res.size(); i++) {
    int pred = 0;

    for (int j = 1; j < 10; j++)
      if (res[i](j, 0) > res[i](pred, 0))
        pred = j;

    out << pred;
    for (int j = 0; j < 10; j++)
      out << "," << res[i](j, 0);
    out << endl;
  }
}

int main() {
  NeuralNetwork<true, true> n({900, 128, 128, 10});
  n.set_convolution_params(32, 32);

  // Elegir entre hacer el entrenamiento desde cero o usar los pesos ya generados
  // train_digits(n);
  std::ifstream weights("weights");
  n.load_weights(weights);

  // Ver accuracy de la red en el conjunto de test
  // test_digits(n);

  predict_digits(n);
}
