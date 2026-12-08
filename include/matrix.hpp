#pragma once

#include <vector>

using namespace std;

class Matrix {
private:
  int r, c;
  vector<float> v;
	float diag() const;
	float norm_2() const;
public:
  Matrix(int rows, int cols);
  Matrix(const Matrix &m);
  Matrix(Matrix &&m);
	Matrix &operator=(const Matrix &M);
	Matrix &operator=(Matrix &&M);

	Matrix operator*(float x) const;
	Matrix operator*(const Matrix &m) const;
	Matrix operator+(const Matrix &m) const;
	Matrix &operator+=(const Matrix &B);
	Matrix operator-(const Matrix &m) const;
	vector<float> to_vector() const;

	// Hace que todos los elementos de la matriz sumen 1
	Matrix &normalize();

	int rows() const {
  	return r;
	}

	int cols() const {
  	return c;
	}

	float &operator()(int row, int col) {
		return v[row * c + col];
	}

	float operator()(int row, int col) const {
		return v[row * c + col];
	}

	float at(int row, int col) const {
		return v[row * c + col];
	}
};

ostream &operator<<(ostream &os, const Matrix &M);
istream &operator>>(istream &is, Matrix &M);
Matrix operator*(float x, const Matrix &M);

Matrix operator+(Matrix &&a, const Matrix &b);
Matrix operator+(const Matrix &a, const Matrix &b);
