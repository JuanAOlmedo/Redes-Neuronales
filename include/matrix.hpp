#pragma once

#include <vector>

using namespace std;

class Matrix {
private:
  int r, c;
  vector<double> v;
	double diag() const;
	double norm_2() const;
public:
  Matrix(int rows, int cols);
  Matrix(const Matrix &m);
  Matrix(Matrix &&m);
	Matrix &operator=(const Matrix &M);
	Matrix &operator=(Matrix &&M);
	int rows() const;
	int cols() const;
	Matrix col(int i) const;
	Matrix row(int i) const;
	Matrix operator*(double x) const;
	Matrix operator*(const Matrix &m) const;
	Matrix operator+(const Matrix &m) const;
	Matrix &operator+=(const Matrix &B);
	Matrix operator-(const Matrix &m) const;
	vector<double> to_vector() const;

	double &operator()(int row, int col) {
		return v[row * c + col];
	}

	double at(int row, int col) const {
		return v[row * c + col];
	}
};

ostream &operator<<(ostream &os, const Matrix &M);
istream &operator>>(istream &is, Matrix &M);
Matrix operator*(double x, const Matrix &M);

Matrix operator+(Matrix &&a, const Matrix &b);
Matrix operator+(const Matrix &a, const Matrix &b);
