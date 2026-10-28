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
	double &operator()(int i, int j);
	double at(int i, int j) const;
	Matrix col(int i) const;
	Matrix row(int i) const;
	Matrix operator*(double x) const;
	Matrix operator*(const Matrix &m) const;
	Matrix operator+(const Matrix &m) const;
	Matrix operator-(const Matrix &m) const;
	Matrix transpose() const;
	vector<double> to_vector() const;
};

ostream &operator<<(ostream &os, const Matrix &M);
istream &operator>>(istream &is, Matrix &M);
Matrix operator*(double x, const Matrix &M);
