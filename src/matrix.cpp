#include "matrix.hpp"

#include <math.h>
#include <iostream>
#include <cassert>
#include <algorithm>

using namespace std;

#define pointer_to(A, row, col) ((A).mat + (row) * (A).cols + col)

Matrix::Matrix(int rows, int cols) : r{rows}, c{cols}, v{vector<double>(rows * cols, 0)}
{}

Matrix::Matrix(const Matrix &M) : r{M.r}, c{M.c}, v{M.v}
{}

Matrix &Matrix::operator=(const Matrix &M)
{
	r = M.r;
	c = M.c;
	v = M.v;

	return *this;
}

Matrix::Matrix(Matrix &&M) : r{M.r}, c{M.c}, v{std::move(M.v)}
{
	M.r = M.c = 0;
}

vector<double> Matrix::to_vector() const
{
	return v;
}

Matrix &Matrix::operator=(Matrix &&M)
{
  if (this != &M) {
  	r = M.r;
  	c = M.c;
  	v = std::move(M.v);

  	M.r = M.c = 0;
  }

	return *this;
}

ostream &operator<<(ostream &os, const Matrix &M)
{
	for (int i = 0; i < M.rows(); i++) {
		for (int j = 0; j < M.cols(); j++)
			os << M.at(i, j) << " ";
		os << endl;
	}

	return os;
}

istream &operator>>(istream &is, Matrix &M)
{
	for (int i = 0; i < M.rows(); i++)
		for (int j = 0; j < M.cols(); j++)
			is >> M(i, j);

	return is;
}

int Matrix::rows() const
{
	return r;
}

int Matrix::cols() const
{
	return c;
}

Matrix Matrix::col(int n) const
{
	Matrix u(r, 1);

	for (int i = 0; i < r; i++)
		u(i, 0) = at(i, n);

	return u;
}

Matrix Matrix::row(int n) const
{
	Matrix u(1, c);

	for (int j = 0; j < c; j++)
		u(0, j) = at(n, j);

	return u;
}

Matrix Matrix::operator*(double x) const
{
	Matrix Mx = *this;

	transform(Mx.v.begin(), Mx.v.end(), Mx.v.begin(), [&](const double m){ return m * x; });

  return Mx;
}

Matrix operator*(double x, const Matrix &M)
{
	return M * x;
}

Matrix Matrix::operator*(const Matrix &B) const
{
	if (c != B.r) {
  	cout << r << " " << c << endl;
  	cout << B.r << " " << B.c << endl;
		throw runtime_error("Matrices no conformantes");
	}

	Matrix AB(r, B.c);

	for (int i = 0; i < AB.r; i++)
		for (int j = 0; j < AB.c; j++)
			for (int k = 0; k < c; k++)
				AB(i, j) += at(i, k) * B.at(k, j);

    return AB;
}

Matrix Matrix::operator+(const Matrix &B) const
{
	if (r != B.r || c != B.c)
		throw runtime_error("Matrices no conformantes");
	Matrix M = *this;

	for (int i = 0; i < v.size(); i++)
		M.v[i] += B.v[i];

  return M;
}

Matrix &Matrix::operator+=(const Matrix &B)
{
	if (r != B.r || c != B.c)
		throw runtime_error("Matrices no conformantes");

	for (int i = 0; i < v.size(); i++)
		v[i] += B.v[i];

  return *this;
}

Matrix Matrix::operator-(const Matrix &B) const
{
	if (r != B.r || c != B.c)
		throw runtime_error("Matrices no conformantes");
	Matrix M = *this;

	for (int i = 0; i < v.size(); i++)
		M.v[i] -= B.v[i];

  return M;
}

Matrix operator+(Matrix &&a, const Matrix &b) {
	a += b;
	return std::move(a);
}

Matrix operator+(const Matrix &a, const Matrix &b) {
	Matrix r(a);
	r += b;
	return r;
}
