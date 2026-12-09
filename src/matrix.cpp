#include "matrix.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <math.h>

using namespace std;

#define pointer_to(A, row, col) ((A).mat + (row) * (A).cols + col)

Matrix::Matrix(int rows, int cols)
    : r{rows}, c{cols}, v{vector<float>(rows * cols, 0)} {}

Matrix::Matrix(const Matrix &M) : r{M.r}, c{M.c}, v{M.v} {}

Matrix::Matrix(Matrix &&M) : r{M.r}, c{M.c}, v{std::move(M.v)} {
  M.r = M.c = 0;
}

vector<float> Matrix::to_vector() const { return v; }

Matrix &Matrix::operator=(Matrix &&M) {
  if (this != &M) {
    r = M.r;
    c = M.c;
    v = std::move(M.v);

    M.r = M.c = 0;
  }

  return *this;
}

ostream &operator<<(ostream &os, const Matrix &M) {
  for (int i = 0; i < M.rows(); i++) {
    for (int j = 0; j < M.cols(); j++)
      os << M.at(i, j) << " ";
    os << endl;
  }

  return os;
}

istream &operator>>(istream &is, Matrix &M) {
  for (int i = 0; i < M.rows(); i++)
    for (int j = 0; j < M.cols(); j++)
      is >> M(i, j);

  return is;
}

Matrix &Matrix::operator+=(const Matrix &B) {
  if (r != B.r || c != B.c)
    throw runtime_error("Matrices no conformantes");

  for (size_t i = 0; i < v.size(); i++)
    v[i] += B.v[i];

  return *this;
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
