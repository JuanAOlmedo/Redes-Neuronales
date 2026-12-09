#pragma once

struct Mul;

#include "mul.hpp"
#include <cmath>
#include <vector>

using namespace std;

class Matrix {
private:
  int r, c;
  vector<float> v;

public:
  Matrix(int rows, int cols);
  Matrix(const Matrix &m);
  Matrix(Matrix &&m);
  Matrix &operator=(const Matrix &M) {
    if (r == M.r && c == M.c) {
      std::copy(M.v.begin(), M.v.end(), v.begin());
    } else {
      r = M.r;
      c = M.c;
      v = M.v;
    }

    return *this;
  }

  Matrix &operator=(Matrix &&M);

  Matrix operator*(float x) const;
  Mul operator*(const Matrix &m) const { return {*this, m}; }

  Matrix operator+(const Matrix &m) const;
  Matrix &operator+=(const Matrix &B);
  Matrix operator-(const Matrix &m) const;
  vector<float> to_vector() const;

  // Hace que todos los elementos de la matriz sumen 1
  Matrix &normalize() {
    float sum = 0;

    for (auto x : v)
      sum += x;

    for (auto &x : v)
      x /= sum;

    return *this;
  }

  // Devuelve el elemento más grande de la matriz
  float max() {
    float res = v[0];

    for (auto x : v)
      if (res < x)
        res = x;

    return res;
  }

  int rows() const { return r; }

  int cols() const { return c; }

  float &operator()(int row, int col) { return v[row * c + col]; }

  float operator()(int row, int col) const { return v[row * c + col]; }

  float at(int row, int col) const { return v[row * c + col]; }

  Matrix mul(const Matrix &B) const {
    if (c != B.r)
      throw runtime_error("Matrices no conformantes");

    Matrix AB(r, B.c);

    for (int i = 0; i < AB.r; i++)
      for (int j = 0; j < AB.c; j++)
        for (int k = 0; k < c; k++)
          AB(i, j) += at(i, k) * B.at(k, j);

    return AB;
  }

  Matrix &operator+=(Mul &&M) {
    for (int i = 0; i < r; i++)
      for (int j = 0; j < c; j++)
        for (int k = 0; k < M.b.c; k++)
          v[i * c + j] = std::fma(M.b.at(i, k), M.c.at(k, j), v[i * c + j]);

    return *this;
  }
};

ostream &operator<<(ostream &os, const Matrix &M);
istream &operator>>(istream &is, Matrix &M);
Matrix operator*(float x, const Matrix &M);

Matrix operator+(Matrix &&a, const Matrix &b);
Matrix operator+(const Matrix &a, const Matrix &b);
