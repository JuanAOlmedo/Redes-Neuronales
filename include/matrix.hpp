#pragma once

struct Mul;
struct Sum;
struct SumMul;
struct Sub;

#include "mul.hpp"
#include "sum.hpp"
#include <cmath>
#include <iostream>
#include <vector>

#define CHECK_OPS 0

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

  Matrix &operator=(const Sub &M) {
    #if CHECK_OPS > 0
    if (r != M.b.r || c != M.b.c || r != M.c.r || c != M.c.c)
      throw runtime_error("Matrices no conformantes");
    #endif

    for (int i = 0; i < r; i++)
      for (int j = 0; j < c; j++)
        v[i * c + j] = M.b(i, j) - M.c(i, j);

    return *this;
  }

  Matrix &operator=(const SumMul &M) {
    #if CHECK_OPS > 0
    if (r != M.b.r || c != M.b.c || r != M.c.b.r || c != M.c.c.c || M.c.b.c != M.c.c.r)
      throw runtime_error("Matrices no conformantes");
    #endif

    for (int i = 0; i < r; i++) {
      for (int j = 0; j < c; j++) {
        v[i * c + j] = M.b(i, j);

        for (int k = 0; k < M.c.b.c; k++)
          v[i * c + j] = std::fma(M.c.b(i, k), M.c.c(k, j), v[i * c + j]);
      }
    }

    return *this;
  }

  Matrix &operator=(Matrix &&M);

  Matrix operator*(float x) const;
  Mul operator*(const Matrix &m) const { return {*this, m}; }

  Sum operator+(const Matrix &m) const {
    return {*this, m};
  }

  Sub operator-(const Matrix &m) const {
    return {*this, m};
  }

  SumMul operator+(const Mul &m) const {
    return {*this, m};
  }

  Matrix &operator+=(const Matrix &B);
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
    #if CHECK_OPS > 0
    if (c != B.r)
      throw runtime_error("Matrices no conformantes");
    #endif

    Matrix AB(r, B.c);

    for (int i = 0; i < AB.r; i++)
      for (int j = 0; j < AB.c; j++)
        for (int k = 0; k < c; k++)
          AB(i, j) += at(i, k) * B.at(k, j);

    return AB;
  }

  Matrix sum(const Matrix &B) const {
    Matrix M = *this;

    for (size_t i = 0; i < v.size(); i++)
      M.v[i] += B.v[i];

    return M;
  }

  Matrix sub(const Matrix &B) const {
    Matrix M = *this;

    for (size_t i = 0; i < v.size(); i++)
      M.v[i] += B.v[i];

    return M;
  }

  Matrix sum_mul(const Matrix &B, const Matrix &C) const {
    Matrix M(B.r, C.c);

    for (int i = 0; i < r; i++)
      for (int j = 0; j < c; j++)
        for (int k = 0; k < B.c; k++)
          M(i, j) = std::fma(B.at(i, k), C.at(k, j), M(i, j));

    return M;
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
