#pragma once

struct Mul;
struct FloatMul;
struct Sum;
struct SumMul;
struct Sub;

#include "matrix_ops.hpp"
#include <cmath>
#include <iostream>
#include <vector>
#include <algorithm>

#define CHECK_OPS 0

using namespace std;

class Matrix {
private:
  int r, c;
  vector<float> v;

public:
  // Constructores
  Matrix(int rows, int cols)
      : r{rows}, c{cols}, v{vector<float>(rows * cols, 0)} {}

  Matrix(const Matrix &M) : r{M.r}, c{M.c}, v{M.v} {}

  Matrix(Matrix &&M) : r{M.r}, c{M.c}, v{std::move(M.v)} { M.r = M.c = 0; }

  Matrix &operator=(Matrix &&M) {
    if (this != &M) {
      r = M.r;
      c = M.c;
      v = std::move(M.v);

      M.r = M.c = 0;
    }

    return *this;
  }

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
    if (r != M.b.r || c != M.b.c || r != M.c.r || c != M.c.c) {
      cerr << r << " " << c << " " << M.b.r << " " << M.b.c << " " << M.c.r
           << " " << M.c.c << endl;
      throw runtime_error("Matrices no conformantes");
    }
#endif

    for (int i = 0; i < r; i++)
      for (int j = 0; j < c; j++)
        v[i * c + j] = M.b(i, j) - M.c(i, j);

    return *this;
  }

  Matrix &operator=(const SumMul &M) {
#if CHECK_OPS > 0
    if (r != M.b.r || c != M.b.c || r != M.c.b.r || c != M.c.c.c ||
        M.c.b.c != M.c.c.r)
      throw runtime_error("Matrices no conformantes");
#endif

    if (c == 1) {
      for (int i = 0; i < r; i++) {
        v[i] = M.b.v[i];

        for (int k = 0; k < M.c.b.c; k++) {
#pragma clang fp reassociate(on)
          v[i] += M.c.b.v[i * M.c.b.c + k] * M.c.c.v[k];
        }
      }
    } else {
      for (int i = 0; i < r; i++) {
        for (int j = 0; j < c; j++) {
          v[i * c + j] = M.b(i, j);

          for (int k = 0; k < M.c.b.c; k++)
            v[i * c + j] = std::fma(M.c.b(i, k), M.c.c(k, j), v[i * c + j]);
        }
      }
    }

    return *this;
  }

  Matrix &operator=(const Mul &M) {
#if CHECK_OPS > 0
    if (r != M.b.r || c != M.c.c || M.b.c != M.c.r)
      throw runtime_error("Matrices no conformantes");
#endif

    if (c == 1) {
      for (int i = 0; i < r; i++) {
        v[i] = 0;
        for (int k = 0; k < M.b.c; k++) {
#pragma clang fp reassociate(on)
          v[i] += M.b.v[i * M.b.c + k] * M.c.v[k];
        }
      }
    } else {
      for (int i = 0; i < r; i++) {
        float a = M.b.v[i * M.b.c];
        for (int j = 0; j < M.c.c; j++)
          v[i * M.c.c + j] = a * M.c.v[j];

        for (int k = 1; k < M.b.c; k++) {
          float a = M.b.v[i * M.b.c + k];
          for (int j = 0; j < M.c.c; j++)
            v[i * M.c.c + j] += a * M.c.v[k * M.c.c + j];
        }
      }
    }

    return *this;
  }

  Mul operator*(const Matrix &m) const { return {*this, m}; }

  Sum operator+(const Matrix &m) const { return {*this, m}; }

  FloatMul operator*(float x) const { return {*this, x}; }

  Sub operator-(const Matrix &m) const { return {*this, m}; }

  SumMul operator+(const Mul &m) const { return {*this, m}; }

  Matrix &operator+=(const Matrix &B) {
    if (r != B.r || c != B.c)
      throw runtime_error("Matrices no conformantes");

    for (size_t i = 0; i < v.size(); i++)
      v[i] += B.v[i];

    return *this;
  }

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

  vector<float> to_vector() const { return v; }

  float &operator()(int row, int col) {
#if CHECK_OPS > 0
    if (row >= r || col >= c || row < 0 || col < 0) {
      cerr << "Accedido: " << row << " " << col << endl;
      cerr << "Dimensiones: " << r << "x" << c << endl;
      throw runtime_error("Error de acceso");
    }
#endif

    return v[row * c + col];
  }

  float operator()(int row, int col) const {
#if CHECK_OPS > 0
    if (row >= r || col >= c || row < 0 || col < 0) {
      cerr << "Accedido: " << row << " " << col << endl;
      cerr << "Dimensiones: " << r << "x" << c << endl;
      throw runtime_error("Error de acceso");
    }
#endif

    return v[row * c + col];
  }

  float at(int row, int col) const {
#if CHECK_OPS > 0
    if (row >= r || col >= c || row < 0 || col < 0) {
      cerr << "Accedido: " << row << " " << col << endl;
      cerr << "Dimensiones: " << r << "x" << c << endl;
      throw runtime_error("Error de acceso");
    }
#endif

    return v[row * c + col];
  }

  Matrix mul(const Matrix &B) const {
#if CHECK_OPS > 0
    if (c != B.r)
      throw runtime_error("Matrices no conformantes");
#endif
    Matrix AB(r, B.c);

    if (B.c == 1) {
      for (int i = 0; i < r; i++) {
        float acc = 0;
        for (int k = 0; k < c; k++) {
#pragma clang fp reassociate(on)
          acc += v[i * c + k] * B.v[k];
        }
        AB.v[i] = acc;
      }
    } else {
      for (int i = 0; i < r; i++)
        for (int k = 0; k < c; k++) {
          float a = v[i * c + k];
          for (int j = 0; j < B.c; j++)
            AB.v[i * B.c + j] += a * B.v[k * B.c + j];
        }
    }
    return AB;
  }

  Matrix sum(const Matrix &B) const {
#if CHECK_OPS > 0
    if (r != B.r || c != B.c)
      throw runtime_error("Matrices no conformantes");
#endif

    Matrix M = *this;

    for (size_t i = 0; i < v.size(); i++)
      M.v[i] += B.v[i];

    return M;
  }

  Matrix sub(const Matrix &B) const {
#if CHECK_OPS > 0
    if (r != B.r || c != B.c)
      throw runtime_error("Matrices no conformantes");
#endif

    Matrix M = *this;

    for (size_t i = 0; i < v.size(); i++)
      M.v[i] -= B.v[i];

    return M;
  }

  Matrix sum_mul(const Matrix &B, const Matrix &C) const {
#if CHECK_OPS > 0
    if (r != B.r || c != C.c || B.c != C.r)
      throw runtime_error("Matrices no conformantes");
#endif

    Matrix M = *this;

    for (int i = 0; i < r; i++)
      for (int j = 0; j < c; j++)
        for (int k = 0; k < B.c; k++)
          M(i, j) += B.at(i, k) * C.at(k, j);

    return M;
  }

  Matrix float_mul(float x) const {
    Matrix Mx = *this;

    transform(Mx.v.begin(), Mx.v.end(), Mx.v.begin(),
              [&](const float m) { return m * x; });

    return Mx;
  }

  Matrix &operator+=(Mul &&M) {
#if CHECK_OPS > 0
    if (r != M.b.r || c != M.c.c || M.b.c != M.c.r)
      throw runtime_error("Matrices no conformantes");
#endif

    for (int i = 0; i < r; i++)
      for (int j = 0; j < c; j++)
        for (int k = 0; k < M.b.c; k++)
          v[i * c + j] += M.b.at(i, k) * M.c.at(k, j);

    return *this;
  }

  Matrix &operator-=(FloatMul &&M) {
#if CHECK_OPS > 0
    if (r != M.a.r || c != M.a.c)
      throw runtime_error("Matrices no conformantes");
#endif

    for (size_t i = 0; i < v.size(); i++)
      v[i] -= M.a.v[i] * M.x;

    return *this;
  }

  Matrix &operator+=(FloatMul &&M) {
#if CHECK_OPS > 0
    if (r != M.a.r || c != M.a.c)
      throw runtime_error("Matrices no conformantes");
#endif

    for (size_t i = 0; i < v.size(); i++)
      v[i] += M.a.v[i] * M.x;

    return *this;
  }
};

inline FloatMul operator*(float x, const Matrix &M) { return {M, x}; }

inline ostream &operator<<(ostream &os, const Matrix &M) {
  for (int i = 0; i < M.rows(); i++) {
    for (int j = 0; j < M.cols(); j++)
      os << M.at(i, j) << " ";
    os << endl;
  }

  return os;
}

inline istream &operator>>(istream &is, Matrix &M) {
  for (int i = 0; i < M.rows(); i++)
    for (int j = 0; j < M.cols(); j++)
      is >> M(i, j);

  return is;
}

inline Matrix operator+(Matrix &&a, const Matrix &b) {
  a += b;
  return std::move(a);
}

inline Matrix operator+(const Matrix &a, const Matrix &b) {
  Matrix r(a);
  r += b;
  return r;
}
