#pragma once

class Matrix;
struct Mul;

struct Sub {
  const Matrix &b;
  const Matrix &c;

  operator Matrix() const;
};

struct Sum {
  const Matrix &b;
  const Matrix &c;

  operator Matrix() const;
};

struct SumMul {
  const Matrix &b;
  const Mul &c;

  operator Matrix() const;
};

struct Mul {
  const Matrix &b;
  const Matrix &c;

  operator Matrix() const;
  SumMul operator+(const Matrix &M) const;
};

struct FloatMul {
  const Matrix &a;
  float x;

  operator Matrix() const;
};
