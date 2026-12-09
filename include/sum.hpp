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
