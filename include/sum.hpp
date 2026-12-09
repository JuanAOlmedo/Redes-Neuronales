#pragma once

class Matrix;
struct Mul;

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
