#pragma once

class Matrix;
struct SumMul;

struct Mul {
  const Matrix &b;
  const Matrix &c;

  operator Matrix() const;
  SumMul operator+(const Matrix &M) const;
};
