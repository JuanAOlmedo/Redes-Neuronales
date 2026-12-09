#include "matrix_ops.hpp"
#include "matrix.hpp"

Sub::operator Matrix() const {
  return b.sub(c);
}

Sum::operator Matrix() const {
  return b.sum(c);
}

SumMul::operator Matrix() const {
  return b.sum_mul(c.b, c.c);
}

Mul::operator Matrix() const {
  return b.mul(c);
}

SumMul Mul::operator+(const Matrix &M) const {
  return {M, *this};
}

FloatMul::operator Matrix() const {
  return a.float_mul(x);
}
