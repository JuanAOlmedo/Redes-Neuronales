#include "mul.hpp"
#include "sum.hpp"
#include "matrix.hpp"

Mul::operator Matrix() const {
  return b.mul(c);
}

SumMul Mul::operator+(const Matrix &M) const {
  return {M, *this};
}

FloatMul::operator Matrix() const {
  return a.float_mul(x);
}
