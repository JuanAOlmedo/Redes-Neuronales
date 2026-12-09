#include "sum.hpp"
#include "mul.hpp"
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
