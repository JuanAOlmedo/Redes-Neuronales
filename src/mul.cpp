#include "mul.hpp"
#include "matrix.hpp"

operator Mul::Matrix() const {
  return b.mul(c);
}
