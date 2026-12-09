#pragma once

class Matrix;

struct Mul {
  const Matrix &b;
  const Matrix &c;

  operator Matrix() const;
};
