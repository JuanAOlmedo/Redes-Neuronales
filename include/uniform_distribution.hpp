#pragma once

#include <random>
#include <algorithm>
#include <cstdlib>

// Genera números distribuidos uniformemente en el intervalo [-d/2, d/2]
class UniformDistribution {
private:
  float d;
public:
  // Calcula el largo que debería tener el intervalo de forma de que su varianza sea var
  explicit UniformDistribution(float var) {
    d = sqrt(12 * var);
  }

  double pick() {
    return ((double) std::rand() / RAND_MAX - 0.5) * d;
  }
};
