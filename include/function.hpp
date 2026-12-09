#pragma once

#include <concepts>
#include <cmath>
#include <cassert>
#include <algorithm>

template <typename S>
concept Function = requires(const S &s, float x, float y) {
  // Calcula el valor de la función en el punto x
  { s(x) } -> std::convertible_to<float>;
  // Calcula el valor de la derivada en el punto x, asumiendo que y = f(x)
  { s.derivative(x, y) } -> std::convertible_to<float>;
};

// La función logísitca usual
struct Logistic {
  float operator()(float x) const {
    return 1 / (1 + exp(-x));
  }

  float derivative([[maybe_unused]] float x, float eval_x) const {
    return eval_x * (1 - eval_x);
  }
};

struct ReLU {
  float operator()(float x) const {
    return std::max(x, 0.0f);
  }

  float derivative(float x, [[maybe_unused]] float eval_x) const {
    return x > 0 ? 1 : 0;
  }
};

// La función 1.7159 * tanh(x * 2/3)
// con una aproximación de Padé (https://mathr.co.uk/blog/2017-09-06_approximating_hyperbolic_tangent.html)
struct TanH {
  float operator()(float x) const {
    constexpr float a = 1.7159f;
    constexpr float b = 2.0f / 3.0f;
    x = std::clamp(b * x, -4.97f, 4.97f);
    float x2 = x * x;

    return a * x * (135135 + x2 * (17325 + x2 * (378 + x2))) / (135135 + x2 * (62370 + x2 * (3150 + 28 * x2)));
  }

  float derivative([[maybe_unused]] float x, float eval_x) const {
    constexpr float c0 = 1.14393f;
    constexpr float c1 = 0.388509f;

    return c0 - c1 * eval_x * eval_x;
  }
};
