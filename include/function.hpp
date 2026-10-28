#pragma once

#include <concepts>
#include <cmath>
#include <cassert>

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

// La función 1.7159 * tanh(x * 2/3)
struct TanH {
  float operator()(float x) const {
    constexpr float a = 1.7159f;
    constexpr float b = 2.0f / 3.0f;

    return a * std::tanh(b * x);
  }

  float derivative([[maybe_unused]] float x, float eval_x) const {
    constexpr float c0 = 1.14393f;
    constexpr float c1 = 0.388509f;

    return c0 - c1 * eval_x * eval_x;
  }
};
