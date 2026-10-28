#pragma once

#include <concepts>
#include <cmath>

template <typename S>
concept Function = requires(const S &s, float x) {
    { s(x) } -> std::convertible_to<float>;
    { s.derivative(x, x) } -> std::convertible_to<float>;
};

// La función logísitca usual
struct Logistic {
  float operator()(float x) const {
    return 1 / (1 + exp(-x));
  }

  float derivative(float x, float eval_x) const {
    return eval_x * (1 - eval_x);
  }
};

// La función 1.7159 * tanh(x * 2/3)
struct TanH {
  float operator()(float x) const {
    double x_x = x * x;

    return
      x * (1.14393 + (
        x_x * (-0.169472 + (
          x_x * (0.0301283 + (
            x_x * (-0.0054199 + (
              x_x * (0.000976134 + (
                -0.000175825 * x_x
              ))
            ))
          ))
        ))
      ));
  }

  float derivative(float x, float eval_x) const {
    double x_x = x * x;

    return 1.14393 + (
      x_x * (-0.508415 + (
        x_x * (0.150641 + (
          x_x * (-0.0379393 + (
            x_x * (0.0087852 + (
              x_x * -0.00193407
            ))
          ))
        ))
      ))
    );
  }
};
