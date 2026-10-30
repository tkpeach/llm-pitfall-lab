// Finite experiment for an opaque project Tensor around MLX.
#include <mlx/mlx.h>

#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace mx = mlx::core;

class Tensor {
public:
  static Tensor from_native_for_test(mx::array value) {
    return Tensor(std::move(value));
  }

  Tensor(const Tensor &) = default;
  Tensor(Tensor &&) noexcept = default;
  Tensor &operator=(const Tensor &) = default;
  Tensor &operator=(Tensor &&) noexcept = default;

private:
  explicit Tensor(mx::array value) : value_(std::make_shared<const mx::array>(std::move(value))) {
  }

  const mx::array &value() const {
    return *value_;
  }

  std::shared_ptr<const mx::array> value_;

  friend Tensor add(const Tensor &, const Tensor &);
  friend Tensor multiply(const Tensor &, const Tensor &);
  friend Tensor squared_mean(const Tensor &);
  friend auto compile(std::function<Tensor(const std::vector<Tensor> &)>);
  friend auto value_and_grad(std::function<Tensor(const std::vector<Tensor> &)>);
  friend float read_scalar(const Tensor &);
  friend void save_tensor(const Tensor &, const std::filesystem::path &);
  friend Tensor load_tensor(const std::filesystem::path &);
  friend Tensor random_draw(const Tensor &);
  friend bool same_tensor(const Tensor &, const Tensor &);
};

float read_scalar(const Tensor &value) {
  mx::eval(value.value());
  return value.value().item<float>();
}

void save_tensor(const Tensor &value, const std::filesystem::path &path) {
  mx::save_safetensors(path.string(), {{"value", value.value()}});
}

Tensor load_tensor(const std::filesystem::path &path) {
  return Tensor(mx::load_safetensors(path.string()).first.at("value"));
}

Tensor random_draw(const Tensor &key) {
  return Tensor(mx::random::normal({8}, mx::float32, 0.0f, 1.0f, key.value()));
}

bool same_tensor(const Tensor &left, const Tensor &right) {
  return mx::array_equal(left.value(), right.value()).item<bool>();
}

Tensor add(const Tensor &left, const Tensor &right) {
  return Tensor(left.value() + right.value());
}

Tensor multiply(const Tensor &left, const Tensor &right) {
  return Tensor(left.value() * right.value());
}

Tensor squared_mean(const Tensor &input) {
  return Tensor(mx::mean(mx::square(input.value())));
}

auto compile(std::function<Tensor(const std::vector<Tensor> &)> operation) {
  return mx::compile(
      [operation = std::move(operation)](const std::vector<mx::array> &inputs) {
        std::vector<Tensor> wrapped;
        wrapped.reserve(inputs.size());
        for (const auto &input : inputs) {
          wrapped.emplace_back(Tensor(input));
        }
        return std::vector<mx::array>{operation(wrapped).value()};
      },
      true);
}

auto value_and_grad(std::function<Tensor(const std::vector<Tensor> &)> objective) {
  return mx::value_and_grad(
      [objective = std::move(objective)](const std::vector<mx::array> &inputs) {
        std::vector<Tensor> wrapped;
        wrapped.reserve(inputs.size());
        for (const auto &input : inputs) {
          wrapped.emplace_back(Tensor(input));
        }
        return objective(wrapped).value();
      },
      {0, 1, 2});
}

int main() {
  auto compiled = compile([](const std::vector<Tensor> &p) {
    return squared_mean(add(multiply(p.at(0), p.at(1)), p.at(2)));
  });
  std::vector<mx::array> first{mx::array({1.0f, 2.0f}), mx::array({3.0f, 4.0f}), mx::array(0.5f)};
  std::vector<mx::array> second{
      mx::array({2.0f, 1.0f}), mx::array({1.0f, 3.0f}), mx::array(-0.25f)};

  auto first_value = compiled(first).front();
  auto second_value = compiled(second).front();
  mx::eval(first_value, second_value);
  if (std::abs(first_value.item<float>() - 42.25f) > 1e-5f ||
      std::abs(second_value.item<float>() - 5.3125f) > 1e-5f) {
    throw std::runtime_error("compiled callback reused captured values");
  }

  auto objective = [](const std::vector<Tensor> &p) {
    return squared_mean(add(multiply(p.at(0), p.at(1)), p.at(2)));
  };
  auto differentiated = value_and_grad(objective)(first);
  auto evaluated = differentiated.second;
  evaluated.push_back(differentiated.first);
  mx::eval(evaluated);
  if (differentiated.second.size() != 3 ||
      mx::max(mx::abs(differentiated.second[0])).item<float>() == 0.0f ||
      mx::max(mx::abs(differentiated.second[1])).item<float>() == 0.0f) {
    throw std::runtime_error("project Tensor callback lost gradients");
  }

  auto shared = Tensor::from_native_for_test(mx::array(1.0f));
  auto alias = shared;
  auto independent = multiply(shared, alias);
  const float alias_value = read_scalar(independent);
  if (alias_value != 1.0f) {
    throw std::runtime_error("copied Tensor handle changed its value");
  }

  auto key = mx::random::key(42);
  auto rng_path =
      std::filesystem::temp_directory_path() / "llm-pitfall-project-tensor-rng.safetensors";
  save_tensor(Tensor::from_native_for_test(key), rng_path);
  auto restored_key = load_tensor(rng_path);
  auto draw = random_draw(Tensor::from_native_for_test(key));
  auto restored_draw = random_draw(restored_key);
  const bool rng_restored = same_tensor(draw, restored_draw);
  std::filesystem::remove(rng_path);
  if (!rng_restored) {
    throw std::runtime_error("Tensor serialization changed the RNG key");
  }

  std::cout << "compiled_values=" << first_value.item<float>() << "," << second_value.item<float>()
            << " gradient_count=" << differentiated.second.size() << " rng_restore=" << rng_restored
            << " alias_value=" << alias_value << '\n';
}
