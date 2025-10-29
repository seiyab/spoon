from typing import Callable, List, Self
from dataclasses import dataclass
import jax.numpy as jnp
import jax


def main():
    def objective(x: jax.Array) -> jax.Array:
        return x[0] ** 2 + 2 * x[1] ** 2

    def constraint1(x: jax.Array) -> jax.Array:
        return x[0] + x[1] - 1

    lagrangian = Lagrangian(
        objective=objective,
        constraints=[constraint1],
    )

    x_init = jnp.array([0.5, 0.5])
    λ_init = jnp.array([0.0 for _ in lagrangian.constraints])

    α = 0.1
    num_iterations = 100

    x, λ = uzawa_algorithm(x_init, λ_init, lagrangian, α, num_iterations)
    print("Optimal x:", x)
    print("Optimal λ:", λ)
    print("Optimal objective value:", lagrangian.objective(x))


def uzawa_algorithm(
    x_init: jax.Array,
    λ_init: jax.Array,
    lagrangian: "Lagrangian",
    α: float,
    num_iterations: int,
) -> tuple[jax.Array, jax.Array]:
    x = x_init
    λ = λ_init
    for _ in range(num_iterations):
        x, λ = uzawa_step(x, λ, lagrangian, α)
    return x, λ


def uzawa_step(
    x: jax.Array,
    λ: jax.Array,
    lagrangian: "Lagrangian",
    α: float,
) -> tuple[jax.Array, jax.Array]:
    x_new = x - α * lagrangian.grad_x(x, λ)
    # λ_new = (λ + α * lagrangian.grad_λ(x_new)).clip(0, None)
    λ_new = λ + α * lagrangian.grad_λ(x_new)
    return x_new, λ_new


@dataclass
class Lagrangian:
    objective: Callable[[jax.Array], jax.Array]
    constraints: List[Callable[[jax.Array], float]]

    def eval(self: Self, x: jax.Array, λ: jax.Array) -> jax.Array:
        lagrangian_value = self.objective(x)
        for i, constraint in enumerate(self.constraints):
            lagrangian_value += λ[i] * constraint(x)
        return lagrangian_value

    def grad_λ(self: Self, x: jax.Array) -> jax.Array:
        return jnp.array([constraint(x) for constraint in self.constraints])

    def grad_x(self: Self, x: jax.Array, λ: jax.Array) -> jax.Array:
        return jax.grad(self.eval, argnums=0)(x, λ)


if __name__ == "__main__":
    main()
