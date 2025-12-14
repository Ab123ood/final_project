"""Particle Swarm Optimization utilities for hyperparameter tuning.

The optimizer is model-agnostic and relies on a user-provided fitness
function that evaluates a given hyperparameter dictionary and returns a
scalar fitness value (lower is better by default).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Any


@dataclass
class ParameterRange:
    """Bounds and casting information for a hyperparameter."""

    low: float
    high: float
    cast: Callable[[float], Any] = float

    def sample(self) -> Any:
        return self.cast(random.uniform(self.low, self.high))

    def clip(self, value: float) -> Any:
        return self.cast(min(max(value, self.low), self.high))


class PSOOptimizer:
    """Simple Particle Swarm Optimizer for hyperparameter search."""

    def __init__(
        self,
        search_space: Dict[str, ParameterRange],
        n_particles: int = 10,
        n_iterations: int = 20,
        inertia: float = 0.5,
        cognitive: float = 1.0,
        social: float = 2.0,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            random.seed(seed)

        self.search_space = search_space
        self.n_particles = max(1, n_particles)
        self.n_iterations = max(1, n_iterations)
        self.w = inertia
        self.c1 = cognitive
        self.c2 = social

        # Initialize particles
        self.particles: List[Dict[str, Any]] = [
            {k: rng.sample() for k, rng in self.search_space.items()}
            for _ in range(self.n_particles)
        ]
        self.velocities: List[Dict[str, float]] = [
            {k: 0.0 for k in self.search_space} for _ in range(self.n_particles)
        ]
        self.personal_best = list(self.particles)
        self.personal_best_scores = [math.inf] * self.n_particles
        self.global_best: Dict[str, Any] | None = None
        self.global_best_score = math.inf

    def optimize(
        self,
        fitness_fn: Callable[[Dict[str, Any]], float],
        verbose: bool = True,
    ) -> Tuple[Dict[str, Any], List[float]]:
        """Run the PSO loop.

        Args:
            fitness_fn: Callable that returns a scalar fitness (lower is better).
            verbose: Whether to print progress each iteration.

        Returns:
            Tuple of (best_params, history of global best scores).
        """
        history: List[float] = []

        for iteration in range(self.n_iterations):
            for i, particle in enumerate(self.particles):
                score = fitness_fn(particle)

                if score < self.personal_best_scores[i]:
                    self.personal_best_scores[i] = score
                    self.personal_best[i] = dict(particle)

                if score < self.global_best_score:
                    self.global_best_score = score
                    self.global_best = dict(particle)

            history.append(self.global_best_score)

            if verbose:
                print(f"[PSO] Iter {iteration + 1}/{self.n_iterations} best score: {self.global_best_score:.4f}")

            # Update velocities and positions
            for i in range(self.n_particles):
                for key, rng in self.search_space.items():
                    r1, r2 = random.random(), random.random()
                    cognitive_term = self.c1 * r1 * (self.personal_best[i][key] - self.particles[i][key])
                    social_term = self.c2 * r2 * (self.global_best[key] - self.particles[i][key])  # type: ignore[arg-type]
                    new_velocity = self.w * self.velocities[i][key] + cognitive_term + social_term
                    self.velocities[i][key] = new_velocity

                    # Update position and clip to bounds
                    self.particles[i][key] = rng.clip(self.particles[i][key] + new_velocity)

        return self.global_best or {}, history
