"""Neuroevolution engine (feed-forward MLP with evolvable connection masks)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .game import NUM_INPUTS

LAYERS = [NUM_INPUTS, 16, 8, 3]
OUTPUT_NAMES = ("LEFT", "RIGHT", "JUMP")


class Genome:
    """Feed-forward neural network with per-connection on/off mask."""

    def __init__(self, layers: list[int] | None = None) -> None:
        self.layers = list(layers or LAYERS)
        self.w: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.m: list[np.ndarray] = []
        for i, o in zip(self.layers[:-1], self.layers[1:]):
            self.w.append(np.zeros((i, o), dtype=np.float32))
            self.b.append(np.zeros(o, dtype=np.float32))
            self.m.append(np.zeros((i, o), dtype=np.uint8))
        self.acts: list[np.ndarray] = [np.zeros(n, dtype=np.float32) for n in self.layers]

    @classmethod
    def random(cls, rng: np.random.Generator, density: float = 0.55) -> Genome:
        g = cls()
        for l, (n_in, n_out) in enumerate(zip(g.layers[:-1], g.layers[1:])):
            std = 1.4 / np.sqrt(n_in * density)
            g.w[l] = rng.normal(0.0, std, size=(n_in, n_out)).astype(np.float32)
            g.b[l] = rng.normal(0.0, 0.25, size=n_out).astype(np.float32)
            g.m[l] = (rng.random((n_in, n_out)) < density).astype(np.uint8)
        # Slight initial bias toward moving right so generation 0 explores
        g.b[-1][1] += 0.35
        return g

    def clone(self) -> Genome:
        g = Genome(self.layers)
        for l in range(len(self.w)):
            g.w[l] = self.w[l].copy()
            g.b[l] = self.b[l].copy()
            g.m[l] = self.m[l].copy()
        return g

    def forward(self, inputs: np.ndarray) -> tuple[bool, bool, bool]:
        self.acts[0][:] = inputs
        x = self.acts[0]
        for l in range(len(self.w)):
            eff_w = self.w[l] * self.m[l]
            z = x @ eff_w + self.b[l]
            if l < len(self.w) - 1:
                x = np.tanh(z)
            else:
                x = 1.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))
            self.acts[l + 1][:] = x
        out = self.acts[-1]
        return bool(out[0] > 0.5), bool(out[1] > 0.5), bool(out[2] > 0.5)

    @staticmethod
    def crossover(a: Genome, b: Genome, rng: np.random.Generator) -> Genome:
        child = a.clone()
        for l in range(len(child.w)):
            pick_b = rng.random(child.w[l].shape) < 0.5
            child.w[l] = np.where(pick_b, b.w[l], a.w[l]).astype(np.float32)
            child.m[l] = np.where(pick_b, b.m[l], a.m[l]).astype(np.uint8)
            pick_bb = rng.random(child.b[l].shape) < 0.5
            child.b[l] = np.where(pick_bb, b.b[l], a.b[l]).astype(np.float32)
        return child

    def mutate(self, rng: np.random.Generator, rate: float = 0.12, scale: float = 0.35) -> None:
        for l in range(len(self.w)):
            mut_w = rng.random(self.w[l].shape) < rate
            self.w[l] += mut_w * rng.normal(0.0, scale, size=self.w[l].shape).astype(np.float32)
            np.clip(self.w[l], -4.5, 4.5, out=self.w[l])

            mut_b = rng.random(self.b[l].shape) < rate
            self.b[l] += mut_b * rng.normal(0.0, scale * 0.6, size=self.b[l].shape).astype(np.float32)
            np.clip(self.b[l], -3.0, 3.0, out=self.b[l])

            # Topology mutation: toggle connection mask occasionally
            flip_m = rng.random(self.m[l].shape) < (rate * 0.25)
            self.m[l] = np.where(flip_m, 1 - self.m[l], self.m[l]).astype(np.uint8)

    def to_dict(self) -> dict:
        return {
            "layers": self.layers,
            "w": [arr.tolist() for arr in self.w],
            "b": [arr.tolist() for arr in self.b],
            "m": [arr.tolist() for arr in self.m],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Genome:
        g = cls(data["layers"])
        g.w = [np.array(x, dtype=np.float32) for x in data["w"]]
        g.b = [np.array(x, dtype=np.float32) for x in data["b"]]
        g.m = [np.array(x, dtype=np.uint8) for x in data["m"]]
        return g

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")


class Population:
    """Manages evolutionary generations of Genomes."""

    def __init__(self, size: int = 60, seed: int = 42, base_mutation: float = 0.14) -> None:
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.base_mutation = base_mutation
        self.mutation_rate = base_mutation
        self.generation = 1
        self.genomes = [Genome.random(self.rng) for _ in range(size)]
        self.best_history: list[float] = []
        self.avg_history: list[float] = []
        self.best_ever_fitness = 0.0
        self.best_ever_genome: Genome | None = None
        self.stagnant_gens = 0

    def _tournament(self, ranked: list[tuple[float, Genome]], k: int = 3) -> Genome:
        pool_n = max(2, int(len(ranked) * 0.45))
        idxs = self.rng.integers(0, pool_n, size=k)
        best_idx = int(min(idxs))  # ranked is sorted descending, so smaller index = higher fitness
        return ranked[best_idx][1]

    def evolve(self, fitnesses: list[float]) -> dict[str, float]:
        ranked = sorted(
            zip(fitnesses, self.genomes),
            key=lambda item: item[0],
            reverse=True,
        )
        best_fit = float(ranked[0][0])
        avg_fit = float(np.mean(fitnesses))
        self.best_history.append(best_fit)
        self.avg_history.append(avg_fit)

        if best_fit > self.best_ever_fitness + 2.0:
            self.best_ever_fitness = best_fit
            self.best_ever_genome = ranked[0][1].clone()
            self.stagnant_gens = 0
            self.mutation_rate = self.base_mutation
        else:
            self.stagnant_gens += 1
            if self.stagnant_gens >= 5:
                self.mutation_rate = min(0.40, self.base_mutation * (1.0 + 0.15 * (self.stagnant_gens - 4)))

        elites_n = max(2, int(self.size * 0.08))
        fresh_n = max(2, int(self.size * 0.05))
        next_gen: list[Genome] = [ranked[i][1].clone() for i in range(elites_n)]

        while len(next_gen) < self.size - fresh_n:
            p1 = self._tournament(ranked)
            p2 = self._tournament(ranked)
            child = Genome.crossover(p1, p2, self.rng)
            child.mutate(self.rng, rate=self.mutation_rate)
            next_gen.append(child)

        for _ in range(fresh_n):
            next_gen.append(Genome.random(self.rng))

        self.genomes = next_gen
        self.generation += 1
        return {"best": best_fit, "avg": avg_fit, "mutation": self.mutation_rate}
