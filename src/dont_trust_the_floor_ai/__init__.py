"""CLI entry point for Don't Trust The Floor Neuroevolution."""

from __future__ import annotations

import argparse
import numpy as np

from .game import LEVEL_NAMES, NUM_INPUTS, GameEnv
from .neuro import Population


def run_headless(level: int, gens: int, pop_size: int, seed: int) -> None:
    pop = Population(size=pop_size, seed=seed)
    buf = np.zeros(NUM_INPUTS, dtype=np.float32)
    print(f"Training {LEVEL_NAMES[level]} | pop={pop_size} | gens={gens}")
    for gen in range(1, gens + 1):
        envs = [GameEnv(level=level) for _ in range(pop_size)]
        while True:
            alive = 0
            for env, genome in zip(envs, pop.genomes):
                if env.alive and not env.won:
                    env.get_inputs(buf)
                    l, r, j = genome.forward(buf)
                    env.step(l, r, j)
                if env.alive and not env.won:
                    alive += 1
            if alive == 0:
                break
        wins = sum(1 for e in envs if e.won)
        stats = pop.evolve([e.fitness() for e in envs])
        print(
            f"Gen {gen:3d} | best={stats['best']:6.1f} | avg={stats['avg']:6.1f} "
            f"| wins={wins:2d}/{pop_size} | mut={stats['mutation']:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Don't Trust The Floor — Neuroevolution AI")
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Starting level (1-5)")
    parser.add_argument("--pop", type=int, default=60, help="Population size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--headless", action="store_true", help="Run fast headless training without UI")
    parser.add_argument("--gens", type=int, default=20, help="Generations for headless mode")
    args = parser.parse_args()

    if args.headless:
        run_headless(args.level - 1, args.gens, args.pop, args.seed)
    else:
        from .app import TrainerApp

        TrainerApp(level=args.level - 1, pop_size=args.pop, seed=args.seed).run()
