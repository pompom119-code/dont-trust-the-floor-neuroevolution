# 😈 Don't Trust The Floor — Neuroevolution Lab

> A **Neuroevolution AI** trainer & visualizer for the troll platformer *Don't Trust The Floor*, built with **`uv` + Python (`numpy` + `pygame`)**.

🌐 **Live Showcase & Playable Web Version:** https://pompom119-code.github.io/dont-trust-the-floor-neuroevolution/  
📄 **Course Research Paper (PDF):** [Neuroevolution_Dont_Trust_The_Floor_Paper.pdf](Neuroevolution_Dont_Trust_The_Floor_Paper.pdf)

---

## ✨ Highlights

- **5 Deceptive Troll Levels** ported headlessly to Python (`60 Hz` physics, coyote time, collapsing floors, runaway flag, pop-up spikes, swapped controls, falling ceiling & left-edge wrap-around).
- **46-D AI Perception**: `8 × 5` local vision grid (`+1` solid, `-1` hazard, `+0.5` goal, `0` air) + `6` proprioceptive/goal states.
- **Neuroevolution (`46 → 16 → 8 → 3`)**: Feed-forward MLP with evolvable binary connection masks, elitism (`8%`), tournament selection, uniform crossover, Gaussian mutation, and stagnation-adaptive mutation rates.
- **Interactive Pygame Lab**: Watch 60 agents evolve simultaneously, inspect the leader's vision grid & live neural network activations, plot fitness curves, or race against the best AI ghost (`H`).

---

## 🚀 Quick Start (`uv` + Python)

```powershell
uv sync
uv run main.py
```

### Headless CLI Training

```powershell
uv run main.py --headless --level 1 --gens 20
```

### Controls

| Key | Action |
|---|---|
| `Space` | Pause / Resume |
| `1` – `5` | Switch Level 1–5 |
| `F` | Cycle speed (`1x` / `2x` / `5x` / `15x`) |
| `N` | Fast-forward current generation |
| `V` | Toggle `8 × 5` AI vision grid |
| `H` | Human vs Best AI Ghost mode |
| `S` | Save best genome (`best_level_<N>.json`) |
| `R` | Reset population |

---

## 📊 20-Generation Benchmark (`pop = 60`)

| Level | Gen 1 Win | Gen 20 Win | Peak Win Rate | Gen 20 Avg Fitness |
|---|---:|---:|---:|---:|
| Level 1: The Trustworthy Floor | 7 / 60 | 37 / 60 | **61.7%** | 1296.3 |
| Level 2: Peek-a-Boo Spikes | 1 / 60 | 7 / 60 | **11.7%** | 465.2 |
| Level 3: Swapped Controls | 0 / 60 | 0 / 60 | 0.0% | 147.9 |
| Level 4: Think Backwards | 17 / 60 | 38 / 60 | **65.0%** (Gen 12) | 1425.8 |
| Level 5: Final Boss | 0 / 60 | 0 / 60 | 0.0% | 242.2 |

---

## 📁 Project Structure

```text
├── main.py                                  # uv / Python entry point
├── pyproject.toml                           # Dependencies (numpy, pygame)
├── src/dont_trust_the_floor_ai/
│   ├── __init__.py                          # CLI & headless runner
│   ├── game.py                              # 5 troll levels + 46-D AI vision
│   ├── neuro.py                             # Genome & Population evolution
│   └── app.py                               # Pygame live trainer & visualizer
├── index.html                               # GitHub Pages showcase page
├── play.html                                # Original playable HTML5 Canvas game
└── Neuroevolution_Dont_Trust_The_Floor_Paper.pdf  # Course mini-paper (PDF)
```

## License
MIT
