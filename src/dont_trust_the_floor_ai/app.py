"""Pygame live trainer & visualizer for Don't Trust The Floor Neuroevolution."""

from __future__ import annotations

import numpy as np
import pygame

from .game import (
    HEIGHT,
    LEVEL_NAMES,
    NUM_INPUTS,
    VISION_CELL,
    VISION_COLS,
    VISION_ROWS,
    WIDTH,
    GameEnv,
)
from .neuro import OUTPUT_NAMES, Population

WIN_W, WIN_H = 1180, 580
GAME_X, GAME_Y = 20, 82

# Palette
BG_DARK = (17, 24, 39)
PANEL_BG = (31, 41, 55)
BORDER = (55, 65, 81)
CREAM = (254, 243, 199)
BROWN_BODY = (146, 64, 14)
BROWN_TOP = (180, 83, 9)
RED = (220, 38, 38)
GREEN = (16, 185, 129)
AMBER = (245, 158, 11)
YELLOW = (253, 224, 71)
WHITE = (249, 250, 251)
MUTED = (156, 163, 175)


class TrainerApp:
    """Interactive Neuroevolution trainer & visualizer."""

    def __init__(self, level: int = 0, pop_size: int = 60, seed: int = 42) -> None:
        self.level = level % 5
        self.pop = Population(size=pop_size, seed=seed)
        self.envs: list[GameEnv] = [GameEnv(level=self.level) for _ in range(pop_size)]
        self.input_buf = np.zeros(NUM_INPUTS, dtype=np.float32)

        self.paused = False
        self.show_vision = True
        self.speed_options = [1, 2, 5, 15]
        self.speed_idx = 0
        self.wins_this_gen = 0
        self.total_wins = 0
        self.human_mode = False
        self.human_env = GameEnv(level=self.level)
        self.ghost_env = GameEnv(level=self.level)
        self.status_msg = ""

    def reset_population(self, level: int | None = None) -> None:
        if level is not None:
            self.level = level % 5
        self.pop = Population(size=self.pop.size, seed=42 + self.level)
        self.envs = [GameEnv(level=self.level) for _ in range(self.pop.size)]
        self.wins_this_gen = 0
        self.total_wins = 0
        self.human_env = GameEnv(level=self.level)
        self.ghost_env = GameEnv(level=self.level)
        self.status_msg = f"Reset population for {LEVEL_NAMES[self.level]}"

    def _step_population_once(self) -> None:
        alive_count = 0
        wins = 0
        for env, genome in zip(self.envs, self.pop.genomes):
            if env.alive and not env.won:
                env.get_inputs(self.input_buf)
                l, r, j = genome.forward(self.input_buf)
                env.step(l, r, j)
            if env.alive and not env.won:
                alive_count += 1
            if env.won:
                wins += 1

        self.wins_this_gen = wins
        if alive_count == 0:
            self.total_wins += wins
            fitnesses = [e.fitness() for e in self.envs]
            self.pop.evolve(fitnesses)
            self.envs = [GameEnv(level=self.level) for _ in range(self.pop.size)]
            self.wins_this_gen = 0

    def fast_forward_generation(self) -> None:
        start_gen = self.pop.generation
        while self.pop.generation == start_gen:
            self._step_population_once()

    def _leader_index(self) -> int:
        best_i = 0
        best_f = -1.0
        for i, env in enumerate(self.envs):
            f = env.fitness()
            if (env.alive or env.won) and f > best_f:
                best_f = f
                best_i = i
        if best_f < 0:
            for i, env in enumerate(self.envs):
                f = env.fitness()
                if f > best_f:
                    best_f = f
                    best_i = i
        return best_i

    def run(self) -> None:
        pygame.init()
        screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("Don't Trust The Floor — Neuroevolution Lab (uv + Python)")
        clock = pygame.time.Clock()
        font_sm = pygame.font.SysFont("consolas", 13)
        font_md = pygame.font.SysFont("consolas", 15, bold=True)
        font_lg = pygame.font.SysFont("consolas", 18, bold=True)

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_v:
                        self.show_vision = not self.show_vision
                    elif event.key == pygame.K_f:
                        self.speed_idx = (self.speed_idx + 1) % len(self.speed_options)
                    elif event.key == pygame.K_n and not self.human_mode:
                        self.fast_forward_generation()
                    elif event.key == pygame.K_r:
                        self.reset_population()
                    elif event.key == pygame.K_h:
                        self.human_mode = not self.human_mode
                        self.human_env.reset(self.level)
                        self.ghost_env.reset(self.level)
                    elif event.key == pygame.K_s:
                        if self.pop.best_ever_genome is not None:
                            out_path = f"best_level_{self.level + 1}.json"
                            self.pop.best_ever_genome.save(out_path)
                            self.status_msg = f"Saved {out_path}"
                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                        lvl = event.key - pygame.K_1
                        self.reset_population(level=lvl)

            if not self.paused:
                if self.human_mode:
                    keys = pygame.key.get_pressed()
                    hl = keys[pygame.K_LEFT] or keys[pygame.K_a]
                    hr = keys[pygame.K_RIGHT] or keys[pygame.K_d]
                    hj = keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]
                    self.human_env.step(hl, hr, hj)
                    if not self.human_env.alive or self.human_env.won:
                        self.human_env.reset(self.level)
                        self.ghost_env.reset(self.level)
                    if self.pop.best_ever_genome is not None and self.ghost_env.alive and not self.ghost_env.won:
                        self.ghost_env.get_inputs(self.input_buf)
                        gl, gr, gj = self.pop.best_ever_genome.forward(self.input_buf)
                        self.ghost_env.step(gl, gr, gj)
                else:
                    steps = self.speed_options[self.speed_idx]
                    for _ in range(steps):
                        self._step_population_once()

            self._draw(screen, font_sm, font_md, font_lg)
            pygame.display.flip()
            clock.tick(60)

        pygame.quit()

    def _draw(
        self,
        screen: pygame.Surface,
        font_sm: pygame.font.Font,
        font_md: pygame.font.Font,
        font_lg: pygame.font.Font,
    ) -> None:
        screen.fill(BG_DARK)
        leader_idx = self._leader_index()
        leader_env = self.human_env if self.human_mode else self.envs[leader_idx]
        leader_genome = (
            self.pop.best_ever_genome or self.pop.genomes[leader_idx]
            if self.human_mode
            else self.pop.genomes[leader_idx]
        )

        # Header
        mode_tag = "HUMAN vs BEST GHOST" if self.human_mode else f"GEN {self.pop.generation}"
        title = font_lg.render(
            f"Don't Trust The Floor AI  |  {LEVEL_NAMES[self.level]}  |  {mode_tag}",
            True,
            WHITE,
        )
        screen.blit(title, (20, 14))

        alive_n = sum(1 for e in self.envs if e.alive and not e.won)
        stats_txt = (
            f"Alive: {alive_n}/{self.pop.size}   "
            f"Best: {self.pop.best_ever_fitness:.0f}   "
            f"Wins(gen/tot): {self.wins_this_gen}/{self.total_wins}   "
            f"Mut: {self.pop.mutation_rate:.2f}   "
            f"Speed: {self.speed_options[self.speed_idx]}x"
        )
        screen.blit(font_sm.render(stats_txt, True, YELLOW), (20, 44))
        if self.status_msg:
            screen.blit(font_sm.render(self.status_msg, True, GREEN), (760, 44))

        # Game viewport
        game_surf = pygame.Surface((WIDTH, HEIGHT))
        game_surf.fill(CREAM)

        # Platforms
        for plat in leader_env.platforms:
            if plat.dropped:
                continue
            pygame.draw.rect(game_surf, BROWN_BODY, (plat.x, plat.y, plat.w, plat.h))
            pygame.draw.rect(game_surf, BROWN_TOP, (plat.x, plat.y, plat.w, 6))

        # Falling ceiling (Level 4)
        if leader_env.level == 3:
            pygame.draw.rect(game_surf, RED, (0, 0, WIDTH, max(0, int(leader_env.ceiling_y + 24))))

        # Spikes
        for s in leader_env.spikes:
            if s.hidden:
                continue
            cnt = max(1, int(s.w // 14))
            sw = s.w / cnt
            for i in range(cnt):
                pts = [
                    (s.x + i * sw, s.y + s.h),
                    (s.x + i * sw + sw * 0.5, s.y),
                    (s.x + (i + 1) * sw, s.y + s.h),
                ]
                pygame.draw.polygon(game_surf, RED, pts)

        # Goal Flag
        g = leader_env.goal
        pygame.draw.rect(game_surf, BG_DARK, (g.x + 2, g.y, 4, g.h))
        pygame.draw.polygon(
            game_surf,
            GREEN,
            [(g.x + 6, g.y), (g.x + 28, g.y + 10), (g.x + 6, g.y + 20)],
        )

        # Population ghosts or best ghost
        if self.human_mode:
            if self.pop.best_ever_genome is not None:
                gp = self.ghost_env.player
                ghost_surf = pygame.Surface((int(gp.w), int(gp.h)), pygame.SRCALPHA)
                ghost_surf.fill((16, 185, 129, 130))
                game_surf.blit(ghost_surf, (gp.x, gp.y))
        else:
            ghost_surf = pygame.Surface((24, 24), pygame.SRCALPHA)
            ghost_surf.fill((17, 24, 39, 55))
            for i, env in enumerate(self.envs):
                if i == leader_idx or (not env.alive and not env.won):
                    continue
                game_surf.blit(ghost_surf, (env.player.x, env.player.y))

        # Leader / Human player
        p = leader_env.player
        pygame.draw.rect(game_surf, BG_DARK, (p.x, p.y, p.w, p.h))
        pygame.draw.rect(game_surf, AMBER, (p.x - 1, p.y - 1, p.w + 2, p.h + 2), 2)
        pygame.draw.rect(game_surf, WHITE, (p.x + 5, p.y + 6, 4, 5))
        pygame.draw.rect(game_surf, WHITE, (p.x + 15, p.y + 6, 4, 5))

        # Vision grid overlay
        if self.show_vision:
            inputs = leader_env.get_inputs()
            ox, oy = leader_env.vision_origin()
            vis_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            idx = 0
            for r in range(VISION_ROWS):
                for c in range(VISION_COLS):
                    val = inputs[idx]
                    idx += 1
                    rx = int(ox + c * VISION_CELL)
                    ry = int(oy + r * VISION_CELL)
                    if val > 0.7:
                        pygame.draw.rect(vis_surf, (245, 158, 11, 70), (rx, ry, VISION_CELL, VISION_CELL))
                    elif val < -0.5:
                        pygame.draw.rect(vis_surf, (220, 38, 38, 85), (rx, ry, VISION_CELL, VISION_CELL))
                    elif val > 0.2:
                        pygame.draw.rect(vis_surf, (16, 185, 129, 95), (rx, ry, VISION_CELL, VISION_CELL))
                    pygame.draw.rect(vis_surf, (55, 65, 81, 60), (rx, ry, VISION_CELL, VISION_CELL), 1)
            game_surf.blit(vis_surf, (0, 0))

        pygame.draw.rect(screen, BORDER, (GAME_X - 3, GAME_Y - 3, WIDTH + 6, HEIGHT + 6), border_radius=8)
        screen.blit(game_surf, (GAME_X, GAME_Y))

        # Quip & Controls bar under game
        quip_rect = pygame.Rect(GAME_X, GAME_Y + HEIGHT + 12, WIDTH, 36)
        pygame.draw.rect(screen, PANEL_BG, quip_rect, border_radius=8)
        pygame.draw.rect(screen, BORDER, quip_rect, 1, border_radius=8)
        screen.blit(font_sm.render(leader_env.quip, True, YELLOW), (GAME_X + 12, GAME_Y + HEIGHT + 23))

        controls = "[Space] Pause  [1-5] Level  [F] Speed  [N] Next Gen  [V] Vision  [H] Human vs AI  [S] Save  [R] Reset"
        screen.blit(font_sm.render(controls, True, MUTED), (GAME_X, GAME_Y + HEIGHT + 58))

        # Right Panel: Neural Network + Fitness Chart
        self._draw_network(screen, leader_genome, font_sm, font_md)
        self._draw_chart(screen, font_sm, font_md)

    def _draw_network(
        self,
        screen: pygame.Surface,
        genome,
        font_sm: pygame.font.Font,
        font_md: pygame.font.Font,
    ) -> None:
        panel = pygame.Rect(760, 82, 400, 270)
        pygame.draw.rect(screen, PANEL_BG, panel, border_radius=10)
        pygame.draw.rect(screen, BORDER, panel, 1, border_radius=10)
        screen.blit(font_md.render("Leader Brain (46 -> 16 -> 8 -> 3)", True, WHITE), (774, 92))

        # Compute node positions for 4 layers
        layer_x = [790, 910, 1020, 1110]
        positions: list[list[tuple[int, int]]] = []

        # Input layer: 8x5 grid + 6 state nodes
        in_pos: list[tuple[int, int]] = []
        for r in range(VISION_ROWS):
            for c in range(VISION_COLS):
                in_pos.append((780 + c * 11, 130 + r * 14))
        for k in range(6):
            in_pos.append((780 + k * 14, 212))
        positions.append(in_pos)

        for l_idx, n_nodes in enumerate(genome.layers[1:], start=1):
            x = layer_x[l_idx]
            span = 180
            y0 = 130 + (180 - span) // 2
            step = span / max(1, n_nodes - 1)
            positions.append([(x, int(y0 + i * step)) for i in range(n_nodes)])

        # Draw active strong connections (hidden -> output and sampled input -> hidden)
        for l in range(len(genome.w)):
            w = genome.w[l]
            m = genome.m[l]
            src_pts = positions[l]
            dst_pts = positions[l + 1]
            for i in range(w.shape[0]):
                for j in range(w.shape[1]):
                    if m[i, j] == 0:
                        continue
                    wt = float(w[i, j])
                    if abs(wt) < 0.35:
                        continue
                    color = (245, 158, 11) if wt > 0 else (59, 130, 246)
                    pygame.draw.line(screen, color, src_pts[i], dst_pts[j], 1)

        # Draw nodes
        for l, pts in enumerate(positions):
            acts = genome.acts[l]
            for idx, (nx, ny) in enumerate(pts):
                val = float(acts[idx])
                if val > 0.25:
                    col = GREEN
                elif val < -0.25:
                    col = RED
                else:
                    col = (107, 114, 128)
                rad = 4 if l == 0 else (6 if l < 3 else 9)
                pygame.draw.circle(screen, col, (nx, ny), rad)

        # Output labels
        for j, name in enumerate(OUTPUT_NAMES):
            nx, ny = positions[-1][j]
            active = genome.acts[-1][j] > 0.5
            lbl = font_sm.render(name, True, GREEN if active else MUTED)
            screen.blit(lbl, (nx + 14, ny - 7))

    def _draw_chart(
        self,
        screen: pygame.Surface,
        font_sm: pygame.font.Font,
        font_md: pygame.font.Font,
    ) -> None:
        panel = pygame.Rect(760, 366, 400, 174)
        pygame.draw.rect(screen, PANEL_BG, panel, border_radius=10)
        pygame.draw.rect(screen, BORDER, panel, 1, border_radius=10)
        screen.blit(font_md.render("Fitness History (Best / Avg)", True, WHITE), (774, 376))

        best_h = self.pop.best_history
        avg_h = self.pop.avg_history
        if len(best_h) < 2:
            screen.blit(font_sm.render("Waiting for generation 1 to finish...", True, MUTED), (774, 430))
            return

        gx, gy, gw, gh = 776, 406, 368, 118
        pygame.draw.rect(screen, BG_DARK, (gx, gy, gw, gh), border_radius=6)
        max_v = max(100.0, max(best_h))
        n = len(best_h)

        def to_pts(vals: list[float]) -> list[tuple[int, int]]:
            return [
                (
                    int(gx + (i / (n - 1)) * (gw - 8) + 4),
                    int(gy + gh - 6 - (v / max_v) * (gh - 14)),
                )
                for i, v in enumerate(vals)
            ]

        pygame.draw.lines(screen, AMBER, False, to_pts(avg_h), 2)
        pygame.draw.lines(screen, GREEN, False, to_pts(best_h), 2)
        screen.blit(font_sm.render(f"Peak: {max_v:.0f}", True, GREEN), (1075, 378))
