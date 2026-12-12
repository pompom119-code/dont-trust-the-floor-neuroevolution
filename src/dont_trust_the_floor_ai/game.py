"""Headless port of Don't Trust The Floor (all 5 troll levels + AI vision)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

WIDTH = 720
HEIGHT = 380

VISION_COLS = 8
VISION_ROWS = 5
VISION_CELL = 26  # pixels per vision cell
NUM_INPUTS = VISION_COLS * VISION_ROWS + 6

LEVEL_NAMES = [
    "Level 1: The Trustworthy Floor",
    "Level 2: Peek-a-Boo Spikes",
    "Level 3: Swapped Controls",
    "Level 4: Think Backwards",
    "Level 5: Final Boss",
]


@dataclass
class Platform:
    x: float
    y: float
    w: float
    h: float
    trap_drop: bool = False
    dropped: bool = False


@dataclass
class Spike:
    x: float
    y: float
    w: float
    h: float
    hidden: bool = False
    trigger_x: float = 0.0


@dataclass
class Goal:
    x: float
    y: float
    w: float = 26.0
    h: float = 36.0
    run_away: bool = False


@dataclass
class Player:
    x: float = 46.0
    y: float = 260.0
    vx: float = 0.0
    vy: float = 0.0
    w: float = 24.0
    h: float = 24.0
    on_ground: bool = False
    coyote: int = 0


def _rect_hit(ax: float, ay: float, aw: float, ah: float,
              bx: float, by: float, bw: float, bh: float) -> bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


@dataclass
class GameEnv:
    """Single-agent simulation of Don't Trust The Floor."""

    level: int = 0
    max_frames: int = 540
    player: Player = field(default_factory=Player)
    platforms: list[Platform] = field(default_factory=list)
    spikes: list[Spike] = field(default_factory=list)
    goal: Goal = field(default_factory=lambda: Goal(520, 274))
    ceiling_y: float = -40.0
    inverted: bool = False
    flag_moved: bool = False
    wrapped: bool = False
    alive: bool = True
    won: bool = False
    frame: int = 0
    max_x: float = 46.0
    min_x: float = 46.0
    stall_frames: int = 0
    quip: str = ""

    def __post_init__(self) -> None:
        self.reset(self.level)

    def reset(self, level: int | None = None) -> None:
        if level is not None:
            self.level = level % 5
        self.player = Player()
        self.spikes = []
        self.ceiling_y = -40.0
        self.inverted = False
        self.flag_moved = False
        self.wrapped = False
        self.alive = True
        self.won = False
        self.frame = 0
        self.max_x = self.player.x
        self.min_x = self.player.x
        self.stall_frames = 0

        idx = self.level
        if idx == 0:
            self.quip = "Level 1: Just walk to the green flag. Totally normal."
            self.platforms = [
                Platform(0, 310, 240, 70),
                Platform(240, 310, 120, 70, trap_drop=True),
                Platform(360, 310, 360, 70),
            ]
            self.goal = Goal(520, 274, run_away=True)
        elif idx == 1:
            self.quip = "Level 2: Jump the gap. Definitely no pop-up spikes."
            self.platforms = [
                Platform(0, 310, 190, 70),
                Platform(250, 280, 140, 24),
                Platform(460, 310, 260, 70),
            ]
            self.spikes = [
                Spike(300, 280, 38, 16, hidden=True, trigger_x=255),
                Spike(540, 310, 42, 16, hidden=True, trigger_x=500),
            ]
            self.goal = Goal(650, 274)
        elif idx == 2:
            self.quip = "Level 3: Easy bridge! (Wait... why does Left feel weird?)"
            self.platforms = [
                Platform(0, 310, 210, 70),
                Platform(260, 285, 170, 24),
                Platform(490, 310, 230, 70),
            ]
            self.spikes = [Spike(330, 269, 28, 16, hidden=False)]
            self.goal = Goal(650, 274)
        elif idx == 3:
            self.quip = "Level 4: Ceiling falling & wall blocking. Think backwards!"
            self.ceiling_y = 0.0
            self.platforms = [
                Platform(0, 310, 720, 70),
                Platform(580, 180, 26, 130),
            ]
            self.goal = Goal(645, 274)
        else:
            self.quip = "Level 5: The Final Boss. One tiny jump to victory."
            self.platforms = [
                Platform(0, 310, 220, 70),
                Platform(290, 290, 120, 24, trap_drop=True),
                Platform(480, 310, 240, 70),
            ]
            self.goal = Goal(640, 274)

    def step(self, left: bool, right: bool, jump: bool) -> None:
        if not self.alive or self.won:
            return

        self.frame += 1
        p = self.player

        # Level 3 sneaky control inversion past x > 215
        if self.level == 2 and p.x > 215 and not self.inverted:
            self.inverted = True
            self.quip = "SURPRISE! Left & Right are now SWAPPED!"

        go_l = right if self.inverted else left
        go_r = left if self.inverted else right
        if go_l:
            p.vx = -4.2
        elif go_r:
            p.vx = 4.2
        else:
            p.vx *= 0.72

        if p.on_ground:
            p.coyote = 6
        elif p.coyote > 0:
            p.coyote -= 1

        if jump and p.coyote > 0:
            p.vy = -9.6
            p.on_ground = False
            p.coyote = 0

        p.vy = min(12.0, p.vy + 0.52)
        p.x += p.vx

        # Level 4 secret wrap-around (do not clamp left edge in level 4)
        if self.level == 3:
            if p.x < -18:
                p.x = WIDTH - 30
                self.wrapped = True
                self.quip = "Big brain! Walked off the left edge!"
            else:
                p.x = min(WIDTH - p.w, p.x)
        else:
            p.x = max(0.0, min(WIDTH - p.w, p.x))

        # Horizontal wall collisions
        for plat in self.platforms:
            if plat.dropped:
                continue
            if _rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vx > 0:
                    p.x = plat.x - p.w
                elif p.vx < 0:
                    p.x = plat.x + plat.w

        p.y += p.vy
        p.on_ground = False
        for plat in self.platforms:
            if plat.trap_drop and not plat.dropped and p.x + p.w > plat.x + 26 and p.x < plat.x + plat.w:
                plat.dropped = True
                self.quip = "Oops! Forgot to bolt that floor down!"
            if plat.dropped:
                continue
            if _rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vy > 0:
                    p.y = plat.y - p.h
                    p.vy = 0.0
                    p.on_ground = True
                elif p.vy < 0:
                    p.y = plat.y + plat.h
                    p.vy = 0.0

        # Level 1 runaway flag
        if self.goal.run_away and not self.flag_moved and p.x > 470:
            self.flag_moved = True
            self.goal.x = 668.0
            self.quip = "Nope! The flag has legs. Catch it!"

        # Level 4 falling ceiling
        if self.level == 3:
            self.ceiling_y += 0.36
            if p.y < self.ceiling_y + 24:
                self.alive = False
                self.quip = "Flat as a pancake!"
                return

        # Spikes trigger & collision
        for s in self.spikes:
            if s.hidden and p.x + p.w > s.trigger_x:
                s.hidden = False
                s.y -= 16
                self.quip = "Peek-a-boo spikes!"
            if not s.hidden and _rect_hit(p.x, p.y, p.w, p.h, s.x, s.y, s.w, s.h):
                self.alive = False
                self.quip = "Ouch! Spikes!"
                return

        if p.y > HEIGHT + 20:
            self.alive = False
            self.quip = "Gravity sends its warmest regards."
            return

        if _rect_hit(p.x, p.y, p.w, p.h, self.goal.x, self.goal.y, self.goal.w, self.goal.h):
            self.won = True
            self.quip = "FLAG REACHED!"
            return

        # Progress tracking & stall cutoff
        progressed = False
        if self.level == 3:
            if not self.wrapped and p.x < self.min_x - 1.0:
                self.min_x = p.x
                progressed = True
            elif self.wrapped and p.x > self.goal.x:
                progressed = True
        else:
            if p.x > self.max_x + 1.0:
                self.max_x = p.x
                progressed = True

        self.stall_frames = 0 if progressed else self.stall_frames + 1
        if self.frame >= self.max_frames or self.stall_frames >= 160:
            self.alive = False

    def vision_origin(self) -> tuple[float, float]:
        """Top-left corner of the 8x5 vision grid around the player."""
        cx = self.player.x + self.player.w * 0.5
        cy = self.player.y + self.player.h * 0.5
        # Shift slightly forward (right, or left in level 4 before wrap)
        ox = cx - VISION_CELL * 2.5
        oy = cy - VISION_CELL * 2.5
        return ox, oy

    def get_inputs(self, out: np.ndarray | None = None) -> np.ndarray:
        """Compute 46-element input vector for the neural network."""
        if out is None:
            out = np.zeros(NUM_INPUTS, dtype=np.float32)
        else:
            out.fill(0.0)

        ox, oy = self.vision_origin()
        idx = 0
        for r in range(VISION_ROWS):
            cy = oy + (r + 0.5) * VISION_CELL
            for c in range(VISION_COLS):
                cx = ox + (c + 0.5) * VISION_CELL
                val = 0.0
                # Below floor pit
                if cy > HEIGHT - 5:
                    val = -1.0
                elif self.level == 3 and cy < self.ceiling_y + 24:
                    val = -1.0
                else:
                    # Check goal
                    g = self.goal
                    if g.x <= cx <= g.x + g.w and g.y <= cy <= g.y + g.h:
                        val = 0.5
                    # Check visible spikes (highest danger priority)
                    for s in self.spikes:
                        if not s.hidden and s.x <= cx <= s.x + s.w and s.y <= cy <= s.y + s.h:
                            val = -1.0
                            break
                    # Check solid platforms if not already spike
                    if val == 0.0:
                        for plat in self.platforms:
                            if not plat.dropped and plat.x <= cx <= plat.x + plat.w and plat.y <= cy <= plat.y + plat.h:
                                val = 1.0
                                break
                out[idx] = val
                idx += 1

        p = self.player
        out[idx] = 1.0 if p.on_ground else 0.0
        out[idx + 1] = p.vx / 4.2
        out[idx + 2] = p.vy / 12.0
        out[idx + 3] = (self.goal.x - p.x) / WIDTH
        out[idx + 4] = (self.goal.y - p.y) / HEIGHT
        out[idx + 5] = (
            max(0.0, (p.y - (self.ceiling_y + 24)) / HEIGHT)
            if self.level == 3
            else 1.0
        )
        return out

    def fitness(self) -> float:
        """Compute fitness score for neuroevolution."""
        p = self.player
        if self.level == 3:
            # Level 4: reward walking left off-screen, then reaching goal from right
            if not self.wrapped:
                score = max(0.0, 46.0 - self.min_x) * 3.0
                # Small penalty for running right into the wall
                if p.x > 100:
                    score -= (p.x - 100) * 0.2
            else:
                dist_to_goal = abs(p.x - self.goal.x)
                score = 450.0 + max(0.0, 120.0 - dist_to_goal) * 2.0
        else:
            score = self.max_x
            if self.flag_moved:
                score += 80.0

        if self.won:
            score += 600.0 + (self.max_frames - self.frame) * 1.5
        return max(0.0, float(score))
