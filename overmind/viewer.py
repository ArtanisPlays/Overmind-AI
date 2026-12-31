"""The window: watch the hive, change its speed, and interfere with its life."""

import time
from collections import deque
from pathlib import Path

import numpy as np
import pygame
import torch.nn.functional as F
from .chronicle import Chronicle, Frame, describe

from . import world as w
from .brain import NO_ORDER

PANEL = 362
FPS = 30
SPEEDS = [("Slow", 4), ("1x", 12), ("4x", 48), ("MAX", None)]
AUTOSAVE_SECONDS = 300
SNAPSHOT_TICKS = 50_000

INK, DIM, FAINT = (238, 241, 250), (177, 188, 206), (58, 63, 78)
PANEL_BG, BUTTON, BUTTON_ON = (19, 23, 33), (34, 41, 56), (90, 71, 162)
HIVE, GRAZER, STALKER = (204, 165, 255), (245, 205, 110), (255, 92, 92)

TOOLS = ["Look", "Food", "Wall", "Water", "Erase", "Grazer", "Stalker", "Smite",
         "Spore", "Trail R", "Trail G", "Trail B", "Camp"]
OVERLAYS = ["Terrain", "Trails", "Calls", "Memory", "Impact", "Brood"]
CALLS, IMPACT, BROOD = 2, 4, 5

MINT, GOLD = (96, 228, 192), (255, 202, 117)
FIGHTER, GUARDIAN, BEHEMOTH = (255, 138, 196), (255, 120, 48), (214, 226, 240)
SETTLER, SOLDIER, HUMAN_CAMP, TANK_COLOR = (102, 206, 255), (255, 146, 92), (242, 182, 72), (255, 78, 56)
STRAINS = [(195, 175, 255), (120, 205, 255), (125, 240, 165), (255, 205, 110)]  # Core, Brood I, II, III
FIGHTER_BROODS = [(255, 138, 196), (255, 118, 136), (230, 155, 255), (255, 168, 86)]
MORPH_COLORS = STRAINS + FIGHTER_BROODS
FERAL_COLOR = (132, 128, 142)
DRONE = ["..##..", ".####.", "##..##", "######", ".####.", ".#..#."]
EGG = ["......", "..##..", ".####.", ".####.", "..##..", "......"]
# In drawing order: things on the ground first.
SPRITES = {
    "egg": ((226, 214, 250), EGG),
    "fighter egg": ((255, 160, 205), EGG),
    "outpost egg": (MINT, EGG),
    "outpost": (MINT, ["..##..", ".#..#.", "#.##.#", "#.##.#", ".####.", "##..##"]),
    "camp": (HUMAN_CAMP, ["#.##.#", "######", "#.oo.#", "#.oo.#", "######", "##..##"]),
    "worker": (HIVE, DRONE),
    "hauler": (HIVE, ["..oo..", ".oooo.", "##oo##", "######", ".####.", ".#..#."]),
    "fighter": (FIGHTER, ["#.##.#", "######", "##..##", ".####.", "######", "#.##.#"]),
    "ultralisk": (FIGHTER, ["#....#", "##..##", "######", "#o##o#", "######", "##..##"]),
    "grazer": (GRAZER, ["......", ".###.#", "######", "#####.", "#..#..", "#..#.."]),
    "stalker": (STALKER, ["#....#", "##..##", "######", "#.##.#", ".####.", ".#..#."]),
    "guardian": (GUARDIAN, ["##..##", "######", "#.##.#", "######", "######", "#.##.#"]),
    "settler": (SETTLER, ["..##..", "..##..", ".####.", "..##..", ".#..#.", ".#..#."]),
    "soldier": (SOLDIER, ["..##..", ".####.", "######", ".####.", ".#..#.", "##..##"]),
    "tank": (TANK_COLOR, ["..oo..", ".oooo.", "######", "#oooo#", "######", "##..##"]),
    "calf": (BEHEMOTH, ["......", "#....#", "######", ".####.", "######", ".#..#."]),
    "behemoth": (BEHEMOTH, ["#....#", "######", "#.##.#", "######", "######", "##..##"]),
    "overmind": ((226, 190, 255), [".####.", "##.###", "#.##.#", "###.##", ".####.", "#.##.#"]),
}
BIG = {"outpost": 2, "ultralisk": 2, "camp": 3, "guardian": 2, "behemoth": 3, "tank": 3, "overmind": 4}  # drawn larger than their one tile
FORETOLD = (104, 88, 140)  # what the Overmind expects, behind what happens
BROOD_COLORS = np.array([HIVE, FIGHTER, MINT], float)

TRAILS = [(255, 112, 119), (94, 234, 150), (116, 173, 255)]
EVENT_COLORS = [GOLD, STALKER, STALKER, MINT, HIVE, STALKER, (209, 212, 227), INK, DIM, MINT, GOLD, DIM]
BRUSHES = {1: 3, 2: 0, 3: 1, 4: 2, 7: 4, 9: 1, 10: 1, 11: 1}
CLIP_FPS = 7
DETAILS = {
    1: ((61, 118, 151), ["....##", "####..", "......", "..##.."]),
    2: ((102, 156, 84), ["..#...", "#.#..#", ".#.##.", "..##.."]),
    3: ((151, 202, 84), ["..#..#", "#.#.#.", "##.##.", "..#...", "..#..."]),
    4: ((247, 140, 98), [".###..", "#####.", ".####.", "....##"]),
}


class Viewer:
    def __init__(self, hive, save_dir: Path):
        pygame.init()
        pygame.display.set_caption("Overmind")
        desktop = pygame.display.get_desktop_sizes()[0]
        side = min(896, desktop[1] - 110, desktop[0] - PANEL - 20)
        self.screen = pygame.display.set_mode((side + PANEL, side), pygame.RESIZABLE)
        self.font = pygame.font.SysFont("segoeui", 15)
        self.small = pygame.font.SysFont("segoeui", 14)
        self.big = pygame.font.SysFont("segoeui", 26, bold=True)
        self.hive, self.save_dir = hive, save_dir
        self.log = Chronicle()
        self.shown_clips = ()
        self.frame = Frame.capture(hive.world, False)
        self.log.frames.append(self.frame)
        self.effects = deque(maxlen=128)
        self.watch = 0
        self.last_action = ""
        self.clip = None
        self.mini = pygame.Rect(0, 0, 0, 0)
        self.radii = BRUSHES.copy()
        self.painting = False
        self.scroll = 0
        self.panel_height = 0
        self.step_once = False
        self.comparison = {}
        self.strain = 0  # whose calls to show: 0 everyone's average, then one strain at a time
        self.unlocked = hive.world.clock.copy()
        self._last_ep_tick = int(hive.world.clock[w.TICK])
        self.title = pygame.font.SysFont("segoeui", 17, bold=True)
        self.history = deque(maxlen=1500)
        self.speed, self.paused, self.tool, self.overlay = 1, False, 0, 0
        ws = int(hive.world.terrain.shape[0])
        self.zoom, self.cam = 1.0, [ws / 2, ws / 2]
        self.buttons, self.sprites = [], {}
        self.owed, self.tps = 0.0, 0.0
        self.message, self.message_until = "", 0.0
        self.last_save = time.perf_counter()
        self.running = True

    # --- main loop -----------------------------------------------------------

    def run(self):
        clock = pygame.time.Clock()
        last = time.perf_counter()
        while self.running:
            now = time.perf_counter()
            elapsed, last = now - last, now
            for event in pygame.event.get():
                self.handle(event)
            if not self.running:
                break
            self.drag_tool()
            self.live(elapsed)
            self.draw()
            pygame.display.flip()
            if time.perf_counter() - self.last_save > AUTOSAVE_SECONDS:
                self.save()
            clock.tick(FPS)
        self.hive.save(self.save_dir / "latest.pt")
        pygame.quit()

    def live(self, elapsed):
        if self.clip:
            self.playhead += elapsed * CLIP_FPS
            if self.playhead >= len(self.clip.frames) + CLIP_FPS:
                self.end_clip()
            return
        if self.paused and not self.step_once:
            self.owed = self.tps = 0
            return
        rate = SPEEDS[self.speed][1]
        start, done = time.perf_counter(), 0
        self.owed = 1 if self.step_once else (1e9 if rate is None else min(self.owed + rate * min(elapsed, 0.2), 20))
        self.step_once = False
        budget = 0.075 if rate is None else 0.028
        while self.owed >= 1 and time.perf_counter() - start < budget:
            self.advance()
            self.owed -= 1
            done += 1
        self.tps += 0.1 * (done / max(elapsed, 1e-3) - self.tps)

    def advance(self):
        self.hive.tick()
        s = self.hive.world
        tick = int(s.clock[w.TICK])
        if tick < self._last_ep_tick:
            # A new episode replaced world 0: clear episode-local UI & chronicle state while keeping finished clips.
            self.history.clear()
            self.effects.clear()
            self.watch = 0
            self.last_action = ""
            self.unlocked = s.clock.copy()
            self.log.reset_episode(self.hive.episodes_done)
        self._last_ep_tick = tick
        self.frame = Frame.capture(s)
        self.log.record(self.frame)
        self.observe_events(self.frame.events)
        if self.watch:
            self.center(*self.location(self.watch))
            if self.watch > 0:
                self.last_action = w.ACTION_NAMES[self.hive.actions[self.watch - 1]]
        if tick % 20 == 0:
            self.history.append((*self.census(), int(self.hive.outlook[0])))
        for k, news in ((w.STALKERS_ON, "Stalkers have found the hive"),
                        (w.OUTPOSTS_ON, "The hive is big enough for outposts"),
                        (w.GUARDIANS_ON, "Guardians now hold the richest blooms"),
                        (w.COLONIES_ON, "Human settlers have founded a camp")):
            if s.clock[k] and not self.unlocked[k]:
                self.unlocked[k] = 1
                self.say(news, 6)
        life = int(self.hive.lifetime_ticks)
        if life > 0 and life % SNAPSHOT_TICKS == 0:
            self.hive.save_brain(self.save_dir / f"brain_{life:09d}.pt")

    def census(self):
        n = {name: len(ys) for name, (ys, _) in self.frame.bodies.items()}
        return n["worker"] + n["hauler"] + n["fighter"] + n["ultralisk"], n["grazer"], n["stalker"]

    def observe_events(self, events):
        for event in events:
            self.effects.append((self.frame.tick, event))
            if self.watch and event[2] == self.watch and event[-1]:
                self.center(event[5], event[6])
                self.watch = 0
                self.say(describe(event))

    def location(self, entity):
        s = self.hive.world
        if entity > 0:
            return s.u_y[entity - 1], s.u_x[entity - 1]
        return s.c_y[-entity - 1], s.c_x[-entity - 1]

    def center(self, y, x):
        self.cam = [y + 0.5, x + 0.5]
        self.clamp_camera()

    def replay(self, clip):
        if not self.clip:
            self.live_camera = self.zoom, self.cam.copy()
        self.clip, self.playhead = clip, 0.0
        self.path = clip.track()
        self.painting = False
        points = np.array([p for p in self.path if p is not None])
        lo, hi = points.min(0), points.max(0)
        self.zoom = min(5.0, self.world_size / (max(hi - lo) + 6))
        self.center(*((lo + hi) / 2))

    def end_clip(self):
        self.clip = None
        self.zoom, self.cam = self.live_camera

    def save(self):
        self.hive.save(self.save_dir / "latest.pt")
        self.last_save = time.perf_counter()
        self.say("Saved")

    def say(self, text, seconds=2.5):
        self.message, self.message_until = text, time.perf_counter() + seconds

    # --- input ---------------------------------------------------------------

    def select_tool(self, k):
        self.tool, self.watch, self.painting = k, 0, False
        if 9 <= k <= 11:
            self.overlay = 1

    def set_speed(self, k):
        self.owed = 0
        if k == 0:
            self.paused = not self.paused
        else:
            self.speed, self.paused = k - 1, False

    def home(self):
        self.watch, self.zoom = 0, 1.0
        self.clamp_camera()

    def step(self):
        self.paused = self.step_once = True

    def challenge(self, mode):
        s = self.hive.world
        self.hive.set_challenge(mode)
        self.frame = Frame.capture(s, False)
        self.say(w.CHALLENGES[mode] + " selected")

    def handle(self, e):
        if e.type == pygame.QUIT:
            self.running = False
            return
        if self.clip:
            if e.type == pygame.MOUSEBUTTONDOWN or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_SPACE)):
                self.end_clip()
            return
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_SPACE:
                self.set_speed(0)
            elif e.key == pygame.K_n:
                self.step()
            elif e.key in (pygame.K_ESCAPE, pygame.K_HOME):
                self.select_tool(0)
                self.home()
            elif pygame.K_1 <= e.key <= pygame.K_9:
                self.select_tool(e.key - pygame.K_1)
            elif e.key == pygame.K_TAB:
                self.overlay = (self.overlay + 1) % len(OVERLAYS)
            elif e.key == pygame.K_i:
                self.overlay = 0 if self.overlay == IMPACT else IMPACT
            elif e.key == pygame.K_k:
                self.overlay, self.strain = CALLS, (self.strain + 1) % (1 + w.STRAINS) if self.overlay == CALLS else self.strain
            elif e.key == pygame.K_c:
                self.challenge((int(self.hive.world.challenge[0]) + 1) % len(w.CHALLENGES))
            elif e.key in (pygame.K_PERIOD, pygame.K_COMMA):
                step = 1 if e.key == pygame.K_PERIOD else -1
                self.set_speed(max(1, min(len(SPEEDS), self.speed + 1 + step)))
            elif e.key == pygame.K_d:
                w.toggle_drought(self.hive.world)
            elif e.key == pygame.K_l:
                self.hive.set_learning(not self.hive.learning)
            elif e.key == pygame.K_o:
                self.hive.set_overmind(not self.hive.overmind_on)
            elif e.key == pygame.K_F5:
                self.save()
            elif self.tool in self.radii and e.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                self.resize_brush(1 if e.key == pygame.K_RIGHTBRACKET else -1)
        elif e.type == pygame.MOUSEWHEEL:
            mouse = pygame.mouse.get_pos()
            if self.on_map(mouse):
                before = self.tile_at(mouse)
                self.zoom = max(1.0, min(8.0, self.zoom * 1.2 ** e.y))
                after = self.tile_at(mouse)
                self.cam[0] += before[0] - after[0]
                self.cam[1] += before[1] - after[1]
                if self.watch:
                    self.center(*self.location(self.watch))
                self.clamp_camera()
            else:
                self.scroll -= e.y * 42
        elif e.type == pygame.MOUSEMOTION and (e.buttons[1] or e.buttons[2]):
            self.watch = 0
            self.cam[0] -= e.rel[1] / self.scale
            self.cam[1] -= e.rel[0] / self.scale
            self.clamp_camera()
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            self.painting = False
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            if self.mini.collidepoint(e.pos):
                self.watch = 0
                ws = self.world_size
                self.center((e.pos[1] - self.mini.y) * ws / self.mini.h,
                            (e.pos[0] - self.mini.x) * ws / self.mini.w)
                return
            for rect, action in self.buttons:
                if rect.collidepoint(e.pos):
                    action()
                    return
            if self.on_map(e.pos):
                self.painting = self.tool in self.radii and self.tool != 7
                self.use_tool_once(*map(int, self.tile_at(e.pos)))

    def resize_brush(self, delta):
        self.radii[self.tool] = max(0, min(10, self.radii[self.tool] + delta))

    def use_tool_once(self, y, x):
        s, k = self.hive.world, self.tool
        if k == 0:
            self.watch = int(s.occ[y, x])
            if self.watch:
                self.last_action = ""
                self.zoom = max(3.5, self.zoom)
                self.center(y, x)
            return
        if k in (5, 6):
            if not w.place_wild_critter(s, w.GRAZER if k == 5 else w.STALKER, y, x):
                self.say("Choose an empty land tile")
        elif k == 7:
            self.hive.smite(y, x, self.radii[k])
            self.observe_events(s.events[1:1 + s.events[0, 0]].tolist())
        elif k == 8:
            if not w.seed_drone(s, y, x):
                self.say("A drone needs open land and a free drone slot")
        elif 9 <= k <= 11:
            r = self.radii[k]
            ws = self.world_size
            yy, xx = np.ogrid[:ws, :ws]
            s.pher[k - 9, (yy - y)**2 + (xx - x)**2 <= r*r] = 1
        elif k == 12:
            if w.found_colony_at(s, y, x):
                s.clock[w.COLONIES_ON] = 1
            else:
                self.say(f"A human camp needs open land away from the Overmind (max {w.MAX_COLONIES})")
        else:
            w.paint(s, y, x, self.radii[k], k - 1)
        self.frame = Frame.capture(s, False)

    def drag_tool(self):
        mouse = pygame.mouse.get_pos()
        if self.painting and pygame.mouse.get_pressed()[0] and self.on_map(mouse) and not self.mini.collidepoint(mouse):
            self.use_tool_once(*map(int, self.tile_at(mouse)))

    # --- camera --------------------------------------------------------------

    @property
    def world_size(self):
        return int(self.hive.world.terrain.shape[0])

    @property
    def map_size(self):
        return max(100, min(self.screen.get_width() - PANEL, self.screen.get_height()))

    @property
    def scale(self):
        return self.map_size / self.world_size * self.zoom

    def on_map(self, p):
        return 0 <= p[0] < self.map_size and 0 <= p[1] < self.map_size

    def tile_at(self, p):
        ws = self.world_size
        half = ws / self.zoom / 2
        y = self.cam[0] - half + p[1] / self.scale
        x = self.cam[1] - half + p[0] / self.scale
        return max(0, min(ws - 1e-6, y)), max(0, min(ws - 1e-6, x))

    def clamp_camera(self):
        ws = self.world_size
        half = ws / self.zoom / 2
        self.cam = [max(half, min(ws - half, c)) for c in self.cam]

    # --- drawing ---------------------------------------------------------------

    def sprite(self, name, px):
        if (name, px) not in self.sprites:
            if len(self.sprites) > 120:
                self.sprites.clear()
            color, rows = DETAILS[name] if name in DETAILS else SPRITES[name]
            art = pygame.Surface((8, 8), pygame.SRCALPHA)
            for y, row in enumerate(rows):
                for x, c in enumerate(row):
                    if c != ".":
                        art.set_at((x + 1, y + 1), color if c == "#" else GOLD)
            if name not in DETAILS and px >= 8:
                shadow = pygame.mask.from_surface(art).to_surface(setcolor=(13, 15, 29), unsetcolor=(0, 0, 0, 0))
                outlined = pygame.Surface((8, 8), pygame.SRCALPHA)
                for offset in ((0, 1), (1, 0), (-1, 0), (0, -1)):
                    outlined.blit(shadow, offset)
                outlined.blit(art, (0, 0))
                art = outlined
            elif name not in DETAILS:
                art = art.subsurface((1, 1, 6, 6))
            self.sprites[name, px] = pygame.transform.scale(art, (px, px))
        return self.sprites[name, px]

    def draw(self):
        s = self.hive.world
        self.screen.fill(PANEL_BG)
        if self.clip:
            index = min(int(self.playhead), len(self.clip.frames) - 1)
            frame = self.clip.frames[index]
            events = [(f.tick, event) for f in self.clip.frames[:index + 1] for event in f.events]
        else:
            frame, events = self.frame, self.effects
        self.ground = frame.ground.copy()
        ws = self.world_size
        cer_r = int(w._cerebrate_radius(ws))
        creep_r = int(w._creep_radius(ws))
        if not self.clip:
            rooted = np.flatnonzero(s.n_alive[1:] & ~s.n_moving[1:]) + 1
            if rooted.size:
                r = float(creep_r)
                r2 = r * r
                min_d2 = np.full((ws, ws), 1e9, dtype=np.float32)
                for node in rooted:
                    cy, cx = int(s.n_y[node]), int(s.n_x[node])
                    y_a, y_b = max(0, cy - creep_r), min(ws, cy + creep_r + 1)
                    x_a, x_b = max(0, cx - creep_r), min(ws, cx + creep_r + 1)
                    yy, xx = np.ogrid[y_a:y_b, x_a:x_b]
                    d2 = ((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.float32)
                    np.minimum(min_d2[y_a:y_b, x_a:x_b], d2, out=min_d2[y_a:y_b, x_a:x_b])
                mask = (s.terrain == w.LAND) & (min_d2 <= r2)
                if mask.any():
                    ys, xs = np.nonzero(mask)
                    dist = np.sqrt(min_d2[ys, xs])
                    u = dist / max(1.0, r)
                    # Translucent unified Zerg Creep carpet: rich core glow + readable outer territory + merged frontier rim
                    core_a = (0.18 + 0.34 * np.clip(1.0 - u, 0.0, 1.0) ** 1.8)[:, None]
                    rim_a = (0.28 * np.exp(-((dist - (r - 0.6)) / 1.1) ** 2))[:, None]
                    creep_rgb = np.array([142.0, 44.0, 182.0], dtype=np.float32)
                    rim_rgb = np.array([216.0, 112.0, 248.0], dtype=np.float32)
                    patch = self.ground[xs, ys].astype(np.float32)
                    blended = patch * (1.0 - core_a) + creep_rgb * core_a
                    blended = blended * (1.0 - rim_a) + rim_rgb * rim_a
                    self.ground[xs, ys] = np.clip(blended, 0, 255).astype(np.uint8)
            self.apply_overlay()

        size, scale = self.map_size, self.scale
        half = ws / self.zoom / 2
        top, left = self.cam[0] - half, self.cam[1] - half
        y0, x0 = int(top), int(left)
        span = min(ws, int(2 * half) + 2)
        y1, x1 = min(ws, y0 + span), min(ws, x0 + span)
        view = pygame.Rect(0, 0, size, size)
        self.screen.set_clip(view)

        surface = pygame.surfarray.make_surface(self.ground[x0:x1, y0:y1])
        surface = pygame.transform.scale(surface, (round((x1 - x0) * scale), round((y1 - y0) * scale)))
        self.screen.blit(surface, (round((x0 - left) * scale), round((y0 - top) * scale)))

        def put(ys, xs, name):
            size_up = BIG.get(name, 1)
            px = max(3, round(scale * size_up))
            art = self.sprite(name, px)
            shift = (size_up - 1) / 2
            sx, sy = np.rint((xs - left - shift) * scale), np.rint((ys - top - shift) * scale)
            show = (sx > -px) & (sx < size) & (sy > -px) & (sy < size)
            self.screen.blits([(art, p) for p in zip(sx[show].tolist(), sy[show].tolist())], False)

        for ny, nx in [s.core, *zip(*frame.bodies["outpost"])]:
            is_core = (ny, nx) == tuple(s.core)
            reach = (2 * w.DROP_RADIUS + 1) * scale
            pygame.draw.rect(self.screen, HIVE if is_core else MINT,
                             ((nx - w.DROP_RADIUS - left) * scale, (ny - w.DROP_RADIUS - top) * scale, reach, reach),
                             1, border_radius=int(scale))
            if is_core and s.n_hp[0] < w.CORE_HP - 0.05:
                cx_px = round((nx + 0.5 - left) * scale)
                cy_px = round((ny + 0.5 - top) * scale)
                pulse = 1.6 + 0.4 * float(np.sin(frame.tick * 0.25))
                pygame.draw.circle(self.screen, STALKER, (cx_px, cy_px), max(6, round(pulse * scale)), 2)
            if not is_core and self.hive.cerebrates_on and self.hive.overmind_on:
                cx_px = round((nx + 0.5 - left) * scale)
                cy_px = round((ny + 0.5 - top) * scale)
                pygame.draw.circle(self.screen, MINT, (cx_px, cy_px), max(6, round(cer_r * scale)), 1)
        if not self.clip:
            for node in np.flatnonzero(s.n_alive[1:] & s.n_moving[1:]) + 1:
                ny, nx = float(s.n_y[node]), float(s.n_x[node])
                py, px = float(s.n_pull[node, 0]), float(s.n_pull[node, 1])
                mag = float(np.hypot(py, px))
                if mag >= w.CEREBRATE_DEADZONE:
                    cx_px, cy_px = round((nx + 0.5 - left) * scale), round((ny + 0.5 - top) * scale)
                    tx_px = round((nx + 0.5 + px / mag * 6.0 - left) * scale)
                    ty_px = round((ny + 0.5 + py / mag * 6.0 - top) * scale)
                    pygame.draw.circle(self.screen, GOLD, (cx_px, cy_px), max(5, round(1.8 * scale)), 2)
                    pygame.draw.line(self.screen, GOLD, (cx_px, cy_px), (tx_px, ty_px), 2)
        put(s.core[:1], s.core[1:], "overmind")
        if scale >= 13 and (self.clip or self.overlay == 0):
            tiles = frame.details[y0:y1, x0:x1]
            for key in DETAILS:
                ys, xs = np.nonzero(tiles == key)
                put(ys + y0, xs + x0, key)
        for name, (ys, xs) in frame.bodies.items():
            put(ys, xs, name)

        def point(y, x):
            return round((x + 0.5 - left) * scale), round((y + 0.5 - top) * scale)

        if self.overlay == IMPACT and not self.clip:
            self.draw_impact(point)
        elif self.overlay == CALLS and not self.clip:
            self.draw_calls(point)

        for tick, event in events:
            kind, actor, target, y, x, ty, tx, killed = event
            age = frame.tick - tick
            if age > (7 if killed else 3):
                continue
            color = EVENT_COLORS[kind]
            end = point(ty, tx)
            r = max(3, round(scale * (0.45 + 0.09 * age)))
            if actor and age < 2:
                pygame.draw.line(self.screen, color, point(y, x), end, max(1, int(scale * 0.13)))
            if killed:
                a, b = end
                for d in (-1, 1):
                    pygame.draw.line(self.screen, color, (a - r, b - d*r), (a + r, b + d*r), 2)
            elif kind in (w.HATCH, w.FOUNDED) or age <= 1:
                pygame.draw.circle(self.screen, color, end, r, 1 if scale < 12 else 2)

        mouse = pygame.mouse.get_pos()
        if self.clip:
            trail = [point(*p) for p in self.path[:index + 1] if p is not None]
            if len(trail) > 1:
                pygame.draw.lines(self.screen, GOLD, False, trail, 2)
            if trail:
                pygame.draw.circle(self.screen, GOLD, trail[-1], int(scale * 0.88), 2)
            self.card(["REPLAY   /   " + self.clip.title, f"Tick {frame.tick:,}    Click or press Esc to return"],
                      14, 14, GOLD)
            pygame.draw.rect(self.screen, GOLD, (0, size - 4, size * (index + 1) / len(self.clip.frames), 4))
        elif self.watch:
            y, x = self.location(self.watch)
            pos = point(y, x)
            if self.watch > 0:
                extent = 3 * scale  # all it can feel
                box = pygame.Rect(0, 0, extent, extent)
                box.center = pos
                pygame.draw.rect(self.screen, (170, 147, 219), box, 1)
            pygame.draw.circle(self.screen, INK, pos, max(6, int(scale * 0.76)), 2)
            lines = self.inspect(y, x)
            if self.last_action:
                lines.append("Last action   " + self.last_action)
            lines.append("Click empty ground to unfollow   /   Esc for map")
            self.card(lines, 14, 14, HIVE if self.watch > 0 else GOLD)
        elif self.on_map(mouse) and not self.mini.collidepoint(mouse):
            y, x = map(int, self.tile_at(mouse))
            if self.tool in self.radii:
                r = self.radii[self.tool]
                color = TRAILS[self.tool - 9] if self.tool >= 9 else INK
                if self.tool == 7:
                    a, b = point(y, x)
                    span = (r + 0.5) * scale
                    pygame.draw.rect(self.screen, STALKER, (a - span, b - span, 2*span, 2*span), 2)
                else:
                    pygame.draw.circle(self.screen, color, point(y, x), max(3, round((r + 0.5) * scale)), 1)
            elif self.tool == 0:
                self.card(self.inspect(y, x), mouse[0] + 14, mouse[1] + 14, MINT)
        self.mini = pygame.Rect(0, 0, 0, 0)
        if self.zoom > 1.2 and not self.clip and size > 380:
            side = min(ws, size // 5)
            self.mini = pygame.Rect(size - side - 14, size - side - 14, side, side)
            overview = frame.ground.copy()
            for name, (ys, xs) in frame.bodies.items():
                overview[xs, ys] = SPRITES[name][0]
            pygame.draw.rect(self.screen, PANEL_BG, self.mini.inflate(8, 8), border_radius=4)
            self.screen.blit(pygame.transform.scale(pygame.surfarray.make_surface(overview), self.mini.size), self.mini)
            pygame.draw.rect(self.screen, INK, (self.mini.x + left * side / ws, self.mini.y + top * side / ws,
                                                side / self.zoom, side / self.zoom), 1)
        if time.perf_counter() < self.message_until and not self.clip:
            self.card([self.message], 12, size - (166 if self.overlay == IMPACT else 54), GOLD)
        self.screen.set_clip(None)
        self.draw_panel(size + 16)

    def apply_overlay(self):
        g = self.ground
        if self.overlay == 1:
            p = np.clip(self.hive.world.pher.transpose(2, 1, 0), 0, 1)
            g[:] = np.minimum(255, g * 0.35 + 255 * np.sqrt(p) * 0.8).astype(np.uint8)
        elif self.overlay == CALLS:
            ws = self.world_size
            if self.hive.kits_live:
                # Starter-Kit drones hear no moods: glow where a Cerebrate rallies workers (mint) and fighters (pink).
                rally = self.hive.kit_rally_field(role=self.kit_role())
                pull = np.stack((np.hypot(rally[..., 0], rally[..., 1]), np.hypot(rally[..., 2], rally[..., 3])))
                glow = np.einsum("kyx,kc->xyc", pull, np.array((MINT, FIGHTER), np.float32))
                side = ws // pull.shape[-1]
                glow = glow.repeat(side, 0).repeat(side, 1)
                g[:] = np.minimum(255, g * 0.35 + glow * 0.6).astype(np.uint8)
                return
            mood = F.interpolate(self.hive.tactical_moods[:, :3], size=(ws, ws), mode="bilinear", align_corners=False)
            rgb = np.clip((mood[0].permute(2, 1, 0).cpu().numpy() + 1) / 2, 0, 1)
            g[:] = (g * 0.35 + rgb * 255 * 0.6).astype(np.uint8)
        elif self.overlay == 3:
            fresh = self.hive.known[-1].cpu().numpy().T[:, :, None]
            known = self.hive.known.cpu().numpy()
            # Show remembered food, elevation, and obstacles, never unseen current terrain.
            food, blocked, elev = known[1].T, known[0].T, known[w.ELEVATION_CHANNEL].T
            memory = np.stack([58 - 34*blocked + 45*elev, 60 + 95*food + 35*elev, 56 + 60*blocked + 30*elev], axis=2)
            g[:] = (np.clip(memory, 0, 255) * (0.18 + 0.82 * fresh)).astype(np.uint8)
        elif self.overlay == BROOD:
            # Where the Overmind would lay each kind right now, brightest at its favourite spot.
            ws = self.world_size
            wish = self.hive.wishes
            wish = (wish / wish.amax((1, 2), keepdim=True).clamp_min(1e-6)).cpu().numpy()
            glow = np.einsum("kyx,kc->xyc", wish**1.5, BROOD_COLORS)
            glow = glow.repeat(ws // len(wish[0]), 0).repeat(ws // len(wish[0]), 1)
            g[:] = np.minimum(255, g * 0.35 + glow * 0.7).astype(np.uint8)
        elif self.overlay == IMPACT:
            g[:] = (g * 0.55).astype(np.uint8)

    def kit_role(self):
        """The brood role whose rally field is shown: None for all, 0 (which has none) for the Core brood."""
        return None if self.strain == 0 else self.strain - 1

    def draw_kit_calls(self, point):
        """Starter-Kit mode: the local rally field every grown Cerebrate broadcasts to its own brood."""
        hive, s, k = self.hive, self.hive.world, self.strain
        rally = hive.kit_rally_field(role=self.kit_role())
        fside, stride = self.world_size / len(rally), 1 if self.zoom >= 1.8 else 2
        for c, color in ((0, MINT), (2, FIGHTER)):
            for fy in range(0, len(rally), stride):
                for fx in range(0, len(rally), stride):
                    dy, dx = map(float, rally[fy, fx, c:c + 2])
                    length = float(np.hypot(dy, dx))
                    if length < 0.12:
                        continue
                    reach = fside * min(1.0, length) * 0.85 / length
                    y, x = (fy + 0.5) * fside - 0.5, (fx + 0.5) * fside - 0.5
                    a, b = point(y + dy * reach, x + dx * reach)
                    pygame.draw.line(self.screen, color, point(y, x), (a, b), 1)
                    pygame.draw.circle(self.screen, color, (a, b), 2)
        # The Cerebrates' own voices: a line from each drone to where it is sent. Filled for fight, hollow for hold back.
        for i in np.flatnonzero(s.u_alive & (s.u_owner > 0) & (hive.unit_order[0] != NO_ORDER).any(1)):
            if self.kit_role() in (None, int(s.n_role[s.u_owner[i]])):
                y, x, stance = map(float, hive.unit_order[0, i])
                color, here = FIGHTER if s.u_kind[i] == w.FIGHTER else MINT, point(s.u_y[i], s.u_x[i])
                if y >= 0:
                    pygame.draw.line(self.screen, color, here, point(y, x), 2)
                if stance:
                    pygame.draw.circle(self.screen, color, here, 6, 0 if stance == 1 else 2)
        kits, rallies = int(hive.node_kit_active[0].sum()), int((hive.node_has_rally[0] & s.n_alive).sum())
        who = ("All broods together", *w.BROOD_LABELS)[k]
        self.card(["STARTER-KITS" if hive.overmind_on else "OVERMIND MUTED", f"{who}    /    K for next brood",
                   f"{kits} node kit{'s' if kits != 1 else ''} active    {rallies} Cerebrate rall{'ies' if rallies != 1 else 'y'}",
                   "Mint   worker rally      Pink   fighter rally"], 12, self.map_size - 118, MINT)

    def draw_calls(self, point):
        """Where the Overmind is pulling its drones from every region."""
        ws = self.world_size
        s, k = self.hive.world, self.strain
        for i in np.flatnonzero(s.u_alive & ((k == 0) | (s.u_strain == k - 1))):
            color = FERAL_COLOR if s.u_owner[i] < 0 else MORPH_COLORS[s.u_kind[i] * w.STRAINS + s.u_strain[i]]
            pygame.draw.circle(self.screen, color, point(s.u_y[i], s.u_x[i]), max(3, round(self.scale * 0.6)), 1)
        if self.hive.kits_live:
            self.draw_kit_calls(point)
            return
        calls = self.hive.moods[0, 3:].cpu().numpy()
        n = calls.shape[-1]
        side = ws / n
        calls = calls.reshape(-1, 2, n, n)
        empty, fighter = calls[1:1 + w.STRAINS], calls[1 + w.STRAINS:1 + 2 * w.STRAINS]
        shown = (empty.mean(0), calls[0], fighter.mean(0)) if k == 0 else (empty[k - 1], calls[0], fighter[k - 1])
        w_col = INK if k == 0 else STRAINS[k - 1]
        f_col = FIGHTER if k == 0 else FIGHTER_BROODS[k - 1]
        for (dys, dxs), color in zip(shown, (w_col, GOLD, f_col)):
            for (ry, rx), length in np.ndenumerate(np.hypot(dys, dxs)):
                if length < 0.08:
                    continue
                dy, dx = float(dys[ry, rx] / length), float(dxs[ry, rx] / length)
                reach = side * min(1.0, length) * 0.9
                y, x = (ry + 0.5) * side - 0.5, (rx + 0.5) * side - 0.5
                a, b = point(y + dy * reach, x + dx * reach)
                pygame.draw.line(self.screen, color, point(y, x), (a, b), 2)
                pygame.draw.polygon(self.screen, color, [(a + 5*dx, b + 5*dy), (a - 3*dy, b + 3*dx), (a + 3*dy, b - 3*dx)])
        # Inside grown Cerebrate auras, draw fine local tactical vectors (4x4 cells).
        if self.hive.overmind_on and self.hive.cerebrates_on and self.hive.aura[0].any():
            fcalls = self.hive.tactical_moods[0, 3:].cpu().numpy()
            fn = fcalls.shape[-1]
            fside = ws / fn
            fcalls = fcalls.reshape(-1, 2, fn, fn)
            fempty, ffighter = fcalls[1:1 + w.STRAINS], fcalls[1 + w.STRAINS:1 + 2 * w.STRAINS]
            fshown = (fempty.mean(0), fcalls[0], ffighter.mean(0)) if k == 0 else (fempty[k - 1], fcalls[0], ffighter[k - 1])
            aura0 = self.hive.aura[0, 0].cpu().numpy()
            stride = 1 if self.zoom >= 1.8 else 2
            for (dys, dxs), color in zip(fshown, (MINT, GOLD, FIGHTER)):
                for fy in range(0, fn, stride):
                    for fx in range(0, fn, stride):
                        if aura0[fy, fx] < 0.25:
                            continue
                        length = float(np.hypot(dys[fy, fx], dxs[fy, fx]))
                        if length < 0.12:
                            continue
                        dy, dx = float(dys[fy, fx] / length), float(dxs[fy, fx] / length)
                        reach = fside * min(1.0, length) * 0.85
                        y, x = (fy + 0.5) * fside - 0.5, (fx + 0.5) * fside - 0.5
                        a, b = point(y + dy * reach, x + dx * reach)
                        pygame.draw.line(self.screen, color, point(y, x), (a, b), 1)
                        pygame.draw.circle(self.screen, color, (a, b), 2)
        heading = "THE OVERMIND & CEREBRATES" if (self.hive.overmind_on and self.hive.cerebrates_on) else (
            "THE OVERMIND CALLS" if self.hive.overmind_on else "OVERMIND MUTED")
        who = ("All broods together", *w.BROOD_LABELS)[k]
        w_label = ("White   empty workers", *(f"{label} workers" for label in w.BROOD_LABELS))[k]
        f_label = ("Pink   fighters", *(f"{label} fighters" for label in w.BROOD_LABELS))[k]
        self.card([heading, f"{who}    /    K for next brood", w_label, f"Gold   loaded workers      {f_label}"],
                  12, self.map_size - 118, MINT)

    def draw_impact(self, point):
        """Show probability changes with identical inputs, without sampling an action."""
        s = self.hive.world
        alive, live, quiet = self.hive.compare_actions()
        self.comparison = dict(zip(alive, zip(live, quiet)))
        delta = live - quiet
        shifts = np.abs(delta).sum(1) / 2
        changed = live.argmax(1) != quiet.argmax(1)
        for i, action, shift, flip in zip(alive, delta.argmax(1), shifts, changed):
            if shift < 0.001 and not flip:
                continue
            x, y = point(s.u_y[i], s.u_x[i])
            radius = max(5, round(self.scale * 0.55)) + int(min(10, shift * 80))
            color = GOLD if flip else MINT
            pygame.draw.circle(self.screen, color, (x, y), radius, 2 if flip else 1)
            if w.UP <= action <= w.RIGHT:
                dx, dy = ((0, -1), (0, 1), (-1, 0), (1, 0))[action - 1]
                a, b = x + radius * dx, y + radius * dy
                pygame.draw.polygon(self.screen, color, [(a + 6*dx, b + 6*dy),
                                    (a - 3*dy, b + 3*dx), (a + 3*dy, b - 3*dx)])
        mean = shifts.mean() if len(alive) else 0.0
        heading = "OVERMIND   /   " + ("LIVE" if self.hive.overmind_on else "MUTED")
        self.card([heading, f"Gold   {changed.sum()} of {len(alive)} changed top action",
                   f"Mean probability shift   {mean:.2%}", "Arrow   Movement gained the most"],
                  12, self.map_size - 118, MINT)

    def inspect(self, y, x):
        s = self.hive.world
        o = int(s.occ[y, x])
        if o > 0:
            i = o - 1
            tr = s.u_traits[i]
            max_hp = w.trait_hp(s.u_kind[i], tr[w.T_SHELL], tr[w.T_HAUL])
            cap = w.trait_cargo(s.u_kind[i], tr[w.T_HAUL])
            act, signal = self.hive.explain(i)
            wants = sorted(zip(act, w.ACTION_NAMES), reverse=True)[:3]
            remaining = s.u_max_age[i] - s.u_age[i]
            owner = int(s.u_owner[i])
            if owner < 0:
                brood_tag = "FERAL (Cerebrate lost)"
            elif owner == 0:
                brood_tag = "Core Brood"
            else:
                brood_tag = f"{w.BROOD_LABELS[s.u_strain[i]]} (Cerebrate #{owner})"
            lines = [
                f"{w.BROOD_NAMES[s.u_kind[i]].title()} {o}   /   {brood_tag}",
                f"Age {s.u_age[i]:,} / {s.u_max_age[i]:,}    {remaining:,} tick{'s' if remaining != 1 else ''} left",
                f"Energy {s.u_energy[i]:.2f}    Health {s.u_hp[i] / max_hp:.0%}"
                + (f"    Carrying {s.u_cargo[i]:.2f}/{cap:.1f}" if s.u_kind[i] == w.WORKER else ""),
                f"Genome   Bite {tr[0]:.2f}   Shell {tr[1]:.2f}   {'Size' if s.u_kind[i] == w.FIGHTER else 'Haul'} {tr[2]:.2f}   Sight {tr[3]:.2f}",
                "Intent    " + "    ".join(f"{n} {p:.0%}" for p, n in wants),
                "Signal    " + "    ".join(f"{n} {p:.0%}" for p, n in zip(signal, ("quiet", "R", "G", "B"))),
            ]
            if self.overlay == IMPACT and i in self.comparison:
                live, quiet = self.comparison[i]
                k = int((live - quiet).argmax())
                lines.append(f"Muted   {w.ACTION_NAMES[quiet.argmax()]}    /    Live   {w.ACTION_NAMES[live.argmax()]}")
                lines.append(f"{w.ACTION_NAMES[k].title()}    {quiet[k]:.1%} to {live[k]:.1%}")
            return lines
        if o < 0:
            j = -o - 1
            ck = int(s.c_kind[j])
            name = w.CRITTER_NAMES[ck]
            if ck == w.CAMP:
                c = int(s.c_home[j])
                if 0 <= c < w.MAX_COLONIES and s.colonies[c, w.C_ALIVE] > 0:
                    store = s.colonies[c, w.C_STORE]
                    alarm = int(s.colonies[c, w.C_ALARM])
                    genes = s.colonies[c, w.C_GENE:w.C_GENE + w.H_TRAITS]
                    gen = int(s.colonies[c, w.C_GEN])
                    age = int(s.colonies[c, w.C_AGE])
                    max_hp = w._camp_max_hp(float(genes[w.H_FORTIFY]))
                    label = w.human_archetype(genes)
                    return [
                        f"{name} {c + 1}   /   Gen {gen}  ({label})",
                        f"Health {s.c_hp[j]:.1f}/{max_hp:.0f}    Stockpile {store:.1f}    Age {age:,}t",
                        f"Genes   Mil {genes[0]:.2f}  Fort {genes[1]:.2f}  Noc {genes[2]:.2f}  High {genes[3]:.2f}  Agi {genes[4]:.2f}",
                        f"Status   {'ALARM (' + str(alarm) + 't)' if alarm > 0 else 'Quiet'}",
                    ]
                return [
                    f"{name} {c + 1}",
                    f"Health {s.c_hp[j]:.1f}/{w.CRITTER_HP[w.CAMP]:.0f}",
                ]
            if ck in (w.SETTLER, w.SOLDIER, w.TANK):
                c = int(s.c_home[j])
                camp_ok = 0 <= c < w.MAX_COLONIES and s.colonies[c, w.C_ALIVE] > 0
                if camp_ok:
                    genes = s.colonies[c, w.C_GENE:w.C_GENE + w.H_TRAITS]
                    cargo = w._camp_settler_cargo(float(genes[w.H_AGILITY]))
                    raid_store = w._camp_raid_store(float(genes[w.H_MILITANCY]))
                    max_hp = (w._camp_tank_hp(float(genes[w.H_FORTIFY])) if ck == w.TANK
                              else w._camp_soldier_hp(float(genes[w.H_FORTIFY])) if ck == w.SOLDIER
                              else w.CRITTER_HP[ck])
                    label = w.human_archetype(genes)
                else:
                    cargo, raid_store, max_hp, label = w.SETTLER_CARGO, w.COLONY_RAID_STORE, w.CRITTER_HP[ck], "Orphan"
                role = (f"Carrying {s.c_energy[j]:.2f}/{cargo:.2f}" if ck == w.SETTLER
                        else ("Heavy Crusade" if camp_ok and s.colonies[c, w.C_RAID] > 0 else "Garrison") if ck == w.TANK
                        else ("Crusading" if camp_ok and s.colonies[c, w.C_RAID] > 0
                              else "Raiding" if camp_ok and s.c_bold[j] > 0.62 and s.colonies[c, w.C_STORE] >= raid_store
                              else "Alarm" if camp_ok and s.colonies[c, w.C_ALARM] > 0 else "Patrol"))
                extra = f"    Armor {w.TANK_ARMOR:.2f}" if ck == w.TANK else ""
                return [
                    f"{name} {-o}   /   Camp {c + 1}  ({label})",
                    f"Health {s.c_hp[j]:.2f}/{max_hp:.1f}{extra}    {role}",
                ]
            return [
                f"{name} {-o}",
                f"Energy {s.c_energy[j]:.2f}    Health {s.c_hp[j]:.2f}",
                f"Speed {s.c_speed[j]:.2f}    Sight {s.c_vision[j]:.1f}    Boldness {s.c_bold[j]:.2f}",
            ]
        if s.egg[y, x]:
            e = s.egg[y, x] - 1
            return [w.BROOD_NAMES[s.e_kind[e]].title() + " egg", f"Hatches in about {max(0, s.e_left[e]):.0f} ticks"]
        if (y, x) == tuple(s.core):
            return ["The Overmind",
                    f"Core HP {s.n_hp[0]:.1f}/{w.CORE_HP:.0f} ({s.n_hp[0] / w.CORE_HP:.0%})    Eggs {s.e_alive.sum()}",
                    f"Food stored {s.store[0]:.1f}    Brood reserve {s.reserve[0]:.1f}    Inflow {s.n_inflow[0]:.1f}",
                    *self.kit_status(0)]
        for n in np.flatnonzero(s.n_alive[1:]) + 1:
            if s.n_y[n] == y and s.n_x[n] == x:
                role = int(s.n_role[n])
                banner = w.BROOD_LABELS[role] if 0 <= role < w.STRAINS else "Brood"
                brood_pop = int(np.count_nonzero(s.u_alive & (s.u_owner == n)))
                crawling = bool(s.n_moving[n])
                upkeep = w.CEREBRATE_MOVE_UPKEEP if crawling else w.OUTPOST_UPKEEP
                return [
                    f"Cerebrate #{n}   /   {banner}",
                    f"Brood {brood_pop} drones    Health {s.n_hp[n] / w.OUTPOST_HP:.0%}    Age {s.n_age[n]:,}t",
                    f"{'Crawling' if crawling else 'Rooted'} ({upkeep:.3f}/t)    Aura/Creep {int(w._cerebrate_radius(self.world_size))}t    "
                    f"{'Active' if self.hive.cerebrates_on else 'Muted'}",
                    f"Recent deposits {s.n_inflow[n]:.1f}",
                    *self.kit_status(n),
                ]
        if self.overlay == 0 and s.terrain[y, x] == w.LAND:
            e = float(s.elevation[y, x])
            zone = "High ground (+sight/+dmg)" if e >= w.ELEVATION_HIGH else "Lowland (lush)" if e < 0.35 else "Midland"
            lines = [f"{zone}   {e:.0%}", f"Plants {s.food[y,x]:.2f}    Meat {s.meat[y,x]:.2f}"]
            if w.pressure(s) > 0:
                rain, storm = s.weather[:, y, x]
                lines.append(f"Rain {rain:.0%}    Storm {storm:.0%}")
            return lines
        if self.overlay == 1:
            return ["Pheromones", "    ".join(f"{c} {v:.0%}" for c, v in zip("RGB", s.pher[:, y, x]))]
        return []

    def kit_status(self, n):
        """One line about a node's Starter-Kit, or none while the template drones act."""
        hive = self.hive
        if not hive.kits_live:
            return []
        if not hive.node_kit_active[0, n]:
            return ["Starter-Kit pending"]
        age = int(hive.world.clock[w.TICK] - hive.node_last_review[0, n])
        grade = f"    Last grade {hive.node_grade_raw[0, n, 0]:+.2f}" if hive.node_grade_raw[0, n, 7] > 0.5 else ""
        rally = "    Rallying" if hive.node_has_rally[0, n] else ""
        return [f"Starter-Kit {age:,}t old    Reviews {int(hive.node_reviews[0, n])}{grade}{rally}"]

    def card(self, lines, px, py, accent):
        if not lines:
            return
        art = [(self.title if k == 0 else self.small).render(line, True, accent if k == 0 else INK)
               for k, line in enumerate(lines)]
        width, height = max(a.get_width() for a in art) + 26, 20 * len(art) + 22
        px = max(0, min(px, self.map_size - width - 6))
        py = max(0, min(py, self.map_size - height - 6))
        pygame.draw.rect(self.screen, PANEL_BG, (px, py, width, height), border_radius=7)
        pygame.draw.rect(self.screen, accent, (px, py + 8, 3, height - 16), border_radius=2)
        for k, a in enumerate(art):
            self.screen.blit(a, (px + 13, py + 7 + 20*k + (4 if k else 0)))

    def text(self, text, at, font=None, color=INK):
        art = (font or self.font).render(text, True, color)
        self.screen.blit(art, at)
        return art.get_width()

    def button_row(self, x, y, labels, chosen, action, per_row=4):
        gap, width = 6, PANEL - 32
        bw = (width - gap * (per_row - 1)) // per_row
        for k, label in enumerate(labels):
            rect = pygame.Rect(x + (k % per_row) * (bw + gap), y + (k // per_row) * 32, bw, 27)
            pygame.draw.rect(self.screen, BUTTON_ON if chosen(k) else FAINT if rect.collidepoint(pygame.mouse.get_pos()) else BUTTON, rect, border_radius=5)
            art = self.small.render(label, True, INK)
            self.screen.blit(art, art.get_rect(center=rect.center))
            self.buttons.append((rect, lambda k=k: action(k)))
        return y + ((len(labels) - 1) // per_row + 1) * 32

    def draw_panel(self, x):
        hive, s = self.hive, self.hive.world
        self.buttons = []
        tick, width = self.frame.tick, PANEL - 32
        self.scroll = min(max(0, self.scroll), max(0, self.panel_height - self.screen.get_height()))
        y = 12 - self.scroll
        year, part = tick // w.YEAR + 1, (tick % w.YEAR) / w.YEAR
        season = ("Spring", "Summer", "Autumn", "Winter")[int(part * 4)]
        dpart = (tick % w.DAY_LENGTH) / w.DAY_LENGTH
        tod = "Day" if dpart < 0.45 else "Dusk" if dpart < 0.55 else "Night" if dpart < 0.92 else "Dawn"
        drought = tick < s.clock[w.DROUGHT_UNTIL]
        self.text(f"{season} · {tod}   /   Y{year}", (x, y), self.big)
        status = "REPLAY" if self.clip else "PAUSED" if self.paused else f"{self.tps:.0f} ticks/s"
        self.text(status, (x + width - self.small.size(status)[0], y + 12), self.small, MINT)
        detail = f"Drought   {s.clock[w.DROUGHT_UNTIL] - tick} ticks left" if drought else f"Plant growth   {w.growth_factor(s):.2f}x"
        self.text(f"Tick {tick:,}     {detail}", (x, y + 36), self.small, GOLD if drought else DIM)
        y += 61
        groups = (("Drones", "worker", HIVE), ("Grazers", "grazer", GRAZER), ("Stalkers", "stalker", STALKER),
                  ("Herds", "behemoth", BEHEMOTH))
        for k, ((name, art, color), count) in enumerate(zip(groups, (*self.census(), sum(len(self.frame.bodies[b][0]) for b in ("calf", "behemoth"))))):
            cx = x + k * width // 4
            self.screen.blit(self.sprite(art, 19), (cx, y + 9))
            self.text(str(count), (cx + 23, y), self.big, color)
            self.text(name, (cx + 24, y + 31), self.small, DIM)
        y += 56
        chart = max(50, min(95, self.screen.get_height() - 830))
        self.draw_graph(pygame.Rect(x, y, width, chart))
        y += chart + 6
        c = s.counters
        tanks = len(self.frame.bodies["tank"][0])
        humans = len(self.frame.bodies["settler"][0]) + len(self.frame.bodies["soldier"][0]) + tanks
        camps = len(self.frame.bodies["camp"][0])
        self.text(f"Hatched {c[w.HATCHED]:,}    Starved {c[w.STARVED]:,}    Hunted {c[w.HUNTED]:,}", (x, y), self.small, DIM)
        t_kill = f"  {c[w.KILLED_TANKS]:,}T" if c[w.KILLED_TANKS] else ""
        self.text(f"Kills  {c[w.KILLED_GRAZERS]:,}g  {c[w.KILLED_STALKERS]:,}s  "
                  f"{c[w.KILLED_BEHEMOTHS]:,}b  {c[w.KILLED_SETTLERS] + c[w.KILLED_SOLDIERS]:,}h{t_kill}  {c[w.CAMPS_SACKED]:,} camps",
                  (x, y + 18), self.small, DIM)
        if camps or humans:
            top_gen = int(max((s.colonies[k, w.C_GEN] for k in range(w.MAX_COLONIES) if s.colonies[k, w.C_ALIVE] > 0), default=0))
            crusades = sum(1 for k in range(w.MAX_COLONIES)
                           if s.colonies[k, w.C_ALIVE] > 0 and s.colonies[k, w.C_RAID] > 0)
            gen_txt = f"   Gen {top_gen}" if camps else ""
            tank_txt = f" ({tanks}T)" if tanks else ""
            raid_txt = f"   {crusades} crusade{'s' if crusades != 1 else ''}" if crusades else ""
            self.text(f"Humans   {camps} camps   {humans} alive{tank_txt}{raid_txt}{gen_txt}", (x, y + 36), self.small,
                      TANK_COLOR if tanks else STALKER if crusades else HUMAN_CAMP)
            y += 60
        else:
            y += 44
        if s.n_hp[0] < w.CORE_HP - 0.05:
            self.text(f"CORE UNDER SIEGE   {s.n_hp[0]:.1f}/{w.CORE_HP:.0f} HP ({s.n_hp[0] / w.CORE_HP:.0%})",
                      (x, y), self.small, STALKER)
            y += 20
        y = self.draw_brood(x, y, width)
        y = self.button_row(x, y, ["Play" if self.paused else "Pause"] + [n for n, _ in SPEEDS],
                            lambda k: self.paused if k == 0 else not self.paused and self.speed == k - 1,
                            self.set_speed, 5)
        y = self.button_row(x, y, ["Step  N", "Full map", "Save  F5"], lambda k: False,
                            lambda k: (self.step, self.home, self.save)[k](), 3)
        y += 5
        self.text("HIGHLIGHTS", (x, y), self.small, MINT)
        self.text("Click to replay", (x + width - self.small.size("Click to replay")[0], y), self.small, DIM)
        y += 22
        # Keep the target still under the mouse, even at MAX speed.
        hovering = pygame.Rect(x, y, width, 96).collidepoint(pygame.mouse.get_pos())
        if not self.shown_clips or not hovering:
            self.shown_clips = tuple(self.log.clips)
        if not self.shown_clips:
            self.text("Watching for hatchings, hunts and raids...", (x, y + 6), self.small, DIM)
        for i, clip in enumerate(self.shown_clips):
            rect = pygame.Rect(x, y + i * 24, width, 23)
            if rect.collidepoint(pygame.mouse.get_pos()) or clip is self.clip:
                pygame.draw.rect(self.screen, BUTTON, rect, border_radius=4)
            color = EVENT_COLORS[clip.event[0]]
            pygame.draw.polygon(self.screen, color, [(x+5, rect.y+7), (x+5, rect.y+16), (x+12, rect.y+11)])
            self.text(clip.title, (x + 20, rect.y + 2), self.small)
            stamp = f"{clip.tick:,}"
            self.text(stamp, (rect.right - self.small.size(stamp)[0] - 4, rect.y + 2), self.small, DIM)
            self.buttons.append((rect, lambda clip=clip: self.replay(clip)))
        y += 106
        self.text("TOOLS", (x, y), self.small, MINT)
        if self.tool in self.radii:
            self.text(f"Radius   {self.radii[self.tool]}     [  ]", (x + 73, y), self.small, DIM)
            for n, label in enumerate(("-", "+")):
                rect = pygame.Rect(x + width - 62 + n * 33, y - 2, 29, 22)
                pygame.draw.rect(self.screen, BUTTON, rect, border_radius=4)
                self.text(label, (rect.x + 10, rect.y + 1), self.small)
                self.buttons.append((rect, lambda n=n: self.resize_brush(2*n - 1)))
        else:
            tip = "Click a creature to follow" if self.tool == 0 else "Click an empty land tile"
            self.text(tip, (x + 73, y), self.small, DIM)
        y = self.button_row(x, y + 25, TOOLS, lambda k: k == self.tool, self.select_tool)
        self.text("MAP   /   TAB", (x, y + 5), self.small, MINT)
        self.text("I   Compare actions", (x + 192, y + 5), self.small, DIM)
        y = self.button_row(x, y + 27, OVERLAYS, lambda k: k == self.overlay, lambda k: setattr(self, "overlay", k), 3)
        y = self.button_row(x, y + 4, w.CHALLENGES, lambda k: k == s.challenge[0], self.challenge, 3)
        if s.challenge[0] != w.CLASSIC:
            if tick < 1600:
                label = f"Weather ramps up from tick 600 to 1,600   /   {w.pressure(s):.0%}"
            elif s.challenge[0] == w.TEMPEST:
                label = "Teal rain feeds plants   /   Amber drains energy"
            else:
                label = "Rain blooms wander   /   Dry land loses food"
            self.text(label, (x, y), self.small, GOLD if s.challenge[0] == w.TEMPEST else MINT)
            y += 21
        switches = [
            ("Drought", drought, lambda: w.toggle_drought(s)),
            ("Learning", hive.learning, lambda: hive.set_learning(not hive.learning)),
            ("Overmind", hive.overmind_on, lambda: hive.set_overmind(not hive.overmind_on)),
            ("Cerebrates", hive.cerebrates_on, lambda: hive.set_cerebrates(not hive.cerebrates_on)),
        ]
        y = self.button_row(x, y + 4, [n for n, _, _ in switches], lambda k: switches[k][1], lambda k: switches[k][2](), 4)
        y += 9
        info = hive.info
        self.text("BRAIN", (x, y), self.small, MINT)
        self.text(f"{hive.rounds:,} rounds    Reward {info['reward']:+.4f}", (x + 72, y), self.small, DIM)
        y += 22
        for label, value, full, shown in (
            ("Action entropy", info["act_entropy"], 1.0, f"{info['act_entropy']:.0%}"),
            ("Signal entropy", info["signal_entropy"], 1.0, f"{info['signal_entropy']:.0%}"),
            ("Kit strength", float(info["influence"]), 1.0, f"{float(info['influence']):.3f}") if hive.kits_live else
            ("FiLM strength", float(info["influence"]), 0.5, f"{float(info['influence']):.3f}"),
        ):
            self.text(label, (x, y), self.small, DIM)
            pygame.draw.rect(self.screen, FAINT, (x + 115, y + 6, width - 170, 7), border_radius=3)
            fill = int((width - 170) * max(0, min(1, value / full)))
            pygame.draw.rect(self.screen, HIVE, (x + 115, y + 6, fill, 7), border_radius=3)
            self.text(shown, (x + width - 45, y), self.small)
            y += 20
        self.text("Wheel zoom   /   Right-drag pan   /   Space pause", (x, y + 4), self.small, DIM)
        self.panel_height = y + self.scroll + 35
        h = self.screen.get_height()
        if h < self.panel_height:
            pygame.draw.rect(self.screen, FAINT, (x + width + 9, self.scroll * h / self.panel_height,
                                                   3, h * h / self.panel_height))

    def draw_brood(self, x, y, width):
        hive, s, n = self.hive, self.hive.world, self.frame.bodies
        self.text("BROOD", (x, y), self.small, MINT)
        self.text(f"Food stored   {s.store[0]:.1f}", (x + 72, y), self.small)
        pygame.draw.rect(self.screen, FAINT, (x + 200, y + 6, width - 200, 7), border_radius=3)
        fill = int((width - 200) * min(1, s.store[0] / w.STORE_CAP))
        pygame.draw.rect(self.screen, GOLD, (x + 200, y + 6, fill, 7), border_radius=3)
        y += 20
        eggs = sum(len(n[k][0]) for k in ("egg", "fighter egg", "outpost egg"))
        cells = (("egg", eggs, "eggs"), ("hauler", len(n["hauler"][0]), "hauling"),
                 ("fighter", len(n["fighter"][0]) + len(n["ultralisk"][0]), "fighters"), ("outpost", len(n["outpost"][0]), "cereb"))
        for k, (art, count, name) in enumerate(cells):
            cx = x + k * width // 4
            self.screen.blit(self.sprite(art, 16), (cx, y + 1))
            self.text(f"{count} {name}", (cx + 19, y), self.small)
        y += 20
        due = s.u_alive & (s.u_owner >= 0) & (s.u_max_age - s.u_age <= w.REPLACEMENT_WINDOW)
        feral = int(np.count_nonzero(s.u_alive & (s.u_owner < 0)))
        feral_tag = f"    Feral {feral}" if feral else ""
        self.text(f"Old age {s.counters[w.AGED_OUT]:,}    Due {np.count_nonzero(due & (s.u_kind == w.WORKER))}W/"
                  f"{np.count_nonzero(due & (s.u_kind == w.FIGHTER))}F{feral_tag}", (x, y), self.small, DIM)
        y += 18
        if hive.overmind_on:
            acq = hive.info.get("acquired", float(s.total_acquired[0]))
            stock = hive.info.get("biomass", 0.0)
            rem = hive.info.get("hive_value", 0.0)
            line = f"Acquired {acq:.1f}   Stock {stock:.1f}   Rem {rem:.1f}"
        else:
            line = "Overmind muted: laying workers at home by instinct"
        self.text(line, (x, y), self.small, DIM)
        y += 18
        if hive.last_clutch:
            tick, kind, count, ry, rx, strain, traits = hive.last_clutch
            region = self.world_size // len(hive.wishes[0])
            away = region * np.hypot(ry + 0.5 - s.core[0] / region, rx + 0.5 - s.core[1] / region)
            g = (f" ({w.BROOD_LABELS[strain]})" if kind == w.OUTPOST and 0 <= strain < w.STRAINS
                 else f" (B{traits[0]:.1f} S{traits[1]:.1f} H{traits[2]:.1f} V{traits[3]:.1f})" if kind != w.OUTPOST else "")
            line = f"Last laid {count} {w.BROOD_NAMES[kind]}{'s' if count > 1 else ''}{g}, {away:.0f}t away"
            self.text(line, (x, y), self.small, DIM)
        y += 18
        meat = s.gathered[1] / max(1e-9, s.gathered.sum())
        w_alive = s.u_alive & (s.u_kind == w.WORKER)
        f_alive = s.u_alive & (s.u_kind == w.FIGHTER)
        wt = s.u_traits[w_alive].mean(0) if w_alive.any() else np.full(w.N_TRAITS, w.DEFAULT_TRAIT)
        ft = s.u_traits[f_alive].mean(0) if f_alive.any() else np.full(w.N_TRAITS, w.DEFAULT_TRAIT)
        self.text(f"W B{wt[0]:.1f} S{wt[1]:.1f} H{wt[2]:.1f} V{wt[3]:.1f}", (x, y), self.small, STRAINS[1])
        self.text(f"F B{ft[0]:.1f} S{ft[1]:.1f} H{ft[2]:.1f} V{ft[3]:.1f}", (x + 150, y), self.small, FIGHTER)
        self.text(f"Meat {meat:.0%}", (x + 298, y), self.small, DIM)
        y += 22
        outlook = hive.outlook
        season, year = float(outlook[0]), float(outlook[1])
        five_yr = float(outlook[2]) if len(outlook) > 2 else year
        self.text("DREAD", (x, y), self.small, MINT)
        dread = hive.dread
        color = tuple(int(a + (b - a) * dread) for a, b in zip(HIVE, STALKER))
        pygame.draw.rect(self.screen, FAINT, (x + 72, y + 6, width - 72, 7), border_radius=3)
        pygame.draw.rect(self.screen, color, (x + 72, y + 6, int((width - 72) * dread), 7), border_radius=3)
        self.text(f"Rem intake: {season:.0f}/season  /  {year:.0f}/yr  /  {five_yr:.0f}/5yr", (x, y + 18), self.small, DIM)
        return y + 43

    def draw_graph(self, rect):
        pygame.draw.rect(self.screen, (16, 18, 24), rect, border_radius=5)
        if len(self.history) < 2:
            self.text("Population sampled every 20 ticks", (rect.x + 12, rect.centery - 10), self.small, DIM)
            return
        data = np.array(self.history)
        high = max(50, data.max())
        xs = np.linspace(rect.left + 4, rect.right - 4, len(data))
        for k, color in ((3, FORETOLD), (1, GRAZER), (2, STALKER), (0, HIVE)):
            ys = rect.bottom - 5 - data[:, k] / high * (rect.height - 12)
            pygame.draw.aalines(self.screen, color, False, np.stack([xs, ys], 1).tolist())
        self.text(str(high), (rect.left + 6, rect.top + 2), self.small, DIM)
