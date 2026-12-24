"""The rules of the world. Pure CPU, compiled with numba, knows nothing about learning.

All tunable numbers live at the top of this file on purpose: numba bakes them into
the compiled code and only recompiles when *this* file changes.
"""

from typing import NamedTuple

import numpy as np
from numba import njit

# --- sizes -----------------------------------------------------------------
SIZE = 128
MAX_UNITS = 1024
MAX_CRITTERS = 256
VIEW = 5  # units see an 11x11 window
PHEROMONES = 3

# --- unit actions ----------------------------------------------------------
EAT, UP, DOWN, LEFT, RIGHT, ATTACK, SHARE = range(7)
ACTION_NAMES = ["eat", "up", "down", "left", "right", "attack", "share"]
N_ACTIONS = 7
N_SIGNALS = PHEROMONES + 1  # 0 is silence

# --- terrain ---------------------------------------------------------------
LAND, WATER, WALL = 0, 1, 2

# --- unit economics --------------------------------------------------------
UNIT_UPKEEP = 0.005
MOVE_COST = 0.002
ATTACK_COST = 0.003
SIGNAL_COST = 0.0003
BITE = 0.15  # food removed from a tile per eat action
FOOD_ENERGY = 0.4  # energy per unit of food
MEAT_ENERGY = 0.8
MAX_ENERGY = 1.5
BIRTH_ENERGY = 1.0
NEWBORN_ENERGY = 0.45
SHARE_AMOUNT = 0.15
UNIT_DAMAGE = 0.25
UNIT_REGEN = 0.004

# --- rewards: only food, survival and reproduction --------------------------
REWARD_FOOD = 1.0  # per unit of energy eaten
REWARD_BIRTH = 0.5
REWARD_DEATH = -1.0
REWARD_SHARING = 0.4  # how much of a unit's reward is its neighbours' average
SHARING_RADIUS = 5

# --- plants ----------------------------------------------------------------
GROWTH = 0.006
SEEDING = 0.0003
MEAT_DECAY = 0.997
YEAR = 4000
SEASON_STRENGTH = 0.65
DROUGHT_GROWTH = 0.12
DROUGHT_TICKS = 1500

# A fertile belt crosses the map twice per year. Tempest adds a faster,
# perpendicular storm front. The first year eases newborn hives into both.
CLASSIC, MIGRATION, TEMPEST = range(3)
CHALLENGES = ("Classic", "Migration", "Tempest")
STORM_COST = 0.010

# --- pheromones ------------------------------------------------------------
PHER_DEPOSIT = 0.5
PHER_DECAY = 0.985
PHER_SPREAD = 0.06

# --- critters --------------------------------------------------------------
NONE, GRAZER, STALKER = 0, 1, 2
CRITTER_SIZE = (0.0, 0.4, 0.8)
MAX_GRAZERS = 140
MAX_STALKERS = 24
MUTATION = 0.08
GRAZER_HP, STALKER_HP = 0.6, 1.5
GRAZER_UPKEEP, STALKER_UPKEEP = 0.004, 0.003
GRAZER_BITE = 0.08
GRAZER_FOOD_ENERGY = 0.3
GRAZER_MEAT, STALKER_MEAT = 1.8, 2.5
STALKER_DAMAGE = 0.35
STALKER_BITE_CHANCE = 0.6
STALKER_MEAL = 0.55
STALKER_HUNGRY = 1.1
PACK_RADIUS = 2
PACK_SIZE = 3  # stalkers respect groups this big
SANCTUARY = 8  # stalkers stay this far from the core

# --- arrivals --------------------------------------------------------------
START_GRAZERS = 40
SPORE_FLOOR = 48  # the spore bank refills the hive up to this many units
SPORE_RADIUS = 14
STALKER_HIVE_SIZE = 150  # stalkers come once the hive holds this size...
STALKER_PATIENCE = 1500  # ...for this many ticks
RETURN_TICKS = 2500  # an extinct species wanders back in after this long

# --- clock slots -----------------------------------------------------------
TICK, DROUGHT_UNTIL, STABLE, STALKERS_ON, NO_GRAZERS, NO_STALKERS = range(6)
# --- counters ---------------------------------------------------------------
BORN, STARVED, HUNTED, SPORES, KILLED_GRAZERS, KILLED_STALKERS, SMITTEN = range(7)
COUNTER_NAMES = ["born", "starved", "hunted", "spores", "grazers killed", "stalkers killed", "smitten"]

# Observed outcomes for the viewer. Positive actor IDs are drones, negative IDs
# are critters, just like occ. No policy inputs or rewards depend on this log.
HIT, BITE_DRONE, BITE_GRAZER, GIFT, SPLIT, HATCH, FAMINE, LIGHTNING, WILD_DEATH = range(9)

N_CHANNELS = 9 + PHEROMONES
N_STATS = 10
PADDED = SIZE + 2 * VIEW


class State(NamedTuple):
    terrain: np.ndarray
    fertility: np.ndarray
    food: np.ndarray
    meat: np.ndarray
    pher: np.ndarray
    occ: np.ndarray  # 0 empty, i+1 unit i, -(i+1) critter i
    core: np.ndarray
    clock: np.ndarray
    counters: np.ndarray
    u_alive: np.ndarray
    u_y: np.ndarray
    u_x: np.ndarray
    u_energy: np.ndarray
    u_hp: np.ndarray
    u_age: np.ndarray
    c_kind: np.ndarray
    c_y: np.ndarray
    c_x: np.ndarray
    c_energy: np.ndarray
    c_hp: np.ndarray
    c_speed: np.ndarray
    c_vision: np.ndarray
    c_bold: np.ndarray
    c_acc: np.ndarray
    c_dy: np.ndarray
    c_dx: np.ndarray
    events: np.ndarray
    challenge: np.ndarray
    weather: np.ndarray  # local rain and storm intensity for the upcoming tick


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------


def _noise(rng, octaves=(4, 8, 16, 32), falloff=0.55):
    """Smooth 0..1 value noise."""
    out = np.zeros((SIZE, SIZE))
    amp = 1.0
    t = np.arange(SIZE) / SIZE
    for cells in octaves:
        grid = rng.random((cells + 1, cells + 1))
        p = t * cells
        i = p.astype(int)
        f = p - i
        f = f * f * (3 - 2 * f)
        fy, fx = f[:, None], f[None, :]
        a, b = grid[np.ix_(i, i)], grid[np.ix_(i, i + 1)]
        c, d = grid[np.ix_(i + 1, i)], grid[np.ix_(i + 1, i + 1)]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        amp *= falloff
    return (out - out.min()) / (out.max() - out.min())


def _largest_landmass(land):
    seen = np.zeros_like(land)
    best = np.zeros_like(land)
    for sy, sx in np.argwhere(land):
        if seen[sy, sx]:
            continue
        mask = np.zeros_like(land)
        stack = [(sy, sx)]
        seen[sy, sx] = True
        while stack:
            y, x = stack.pop()
            mask[y, x] = True
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < SIZE and 0 <= nx < SIZE and land[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if mask.sum() > best.sum():
            best = mask
    return best


def new_world(seed=0):
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1, 1, SIZE)
    edge = np.maximum(np.abs(axis[:, None]), np.abs(axis[None, :]))
    height = _noise(rng) - 0.75 * np.clip(edge - 0.72, 0, 1) / 0.28
    terrain = np.where(height < 0.33, WATER, LAND).astype(np.uint8)
    main = _largest_landmass(terrain == LAND)
    fertility = np.clip(_noise(rng, (6, 12, 24)) * 1.5 - 0.25, 0.05, 1.0).astype(np.float32)
    fertility[terrain != LAND] = 0

    # The core goes on fertile mainland near the middle.
    score = fertility - 0.8 * np.sqrt(axis[:, None] ** 2 + axis[None, :] ** 2)
    core = np.array(np.unravel_index(np.argmax(np.where(main, score, -9)), score.shape), np.int64)

    def units(dtype):
        return np.zeros(MAX_UNITS, dtype)

    def critters(dtype):
        return np.zeros(MAX_CRITTERS, dtype)

    s = State(
        terrain=terrain,
        fertility=fertility,
        food=(fertility * 0.7).astype(np.float32),
        meat=np.zeros((SIZE, SIZE), np.float32),
        pher=np.zeros((PHEROMONES, SIZE, SIZE), np.float32),
        occ=np.zeros((SIZE, SIZE), np.int32),
        core=core,
        clock=np.zeros(6, np.int64),
        counters=np.zeros(7, np.int64),
        u_alive=units(np.bool_),
        u_y=units(np.int64),
        u_x=units(np.int64),
        u_energy=units(np.float32),
        u_hp=units(np.float32),
        u_age=units(np.int64),
        c_kind=critters(np.uint8),
        c_y=critters(np.int64),
        c_x=critters(np.int64),
        c_energy=critters(np.float32),
        c_hp=critters(np.float32),
        c_speed=critters(np.float32),
        c_vision=critters(np.float32),
        c_bold=critters(np.float32),
        c_acc=critters(np.float32),
        c_dy=critters(np.int64),
        c_dx=critters(np.int64),
        # At most one action and one birth/death per drone, plus critter
        # actions, starvation and spores. Row zero holds the write cursor.
        events=np.zeros((1 + 2 * MAX_UNITS + 2 * MAX_CRITTERS + SPORE_FLOOR, 8), np.int32),
        challenge=np.array([MIGRATION], np.int64),
        weather=np.zeros((2, SIZE, SIZE), np.float32),
    )
    seed_rng(seed)
    update_weather(s)
    immigrate(s, GRAZER, START_GRAZERS)
    refill_from_spores(s, np.zeros(MAX_UNITS, np.bool_), SPORE_FLOOR)
    s.counters[:] = 0
    s.events[0, 0] = 0
    return s


@njit(cache=True)
def seed_rng(seed):
    np.random.seed(seed)


@njit(cache=True)
def _event(s, kind, actor, target, y, x, ty, tx, killed=0):
    n = s.events[0, 0] + 1
    if n < len(s.events):
        s.events[0, 0] = n
        s.events[n, 0], s.events[n, 1], s.events[n, 2] = kind, actor, target
        s.events[n, 3], s.events[n, 4] = y, x
        s.events[n, 5], s.events[n, 6], s.events[n, 7] = ty, tx, killed


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


@njit(cache=True)
def _inside(y, x):
    return 0 <= y < SIZE and 0 <= x < SIZE


@njit(cache=True)
def _free(s, y, x):
    return _inside(y, x) and s.terrain[y, x] == LAND and s.occ[y, x] == 0


@njit(cache=True)
def _direction(k):
    if k == 0:
        return -1, 0
    if k == 1:
        return 1, 0
    if k == 2:
        return 0, -1
    return 0, 1


@njit(cache=True)
def _pack_count(s, y, x):
    """How many units are standing around this tile."""
    n = 0
    for yy in range(max(0, y - PACK_RADIUS), min(SIZE, y + PACK_RADIUS + 1)):
        for xx in range(max(0, x - PACK_RADIUS), min(SIZE, x + PACK_RADIUS + 1)):
            if s.occ[yy, xx] > 0:
                n += 1
    return n


@njit(cache=True)
def _near_core(s, y, x, radius):
    return max(abs(y - s.core[0]), abs(x - s.core[1])) <= radius


@njit(cache=True)
def growth_factor(s):
    if s.clock[TICK] < s.clock[DROUGHT_UNTIL]:
        return DROUGHT_GROWTH
    return 1.0 + SEASON_STRENGTH * np.sin(2 * np.pi * s.clock[TICK] / YEAR)


@njit(cache=True)
def pressure(s):
    if s.challenge[0] == CLASSIC:
        return 0.0
    return min(1.0, max(0.0, (s.clock[TICK] - 600) / 1000))


@njit(cache=True)
def update_weather(s):
    # Weather is deterministic from the clock. Loading or changing modes
    # doesn't reroll any of the animals or reveal unobserved terrain.
    t = s.clock[TICK]
    strength = pressure(s)
    if strength == 0:
        s.weather[:] = 0
        return
    rain_x = SIZE / 2 + 38 * np.sin(2 * np.pi * t / YEAR)
    storm_y = (t % 800) / 800 * (SIZE + 24) - 12
    for y in range(SIZE):
        storm = max(0.0, 1 - abs(y - storm_y) / 12) if s.challenge[0] == TEMPEST else 0.0
        center = rain_x + 8 * np.sin(y / 18)
        for x in range(SIZE):
            s.weather[0, y, x] = strength * max(0.0, 1 - abs(x - center) / 30)
            s.weather[1, y, x] = strength * storm


def set_challenge(s, mode):
    if mode not in (CLASSIC, MIGRATION, TEMPEST):
        raise ValueError("Unknown challenge")
    s.challenge[0] = mode
    update_weather(s)


@njit(cache=True)
def count_critters(s, kind):
    n = 0
    for i in range(MAX_CRITTERS):
        if s.c_kind[i] == kind:
            n += 1
    return n


@njit(cache=True)
def place_critter(s, kind, y, x, speed, vision, bold, energy):
    if not _free(s, y, x):
        return False
    for i in range(MAX_CRITTERS):
        if s.c_kind[i] == NONE:
            s.c_kind[i] = kind
            s.c_y[i], s.c_x[i] = y, x
            s.c_energy[i] = energy
            s.c_hp[i] = GRAZER_HP if kind == GRAZER else STALKER_HP
            s.c_speed[i] = min(1.8, max(0.4, speed))
            s.c_vision[i] = min(12.0, max(2.0, vision))
            s.c_bold[i] = min(1.0, max(0.0, bold))
            s.c_acc[i] = 0
            s.c_dy[i] = s.c_dx[i] = 0
            s.occ[y, x] = -(i + 1)
            return True
    return False


@njit(cache=True)
def place_wild_critter(s, kind, y, x):
    """A critter with fresh, unevolved traits."""
    if kind == GRAZER:
        return place_critter(s, kind, y, x, np.random.normal(1.0, 0.08), np.random.normal(4.0, 0.5),
                             np.random.random() * 0.6, 0.6)
    return place_critter(s, kind, y, x, np.random.normal(1.0, 0.08), np.random.normal(8.0, 0.8),
                         np.random.random() * 0.6, 0.9)


@njit(cache=True)
def immigrate(s, kind, count):
    placed = 0
    for _ in range(count * 200):
        if placed >= count:
            break
        y, x = np.random.randint(0, SIZE), np.random.randint(0, SIZE)
        if _near_core(s, y, x, 10 if kind == GRAZER else 30):
            continue
        if place_wild_critter(s, kind, y, x):
            placed += 1
    return placed


@njit(cache=True)
def _place_unit(s, acted, y, x, energy):
    # Slots that acted this tick stay reserved so their last reward isn't mixed up.
    for i in range(MAX_UNITS):
        if not s.u_alive[i] and not acted[i]:
            s.u_alive[i] = True
            s.u_y[i], s.u_x[i] = y, x
            s.u_energy[i] = energy
            s.u_hp[i] = 1.0
            s.u_age[i] = 0
            s.occ[y, x] = i + 1
            return True
    return False


@njit(cache=True)
def seed_drone(s, y, x):
    """Manually start an outpost with a spore, without counting it as a birth."""
    if not _free(s, y, x):
        return False
    if not _place_unit(s, np.zeros(MAX_UNITS, np.bool_), y, x, 0.5):
        return False
    s.counters[SPORES] += 1
    return True


@njit(cache=True)
def refill_from_spores(s, acted, limit):
    """The spore bank: the hive can crash, but never go extinct."""
    missing = min(limit, SPORE_FLOOR - s.u_alive.sum())
    for _ in range(missing):
        for _try in range(60):
            y = s.core[0] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            x = s.core[1] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            if _free(s, y, x):
                if _place_unit(s, acted, y, x, 0.5):
                    s.counters[SPORES] += 1
                    _event(s, HATCH, 0, s.occ[y, x], y, x, y, x)
                break


@njit(cache=True)
def _drop_meat(s, y, x, amount):
    for yy in range(max(0, y - 1), min(SIZE, y + 2)):
        for xx in range(max(0, x - 1), min(SIZE, x + 2)):
            if s.terrain[yy, xx] == LAND:
                s.meat[yy, xx] = min(2.0, s.meat[yy, xx] + amount / 9)


@njit(cache=True)
def kill_critter(s, i):
    s.occ[s.c_y[i], s.c_x[i]] = 0
    _drop_meat(s, s.c_y[i], s.c_x[i], GRAZER_MEAT if s.c_kind[i] == GRAZER else STALKER_MEAT)
    s.c_kind[i] = NONE


@njit(cache=True)
def _kill_unit(s, i, reward, done, counter):
    if counter != HUNTED:
        y, x = s.u_y[i], s.u_x[i]
        _event(s, FAMINE if counter == STARVED else LIGHTNING, 0, i + 1, y, x, y, x, 1)
    s.u_alive[i] = False
    s.occ[s.u_y[i], s.u_x[i]] = 0
    reward[i] += REWARD_DEATH
    done[i] = True
    s.counters[counter] += 1


# ---------------------------------------------------------------------------
# One tick
# ---------------------------------------------------------------------------


@njit(cache=True)
def _unit_act(s, i, action, signal, reward):
    y, x = s.u_y[i], s.u_x[i]
    cost = UNIT_UPKEEP

    if action == EAT:
        room = max(0.0, MAX_ENERGY - s.u_energy[i])
        gain = 0.0
        if s.meat[y, x] > 0.02:
            take = min(s.meat[y, x], BITE, room / MEAT_ENERGY)
            s.meat[y, x] -= take
            gain = take * MEAT_ENERGY
        elif s.food[y, x] > 0:
            take = min(s.food[y, x], BITE, room / FOOD_ENERGY)
            s.food[y, x] -= take
            gain = take * FOOD_ENERGY
        s.u_energy[i] += gain
        reward[i] += REWARD_FOOD * gain

    elif action <= RIGHT:
        cost += MOVE_COST
        dy, dx = _direction(action - 1)
        if _free(s, y + dy, x + dx):
            s.occ[y, x] = 0
            y, x = y + dy, x + dx
            s.occ[y, x] = i + 1
            s.u_y[i], s.u_x[i] = y, x

    elif action == ATTACK:
        cost += ATTACK_COST
        target, weakest = -1, 99.0
        for yy in range(max(0, y - 1), min(SIZE, y + 2)):
            for xx in range(max(0, x - 1), min(SIZE, x + 2)):
                j = -s.occ[yy, xx] - 1
                if j >= 0 and s.c_hp[j] < weakest:
                    target, weakest = j, s.c_hp[j]
        if target >= 0:
            s.c_hp[target] -= UNIT_DAMAGE
            _event(s, HIT, i + 1, -target - 1, y, x, s.c_y[target], s.c_x[target],
                   s.c_kind[target] if s.c_hp[target] <= 1e-6 else 0)
            if s.c_hp[target] <= 1e-6:
                s.counters[KILLED_GRAZERS if s.c_kind[target] == GRAZER else KILLED_STALKERS] += 1
                kill_critter(s, target)

    else:  # SHARE
        target, poorest = -1, s.u_energy[i] - SHARE_AMOUNT
        for yy in range(max(0, y - 1), min(SIZE, y + 2)):
            for xx in range(max(0, x - 1), min(SIZE, x + 2)):
                j = s.occ[yy, xx] - 1
                if j >= 0 and j != i and s.u_energy[j] < poorest:
                    target, poorest = j, s.u_energy[j]
        if target >= 0:
            s.u_energy[i] -= SHARE_AMOUNT
            s.u_energy[target] += SHARE_AMOUNT
            _event(s, GIFT, i + 1, target + 1, y, x, s.u_y[target], s.u_x[target])

    if signal > 0:
        cost += SIGNAL_COST
        s.pher[signal - 1, y, x] = min(1.0, s.pher[signal - 1, y, x] + PHER_DEPOSIT)
    s.u_energy[i] -= cost + STORM_COST * s.weather[1, y, x]


@njit(cache=True)
def _critter_can_enter(s, kind, y, x):
    return _free(s, y, x) and not (kind == STALKER and _near_core(s, y, x, SANCTUARY))


@njit(cache=True)
def _critter_move(s, i, dy, dx):
    y, x = s.c_y[i] + dy, s.c_x[i] + dx
    if not _critter_can_enter(s, s.c_kind[i], y, x):
        return False
    s.occ[s.c_y[i], s.c_x[i]] = 0
    s.occ[y, x] = -(i + 1)
    s.c_y[i], s.c_x[i] = y, x
    s.c_dy[i], s.c_dx[i] = dy, dx
    return True


@njit(cache=True)
def _wander(s, i):
    if (s.c_dy[i] != 0 or s.c_dx[i] != 0) and np.random.random() < 0.85:
        if _critter_move(s, i, s.c_dy[i], s.c_dx[i]):
            return
    dy, dx = _direction(np.random.randint(4))
    _critter_move(s, i, dy, dx)


@njit(cache=True)
def _flee(s, i, vision, from_units, from_stalkers):
    """Step to whichever neighbouring tile feels least surrounded."""
    y, x = s.c_y[i], s.c_x[i]
    r = int(vision)
    best, best_fear = -1, 1e9
    offset = np.random.randint(4)
    for n in range(5):
        k = 4 if n == 0 else (n + offset) % 4
        dy, dx = (0, 0) if k == 4 else _direction(k)
        if k != 4 and not _critter_can_enter(s, s.c_kind[i], y + dy, x + dx):
            continue
        fear = 0.0
        for yy in range(max(0, y - r), min(SIZE, y + r + 1)):
            for xx in range(max(0, x - r), min(SIZE, x + r + 1)):
                o = s.occ[yy, xx]
                if (o > 0 and from_units) or (o < 0 and from_stalkers and s.c_kind[-o - 1] == STALKER):
                    d2 = (yy - y - dy) ** 2 + (xx - x - dx) ** 2
                    fear += 1.0 / (d2 + 0.1)
        if fear < best_fear:
            best, best_fear = k, fear
    if best != 4 and best >= 0:
        dy, dx = _direction(best)
        _critter_move(s, i, dy, dx)


@njit(cache=True)
def _grazer_act(s, i):
    y, x = s.c_y[i], s.c_x[i]
    r = int(s.c_vision[i])
    nearest = 99
    for yy in range(max(0, y - r), min(SIZE, y + r + 1)):
        for xx in range(max(0, x - r), min(SIZE, x + r + 1)):
            o = s.occ[yy, xx]
            if o > 0 or (o < 0 and s.c_kind[-o - 1] == STALKER):
                nearest = min(nearest, max(abs(yy - y), abs(xx - x)))
    # Bold grazers let things get closer; all of them zone out now and then.
    if nearest <= s.c_vision[i] * (1 - 0.5 * s.c_bold[i]) and np.random.random() > 0.08:
        s.c_acc[i] += s.c_speed[i]
        while s.c_acc[i] >= 1:
            s.c_acc[i] -= 1
            _flee(s, i, s.c_vision[i], True, True)
        return

    if s.food[y, x] > 0.12 and s.c_energy[i] < 1.2:
        take = min(s.food[y, x], GRAZER_BITE)
        s.food[y, x] -= take
        s.c_energy[i] += take * GRAZER_FOOD_ENERGY
        s.c_dy[i] = s.c_dx[i] = 0
        return
    if np.random.random() < 0.4:
        best, best_food = -1, s.food[y, x] + 0.05
        for k in range(4):
            dy, dx = _direction(k)
            if _free(s, y + dy, x + dx) and s.food[y + dy, x + dx] > best_food:
                best, best_food = k, s.food[y + dy, x + dx]
        if best >= 0:
            dy, dx = _direction(best)
            _critter_move(s, i, dy, dx)
        else:
            _wander(s, i)


@njit(cache=True)
def _stalker_act(s, i, reward, done):
    y, x = s.c_y[i], s.c_x[i]
    respected = PACK_SIZE + int(s.c_bold[i] * 2)
    s.c_acc[i] += s.c_speed[i]

    if _pack_count(s, y, x) >= respected:
        while s.c_acc[i] >= 1:
            s.c_acc[i] -= 1
            _flee(s, i, s.c_vision[i], True, False)
        return

    target, best = 0, 1e9
    if s.c_energy[i] < STALKER_HUNGRY:
        r = int(s.c_vision[i])
        for yy in range(max(0, y - r), min(SIZE, y + r + 1)):
            for xx in range(max(0, x - r), min(SIZE, x + r + 1)):
                o = s.occ[yy, xx]
                if o == 0 or (o < 0 and s.c_kind[-o - 1] != GRAZER):
                    continue
                if o > 0 and (_near_core(s, yy, xx, SANCTUARY) or _pack_count(s, yy, xx) >= respected):
                    continue
                d = abs(yy - y) + abs(xx - x)
                if d < best:
                    target, best = o, d

    while s.c_acc[i] >= 1:
        s.c_acc[i] -= 1
        y, x = s.c_y[i], s.c_x[i]
        if target == 0:
            if np.random.random() < 0.4:
                _wander(s, i)
            continue
        j = target - 1 if target > 0 else -target - 1
        ty, tx = (s.u_y[j], s.u_x[j]) if target > 0 else (s.c_y[j], s.c_x[j])
        if max(abs(ty - y), abs(tx - x)) <= 1:
            if np.random.random() < STALKER_BITE_CHANCE:
                if target > 0:
                    s.u_hp[j] -= STALKER_DAMAGE
                    dead = s.u_hp[j] <= 0
                    if dead:
                        _kill_unit(s, j, reward, done, HUNTED)
                else:
                    s.c_hp[j] -= STALKER_DAMAGE
                    dead = s.c_hp[j] <= 0
                    if dead:
                        s.occ[ty, tx] = 0
                        s.c_kind[j] = NONE
                _event(s, BITE_DRONE if target > 0 else BITE_GRAZER, -i - 1, target,
                       y, x, ty, tx, int(dead))
                if dead:
                    s.c_energy[i] += STALKER_MEAL
                    target = 0
            s.c_acc[i] = 0  # one lunge per tick, however fast it is
            return
        vertical = abs(ty - y) > abs(tx - x) or (abs(ty - y) == abs(tx - x) and np.random.random() < 0.5)
        sy, sx = np.sign(ty - y), np.sign(tx - x)
        moved = _critter_move(s, i, sy, 0) if vertical else _critter_move(s, i, 0, sx)
        if not moved:
            if vertical and sx != 0:
                moved = _critter_move(s, i, 0, sx)
            elif not vertical and sy != 0:
                moved = _critter_move(s, i, sy, 0)
        if not moved:
            _wander(s, i)


@njit(cache=True)
def _critters_live(s, reward, done):
    grazers, stalkers = count_critters(s, GRAZER), count_critters(s, STALKER)
    for i in range(MAX_CRITTERS):
        kind = s.c_kind[i]
        if kind == NONE:
            continue
        if kind == GRAZER:
            _grazer_act(s, i)
            upkeep, birth, limit, crowd = GRAZER_UPKEEP, 1.0, MAX_GRAZERS, grazers
        else:
            _stalker_act(s, i, reward, done)
            upkeep, birth, limit, crowd = STALKER_UPKEEP, 1.4, MAX_STALKERS, stalkers
        # Speed and eyesight are not free, or evolution would just max them out.
        s.c_energy[i] -= upkeep * (0.4 + 0.45 * s.c_speed[i] ** 2 + 0.15 * s.c_vision[i] / 6)
        s.c_hp[i] = min(GRAZER_HP if kind == GRAZER else STALKER_HP, s.c_hp[i] + 0.004)
        if s.c_energy[i] <= 0:
            _event(s, WILD_DEATH, 0, -i - 1, s.c_y[i], s.c_x[i], s.c_y[i], s.c_x[i], kind)
            s.occ[s.c_y[i], s.c_x[i]] = 0
            s.c_kind[i] = NONE
        elif s.c_energy[i] >= birth and crowd < limit:
            for k in range(4):
                dy, dx = _direction(k)
                if place_critter(
                    s, kind, s.c_y[i] + dy, s.c_x[i] + dx,
                    s.c_speed[i] * (1 + np.random.normal(0, MUTATION)),
                    s.c_vision[i] * (1 + np.random.normal(0, MUTATION)),
                    s.c_bold[i] + np.random.normal(0, MUTATION),
                    s.c_energy[i] * 0.5,
                ):
                    s.c_energy[i] *= 0.5
                    if kind == GRAZER:
                        grazers += 1
                    else:
                        stalkers += 1
                    break


@njit(cache=True)
def _land_lives(s):
    g = GROWTH * growth_factor(s)
    seed = SEEDING * growth_factor(s)
    strength = pressure(s)
    for y in range(SIZE):
        for x in range(SIZE):
            cap = s.fertility[y, x]
            if cap > 0 and s.terrain[y, x] == LAND:
                f = s.food[y, x]
                rain, storm = s.weather[0, y, x], s.weather[1, y, x]
                # Food withers when the belt moves on. Waiting on an old
                # stockpile becomes less attractive than finding the next one.
                f *= 1 - 0.003 * max(0.0, strength - 2 * rain) - 0.018 * storm
                growth = 1 - 0.70 * strength + 2.6 * rain
                if f < cap:
                    f = min(cap, f + growth * (g * f * (1 - f / cap) + seed) * (0.3 + cap))
                s.food[y, x] = f
            s.meat[y, x] *= MEAT_DECAY


@njit(cache=True)
def _pheromones_drift(s):
    last = SIZE - 1
    for c in range(PHEROMONES):
        src = s.pher[c].copy()
        for y in range(SIZE):
            up, down = max(0, y - 1), min(last, y + 1)
            for x in range(SIZE):
                here = src[y, x]
                around = src[up, x] + src[down, x] + src[y, max(0, x - 1)] + src[y, min(last, x + 1)]
                v = here + PHER_SPREAD * (around - 4 * here)
                s.pher[c, y, x] = v * PHER_DECAY if v > 0.004 else 0.0


@njit(cache=True)
def _arrivals(s, acted):
    pop = s.u_alive.sum()
    if pop < SPORE_FLOOR:
        refill_from_spores(s, acted, 2)

    if s.clock[STALKERS_ON] == 0:
        s.clock[STABLE] = s.clock[STABLE] + 1 if pop >= STALKER_HIVE_SIZE else 0
        if s.clock[STABLE] >= STALKER_PATIENCE:
            s.clock[STALKERS_ON] = 1
            immigrate(s, STALKER, 5)

    s.clock[NO_GRAZERS] = 0 if count_critters(s, GRAZER) else s.clock[NO_GRAZERS] + 1
    if s.clock[NO_GRAZERS] > RETURN_TICKS:
        immigrate(s, GRAZER, 12)
    if s.clock[STALKERS_ON]:
        s.clock[NO_STALKERS] = 0 if count_critters(s, STALKER) else s.clock[NO_STALKERS] + 1
        if s.clock[NO_STALKERS] > RETURN_TICKS:
            immigrate(s, STALKER, 4)


@njit(cache=True)
def _share_rewards(s, acted, reward):
    """Blend each unit's reward with the average of the units around it."""
    total = np.zeros((SIZE + 1, SIZE + 1), np.float64)
    count = np.zeros((SIZE + 1, SIZE + 1), np.float64)
    for i in range(MAX_UNITS):
        if acted[i]:
            total[s.u_y[i] + 1, s.u_x[i] + 1] += reward[i]
            count[s.u_y[i] + 1, s.u_x[i] + 1] += 1
    for y in range(1, SIZE + 1):
        for x in range(1, SIZE + 1):
            total[y, x] += total[y - 1, x] + total[y, x - 1] - total[y - 1, x - 1]
            count[y, x] += count[y - 1, x] + count[y, x - 1] - count[y - 1, x - 1]
    for i in range(MAX_UNITS):
        if not acted[i]:
            continue
        y0, y1 = max(0, s.u_y[i] - SHARING_RADIUS), min(SIZE, s.u_y[i] + SHARING_RADIUS + 1)
        x0, x1 = max(0, s.u_x[i] - SHARING_RADIUS), min(SIZE, s.u_x[i] + SHARING_RADIUS + 1)
        others = count[y1, x1] - count[y0, x1] - count[y1, x0] + count[y0, x0] - 1
        if others > 0.5:
            around = total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0] - reward[i]
            reward[i] = (1 - REWARD_SHARING) * reward[i] + REWARD_SHARING * around / others


@njit(cache=True)
def step(s, actions, signals, reward, done):
    """Advance one tick. Fills reward/done for every unit that was alive at the start."""
    s.events[0, 0] = 0
    reward[:] = 0
    done[:] = False
    acted = s.u_alive.copy()

    for i in np.random.permutation(MAX_UNITS):
        if s.u_alive[i]:
            _unit_act(s, i, actions[i], signals[i], reward)

    _critters_live(s, reward, done)

    for i in range(MAX_UNITS):
        if not s.u_alive[i] or not acted[i]:
            continue
        s.u_age[i] += 1
        s.u_hp[i] = min(1.0, s.u_hp[i] + UNIT_REGEN)
        if s.u_energy[i] <= 0:
            _kill_unit(s, i, reward, done, STARVED)
        elif s.u_energy[i] >= BIRTH_ENERGY:
            start = np.random.randint(4)
            for n in range(4):
                dy, dx = _direction((start + n) % 4)
                y, x = s.u_y[i] + dy, s.u_x[i] + dx
                if _free(s, y, x):
                    if _place_unit(s, acted, y, x, NEWBORN_ENERGY):
                        s.u_energy[i] -= NEWBORN_ENERGY
                        reward[i] += REWARD_BIRTH
                        s.counters[BORN] += 1
                        _event(s, SPLIT, i + 1, s.occ[y, x], s.u_y[i], s.u_x[i], y, x)
                    break

    _share_rewards(s, acted, reward)
    _land_lives(s)
    _pheromones_drift(s)
    _arrivals(s, acted)
    s.clock[TICK] += 1
    update_weather(s)


# ---------------------------------------------------------------------------
# What the units sense
# ---------------------------------------------------------------------------


@njit(cache=True)
def observe(s, maps, stats):
    """Paint the whole world into byte maps; each unit later sees only its own window.

    There is no "enemy" channel on purpose: units get size, speed and motion and
    have to work out for themselves what is dangerous.
    """
    maps[:] = 0
    maps[0] = 255  # beyond the edge counts as blocked
    maps[7] = 128  # no motion
    maps[8] = 128
    for y in range(SIZE):
        for x in range(SIZE):
            py, px = y + VIEW, x + VIEW
            maps[0, py, px] = 0 if s.terrain[y, x] == LAND else 255
            maps[1, py, px] = int(min(1.0, s.food[y, x]) * 255)
            maps[2, py, px] = int(min(1.0, s.meat[y, x]) * 255)
            for c in range(PHEROMONES):
                maps[9 + c, py, px] = int(min(1.0, s.pher[c, y, x]) * 255)
            o = s.occ[y, x]
            if o > 0:
                maps[3, py, px] = 255
                maps[4, py, px] = int(min(1.0, max(0.0, s.u_energy[o - 1] / MAX_ENERGY)) * 255)
            elif o < 0:
                j = -o - 1
                maps[5, py, px] = int(CRITTER_SIZE[s.c_kind[j]] * 255)
                maps[6, py, px] = int(min(1.0, s.c_speed[j] / 2) * 255)
                maps[7, py, px] = 128 + 100 * s.c_dy[j]
                maps[8, py, px] = 128 + 100 * s.c_dx[j]

    pop = s.u_alive.sum() / MAX_UNITS
    angle = 2 * np.pi * s.clock[TICK] / YEAR
    for i in range(MAX_UNITS):
        if not s.u_alive[i]:
            continue
        dy, dx = s.core[0] - s.u_y[i], s.core[1] - s.u_x[i]
        dist = np.sqrt(dy * dy + dx * dx)
        stats[i, 0] = s.u_energy[i]
        stats[i, 1] = s.u_hp[i]
        stats[i, 2] = np.sin(angle)
        stats[i, 3] = np.cos(angle)
        stats[i, 4] = pop
        stats[i, 5] = dy / (dist + 1)
        stats[i, 6] = dx / (dist + 1)
        stats[i, 7] = dist / SIZE
        stats[i, 8] = s.food[s.u_y[i], s.u_x[i]]
        stats[i, 9] = min(1.0, s.meat[s.u_y[i], s.u_x[i]])


# ---------------------------------------------------------------------------
# God tools
# ---------------------------------------------------------------------------


@njit(cache=True)
def paint(s, y, x, radius, what):
    """what: 0 food, 1 wall, 2 water, 3 clear to land."""
    for yy in range(max(0, y - radius), min(SIZE, y + radius + 1)):
        for xx in range(max(0, x - radius), min(SIZE, x + radius + 1)):
            if (yy - y) ** 2 + (xx - x) ** 2 > radius * radius:
                continue
            if what == 0:
                if s.terrain[yy, xx] == LAND:
                    s.food[yy, xx] = 1.0
            elif what == 3:
                if s.terrain[yy, xx] != LAND:
                    s.terrain[yy, xx] = LAND
                    s.fertility[yy, xx] = max(s.fertility[yy, xx], 0.3)
            elif s.occ[yy, xx] == 0 and not (yy == s.core[0] and xx == s.core[1]):
                s.terrain[yy, xx] = WALL if what == 1 else WATER
                s.food[yy, xx] = 0
                s.meat[yy, xx] = 0


@njit(cache=True)
def smite(s, y, x, radius, reward, done):
    """Lightning. Units hit here are marked dead for the learner by the caller."""
    s.events[0, 0] = 0
    for yy in range(max(0, y - radius), min(SIZE, y + radius + 1)):
        for xx in range(max(0, x - radius), min(SIZE, x + radius + 1)):
            o = s.occ[yy, xx]
            if o > 0:
                _kill_unit(s, o - 1, reward, done, SMITTEN)
            elif o < 0:
                _event(s, LIGHTNING, 0, o, yy, xx, yy, xx, s.c_kind[-o - 1])
                kill_critter(s, -o - 1)


def toggle_drought(s):
    now = s.clock[TICK]
    s.clock[DROUGHT_UNTIL] = 0 if now < s.clock[DROUGHT_UNTIL] else now + DROUGHT_TICKS
