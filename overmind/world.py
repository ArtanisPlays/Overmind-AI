"""The rules of the world. Pure CPU, compiled with numba, knows nothing about learning.

All tunable numbers live at the top of this file on purpose: numba bakes them into
the compiled code and only recompiles when *this* file changes.
"""

from typing import NamedTuple

import numpy as np
from numba import njit

# --- sizes -----------------------------------------------------------------
SIZE = 256
MAX_UNITS = 1024
MAX_CRITTERS = 512
VIEW = 5  # base vision radius for the Overmind through each drone
MED_VIEW, FAR_VIEW = 7, 10  # wider eyes unlocked by high Sight trait (0.35+ and 0.70+)
PHEROMONES = 3

# --- unit actions ----------------------------------------------------------
EAT, UP, DOWN, LEFT, RIGHT, ATTACK, GATHER = range(7)
ACTION_NAMES = ["eat", "up", "down", "left", "right", "attack", "gather"]
N_ACTIONS = 7
N_SIGNALS = PHEROMONES + 1  # 0 is silence

# --- what an egg can become -------------------------------------------------
WORKER, FIGHTER, OUTPOST = range(3)
BROOD_NAMES = ("worker", "fighter", "outpost")
N_BROODS = 3
CEREBRATE_BROODS = 3  # distinct Cerebrate brood banners (Brood I, II, III)
STRAINS = 1 + CEREBRATE_BROODS  # 0 = Core Brood, 1..3 = Cerebrate Broods
BROOD_LABELS = ("Core", "Brood I", "Brood II", "Brood III")
FERAL = -1  # severed from the hive mind after its Cerebrate is killed
T_BITE, T_SHELL, T_HAUL, T_SIGHT = range(4)
TRAIT_NAMES = ("Bite", "Shell", "Haul", "Sight")
N_TRAITS = 4
DEFAULT_TRAIT = 0.35

# --- terrain ---------------------------------------------------------------
LAND, WATER, WALL = 0, 1, 2

# --- unit economics (custom-engineered per clutch from Bite, Shell, Haul, Sight in [0, 1]) ---
ATTACK_COST = 0.003
SIGNAL_COST = 0.0003
BITE = 0.15  # food a drone eats per action
FOOD_ENERGY = 0.4  # energy per unit of plant food
MEAT_ENERGY = 0.8  # energy per unit of meat or stored hive food
STORE_ENERGY = 0.8  # concentrated pantry food feeds hungry drones at home efficiently
UNIT_REGEN = 0.004

# --- hauling: food only counts for the hive once it is carried home ---------
MEAT_VALUE = 3.6  # stored food per unit of meat a worker brings back (turns kills into Zerg counter-waves)
PLANT_VALUE = 0.80  # ...and per unit of plants (~1.9x hive conversion so Swarm can break out against Tank Crusades)
DROP_RADIUS = 2  # cargo drops off by itself this close to the Overmind or an outpost
START_STORE = 6.0
STORE_CAP = 80.0
RESERVE = 0.5  # emergency floor, even a starving drone leaves this much
BROOD_RESERVE = RESERVE + 1.0
SAVING_RESERVE = RESERVE + 3.5

# --- eggs --------------------------------------------------------------------
MAX_EGGS = 160
BASE_EGG_COST = (0.70, 0.95, 1.30)  # worker base, fighter base, outpost (unblocks frontier Cerebrates)
OUTPOST_FEED = 0.004  # an outpost egg also eats this much per tick while it grows (~2.50 total food)
EGG_TICKS = (150.0, 200.0, 300.0)
CLUTCH = 4  # eggs per laying decision; outposts come one at a time
DISTANCE_COST = 1 / 55  # an egg 55 tiles from the nearest nest costs twice as much
CROWD_RADIUS = 2
CROWDING = 0.15  # each egg this close slows hatching by 15%

# --- cerebrates (outposts) ----------------------------------------------------
MAX_NODES = 10  # slot 0 is the Overmind itself; slots 1..9 are grown Cerebrates
OUTPOST_HP = 12.0
CORE_HP = 25.0  # Hive Core health; raiders can siege, loot food, and collapse the Core
CORE_REGEN = 0.015  # slow recovery when unattacked
CORE_LOOT = 0.6  # stored food looted per raid blow on the Hive Core
OUTPOST_UPKEEP = 0.004  # stored food per tick while rooted; an unpaid Cerebrate withers
CEREBRATE_MOVE_UPKEEP = 0.012  # 3x upkeep while uprooted & crawling (and HP regen pauses)
CEREBRATE_SPEED = 0.14  # tiles/tick at full pull (~7 ticks/tile: moves 1+ tile per 8-tick thought, ~8 per rollout)
CEREBRATE_DEADZONE = 0.60  # pull below this keeps Cerebrate rooted (immune to SCATTER=0.3 noise so Creep harvests cleanly)
CEREBRATE_MIN_SEP = 18  # minimum tile spacing between migrating nodes
OUTPOST_SPACING = 32
OUTPOST_HIVE_SIZE = 32
CEREBRATE_RADIUS = 32  # tiles of sharp local tactical aura around each grown Cerebrate
CREEP_RADIUS = 6  # rooted Cerebrate mycelium radius (< CEREBRATE_MIN_SEP/2 so patches never overlap)
CREEP_STUBBLE = 0.12  # Creep thins meadows instead of stripping bare dirt
CREEP_PLANT_RATE = 0.0005  # raw grass siphoned per lush tile per tick (~0.045 stored food/tick on full meadow)
CREEP_MEAT_RATE = 0.008  # raw meat dissolved per tile per tick directly under Creep
CREEP_CAP = 0.05  # max stored food/tick a single rooted Cerebrate can siphon

# --- the ledger: every clutch is judged by what came out of it ----------------
LEDGER = 4096
JUDGE_TICKS = 500  # how much of a drone's life counts
LIFE_VALUE = 1.0  # living through all of it repays a worker's egg
KILL_VALUE = (0.0, 0.5, 3.5, 8.0, 6.5, 2.2, 4.5, 9.0, 14.0)  # none, grazer, stalker, guardian, behemoth, settler, soldier, camp, tank
OUTPOST_SHARE = 0.55  # a Cerebrate's share of food dropped off there
OUTPOST_COMBAT_SHARE = 0.35  # a Cerebrate's share of combat/guard value earned by its own brood
OUTPOST_JUDGE_TICKS = 1200  # productive life after gestation, including a seasonal change
# Fighters protect everyone, which their own clutch would never show. So each tick a hungry
# stalker is turned away only because of a fighter, that fighter earns this. It is about
# what one stalker costs an unguarded hive per tick, in drones and eggs.
GUARD_VALUE = 0.05
STARVE_LOSS = 0.5  # hatching drones into a famine costs their clutch this much each
RAID_LOSS = 0.25  # an eaten egg costs its clutch this much on top of the wasted food

# --- rewards the drones feel ----------------------------------------------------
REWARD_FOOD = 1.0  # per unit of energy eaten
REWARD_GATHER = 0.3  # per unit picked up, a hint that hauling leads somewhere
REWARD_DELIVER = 1.5  # per unit brought home
REWARD_HOMEWARD = 0.03  # per tile closer to a nest, times cargo; walking away costs the same
# Training wheels: a young hive is praised more for picking food up and for every step home with
# it. Neither can be farmed: a full drone has to deliver first, and walking away costs the same.
NUDGE_GATHER, NUDGE_HOMEWARD = 0.7, 0.05  # on top of the above, at first
NUDGE_FADES = (10_000, 30_000)  # ticks between which that praise fades to nothing
REWARD_DAMAGE = 0.15  # modest hit reward: solo suicide into a behemoth loses net reward
REWARD_KILL = (0.0, 0.5, 1.5, 3.0, 2.5, 1.8, 2.6, 5.0, 4.5)  # big kill payoff (shared with packmates) for finishing prey
REWARD_GUARD = 0.01  # the same moment, as the fighter feels it
REWARD_DEATH = -1.0
REWARD_SHARING = 0.4  # how much of a unit's reward is its neighbours' average
SHARING_RADIUS = 5

# --- plants & rhythms ------------------------------------------------------
GROWTH = 0.0032
SEEDING = 0.00018
MEAT_DECAY = 0.9995  # a behemoth carcass lasts long enough for freight trains of Harvesters
YEAR = 4000
MIN_DRONE_AGE, MAX_DRONE_AGE = 4 * YEAR // 5, 6 * YEAR // 5
REPLACEMENT_WINDOW = 300  # enough warning to incubate either caste
DAY_LENGTH = 500  # diurnal rhythm: bright foraging days vs nocturnal stalker nights
SEASON_STRENGTH = 0.65
DROUGHT_GROWTH = 0.12
DROUGHT_TICKS = 1500

# --- topography (high ground / low ground) ---------------------------------
ELEVATION_HIGH = 0.65  # ridges at or above this grant +3 vision tiles
UPHILL_COST = 0.004  # extra move cost per unit of climb
ELEV_COMBAT_SCALE = 0.8  # up to +35% downhill / -25% uphill damage modifier

# Rain clouds appear at random, drift, and fade. Food blooms under them, and no
# clock predicts where. Tempest adds a storm front. The first ticks ease a
# newborn hive in.
N_BLOOMS = 10
GUARDED_BLOOMS = 3  # the first three are the richest, and guardians settle there
BLOOM_RADIUS = 26
BLOOM_LIFE = (1200, 2800)
CLASSIC, MIGRATION, TEMPEST = range(3)
CHALLENGES = ("Classic", "Migration", "Tempest")
STORM_COST = 0.010

# --- pheromones & battlefields ---------------------------------------------
PHER_DEPOSIT = 0.5
PHER_DECAY = 0.985
PHER_SPREAD = 0.06
CASUALTY_DECAY = 0.985  # fading death-scent trail (~45-tick half-life)
COMBAT_DECAY = 0.97  # fading combat/kill flash (~23-tick half-life)

# --- critters & rival human colonies ---------------------------------------
NONE, GRAZER, STALKER, GUARDIAN, BEHEMOTH, SETTLER, SOLDIER, CAMP, TANK = range(9)
CRITTER_NAMES = ("", "Grazer", "Stalker", "Guardian", "Behemoth", "Settler", "Soldier", "Human camp", "Siege tank")
CRITTER_SIZE = (0.0, 0.3, 0.6, 1.0, 0.8, 0.45, 0.65, 1.0, 1.0)
CRITTER_HP = (0.0, 0.6, 1.0, 6.0, 8.0, 2.4, 4.4, 18.0, 9.0)
CRITTER_MEAT = (0.0, 1.8, 2.5, 7.0, 18.0, 3.5, 5.5, 28.0, 14.0)

# Darwinian human colonies: lean frontier tribes, heritable 5-gene lineages, local fission, and a niche-diverse mainland pool.
MAX_COLONIES = 8
ACTIVE_COLONIES_CAP = 5  # active expansion ceiling (keeps 8-slot save layout intact while giving breakout room)
H_MILITANCY, H_FORTIFY, H_NOCTURNAL, H_HIGHLAND, H_AGILITY = range(5)
H_TRAITS = 5
H_TRAIT_NAMES = ("Militancy", "Fortify", "Nocturnal", "Highland", "Agility")
C_ALIVE, C_Y, C_X, C_STORE, C_ALARM, C_AY, C_AX = range(7)
C_GENE = 7  # 7..11: camp genome in [0, 1]
C_AGE = 12
C_HARVESTED = 13
C_OFFSPRING = 14
C_GEN = 15
C_RAID = 16  # >0: active warband crusade ticks remaining; <0: post-crusade cooldown ticks remaining
COLONY_COLS = 17
COLONY_CRUSADE_TICKS = 450
COLONY_HEAVY_CRUSADE_TICKS = 600  # slower siege tank spearhead gets extra march time across the continent
COLONY_CRUSADE_COOLDOWN = 1200  # 1 full season between crusades (or after Core collapse)
COLONY_CRUSADE_COST = 4.0  # camp food spent to provision a warband crusade
COLONY_TANK_COST = 7.0  # extra camp stockpile spent to field a Siege Tank in a Heavy Crusade
COLONY_ESCALATE_CAMPS = 1  # losing a camp wakes humanity: unlocks Crusades, Siege Tanks & armored expeditions
COLONY_TOTAL_WAR_CAMPS = 3  # losing 3+ camps triggers Total War (+1 garrison soldier, faster Crusades)
COLONY_TANK_MIN_AGE = 1200  # kept for backward reference; escalation is now driven by camp losses
COLONY_TANK_SOLDIER_KILLS = 25
COLONY_UPKEEP_TANK = 0.0045
HUMAN_POOL_SIZE = 16
POOL_FIT = H_TRAITS
POOL_GEN = H_TRAITS + 1
POOL_USED = H_TRAITS + 2
POOL_COLS = H_TRAITS + 3
HUMAN_IMMIGRANT_RATE = 0.20  # fresh random expeditions act as a diversity normalizer
HUMAN_MUTATION_STD = 0.11
HUMAN_MILESTONE_TICKS = 1500
HUMAN_POOL_DECAY = 0.94
HUMAN_NICHE_RADIUS = 0.14  # L-inf gene radius for niche-crowding so one strain can't clone over all 16 slots
COLONY_HIVE_SIZE = 75
COLONY_DELIVERIES = 350
COLONY_PATIENCE = 800
COLONY_DISTANCE = 48
COLONY_SPACING = 24
COLONY_DRILL_DISTANCE, COLONY_DRILL_REACH = 14, 28
COLONY_START_STORE = 5.0
COLONY_STORE_CAP = 20.0
COLONY_UPKEEP_BASE = 0.0020  # camp maintenance + garrison food upkeep so camps can't sit at 20/20 forever
COLONY_UPKEEP_SETTLER = 0.0014
COLONY_UPKEEP_SOLDIER = 0.0024
COLONY_PLUNDER_SCALE = 3.0  # rich 5x5 meat/plunder burst per unit of human stockpile on sack
COLONY_SETTLER_COST = 2.0
COLONY_SOLDIER_COST = 3.5
COLONY_EXPAND_COST = 14.0
COLONY_MAX_SETTLERS = 4
COLONY_MAX_SOLDIERS = 3
COLONY_RAID_STORE = 10.0
COLONY_ALARM_TICKS = 160
COLONY_MIN_ACTIVE = 3  # mainland expeditions keep arriving while fewer than this many camps exist
COLONY_INFLUX_TICKS = 1400
COLONY_RETURN_TICKS = 2400
SETTLER_CARGO = 0.6
SETTLER_BITE = 0.12
SETTLER_REACH = 18
SOLDIER_DAMAGE = 0.45
SOLDIER_HIT_CHANCE = 0.65
SOLDIER_LEASH = 14
SOLDIER_VISION = 7
TANK_ARMOR = 0.22  # flat armor: cheap 0.15-Bite workers bounce off (0.02 scratch); heavy Fighters pierce cleanly
TANK_MIN_DAMAGE = 0.02
TANK_DAMAGE = 0.85  # direct shell 1-shots unarmored workers; armored Fighters soak multiple hits
TANK_SPLASH = 0.45  # 3x3 cleave wipes cheap worker clumps around the primary target
TANK_SIEGE_MULT = 1.6  # heavy siege damage against Cerebrates and the Hive Core
TANK_HIT_CHANCE = 0.75
TANK_RELOAD = 0.25  # 4 ticks between booming artillery shells (fixes machine-gun firing)
TANK_SPEED = 0.55  # lumbering juggernaut: slow enough for Fighters to rally and intercept
TANK_VISION = 8
MAX_GRAZERS = 300  # safety ceiling inside MAX_CRITTERS=512; real carrying capacity regulates ~120-170
MAX_STALKERS = 22
MUTATION = 0.08
GRAZER_UPKEEP, STALKER_UPKEEP = 0.0068, 0.0035
GRAZER_BITE = 0.04  # slow chewing: ~25 ticks to graze down a lush tile
GRAZER_MOVE_BITE = 0.015  # light nibble while moving (only when hungry)
GRAZER_FOOD_ENERGY = 0.24
GRAZER_STUBBLE = 0.06  # herds thin meadows instead of stripping to bare dirt
STALKER_DAMAGE = 0.35
STALKER_BITE_CHANCE = 0.6
STALKER_MEAL = 0.45
EGG_MEAL = 0.2
STALKER_HUNGRY = 1.1
PACK_RADIUS = 2
PACK_SIZE = 3  # stalkers respect groups this big; a fighter counts as two
SANCTUARY = 6  # stalkers never come this close to the Overmind itself

GUARDIAN_DAMAGE = 0.6
GUARDIAN_BITE_CHANCE = 0.5
GUARDIAN_LEASH = 9  # how far from its bloom's heart a guardian will chase
GUARDIANS_AFTER = 10  # stalkers the hive must kill before guardians appear

# Behemoths: a feast on legs. They mind their own business until hurt, and then a lone
# drone won't live to tell. Herds move on every season and only grow back if some are spared.
HERDS = 5
HERD_START, HERD_MAX = 5, 12  # safety ceiling; natural elder attrition regulates herds around ~5-7
CALVES = 2  # of the first five. One worker can take a calf, but a herd without calves has no future
CALF = 0.2  # size at birth, of everything: health, kick and meat
GROWING_UP = 1500  # ticks
HERD_PACE = 0.05  # tiles per tick that a herd's heart travels
HERD_SPREAD = 5  # tiles a behemoth strays from it
HERD_DISTANCE = 20  # herds never settle this close to the Overmind...
FIRST_REACH = 36  # ...but a newborn hive finds them no further than this
DRILL_DISTANCE, DRILL_REACH = 9, 22  # and in training worlds they stay close
BREEDING = 0.0008  # chance per tick and grown behemoth, while at least two are left and there is room
BEHEMOTH_BITE = 0.12  # megafauna herds strip grass corridors as they amble
BEHEMOTH_DAMAGE = 0.38
BEHEMOTH_KICK_CHANCE = 0.45
BEHEMOTH_REGEN = 0.06

# --- arrivals --------------------------------------------------------------
START_GRAZERS = 72
ELBOW_ROOM = 16  # the Overmind settles anywhere fertile, with this many tiles around it mostly land
START_DRONES = 64  # initial bootstrap colony on a fresh continent
SPORE_FLOOR = 16  # emergency survival floor: losing a war truly collapses the Hive to a tiny remnant
SPORE_INTERVAL = 15  # slow emergency drip so survival spores can't replace real reproduction
SPORE_RADIUS = 5  # near the Core
SPORE_TICKS = 60
STALKER_HIVE_SIZE = 72  # stalkers come once the hive holds this size...
STALKER_DELIVERIES = 250  # ...has learned to feed itself...
STALKER_PATIENCE = 1000  # ...for this many ticks
RETURN_TICKS = 2500  # an extinct species wanders back in after this long

# --- clock slots -----------------------------------------------------------
TICK, DROUGHT_UNTIL, STABLE, STALKERS_ON, NO_GRAZERS, NO_STALKERS, GUARDIANS_ON, OUTPOSTS_ON, COLONIES_ON, NO_COLONIES = range(10)
# --- counters ---------------------------------------------------------------
(HATCHED, STARVED, HUNTED, SPORES, KILLED_GRAZERS, KILLED_STALKERS, SMITTEN, KILLED_GUARDIANS,
 LAID_WORKERS, LAID_FIGHTERS, LAID_OUTPOSTS, EGGS_EATEN, FOUNDED_OUTPOSTS, LOST_OUTPOSTS, DELIVERIES,
 KILLED_BEHEMOTHS, KILLED_SETTLERS, KILLED_SOLDIERS, CAMPS_SACKED, AGED_OUT, KILLED_TANKS) = range(21)
COUNTER_NAMES = ["hatched", "starved", "hunted", "spores", "grazers killed", "stalkers killed", "smitten",
                 "guardians killed", "workers laid", "fighters laid", "outposts laid", "eggs eaten",
                 "outposts founded", "outposts lost", "deliveries", "behemoths killed",
                 "settlers killed", "soldiers killed", "camps sacked", "old age", "tanks killed"]

# Observed outcomes for the viewer. Positive actor IDs are drones, negative IDs
# are critters, just like occ. No policy inputs or rewards depend on this log.
(HIT, BITE_DRONE, BITE_GRAZER, LAID, HATCH, EGG_EATEN, FAMINE, LIGHTNING, WILD_DEATH,
 FOUNDED, OUTPOST_LOST, OLD_AGE) = range(12)

EGG_CHANNEL, NEST_CHANNEL, FIGHTER_CHANNEL = 9 + PHEROMONES, 10 + PHEROMONES, 11 + PHEROMONES
FLESH_CHANNEL = 12 + PHEROMONES  # how much meat is on a living critter
STRAIN_CHANNEL = 13 + PHEROMONES  # the first of one per squad: where its drones are
SIGHT_CHANNEL = STRAIN_CHANNEL + STRAINS  # each drone's Sight trait, driving Overmind vision range
CARGO_CHANNEL = SIGHT_CHANNEL + 1  # cargo carried by workers (lets Overmind see loaded haulers)
HURT_CHANNEL = SIGHT_CHANNEL + 2  # wounded or starving drones
CASUALTY_CHANNEL = SIGHT_CHANNEL + 3  # fading death-scent where drones recently fell
COMBAT_CHANNEL = SIGHT_CHANNEL + 4  # fading flash where drones landed hits or kills
COLONY_CHANNEL = SIGHT_CHANNEL + 5  # human camps / stockpiles
ELEVATION_CHANNEL = SIGHT_CHANNEL + 6  # persistent topographic height (valleys -> ridges)
AGE_CHANNEL = ELEVATION_CHANNEL + 1  # fraction of natural life spent
MAX_AGE_CHANNEL = AGE_CHANNEL + 1
LIFE_CHANNEL = MAX_AGE_CHANNEL + 1  # remaining ticks relative to the longest normal lifespan
DUE_CHANNEL = LIFE_CHANNEL + 1  # one channel per caste and strain nearing natural death
EGG_PROGRESS_CHANNEL = DUE_CHANNEL + 2 * STRAINS
NODE_HP_CHANNEL = EGG_PROGRESS_CHANNEL + 1
INFLOW_CHANNEL = NODE_HP_CHANNEL + 1
FERAL_CHANNEL = INFLOW_CHANNEL + 1  # severed drones whose Cerebrate was destroyed
NODE_ROLE_CHANNEL = FERAL_CHANNEL + 1  # one live channel per Cerebrate brood banner (1..CEREBRATE_BROODS)
N_CHANNELS = NODE_ROLE_CHANNEL + CEREBRATE_BROODS

# What a drone feels: its body, the ground under it and on four sides, trails, home if near, packmates, traits, and elevation.
NEST_SMELL = 12  # tiles from which a nest can be smelled
ENERGY, HEALTH, LOAD, KIND, FOOD_HERE, MEAT_HERE = range(6)
AROUND = 6  # up, down, left, right: blocked, food, meat, size of any critter
TRAIL = AROUND + 4 * 4  # per pheromone: strength here, then which way it gets stronger (dy, dx)
HOME = TRAIL + 3 * PHEROMONES  # smell of the nearest nest: strength, dy, dx
ALLIES_NEAR, FIGHTERS_NEAR = HOME + 3, HOME + 4  # local packmates
TRAIT_SENSE = HOME + 5  # own Bite, Shell, Haul, Sight
ELEVATION_HERE = TRAIT_SENSE + N_TRAITS  # own topographic height [0, 1]
CAN_EAT, CAN_ATTACK, CAN_GATHER = ELEVATION_HERE + 1, ELEVATION_HERE + 2, ELEVATION_HERE + 3
N_SENSES = CAN_GATHER + 1
# What only the drones' teacher knows: season (2), hive size, stores, and the true way home (3).
STRAIN = N_SENSES + 7  # routing only (never seen by drone or teacher): brood channel 0..STRAINS-1
LINK = STRAIN + 1  # 1.0 if linked to Core or a living Cerebrate, 0.0 if Feral
CEREB_AURA = LINK + 1  # 0.0 for Core/Feral; smooth [0, 1] inside own Cerebrate's tactical aura
OWNER = CEREB_AURA + 1  # owning node slot (0 = Core, 1..MAX_NODES-1 = Cerebrate, -1 = Feral)
N_STATS = OWNER + 1
PADDED = SIZE + 2 * VIEW


class State(NamedTuple):
    terrain: np.ndarray
    elevation: np.ndarray  # topographic height in [0, 1] on land (valleys -> midlands -> ridges)
    fertility: np.ndarray
    mainland: np.ndarray  # where a drone could walk to from home, when the world was made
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
    u_max_age: np.ndarray  # sampled once at birth, including spore and drill drones
    u_kind: np.ndarray
    u_cargo: np.ndarray
    u_brood: np.ndarray  # which laying decision this drone came from
    u_strain: np.ndarray  # brood banner: 0 = Core, 1..CEREBRATE_BROODS = Cerebrate Brood
    u_owner: np.ndarray  # owning node slot: 0 = Core, 1..MAX_NODES-1 = Cerebrate, -1 = Feral
    u_traits: np.ndarray  # (MAX_UNITS, N_TRAITS): Bite, Shell, Haul, Sight in [0, 1]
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
    c_home: np.ndarray  # the bloom a guardian watches, or the herd a behemoth belongs to
    e_alive: np.ndarray
    e_y: np.ndarray
    e_x: np.ndarray
    e_kind: np.ndarray
    e_left: np.ndarray
    e_brood: np.ndarray
    e_strain: np.ndarray
    e_owner: np.ndarray  # owning node slot: 0 = Core, 1..MAX_NODES-1 = Cerebrate, -1 = Feral
    e_traits: np.ndarray  # (MAX_EGGS, N_TRAITS)
    egg: np.ndarray  # 0 empty, i+1 egg i; eggs lie on the ground and block nothing
    n_alive: np.ndarray
    n_y: np.ndarray
    n_x: np.ndarray
    n_hp: np.ndarray
    n_brood: np.ndarray
    n_age: np.ndarray
    n_role: np.ndarray  # 0 for Core, 1..CEREBRATE_BROODS for grown Cerebrates
    n_inflow: np.ndarray  # recent food actually deposited, fading over a few hundred ticks
    n_pull: np.ndarray  # (MAX_NODES, 2) Overmind migration vector (dy, dx) for crawling Cerebrates
    n_acc: np.ndarray  # sub-tile crawl accumulator per Cerebrate
    n_moving: np.ndarray  # whether each Cerebrate is currently uprooted and crawling
    store: np.ndarray
    reserve: np.ndarray
    delivered: np.ndarray  # stored food, after clipping at pantry capacity
    losses: np.ndarray  # by caste and strain: starvation, combat, old age
    ledger: np.ndarray  # per laying decision: value gained, food spent
    blooms: np.ndarray  # y, x, dy, dx, age, lifetime
    herds: np.ndarray  # y, x, where it is heading (y, x), ticks since it was last a herd
    colonies: np.ndarray  # per human colony: alive, y, x, store, alarm, ay, ax, 5 genes, age, harvested, offspring, gen
    human_pool: np.ndarray  # mainland/archipelago gene pool: 5 genes, fitness, gen, used
    casualties: np.ndarray  # fading death-scent map where drones fell
    combat: np.ndarray  # fading combat/kill flash map
    gathered: np.ndarray  # all the plants and meat ever picked up, in stored food
    drill: np.ndarray  # free fighters kept up in a sparring dream; 0 in the real world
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
    raw_h = _noise(rng, (3, 6, 12, 24)) - 0.72 * np.clip(edge - 0.72, 0, 1) / 0.28
    # Carve meandering river valleys so islands naturally form basins, rolling plains, and highlands.
    valley = np.abs(_noise(rng, (3, 6)) - 0.5) * 2.0
    height = raw_h - 0.16 * np.clip(1.0 - valley * 3.2, 0, 1)
    terrain = np.where(height < 0.33, WATER, LAND).astype(np.uint8)
    elevation = np.zeros((SIZE, SIZE), np.float32)
    land_mask = terrain == LAND
    if land_mask.any():
        lo, hi = float(height[land_mask].min()), float(height[land_mask].max())
        elevation[land_mask] = np.clip((height[land_mask] - lo) / max(1e-6, hi - lo), 0.0, 1.0)
        # Natural rocky cliff ledges along the steepest high-ridge edges create choke passes.
        gy = np.abs(np.diff(elevation, axis=0, prepend=elevation[:1]))
        gx = np.abs(np.diff(elevation, axis=1, prepend=elevation[:, :1]))
        slope = np.maximum(gy, gx)
        ridge = land_mask & (elevation > 0.74)
        if ridge.sum() > 40:
            cutoff = float(np.quantile(slope[ridge], 0.88))
            cliffs = ridge & (slope >= max(cutoff, 0.035))
            terrain[cliffs] = WALL
    main = _largest_landmass(terrain == LAND)
    base_fert = np.clip(_noise(rng, (6, 12, 24)) * 1.35 - 0.15, 0.10, 1.0)
    # Lush lowlands vs. sparse highlands: workers must farm valleys while fighters contest ridges.
    elev_factor = np.clip(1.25 - 0.95 * elevation, 0.18, 1.25)
    fertility = np.clip(base_fert * elev_factor, 0.05, 1.0).astype(np.float32)
    fertility[terrain != LAND] = 0

    # The core settles anywhere on the mainland with food and room around it. If it were always
    # in the same area, the Overmind could learn where home is without ever looking.
    total = np.pad(np.where(main, fertility, 0), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    land = np.pad(main.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    side, inside = 2 * ELBOW_ROOM + 1, slice(ELBOW_ROOM, SIZE - ELBOW_ROOM)

    def around(t):
        return (t[side:, side:] - t[:-side, side:] - t[side:, :-side] + t[:-side, :-side]) / side**2

    good = np.zeros_like(main)
    good[inside, inside] = main[inside, inside] & (around(land) > 0.75)
    if not good.any():
        good = main
    plenty = np.zeros((SIZE, SIZE))
    plenty[inside, inside] = around(total)
    good = good & (plenty >= np.median(plenty[good]))
    core = np.argwhere(good)[rng.integers(good.sum())].astype(np.int64)

    def units(dtype):
        return np.zeros(MAX_UNITS, dtype)

    def critters(dtype):
        return np.zeros(MAX_CRITTERS, dtype)

    def eggs(dtype):
        return np.zeros(MAX_EGGS, dtype)

    def nodes(dtype):
        return np.zeros(MAX_NODES, dtype)

    s = State(
        terrain=terrain,
        elevation=elevation,
        fertility=fertility,
        mainland=main,
        food=(fertility * 0.7).astype(np.float32),
        meat=np.zeros((SIZE, SIZE), np.float32),
        pher=np.zeros((PHEROMONES, SIZE, SIZE), np.float32),
        occ=np.zeros((SIZE, SIZE), np.int32),
        core=core,
        clock=np.zeros(10, np.int64),
        counters=np.zeros(len(COUNTER_NAMES), np.int64),
        u_alive=units(np.bool_),
        u_y=units(np.int64),
        u_x=units(np.int64),
        u_energy=units(np.float32),
        u_hp=units(np.float32),
        u_age=units(np.int64),
        u_max_age=units(np.int64),
        u_kind=units(np.int64),
        u_cargo=units(np.float32),
        u_brood=units(np.int64),
        u_strain=units(np.int64),
        u_owner=units(np.int64),
        u_traits=np.full((MAX_UNITS, N_TRAITS), DEFAULT_TRAIT, np.float32),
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
        c_home=critters(np.int64),
        e_alive=eggs(np.bool_),
        e_y=eggs(np.int64),
        e_x=eggs(np.int64),
        e_kind=eggs(np.int64),
        e_left=eggs(np.float32),
        e_brood=eggs(np.int64),
        e_strain=eggs(np.int64),
        e_owner=eggs(np.int64),
        e_traits=np.full((MAX_EGGS, N_TRAITS), DEFAULT_TRAIT, np.float32),
        egg=np.zeros((SIZE, SIZE), np.int32),
        n_alive=nodes(np.bool_),
        n_y=nodes(np.int64),
        n_x=nodes(np.int64),
        n_hp=nodes(np.float32),
        n_brood=nodes(np.int64),
        n_age=nodes(np.int64),
        n_role=nodes(np.int64),
        n_inflow=nodes(np.float64),
        n_pull=np.zeros((MAX_NODES, 2), np.float32),
        n_acc=nodes(np.float32),
        n_moving=nodes(np.bool_),
        store=np.array([START_STORE], np.float64),
        reserve=np.array([BROOD_RESERVE], np.float64),
        delivered=np.zeros(1, np.float64),
        losses=np.zeros((2 * STRAINS, 3), np.int64),
        ledger=np.zeros((LEDGER, 2), np.float64),
        blooms=np.zeros((N_BLOOMS, 6), np.float64),
        herds=np.zeros((HERDS, 5), np.float64),
        colonies=np.zeros((MAX_COLONIES, COLONY_COLS), np.float64),
        human_pool=np.zeros((HUMAN_POOL_SIZE, POOL_COLS), np.float64),
        casualties=np.zeros((SIZE, SIZE), np.float32),
        combat=np.zeros((SIZE, SIZE), np.float32),
        gathered=np.zeros(2, np.float64),
        drill=np.zeros(1, np.int64),
        # At most one action and one death per drone, plus critter actions,
        # starvation, eggs and outposts. Row zero holds the write cursor.
        events=np.zeros((1 + 2 * MAX_UNITS + 2 * MAX_CRITTERS + 3 * MAX_EGGS, 8), np.int32),
        challenge=np.array([MIGRATION], np.int64),
        weather=np.zeros((2, SIZE, SIZE), np.float32),
    )
    s.n_alive[0], s.n_hp[0] = True, CORE_HP
    s.n_y[0], s.n_x[0] = core
    # Seed the mainland human gene pool with diverse founding archetypes covering the 5D trait space.
    for p in range(HUMAN_POOL_SIZE):
        for g in range(H_TRAITS):
            lo = 0.5 * ((p >> g) & 1) if g < 4 else 0.0
            span = 0.5 if g < 4 else 1.0
            s.human_pool[p, g] = float(lo + rng.uniform(0.0, span))
        s.human_pool[p, POOL_FIT] = 0.5
        s.human_pool[p, POOL_GEN] = 0.0
        s.human_pool[p, POOL_USED] = 1.0
    seed_rng(seed)
    for i in range(N_BLOOMS):
        _new_bloom(s, i)
        s.blooms[i, 4] = rng.uniform(200, 900)  # don't let them all fade together
    update_weather(s)
    immigrate(s, GRAZER, START_GRAZERS)
    for h in range(HERDS):
        _found_herd(s, h)
    _scatter_drones(s, START_DRONES)
    s.counters[:] = 0
    s.events[0, 0] = 0
    return s


@njit(cache=True, nogil=True)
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
def trait_hp(kind, shell):
    return (0.70 + 1.40 * shell) if kind == WORKER else (1.15 + 2.45 * shell)


@njit(cache=True)
def trait_damage(kind, bite):
    return (0.12 + 0.28 * bite) if kind == WORKER else (0.32 + 0.48 * bite)


@njit(cache=True)
def trait_cargo(kind, haul):
    return (0.45 + 1.55 * haul) if kind == WORKER else 0.0


@njit(cache=True)
def trait_gather(kind, haul):
    return (0.16 + 0.34 * haul) if kind == WORKER else 0.0


@njit(cache=True)
def trait_max_energy(kind, haul):
    return (1.0 + 0.5 * haul) if kind == WORKER else (1.8 + 1.4 * haul)


@njit(cache=True)
def trait_hatch_energy(kind, haul):
    return (0.65 + 0.35 * haul) if kind == WORKER else (1.5 + 1.1 * haul)


@njit(cache=True)
def trait_pack_weight(kind, bite, shell):
    if kind == FIGHTER:
        return 3 if shell >= 0.55 else 2
    return 2 if bite + shell >= 1.2 else 1


@njit(cache=True)
def trait_upkeep(bite, shell, haul, sight):
    return 0.0026 + 0.0018 * (bite ** 1.5) + 0.0018 * (shell ** 1.5) + 0.0010 * (haul ** 1.5) + 0.0003 * (sight ** 1.5)


@njit(cache=True)
def trait_move_cost(bite, shell, haul):
    return 0.0005 + 0.0015 * (shell ** 1.5) + 0.0008 * (haul ** 1.5) + 0.0004 * (bite ** 1.5)


@njit(cache=True)
def trait_egg_cost(kind, bite, shell, haul, sight):
    if kind == OUTPOST:
        return BASE_EGG_COST[OUTPOST]
    load = 0.55 * (bite ** 1.6) + 0.50 * (shell ** 1.6) + 0.45 * (haul ** 1.6) + 0.10 * (sight ** 1.6)
    synergy = 0.12 * (bite + shell + haul) ** 2
    return BASE_EGG_COST[kind] + load + synergy


@njit(cache=True)
def _pack_count(s, y, x):
    """How intimidating the drones around this tile are."""
    n = 0
    for yy in range(max(0, y - PACK_RADIUS), min(SIZE, y + PACK_RADIUS + 1)):
        for xx in range(max(0, x - PACK_RADIUS), min(SIZE, x + PACK_RADIUS + 1)):
            o = s.occ[yy, xx]
            if o > 0:
                j = o - 1
                n += trait_pack_weight(s.u_kind[j], s.u_traits[j, T_BITE], s.u_traits[j, T_SHELL])
    return n


@njit(cache=True)
def _near_core(s, y, x, radius):
    return max(abs(y - s.core[0]), abs(x - s.core[1])) <= radius


@njit(cache=True)
def nearest_node(s, y, x):
    """The closest place to drop food: the Overmind or an outpost. Returns slot, distance."""
    best, best_d = 0, 1e9
    for n in range(MAX_NODES):
        if s.n_alive[n]:
            d = np.sqrt(float((s.n_y[n] - y) ** 2 + (s.n_x[n] - x) ** 2))
            if d < best_d:
                best, best_d = n, d
    return best, best_d


@njit(cache=True)
def _at_nest(s, y, x):
    n, _ = nearest_node(s, y, x)
    return max(abs(s.n_y[n] - y), abs(s.n_x[n] - x)) <= DROP_RADIUS


@njit(cache=True)
def _credit(s, brood, value):
    if brood > 0:
        s.ledger[brood, 0] += value


@njit(cache=True)
def growth_factor(s):
    if s.clock[TICK] < s.clock[DROUGHT_UNTIL]:
        return DROUGHT_GROWTH
    return 1.0 + SEASON_STRENGTH * np.sin(2 * np.pi * s.clock[TICK] / YEAR)


@njit(cache=True)
def winter_chill(s):
    """Seasonal torpor in [0, 1]: 0 in spring/summer, ramping to 1 in deep winter or drought."""
    return min(1.0, max(0.0, (0.85 - growth_factor(s)) / 0.50))


@njit(cache=True)
def daylight(s):
    """Diurnal brightness in [0, 1]: dawn 0.5 -> noon 1.0 -> dusk 0.5 -> midnight 0.0."""
    return 0.5 + 0.5 * np.sin(2 * np.pi * s.clock[TICK] / DAY_LENGTH)


@njit(cache=True)
def is_night(s):
    return daylight(s) < 0.35


@njit(cache=True)
def elev_combat_mult(s, ay, ax, ty, tx):
    """High ground grants up to +35% damage downhill and -25% uphill."""
    diff = s.elevation[ay, ax] - s.elevation[ty, tx]
    return min(1.35, max(0.75, 1.0 + ELEV_COMBAT_SCALE * diff))


@njit(cache=True)
def pressure(s):
    if s.challenge[0] == CLASSIC:
        return 0.0
    return min(1.0, max(0.0, (s.clock[TICK] - 600) / 1000))


@njit(cache=True)
def _new_bloom(s, i):
    """Somewhere on land, not on top of the Overmind, for a random while."""
    y, x = s.core[0], s.core[1]
    for _ in range(300):
        yy, xx = np.random.randint(8, SIZE - 8), np.random.randint(8, SIZE - 8)
        if s.terrain[yy, xx] == LAND and not _near_core(s, yy, xx, 24 if i < GUARDED_BLOOMS else 14):
            y, x = yy, xx
            break
    angle = np.random.random() * 2 * np.pi
    s.blooms[i, 0], s.blooms[i, 1] = y, x
    s.blooms[i, 2], s.blooms[i, 3] = 0.012 * np.sin(angle), 0.012 * np.cos(angle)
    s.blooms[i, 4] = 0
    s.blooms[i, 5] = BLOOM_LIFE[0] + np.random.random() * (BLOOM_LIFE[1] - BLOOM_LIFE[0])


@njit(cache=True)
def _blooms_drift(s):
    if pressure(s) == 0:
        return
    for i in range(N_BLOOMS):
        b = s.blooms[i]
        b[4] += 1
        if b[4] >= b[5]:
            for j in range(MAX_CRITTERS):
                if s.c_kind[j] == GUARDIAN and s.c_home[j] == i:  # it leaves with the rain
                    s.occ[s.c_y[j], s.c_x[j]] = 0
                    s.c_kind[j] = NONE
            _new_bloom(s, i)
            if i < GUARDED_BLOOMS and s.clock[GUARDIANS_ON]:
                _settle_guardian(s, i)
            continue
        for k in range(2):
            b[2 + k] = min(0.03, max(-0.03, b[2 + k] + np.random.normal(0, 0.0008)))
            b[k] += b[2 + k]
            if b[k] < 6 or b[k] > SIZE - 7:
                b[k] = min(SIZE - 7.0, max(6.0, b[k]))
                b[2 + k] *= -1


@njit(cache=True)
def _settle_guardian(s, i):
    for _ in range(60):
        y = int(s.blooms[i, 0]) + np.random.randint(-3, 4)
        x = int(s.blooms[i, 1]) + np.random.randint(-3, 4)
        if place_critter(s, GUARDIAN, y, x, 0.6, 6.0, 1.0, 1.0):
            s.c_home[-s.occ[y, x] - 1] = i
            return


@njit(cache=True)
def update_weather(s):
    """Paint the clouds where they are now. Moves nothing and rolls no dice."""
    strength = pressure(s)
    s.weather[:] = 0
    if strength == 0:
        return
    for i in range(N_BLOOMS):
        cy, cx, age, life = s.blooms[i, 0], s.blooms[i, 1], s.blooms[i, 4], s.blooms[i, 5]
        peak = strength * (1.0 if i < GUARDED_BLOOMS else 0.7) * max(0.0, min(1.0, age / 200, (life - age) / 200))
        for y in range(max(0, int(cy) - BLOOM_RADIUS), min(SIZE, int(cy) + BLOOM_RADIUS + 2)):
            for x in range(max(0, int(cx) - BLOOM_RADIUS), min(SIZE, int(cx) + BLOOM_RADIUS + 2)):
                d = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
                rain = peak * min(1.0, max(0.0, 1.4 * (1 - d / BLOOM_RADIUS)))
                s.weather[0, y, x] = max(s.weather[0, y, x], rain)
    if s.challenge[0] == TEMPEST:
        storm_y = (s.clock[TICK] % 800) / 800 * (SIZE + 24) - 12
        for y in range(SIZE):
            s.weather[1, y, :] = strength * max(0.0, 1 - abs(y - storm_y) / 12)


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
            s.c_hp[i] = CRITTER_HP[kind]
            s.c_speed[i] = 0.0 if kind == CAMP else min(1.8, max(0.4, speed))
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
        return place_critter(s, kind, y, x, np.random.normal(0.7, 0.06), np.random.normal(4.0, 0.5),
                             np.random.random() * 0.6, 0.6)
    if kind == GUARDIAN:
        return place_critter(s, kind, y, x, 0.6, 6.0, 1.0, 1.0)
    if kind == BEHEMOTH:
        return place_critter(s, kind, y, x, 0.5, 2.0, 1.0, 1.0)
    if kind == SETTLER:
        return place_critter(s, kind, y, x, 0.85, 6.0, 0.25, 0.0)
    if kind == SOLDIER:
        return place_critter(s, kind, y, x, 1.0, float(SOLDIER_VISION), 0.35 + 0.45 * np.random.random(), 1.0)
    if kind == TANK:
        return place_critter(s, kind, y, x, TANK_SPEED, float(TANK_VISION), 0.9, 1.0)
    if kind == CAMP:
        return place_critter(s, kind, y, x, 0.0, 6.0, 0.0, 1.0)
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
def _place_unit(s, acted, y, x, kind, brood, strain, bite=DEFAULT_TRAIT, shell=DEFAULT_TRAIT,
                haul=DEFAULT_TRAIT, sight=DEFAULT_TRAIT, owner=0):
    # Slots that acted this tick stay reserved so their last reward isn't mixed up.
    for i in range(MAX_UNITS):
        if not s.u_alive[i] and not acted[i]:
            s.u_alive[i] = True
            s.u_y[i], s.u_x[i] = y, x
            s.u_kind[i] = kind
            s.u_traits[i, T_BITE] = bite
            s.u_traits[i, T_SHELL] = shell
            s.u_traits[i, T_HAUL] = haul
            s.u_traits[i, T_SIGHT] = sight
            s.u_energy[i] = trait_hatch_energy(kind, haul)
            s.u_hp[i] = trait_hp(kind, shell)
            s.u_age[i] = 0
            s.u_max_age[i] = np.random.randint(MIN_DRONE_AGE, MAX_DRONE_AGE + 1)
            s.u_cargo[i] = 0
            s.u_brood[i], s.u_strain[i], s.u_owner[i] = brood, strain, owner
            s.occ[y, x] = i + 1
            return True
    return False


@njit(cache=True)
def seed_drone(s, y, x, kind=WORKER):
    """Manually place a grown drone, attached to the nearest living node's brood."""
    if not _free(s, y, x):
        return False
    owner, _ = nearest_node(s, y, x)
    strain = s.n_role[owner] if owner > 0 else 0
    if not _place_unit(s, np.zeros(MAX_UNITS, np.bool_), y, x, kind, 0, strain, owner=owner):
        return False
    s.counters[SPORES] += 1
    return True


@njit(cache=True)
def _scatter_drones(s, count):
    """The first generation, with mild trait diversity so reflexes experience custom bodies early."""
    acted = np.zeros(MAX_UNITS, np.bool_)
    for _ in range(count):
        for _try in range(60):
            y = s.core[0] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            x = s.core[1] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            if _free(s, y, x):
                b = 0.20 + 0.30 * np.random.random()
                sh = 0.20 + 0.30 * np.random.random()
                h = 0.20 + 0.30 * np.random.random()
                si = 0.20 + 0.30 * np.random.random()
                if _place_unit(s, acted, y, x, WORKER, 0, 0, b, sh, h, si, owner=0):
                    s.counters[SPORES] += 1
                break


# ---------------------------------------------------------------------------
# Eggs and outposts
# ---------------------------------------------------------------------------


@njit(cache=True)
def egg_cost(s, kind, y, x, bite=DEFAULT_TRAIT, shell=DEFAULT_TRAIT, haul=DEFAULT_TRAIT, sight=DEFAULT_TRAIT):
    base = trait_egg_cost(kind, bite, shell, haul, sight)
    return base * (1 + DISTANCE_COST * nearest_node(s, y, x)[1])


@njit(cache=True)
def _open_for_egg(s, y, x):
    return _inside(y, x) and s.terrain[y, x] == LAND and s.egg[y, x] == 0


@njit(cache=True)
def _add_egg(s, kind, y, x, left, brood, strain=0, bite=DEFAULT_TRAIT, shell=DEFAULT_TRAIT,
             haul=DEFAULT_TRAIT, sight=DEFAULT_TRAIT, owner=0):
    for i in range(MAX_EGGS):
        if not s.e_alive[i]:
            s.e_alive[i] = True
            s.e_y[i], s.e_x[i] = y, x
            s.e_kind[i], s.e_left[i], s.e_brood[i], s.e_strain[i] = kind, left, brood, strain
            s.e_owner[i] = owner
            s.e_traits[i, T_BITE] = bite
            s.e_traits[i, T_SHELL] = shell
            s.e_traits[i, T_HAUL] = haul
            s.e_traits[i, T_SIGHT] = sight
            s.egg[y, x] = i + 1
            return True
    return False


@njit(cache=True)
def _remove_egg(s, i):
    s.e_alive[i] = False
    s.egg[s.e_y[i], s.e_x[i]] = 0


@njit(cache=True)
def _unlocked(s, kind):
    if kind == OUTPOST:
        if s.clock[OUTPOSTS_ON] == 0:
            return False
        used = s.n_alive.sum()
        for i in range(MAX_EGGS):
            if s.e_alive[i] and s.e_kind[i] == OUTPOST:
                used += 1
        return used < MAX_NODES
    return True


@njit(cache=True, nogil=True)
def lay_options_for(s, seen, region, costs):
    """Which regions the Overmind could lay each kind of egg in using per-region base costs."""
    n = SIZE // region
    out = np.zeros((N_BROODS, n, n), np.bool_)
    if s.e_alive.sum() > MAX_EGGS - CLUTCH - SPORE_FLOOR:  # leave slots for emergency eggs
        return out
    unlocked = [_unlocked(s, k) for k in range(N_BROODS)]
    for ry in range(n):
        for rx in range(n):
            room = False
            for y in range(ry * region, (ry + 1) * region):
                for x in range(rx * region, (rx + 1) * region):
                    if seen[y, x] and _open_for_egg(s, y, x):
                        room = True
                        break
                if room:
                    break
            if not room:
                continue
            cy, cx = ry * region + region // 2, rx * region + region // 2
            dist = nearest_node(s, cy, cx)[1]
            outpost_dist = dist
            for i in range(MAX_EGGS):
                if s.e_alive[i] and s.e_kind[i] == OUTPOST:
                    d_egg = np.hypot(s.e_y[i] - cy, s.e_x[i] - cx)
                    if d_egg < outpost_dist:
                        outpost_dist = d_egg
            for k in range(N_BROODS):
                if unlocked[k] and s.store[0] >= costs[k, ry, rx] * (1 + DISTANCE_COST * dist):
                    out[k, ry, rx] = k != OUTPOST or outpost_dist >= OUTPOST_SPACING
    return out


@njit(cache=True, nogil=True)
def lay_options(s, seen, region):
    """Which regions the Overmind could lay each kind of egg in: visible, open and affordable."""
    n = SIZE // region
    costs = np.empty((N_BROODS, n, n), np.float32)
    for k in range(N_BROODS):
        costs[k, :, :] = trait_egg_cost(k, DEFAULT_TRAIT, DEFAULT_TRAIT, DEFAULT_TRAIT, DEFAULT_TRAIT)
    return lay_options_for(s, seen, region, costs)


@njit(cache=True)
def lay(s, kind, ry, rx, region, seen, brood, strain=0, bite=DEFAULT_TRAIT, shell=DEFAULT_TRAIT,
        haul=DEFAULT_TRAIT, sight=DEFAULT_TRAIT):
    """Lay a clutch on random visible open tiles of one region. Returns how many eggs were laid."""
    laid = 0
    for _ in range(1 if kind == OUTPOST else CLUTCH):
        n, ty, tx = 0, -1, -1
        for y in range(ry * region, (ry + 1) * region):
            for x in range(rx * region, (rx + 1) * region):
                if seen[y, x] and _open_for_egg(s, y, x):
                    n += 1
                    if np.random.randint(n) == 0:
                        ty, tx = y, x
        if n == 0:
            break
        cost = egg_cost(s, kind, ty, tx, bite, shell, haul, sight)
        # Strict conservation of mass: every egg pays 100% of its exact designed + distance food cost.
        if s.store[0] < cost:
            break
        paid = cost
        if kind == OUTPOST:
            owner = 0
            egg_strain = max(1, min(CEREBRATE_BROODS, strain if strain > 0 else 1))
        else:
            node, distance = nearest_node(s, ty, tx)
            owner = node
            egg_strain = s.n_role[node] if node > 0 else 0
        if not _add_egg(s, kind, ty, tx, EGG_TICKS[kind], brood, egg_strain, bite, shell, haul, sight, owner):
            break
        s.store[0] -= paid
        s.ledger[brood, 1] += cost
        if kind != OUTPOST:
            # Credit the marginal discount this hatchery provided over the next closest nest.
            if node and s.n_age[node] <= OUTPOST_JUDGE_TICKS:
                alternative = 2.0 * SIZE
                for other in range(MAX_NODES):
                    if other != node and s.n_alive[other]:
                        alternative = min(alternative, np.hypot(s.n_y[other] - ty, s.n_x[other] - tx))
                base = trait_egg_cost(kind, bite, shell, haul, sight)
                _credit(s, s.n_brood[node], min(paid, base * DISTANCE_COST * (alternative - distance)))
        s.counters[LAID_WORKERS + kind] += 1
        laid += 1
    return laid


@njit(cache=True)
def _brood_lives(s, acted):
    """Eggs ripen, slower in a crowd, and hatch where there is room."""
    for i in range(MAX_EGGS):
        if not s.e_alive[i]:
            continue
        y, x, kind = s.e_y[i], s.e_x[i], s.e_kind[i]
        crowd = -1
        for yy in range(max(0, y - CROWD_RADIUS), min(SIZE, y + CROWD_RADIUS + 1)):
            for xx in range(max(0, x - CROWD_RADIUS), min(SIZE, x + CROWD_RADIUS + 1)):
                crowd += s.egg[yy, xx] > 0
        if kind == OUTPOST:
            if s.store[0] < OUTPOST_FEED:
                continue
            s.store[0] -= OUTPOST_FEED
            s.ledger[s.e_brood[i], 1] += OUTPOST_FEED
        s.e_left[i] -= 1 / (1 + CROWDING * crowd)
        if s.e_left[i] > 0:
            continue
        if kind == OUTPOST:
            for n in range(1, MAX_NODES):
                if not s.n_alive[n]:
                    s.n_alive[n] = True
                    s.n_y[n], s.n_x[n], s.n_hp[n] = y, x, OUTPOST_HP
                    s.n_brood[n], s.n_age[n] = s.e_brood[i], 0
                    s.n_role[n] = max(1, min(CEREBRATE_BROODS, s.e_strain[i] if s.e_strain[i] > 0 else 1))
                    s.n_inflow[n] = 0
                    s.n_pull[n, 0], s.n_pull[n, 1] = 0.0, 0.0
                    s.n_acc[n], s.n_moving[n] = 0.0, False
                    s.counters[FOUNDED_OUTPOSTS] += 1
                    _event(s, FOUNDED, 0, 0, y, x, y, x)
                    break
            _remove_egg(s, i)
            continue
        spot = np.random.randint(9)
        for k in range(10):
            dy, dx = (0, 0) if k == 0 else ((spot + k) % 9 // 3 - 1, (spot + k) % 9 % 3 - 1)
            if _free(s, y + dy, x + dx):
                if _place_unit(s, acted, y + dy, x + dx, kind, s.e_brood[i], s.e_strain[i],
                               s.e_traits[i, T_BITE], s.e_traits[i, T_SHELL],
                               s.e_traits[i, T_HAUL], s.e_traits[i, T_SIGHT], s.e_owner[i]):
                    s.counters[HATCHED] += 1
                    _event(s, HATCH, 0, s.occ[y + dy, x + dx], y, x, y + dy, x + dx)
                    _remove_egg(s, i)
                break


@njit(cache=True)
def living_broods(s):
    """Which laying decisions still have an egg, a drone or an outpost to show for themselves."""
    out = np.zeros(LEDGER, np.bool_)
    for i in range(MAX_EGGS):
        if s.e_alive[i]:
            out[s.e_brood[i]] = True
    for i in range(MAX_UNITS):
        if s.u_alive[i]:
            out[s.u_brood[i]] = True
    for n in range(MAX_NODES):
        if s.n_alive[n]:
            out[s.n_brood[n]] = True
    return out


@njit(cache=True)
def _lose_outpost(s, n):
    s.n_alive[n] = False
    s.n_role[n] = 0
    s.n_pull[n, 0], s.n_pull[n, 1] = 0.0, 0.0
    s.n_acc[n], s.n_moving[n] = 0.0, False
    # True Zerg brood failure: losing a Cerebrate severs its entire brood into Feral drones.
    for i in range(MAX_UNITS):
        if s.u_alive[i] and s.u_owner[i] == n:
            s.u_owner[i] = FERAL
    for i in range(MAX_EGGS):
        if s.e_alive[i] and s.e_owner[i] == n:
            s.e_owner[i] = FERAL
    s.counters[LOST_OUTPOSTS] += 1
    _event(s, OUTPOST_LOST, 0, 0, s.n_y[n], s.n_x[n], s.n_y[n], s.n_x[n], 1)


@njit(cache=True)
def _step_cerebrate(s, n, py, px):
    """Attempt one 8-neighbor crawl step along (py, px), respecting terrain and node spacing."""
    y, x = s.n_y[n], s.n_x[n]
    best_score, by, bx = 0.15, y, x
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ty, tx = y + dy, x + dx
            if not _inside(ty, tx) or s.terrain[ty, tx] != LAND:
                continue
            blocked = False
            for other in range(MAX_NODES):
                if other != n and s.n_alive[other]:
                    cur_d = np.hypot(s.n_y[other] - y, s.n_x[other] - x)
                    new_d = np.hypot(s.n_y[other] - ty, s.n_x[other] - tx)
                    if new_d < CEREBRATE_MIN_SEP and new_d < cur_d + 1e-6:
                        blocked = True
                        break
            if blocked:
                continue
            score = (dy * py + dx * px) / np.hypot(float(dy), float(dx))
            if score > best_score:
                best_score, by, bx = score, ty, tx
    if by != y or bx != x:
        s.n_y[n], s.n_x[n] = by, bx
        return True
    return False


@njit(cache=True)
def _creep_harvest(s, n):
    """Rooted Cerebrate mycelium siphons ripe grass & carcasses within CREEP_RADIUS straight into hive store."""
    cy, cx = int(s.n_y[n]), int(s.n_x[n])
    r = CREEP_RADIUS
    r2 = r * r
    gained = 0.0
    y0, y1 = max(0, cy - r), min(SIZE, cy + r + 1)
    x0, x1 = max(0, cx - r), min(SIZE, cx + r + 1)
    for y in range(y0, y1):
        dy = y - cy
        for x in range(x0, x1):
            dx = x - cx
            if dy * dy + dx * dx > r2 or s.terrain[y, x] != LAND:
                continue
            rem = CREEP_CAP - gained
            if rem <= 1e-6:
                break
            if s.meat[y, x] > 0.02:
                take = min(s.meat[y, x], CREEP_MEAT_RATE, rem / MEAT_VALUE)
                if take > 0.0:
                    s.meat[y, x] -= take
                    val = take * MEAT_VALUE
                    gained += val
                    s.gathered[1] += val
                    rem = CREEP_CAP - gained
            if rem > 1e-6 and s.food[y, x] > CREEP_STUBBLE:
                take = min(s.food[y, x] - CREEP_STUBBLE, CREEP_PLANT_RATE, rem / PLANT_VALUE)
                if take > 0.0:
                    s.food[y, x] -= take
                    val = take * PLANT_VALUE
                    gained += val
                    s.gathered[0] += val
        if gained >= CREEP_CAP - 1e-6:
            break
    if gained > 0.0:
        space = max(0.0, STORE_CAP - s.store[0])
        stored = min(gained, space)
        s.store[0] += stored
        s.n_inflow[n] += stored
        if s.n_age[n] <= OUTPOST_JUDGE_TICKS:
            s.ledger[s.n_brood[n], 0] += stored
    return gained


@njit(cache=True)
def _outposts_live(s):
    s.n_inflow[0] *= 0.995
    if s.n_hp[0] < CORE_HP:
        s.n_hp[0] = min(CORE_HP, s.n_hp[0] + CORE_REGEN)
    for n in range(1, MAX_NODES):
        if not s.n_alive[n]:
            continue
        s.n_age[n] += 1
        s.n_inflow[n] *= 0.995
        py, px = float(s.n_pull[n, 0]), float(s.n_pull[n, 1])
        mag = np.hypot(py, px)
        if mag >= CEREBRATE_DEADZONE and s.store[0] >= CEREBRATE_MOVE_UPKEEP:
            s.n_moving[n] = True
            s.store[0] -= CEREBRATE_MOVE_UPKEEP
            if s.n_age[n] <= OUTPOST_JUDGE_TICKS:
                s.ledger[s.n_brood[n], 1] += CEREBRATE_MOVE_UPKEEP
            s.n_acc[n] += CEREBRATE_SPEED * min(1.0, mag)
            if s.n_acc[n] >= 1.0:
                s.n_acc[n] -= 1.0
                _step_cerebrate(s, n, py / mag, px / mag)
        else:
            s.n_moving[n] = False
            s.n_acc[n] *= 0.85
            _creep_harvest(s, n)
            if s.store[0] >= OUTPOST_UPKEEP:
                s.store[0] -= OUTPOST_UPKEEP
                if s.n_age[n] <= OUTPOST_JUDGE_TICKS:
                    s.ledger[s.n_brood[n], 1] += OUTPOST_UPKEEP
                s.n_hp[n] = min(OUTPOST_HP, s.n_hp[n] + 0.01)
            else:
                s.n_hp[n] -= 0.02
        if s.n_hp[n] <= 0:
            _lose_outpost(s, n)


@njit(cache=True)
def _drop_meat(s, y, x, amount, radius=1):
    side = 2 * radius + 1
    per_tile = amount / (side * side)
    for yy in range(max(0, y - radius), min(SIZE, y + radius + 1)):
        for xx in range(max(0, x - radius), min(SIZE, x + radius + 1)):
            if s.terrain[yy, xx] == LAND:
                s.meat[yy, xx] = min(3.0, s.meat[yy, xx] + per_tile)


@njit(cache=True)
def _bulk(s, i):
    """How grown a critter is. Only behemoths are ever small, and theirs is kept as their energy."""
    return s.c_energy[i] if s.c_kind[i] == BEHEMOTH else 1.0


@njit(cache=True)
def _palisade(s, cy, cx, build):
    """Build or clear a compact 4-corner palisade (5x5, radius 2) around a human camp."""
    for dy in (-2, 2):
        for dx in (-2, 2):
            yy, xx = cy + dy, cx + dx
            if not _inside(yy, xx):
                continue
            if build:
                if _free(s, yy, xx) and s.egg[yy, xx] == 0 and not _on_node(s, yy, xx):
                    s.terrain[yy, xx] = WALL
                    s.food[yy, xx] = 0
                    s.meat[yy, xx] = 0
            elif s.terrain[yy, xx] == WALL:
                s.terrain[yy, xx] = LAND
                s.fertility[yy, xx] = max(s.fertility[yy, xx], 0.25)


@njit(cache=True)
def _orphan_colony(s, c):
    """Sever all settlers, soldiers, and siege tanks from a dead/replaced camp so they can never re-attach to slot c."""
    for i in range(MAX_CRITTERS):
        k = s.c_kind[i]
        if (k == SETTLER or k == SOLDIER or k == TANK) and s.c_home[i] == c:
            s.c_home[i] = -1


def sanitize_colonies(s):
    """Clean up pre-fix glitched excess settlers/soldiers/tanks bound to reused colony slots on load."""
    removed = 0
    for i in range(MAX_CRITTERS):
        k = int(s.c_kind[i])
        if k == SETTLER or k == SOLDIER or k == TANK:
            c = int(s.c_home[i])
            if not (0 <= c < MAX_COLONIES and s.colonies[c, C_ALIVE] > 0):
                s.c_home[i] = -1
    for c in range(MAX_COLONIES):
        if s.colonies[c, C_ALIVE] <= 0:
            continue
        cy, cx = float(s.colonies[c, C_Y]), float(s.colonies[c, C_X])
        mil = float(s.colonies[c, C_GENE + H_MILITANCY])
        for kind, cap in ((SETTLER, _camp_max_settlers(mil)), (SOLDIER, _camp_max_soldiers(mil)), (TANK, 1)):
            members = [i for i in range(MAX_CRITTERS) if s.c_kind[i] == kind and s.c_home[i] == c]
            if len(members) > cap:
                members.sort(key=lambda i: (float(s.c_y[i]) - cy) ** 2 + (float(s.c_x[i]) - cx) ** 2)
                for i in members[cap:]:
                    y, x = int(s.c_y[i]), int(s.c_x[i])
                    if s.occ[y, x] == -(i + 1):
                        s.occ[y, x] = 0
                    s.c_kind[i] = NONE
                    s.c_home[i] = -1
                    removed += 1
    return removed


@njit(cache=True)
def kill_critter(s, i):
    kind, y, x = s.c_kind[i], s.c_y[i], s.c_x[i]
    s.occ[y, x] = 0
    drop = CRITTER_MEAT[kind] * _bulk(s, i)
    if kind == CAMP:
        c = s.c_home[i]
        if 0 <= c < MAX_COLONIES and s.colonies[c, C_ALIVE] > 0:
            _record_colony_fitness(s, c)
            drop += s.colonies[c, C_STORE] * COLONY_PLUNDER_SCALE
            _palisade(s, int(s.colonies[c, C_Y]), int(s.colonies[c, C_X]), False)
            s.colonies[c, :] = 0.0
            _orphan_colony(s, c)
        _drop_meat(s, y, x, drop, 2)
    else:
        _drop_meat(s, y, x, drop, 1)
    s.c_kind[i] = NONE


@njit(cache=True)
def _kill_unit(s, i, reward, done, counter):
    y, x = s.u_y[i], s.u_x[i]
    if counter != HUNTED:
        event = OLD_AGE if counter == AGED_OUT else FAMINE if counter == STARVED else LIGHTNING
        _event(s, event, 0, i + 1, y, x, y, x, 1)
    if counter != SMITTEN:
        squad = s.u_kind[i] * STRAINS + s.u_strain[i]
        cause = 2 if counter == AGED_OUT else 1 if counter == HUNTED else 0
        s.losses[squad, cause] += 1
    # A natural death ends the trajectory without teaching that this location was dangerous.
    if counter != AGED_OUT:
        s.casualties[y, x] = min(1.0, s.casualties[y, x] + (1.0 if counter == HUNTED else 0.45))
        reward[i] += REWARD_DEATH
    s.u_alive[i] = False
    s.occ[y, x] = 0
    # Whatever it carried spills where it fell.
    s.food[y, x] = min(1.0, s.food[y, x] + s.u_cargo[i])
    s.u_cargo[i] = 0
    done[i] = True
    s.counters[counter] += 1


# ---------------------------------------------------------------------------
# One tick
# ---------------------------------------------------------------------------


@njit(cache=True)
def nudge(s):
    """How much of the training wheels is left: 1 for a young hive, 0 for a grown one."""
    start, end = NUDGE_FADES
    return min(1.0, max(0.0, (end - s.clock[TICK]) / (end - start)))


@njit(cache=True)
def snack_floor(s, i):
    # A critically hungry drone can break rationing. Always use this same rule in the action mask.
    maximum = trait_max_energy(s.u_kind[i], s.u_traits[i, T_HAUL])
    return RESERVE if s.u_energy[i] < 0.2 * maximum else s.reserve[0]


@njit(cache=True)
def _unit_act(s, i, action, signal, reward):
    y, x, kind = s.u_y[i], s.u_x[i], s.u_kind[i]
    bite = s.u_traits[i, T_BITE]
    shell = s.u_traits[i, T_SHELL]
    haul = s.u_traits[i, T_HAUL]
    sight = s.u_traits[i, T_SIGHT]
    cost = trait_upkeep(bite, shell, haul, sight)

    if action == EAT:
        room = max(0.0, trait_max_energy(kind, haul) - s.u_energy[i])
        take, gain = 0.0, 0.0
        if s.meat[y, x] > 0.01:
            t_meat = min(s.meat[y, x], BITE, room / MEAT_ENERGY)
            s.meat[y, x] -= t_meat
            take += t_meat
            gain += t_meat * MEAT_ENERGY
        if kind == WORKER and take < BITE and room - gain > 1e-6:
            t_food = min(s.food[y, x], BITE - take, (room - gain) / FOOD_ENERGY)
            s.food[y, x] -= t_food
            take += t_food
            gain += t_food * FOOD_ENERGY
        if take < BITE and _at_nest(s, y, x) and room - gain > 1e-6:  # nothing here to eat: turn to the store
            more = max(0.0, min(s.store[0] - snack_floor(s, i), BITE - take, (room - gain) / STORE_ENERGY))
            s.store[0] -= more
            gain += more * STORE_ENERGY
        s.u_energy[i] += gain
        reward[i] += REWARD_FOOD * gain

    elif action <= RIGHT:
        cost += trait_move_cost(bite, shell, haul)
        dy, dx = _direction(action - 1)
        if _free(s, y + dy, x + dx):
            up = s.elevation[y + dy, x + dx] - s.elevation[y, x]
            if up > 0:
                cost += UPHILL_COST * up
            if s.u_cargo[i] > 0:
                closer = nearest_node(s, y, x)[1] - nearest_node(s, y + dy, x + dx)[1]
                reward[i] += (REWARD_HOMEWARD + NUDGE_HOMEWARD * nudge(s)) * s.u_cargo[i] * closer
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
            prey = s.c_kind[target]
            ty, tx = s.c_y[target], s.c_x[target]
            raw_dmg = trait_damage(kind, bite) * elev_combat_mult(s, y, x, ty, tx)
            if prey == TANK:
                raw_dmg = max(TANK_MIN_DAMAGE, raw_dmg - TANK_ARMOR)
            damage = min(raw_dmg, s.c_hp[target])
            s.c_hp[target] -= damage
            killed = s.c_hp[target] <= 1e-6
            reward[i] += REWARD_DAMAGE * damage + (REWARD_KILL[prey] * _bulk(s, target) if killed else 0.0)
            s.combat[ty, tx] = min(1.0, s.combat[ty, tx] + (1.0 if killed else 0.5))
            if s.u_age[i] <= JUDGE_TICKS:
                _credit(s, s.u_brood[i], KILL_VALUE[prey] * damage / CRITTER_HP[prey])
            owner = s.u_owner[i]
            if owner > 0 and s.n_alive[owner] and s.n_age[owner] <= OUTPOST_JUDGE_TICKS:
                _credit(s, s.n_brood[owner], OUTPOST_COMBAT_SHARE * KILL_VALUE[prey] * damage / CRITTER_HP[prey])
            if prey == SETTLER or prey == SOLDIER or prey == CAMP or prey == TANK:
                c = s.c_home[target]
                if 0 <= c < MAX_COLONIES and s.colonies[c, 0] > 0:
                    s.colonies[c, 4] = COLONY_ALARM_TICKS
                    s.colonies[c, 5], s.colonies[c, 6] = y, x
                if prey == CAMP and not killed:
                    _drop_meat(s, ty, tx, 0.45)  # chipping a camp spills plunder immediately
            _event(s, HIT, i + 1, -target - 1, y, x, ty, tx, prey if killed else 0)
            if killed:
                c_slot = (KILLED_GRAZERS if prey == GRAZER else KILLED_STALKERS if prey == STALKER
                          else KILLED_GUARDIANS if prey == GUARDIAN else KILLED_BEHEMOTHS if prey == BEHEMOTH
                          else KILLED_SETTLERS if prey == SETTLER else KILLED_SOLDIERS if prey == SOLDIER
                          else KILLED_TANKS if prey == TANK else CAMPS_SACKED)
                s.counters[c_slot] += 1
                kill_critter(s, target)

    elif kind == WORKER:  # GATHER
        room = trait_cargo(kind, haul) - s.u_cargo[i]
        gbite = trait_gather(kind, haul)
        if s.meat[y, x] > 0.02:
            take = min(s.meat[y, x], gbite, room / MEAT_VALUE)
            s.meat[y, x] -= take
            take *= MEAT_VALUE
            s.gathered[1] += take
        else:
            take = min(s.food[y, x], gbite, room / PLANT_VALUE)
            s.food[y, x] -= take
            take *= PLANT_VALUE
            s.gathered[0] += take
        s.u_cargo[i] += take
        reward[i] += (REWARD_GATHER + NUDGE_GATHER * nudge(s)) * take

    if s.u_cargo[i] > 0:
        if _at_nest(s, y, x):
            n, _ = nearest_node(s, y, x)
            load = min(s.u_cargo[i], max(0.0, STORE_CAP - s.store[0]))
            s.n_inflow[n] += load
            s.delivered[0] += load
            s.counters[DELIVERIES] += 1
            s.u_cargo[i] = 0
            s.store[0] = min(STORE_CAP, s.store[0] + load)
            reward[i] += REWARD_DELIVER * load
            if s.u_age[i] <= JUDGE_TICKS:
                _credit(s, s.u_brood[i], load)
            if n > 0 and s.n_age[n] <= OUTPOST_JUDGE_TICKS:
                _credit(s, s.n_brood[n], OUTPOST_SHARE * load)

    if signal > 0:
        cost += SIGNAL_COST
        s.pher[signal - 1, y, x] = min(1.0, s.pher[signal - 1, y, x] + PHER_DEPOSIT)
    s.u_energy[i] -= cost + STORM_COST * s.weather[1, y, x]


@njit(cache=True)
def _critter_can_enter(s, kind, y, x):
    if not _free(s, y, x):
        return False
    if kind == STALKER and _near_core(s, y, x, SANCTUARY):
        return False
    if (kind == SOLDIER or kind == TANK) and y == s.core[0] and x == s.core[1]:
        return False
    return True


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
def _hunts(kind):
    return kind == STALKER or kind == GUARDIAN or kind == SOLDIER or kind == TANK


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
                if (o > 0 and from_units) or (o < 0 and from_stalkers and _hunts(s.c_kind[-o - 1])):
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
    chill = winter_chill(s)
    r = int(s.c_vision[i])
    nearest = 99
    for yy in range(max(0, y - r), min(SIZE, y + r + 1)):
        for xx in range(max(0, x - r), min(SIZE, x + r + 1)):
            o = s.occ[yy, xx]
            if o > 0 or (o < 0 and _hunts(s.c_kind[-o - 1])):
                nearest = min(nearest, max(abs(yy - y), abs(xx - x)))
    # Bold grazers let things get closer; in winter torpor they flee more sluggishly.
    if nearest <= s.c_vision[i] * (1 - 0.5 * s.c_bold[i]) and np.random.random() > 0.08:
        s.c_acc[i] += s.c_speed[i] * (1.0 - 0.35 * chill)
        while s.c_acc[i] >= 1:
            s.c_acc[i] -= 1
            _flee(s, i, s.c_vision[i], True, True)
            ny, nx = s.c_y[i], s.c_x[i]
            if s.c_energy[i] < 0.95 and s.food[ny, nx] > GRAZER_STUBBLE:
                take = min(s.food[ny, nx] - GRAZER_STUBBLE, GRAZER_MOVE_BITE)
                s.food[ny, nx] -= take
                s.c_energy[i] = min(1.25, s.c_energy[i] + take * GRAZER_FOOD_ENERGY * 0.5)
        return

    # Winter torpor: hunker down most ticks instead of burning energy wandering barren steppe.
    if chill > 0.0 and np.random.random() < 0.55 * chill:
        s.c_dy[i] = s.c_dx[i] = 0
        return

    if s.food[y, x] > GRAZER_STUBBLE + 0.01 and s.c_energy[i] < 1.2:
        take = min(s.food[y, x] - GRAZER_STUBBLE, GRAZER_BITE)
        s.food[y, x] -= take
        s.c_energy[i] += take * GRAZER_FOOD_ENERGY
        s.c_dy[i] = s.c_dx[i] = 0
        return
    if np.random.random() < 0.55:
        # Sniff grass nearby and rain on the horizon so herds migrate between blooms instead of starving in steppe.
        best, best_food = -1, s.food[y, x] * 2.2 + 0.04
        for k in range(4):
            dy, dx = _direction(k)
            if not _free(s, y + dy, x + dx):
                continue
            score = 0.0
            for step in range(1, 5):
                yy, xx = y + dy * step, x + dx * step
                if yy < 0 or yy >= SIZE or xx < 0 or xx >= SIZE or s.terrain[yy, xx] != LAND:
                    break
                score += s.food[yy, xx] * (1.0 - 0.15 * (step - 1))
            # Smell distant rain / lush pasture 8 and 16 tiles out (wildebeest migration).
            for far in (8, 16):
                yy, xx = y + dy * far, x + dx * far
                if 0 <= yy < SIZE and 0 <= xx < SIZE and s.terrain[yy, xx] == LAND:
                    score += 0.35 * s.food[yy, xx] + 0.45 * s.weather[0, yy, xx]
            if score > best_food:
                best, best_food = k, score
        if best >= 0:
            dy, dx = _direction(best)
            _critter_move(s, i, dy, dx)
        else:
            _wander(s, i)
        # Hungry migrating grazers still nibble grass beneath them, but full grazers don't shred lawns.
        ny, nx = s.c_y[i], s.c_x[i]
        if s.c_energy[i] < 0.95 and s.food[ny, nx] > GRAZER_STUBBLE:
            take = min(s.food[ny, nx] - GRAZER_STUBBLE, GRAZER_MOVE_BITE)
            s.food[ny, nx] -= take
            s.c_energy[i] = min(1.25, s.c_energy[i] + take * GRAZER_FOOD_ENERGY)


@njit(cache=True)
def _thank_guards(s, y, x, respected, reward):
    """A stalker was just turned away here. Thank each fighter without whom it would not have been."""
    total = _pack_count(s, y, x)
    for yy in range(max(0, y - PACK_RADIUS), min(SIZE, y + PACK_RADIUS + 1)):
        for xx in range(max(0, x - PACK_RADIUS), min(SIZE, x + PACK_RADIUS + 1)):
            j = s.occ[yy, xx] - 1
            if j >= 0 and s.u_kind[j] == FIGHTER:
                if total - trait_pack_weight(FIGHTER, s.u_traits[j, T_BITE], s.u_traits[j, T_SHELL]) < respected:
                    reward[j] += REWARD_GUARD
                    if s.u_age[j] <= JUDGE_TICKS:
                        _credit(s, s.u_brood[j], GUARD_VALUE)
                    owner = s.u_owner[j]
                    if owner > 0 and s.n_alive[owner] and s.n_age[owner] <= OUTPOST_JUDGE_TICKS:
                        _credit(s, s.n_brood[owner], OUTPOST_COMBAT_SHARE * GUARD_VALUE)


@njit(cache=True)
def _stalker_act(s, i, reward, done):
    y, x = s.c_y[i], s.c_x[i]
    respected = PACK_SIZE + int(s.c_bold[i] * 2)
    night = is_night(s)
    # Stalkers are nocturnal: sluggish and cautious by day, fast and aggressive at night.
    s.c_acc[i] += s.c_speed[i] * (1.20 if night else 0.55)
    hungry = STALKER_HUNGRY if night else STALKER_HUNGRY * 0.75

    if _pack_count(s, y, x) >= respected:
        if s.c_energy[i] < hungry:
            _thank_guards(s, y, x, respected, reward)
        while s.c_acc[i] >= 1:
            s.c_acc[i] -= 1
            _flee(s, i, s.c_vision[i], True, False)
        return

    # What to hunt: 1 drone, 2 grazer, 3 egg, 4 outpost. Guarded prey is left alone.
    prey, j, best, spared = 0, 0, 1e9, False
    if s.c_energy[i] < hungry:
        r = int(s.c_vision[i])
        for yy in range(max(0, y - r), min(SIZE, y + r + 1)):
            for xx in range(max(0, x - r), min(SIZE, x + r + 1)):
                o = s.occ[yy, xx]
                found, slot = 0, 0
                if o > 0:
                    found, slot = 1, o - 1
                elif o < 0 and s.c_kind[-o - 1] == GRAZER:
                    found, slot = 2, -o - 1
                elif s.egg[yy, xx] > 0:
                    found, slot = 3, s.egg[yy, xx] - 1
                if found == 0:
                    continue
                d = abs(yy - y) + abs(xx - x)
                if d >= best:
                    continue
                if found != 2:
                    if _near_core(s, yy, xx, SANCTUARY):
                        continue
                    if _pack_count(s, yy, xx) >= respected:
                        if not spared:  # one thank-you per stalker per tick
                            spared = True
                            _thank_guards(s, yy, xx, respected, reward)
                        continue
                prey, j, best = found, slot, d
        for n in range(1, MAX_NODES):
            if s.n_alive[n]:
                d = abs(s.n_y[n] - y) + abs(s.n_x[n] - x)
                if d <= r and d < best:
                    if _pack_count(s, s.n_y[n], s.n_x[n]) < respected:
                        prey, j, best = 4, n, d
                    elif not spared:
                        spared = True
                        _thank_guards(s, s.n_y[n], s.n_x[n], respected, reward)

    while s.c_acc[i] >= 1:
        s.c_acc[i] -= 1
        y, x = s.c_y[i], s.c_x[i]
        if prey == 0:
            if np.random.random() < 0.4:
                _wander(s, i)
            continue
        if prey == 1:
            ty, tx = s.u_y[j], s.u_x[j]
        elif prey == 2:
            ty, tx = s.c_y[j], s.c_x[j]
        elif prey == 3:
            ty, tx = s.e_y[j], s.e_x[j]
        else:
            ty, tx = s.n_y[j], s.n_x[j]
        if max(abs(ty - y), abs(tx - x)) <= 1:
            if np.random.random() < STALKER_BITE_CHANCE:
                _stalker_bite(s, i, prey, j, ty, tx, reward, done)
            s.c_acc[i] = 0  # one lunge per tick, however fast it is
            return
        _approach(s, i, ty, tx)


@njit(cache=True)
def _approach(s, i, ty, tx):
    y, x = s.c_y[i], s.c_x[i]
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
def _bite_drone(s, i, j, damage, reward, done):
    ty, tx = s.u_y[j], s.u_x[j]
    scaled = damage * elev_combat_mult(s, s.c_y[i], s.c_x[i], ty, tx)
    s.u_hp[j] -= scaled
    dead = s.u_hp[j] <= 0
    if dead:
        _kill_unit(s, j, reward, done, HUNTED)
    _event(s, BITE_DRONE, -i - 1, j + 1, s.c_y[i], s.c_x[i], ty, tx, int(dead))
    return dead


@njit(cache=True)
def _stalker_bite(s, i, prey, j, ty, tx, reward, done):
    y, x = s.c_y[i], s.c_x[i]
    if prey == 1:
        if _bite_drone(s, i, j, STALKER_DAMAGE, reward, done):
            s.c_energy[i] += STALKER_MEAL
    elif prey == 2:
        s.c_hp[j] -= STALKER_DAMAGE
        dead = s.c_hp[j] <= 0
        if dead:
            s.occ[ty, tx] = 0
            s.c_kind[j] = NONE
            s.c_energy[i] += STALKER_MEAL
        _event(s, BITE_GRAZER, -i - 1, -j - 1, y, x, ty, tx, int(dead))
    elif prey == 3:
        _credit(s, s.e_brood[j], -RAID_LOSS)
        _remove_egg(s, j)
        s.c_energy[i] += EGG_MEAL
        s.counters[EGGS_EATEN] += 1
        _event(s, EGG_EATEN, -i - 1, 0, y, x, ty, tx, 1)
    else:
        s.n_hp[j] -= STALKER_DAMAGE
        s.c_energy[i] += 0.1
        if s.n_hp[j] <= 0:
            _lose_outpost(s, j)


@njit(cache=True)
def _guardian_act(s, i, reward, done):
    """Slow and deadly. Holds the heart of its bloom and never runs."""
    y, x = s.c_y[i], s.c_x[i]
    hy, hx = int(s.blooms[s.c_home[i], 0]), int(s.blooms[s.c_home[i], 1])
    target, best = -1, 99
    r = int(s.c_vision[i])
    for yy in range(max(0, y - r), min(SIZE, y + r + 1)):
        for xx in range(max(0, x - r), min(SIZE, x + r + 1)):
            if s.occ[yy, xx] > 0 and max(abs(yy - hy), abs(xx - hx)) <= GUARDIAN_LEASH:
                d = max(abs(yy - y), abs(xx - x))
                if d < best:
                    target, best = s.occ[yy, xx] - 1, d
    if target >= 0 and best <= 1:
        if np.random.random() < GUARDIAN_BITE_CHANCE:
            _bite_drone(s, i, target, GUARDIAN_DAMAGE, reward, done)
        return
    s.c_acc[i] += s.c_speed[i]
    if s.c_acc[i] >= 1:
        s.c_acc[i] -= 1
        if target >= 0:
            _approach(s, i, s.u_y[target], s.u_x[target])
        elif max(abs(y - hy), abs(x - hx)) > 3:
            _approach(s, i, hy, hx)


@njit(cache=True)
def _behemoth_act(s, i, reward, done):
    """Ambles along with its herd. Once hurt, it stands its ground and kicks whoever is closest."""
    y, x = s.c_y[i], s.c_x[i]
    if s.c_hp[i] < CRITTER_HP[BEHEMOTH] * _bulk(s, i) - 0.01:
        n, target = 0, -1
        for yy in range(max(0, y - 1), min(SIZE, y + 2)):
            for xx in range(max(0, x - 1), min(SIZE, x + 2)):
                if s.occ[yy, xx] > 0:
                    n += 1
                    if np.random.randint(n) == 0:
                        target = s.occ[yy, xx] - 1
        if target >= 0:
            if np.random.random() < BEHEMOTH_KICK_CHANCE:
                _bite_drone(s, i, target, BEHEMOTH_DAMAGE * _bulk(s, i), reward, done)
            return
    s.c_acc[i] += s.c_speed[i]
    if s.c_acc[i] < 1:
        return
    s.c_acc[i] -= 1
    hy, hx = int(s.herds[s.c_home[i], 0]), int(s.herds[s.c_home[i], 1])
    if max(abs(y - hy), abs(x - hx)) > HERD_SPREAD:
        _approach(s, i, hy, hx)
    elif np.random.random() < 0.3:
        _wander(s, i)
    ny, nx = s.c_y[i], s.c_x[i]
    if s.food[ny, nx] > 0.03:
        s.food[ny, nx] -= min(s.food[ny, nx] - 0.03, BEHEMOTH_BITE * _bulk(s, i))


@njit(cache=True)
def _pasture(s):
    """Somewhere on land for a herd to go, away from the Overmind."""
    near = DRILL_DISTANCE if s.drill[0] else HERD_DISTANCE
    reach = DRILL_REACH if s.drill[0] else FIRST_REACH if s.clock[TICK] == 0 else SIZE
    y, x = s.core[0], s.core[1]
    for _ in range(1000):
        yy, xx = np.random.randint(8, SIZE - 8), np.random.randint(8, SIZE - 8)
        if s.mainland[yy, xx] and s.terrain[yy, xx] == LAND and s.fertility[yy, xx] > 0.1 and _near_core(s, yy, xx, reach) and not _near_core(
                s, yy, xx, near):
            return yy, xx
    return y, x


@njit(cache=True)
def _join_herd(s, h, y, x, size=1.0):
    if not place_wild_critter(s, BEHEMOTH, y, x):
        return False
    i = -s.occ[y, x] - 1
    s.c_home[i], s.c_energy[i], s.c_hp[i] = h, size, CRITTER_HP[BEHEMOTH] * size
    return True


@njit(cache=True)
def _found_herd(s, h):
    y, x = _pasture(s)
    s.herds[h, 0], s.herds[h, 1], s.herds[h, 2], s.herds[h, 3], s.herds[h, 4] = y, x, y, x, 0
    placed = 0
    for _ in range(200):
        if placed == HERD_START:
            break
        yy, xx = y + np.random.randint(-4, 5), x + np.random.randint(-4, 5)
        if _inside(yy, xx) and s.mainland[yy, xx]:
            placed += _join_herd(s, h, yy, xx, CALF if placed < CALVES else 1.0)


@njit(cache=True)
def _herds_live(s):
    """Herds move on with the seasons, grow slowly, and take long to come back once wiped out."""
    size = np.zeros(HERDS, np.int64)
    for i in range(MAX_CRITTERS):
        if s.c_kind[i] == BEHEMOTH:
            size[s.c_home[i]] += 1
    for h in range(HERDS):
        herd = s.herds[h]
        if s.clock[TICK] % (YEAR // 4) == 0:
            herd[2], herd[3] = _pasture(s)
        far = np.sqrt((herd[2] - herd[0]) ** 2 + (herd[3] - herd[1]) ** 2)
        if far > 1:
            herd[0] += HERD_PACE * (herd[2] - herd[0]) / far
            herd[1] += HERD_PACE * (herd[3] - herd[1]) / far
        herd[4] = 0 if size[h] >= 2 else herd[4] + 1
        if herd[4] > RETURN_TICKS:
            _found_herd(s, h)
    for i in range(MAX_CRITTERS):
        if s.c_kind[i] == BEHEMOTH:
            h = s.c_home[i]
            if s.c_energy[i] >= 1 and size[h] >= 5 and np.random.random() < 0.00025 * (size[h] - 4):
                kill_critter(s, i)  # elder turnover drops wild carrion and prevents 40/40 saturation
                size[h] -= 1
                continue
            if s.c_energy[i] >= 1 and 2 <= size[h] < HERD_MAX and np.random.random() < BREEDING:
                dy, dx = _direction(np.random.randint(4))
                size[h] += _join_herd(s, h, s.c_y[i] + dy, s.c_x[i] + dx, CALF)


@njit(cache=True)
def _camp_max_settlers(militancy):
    return int(round(4.0 - 2.0 * militancy))


@njit(cache=True)
def _camp_max_soldiers(militancy):
    return int(round(1.0 + 2.0 * militancy))


@njit(cache=True)
def _camp_raid_store(militancy):
    return 8.5 - 4.0 * militancy


@njit(cache=True)
def human_escalation_tier(s):
    """Human mobilization tier driven by sacked camps (extensible hook for future human tech).

    0: Peaceful frontier settlers (defensive garrison only, no Crusades or Siege Tanks).
    1: Mechanized mobilization (after 1st camp lost: Heavy Crusades + new camps start with a Siege Tank).
    2: Total War (after 3+ camps lost: +1 max soldier per camp and 2x faster Crusade mobilization).
    """
    lost = s.counters[CAMPS_SACKED]
    if lost >= COLONY_TOTAL_WAR_CAMPS:
        return 2
    if lost >= COLONY_ESCALATE_CAMPS:
        return 1
    return 0


@njit(cache=True)
def _camp_max_hp(fortify):
    return 12.0 + 10.0 * fortify


@njit(cache=True)
def _camp_expand_cost(fortify):
    return 11.0 + 6.0 * fortify


@njit(cache=True)
def _camp_repair_rate(fortify):
    return 0.015 + 0.020 * fortify


@njit(cache=True)
def _camp_soldier_hp(fortify):
    return 2.6 + 1.8 * fortify


@njit(cache=True)
def _camp_tank_hp(fortify):
    return 7.5 + 3.0 * fortify


@njit(cache=True)
def _camp_soldier_speed(fortify):
    return 1.18 - 0.20 * fortify


@njit(cache=True)
def _camp_soldier_vision(agility):
    return 5.5 + 3.0 * agility


@njit(cache=True)
def _camp_soldier_leash(agility):
    return 10 + int(10.0 * agility)


@njit(cache=True)
def _camp_soldier_damage(agility):
    return 0.55 - 0.18 * agility


@njit(cache=True)
def _camp_settler_speed(agility):
    return 0.75 + 0.35 * agility


@njit(cache=True)
def _camp_settler_reach(agility):
    return 14 + int(8.0 * agility)


@njit(cache=True)
def _camp_settler_cargo(agility):
    return 0.75 - 0.30 * agility


def human_archetype(genes):
    """Readable strain label from a camp's 5-gene vector (for UI and diagnostics)."""
    mil, fort, noc, high, agi = [float(x) for x in genes]
    prefix = "Highland" if high >= 0.65 else ("Valley" if high <= 0.35 else ("Nocturnal" if noc >= 0.65 else ""))
    if mil >= 0.65:
        role = "Raiders"
    elif fort >= 0.65:
        role = "Citadel"
    elif noc >= 0.65 and prefix != "Nocturnal":
        role = "Night-Watch"
    elif agi >= 0.65:
        role = "Scouts"
    elif mil <= 0.35:
        role = "Settlers"
    else:
        role = "Balanced"
    return f"{prefix} {role}".strip()


@njit(cache=True)
def _record_colony_fitness(s, c):
    """Record a camp's Darwinian reproductive success into the mainland gene pool with niche-crowding."""
    fit = s.colonies[c, C_AGE] / 1000.0 + 2.5 * s.colonies[c, C_OFFSPRING] + 0.15 * s.colonies[c, C_HARVESTED]
    if fit <= 0.05:
        return
    # Soft recency decay lets the pool track the current Overmind rather than freezing on old wins.
    for p in range(HUMAN_POOL_SIZE):
        if s.human_pool[p, POOL_USED] > 0:
            s.human_pool[p, POOL_FIT] *= HUMAN_POOL_DECAY
    # Niche-crowding: if a genetically close lineage already occupies a slot, update that niche
    # instead of overwriting a different archetype. Prevents monoculture collapse across all 16 slots.
    niche_slot = -1
    niche_dist = HUMAN_NICHE_RADIUS
    for p in range(HUMAN_POOL_SIZE):
        if s.human_pool[p, POOL_USED] == 0:
            continue
        d = 0.0
        for g in range(H_TRAITS):
            diff = abs(s.human_pool[p, g] - s.colonies[c, C_GENE + g])
            if diff > d:
                d = diff
        if d < niche_dist:
            niche_dist = d
            niche_slot = p
    if niche_slot >= 0:
        if fit >= s.human_pool[niche_slot, POOL_FIT]:
            for g in range(H_TRAITS):
                s.human_pool[niche_slot, g] = s.colonies[c, C_GENE + g]
            s.human_pool[niche_slot, POOL_FIT] = fit
            s.human_pool[niche_slot, POOL_GEN] = max(s.human_pool[niche_slot, POOL_GEN], s.colonies[c, C_GEN])
        else:
            s.human_pool[niche_slot, POOL_FIT] = 0.7 * s.human_pool[niche_slot, POOL_FIT] + 0.3 * fit
        return
    target = -1
    worst_fit = 1e18
    best_idx = 0
    best_fit = -1.0
    for p in range(HUMAN_POOL_SIZE):
        if s.human_pool[p, POOL_USED] == 0:
            target = p
            break
        f = s.human_pool[p, POOL_FIT]
        if f < worst_fit:
            worst_fit = f
            target = p
        if f > best_fit:
            best_fit = f
            best_idx = p
    if s.human_pool[target, POOL_USED] > 0 and fit < worst_fit:
        if np.random.random() < 0.10 and fit > 0.35:
            cand = np.random.randint(HUMAN_POOL_SIZE)
            if cand != best_idx:
                target = cand
            else:
                return
        else:
            return
    for g in range(H_TRAITS):
        s.human_pool[target, g] = s.colonies[c, C_GENE + g]
    s.human_pool[target, POOL_FIT] = fit
    s.human_pool[target, POOL_GEN] = s.colonies[c, C_GEN]
    s.human_pool[target, POOL_USED] = 1.0


@njit(cache=True)
def _tournament_pick(s):
    best = -1
    best_fit = -1.0
    for _ in range(3):
        idx = np.random.randint(HUMAN_POOL_SIZE)
        if s.human_pool[idx, POOL_USED] > 0 and s.human_pool[idx, POOL_FIT] > best_fit:
            best_fit = s.human_pool[idx, POOL_FIT]
            best = idx
    if best < 0:
        for p in range(HUMAN_POOL_SIZE):
            if s.human_pool[p, POOL_USED] > 0:
                return p
    return best


@njit(cache=True)
def _pick_human_genome(s, parent_slot):
    """Select a camp genome via local fission mutation or mainland tournament crossover."""
    genes = np.empty(H_TRAITS, np.float64)
    if parent_slot >= 0 and parent_slot < MAX_COLONIES and s.colonies[parent_slot, C_ALIVE] > 0:
        for g in range(H_TRAITS):
            v = s.colonies[parent_slot, C_GENE + g] + np.random.normal(0.0, HUMAN_MUTATION_STD)
            genes[g] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
        return genes, s.colonies[parent_slot, C_GEN] + 1.0
    # Fresh random immigrant expedition keeps selection from collapsing to a single monoculture.
    if np.random.random() < HUMAN_IMMIGRANT_RATE:
        for g in range(H_TRAITS):
            genes[g] = np.random.random()
        return genes, 0.0
    pa = _tournament_pick(s)
    pb = _tournament_pick(s)
    if pa < 0:
        for g in range(H_TRAITS):
            genes[g] = np.random.random()
        return genes, 0.0
    if pb < 0:
        pb = pa
    for g in range(H_TRAITS):
        base = s.human_pool[pa, g] if np.random.random() < 0.5 else s.human_pool[pb, g]
        v = base + np.random.normal(0.0, HUMAN_MUTATION_STD)
        genes[g] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
    gen = max(s.human_pool[pa, POOL_GEN], s.human_pool[pb, POOL_GEN]) + 1.0
    return genes, gen


@njit(cache=True)
def _spawn_human(s, c, kind, cy, cx):
    mil = s.colonies[c, C_GENE + H_MILITANCY]
    fort = s.colonies[c, C_GENE + H_FORTIFY]
    agi = s.colonies[c, C_GENE + H_AGILITY]
    for _ in range(30):
        yy = cy + np.random.randint(-2, 3)
        xx = cx + np.random.randint(-2, 3)
        if _inside(yy, xx) and place_wild_critter(s, kind, yy, xx):
            idx = -s.occ[yy, xx] - 1
            s.c_home[idx] = c
            if kind == SETTLER:
                s.c_speed[idx] = _camp_settler_speed(agi)
                s.c_vision[idx] = 5.5 + 2.0 * agi
            elif kind == SOLDIER:
                s.c_hp[idx] = _camp_soldier_hp(fort)
                s.c_speed[idx] = _camp_soldier_speed(fort)
                s.c_vision[idx] = _camp_soldier_vision(agi)
                b = 0.25 + 0.55 * mil + 0.20 * np.random.random()
                s.c_bold[idx] = 0.0 if b < 0.0 else (1.0 if b > 1.0 else b)
            elif kind == TANK:
                s.c_hp[idx] = _camp_tank_hp(fort)
                s.c_speed[idx] = TANK_SPEED
                s.c_vision[idx] = float(TANK_VISION)
                s.c_bold[idx] = 0.95
            return True
    return False


@njit(cache=True)
def found_colony_with_genome(s, cy, cx, genes, gen):
    """Establish a human camp at (cy, cx) with an explicit 5-gene phenotype and generation."""
    slot = -1
    for c in range(MAX_COLONIES):
        if s.colonies[c, C_ALIVE] == 0:
            slot = c
            break
    if slot < 0 or not _free(s, cy, cx) or _near_core(s, cy, cx, SANCTUARY + 4):
        return False
    if not place_wild_critter(s, CAMP, cy, cx):
        return False
    camp_id = -s.occ[cy, cx] - 1
    s.c_home[camp_id] = slot
    s.c_hp[camp_id] = _camp_max_hp(genes[H_FORTIFY])
    s.colonies[slot, C_ALIVE] = 1.0
    s.colonies[slot, C_Y] = cy
    s.colonies[slot, C_X] = cx
    s.colonies[slot, C_STORE] = COLONY_START_STORE
    s.colonies[slot, C_ALARM] = 0.0
    s.colonies[slot, C_AY] = cy
    s.colonies[slot, C_AX] = cx
    for g in range(H_TRAITS):
        s.colonies[slot, C_GENE + g] = genes[g]
    s.colonies[slot, C_AGE] = 0.0
    s.colonies[slot, C_HARVESTED] = 0.0
    s.colonies[slot, C_OFFSPRING] = 0.0
    s.colonies[slot, C_GEN] = gen
    _palisade(s, cy, cx, True)
    _orphan_colony(s, slot)
    start_settlers = min(2, _camp_max_settlers(genes[H_MILITANCY]))
    for _ in range(start_settlers):
        _spawn_human(s, slot, SETTLER, cy, cx)
    start_soldiers = min(2, _camp_max_soldiers(genes[H_MILITANCY]))
    for _ in range(start_soldiers):
        _spawn_human(s, slot, SOLDIER, cy, cx)
    if human_escalation_tier(s) >= 1:
        _spawn_human(s, slot, TANK, cy, cx)
    return True


@njit(cache=True)
def found_colony_at(s, cy, cx):
    """Establish a human camp at (cy, cx) drawing its genome from the mainland gene pool."""
    genes, gen = _pick_human_genome(s, -1)
    return found_colony_with_genome(s, cy, cx, genes, gen)


@njit(cache=True)
def _found_colony(s, parent_slot=-1):
    genes, gen = _pick_human_genome(s, parent_slot)
    highland = genes[H_HIGHLAND]
    near = COLONY_DRILL_DISTANCE if s.drill[0] else COLONY_DISTANCE
    reach = COLONY_DRILL_REACH if s.drill[0] else SIZE
    best_score = -1e9
    best_y, best_x = -1, -1
    found = 0
    for _ in range(500):
        yy, xx = np.random.randint(10, SIZE - 10), np.random.randint(10, SIZE - 10)
        if not (s.mainland[yy, xx] and _free(s, yy, xx) and s.fertility[yy, xx] > 0.22):
            continue
        if _near_core(s, yy, xx, near) or not _near_core(s, yy, xx, reach):
            continue
        far_enough = True
        for c in range(MAX_COLONIES):
            if s.colonies[c, C_ALIVE] > 0 and max(abs(yy - int(s.colonies[c, C_Y])), abs(xx - int(s.colonies[c, C_X]))) < COLONY_SPACING:
                far_enough = False
                break
        if not far_enough:
            continue
        elev = s.elevation[yy, xx]
        score = s.fertility[yy, xx] * (1.15 - 0.65 * highland) + elev * (1.25 * highland) - 0.25 * abs(elev - highland)
        if score > best_score:
            best_score, best_y, best_x = score, yy, xx
        found += 1
        if found >= 14:
            break
    if best_y >= 0:
        return found_colony_with_genome(s, best_y, best_x, genes, gen)
    return False


@njit(cache=True)
def _settler_act(s, i):
    """Harvests nearby food and carries it along a readable supply trail back to camp."""
    y, x, c = s.c_y[i], s.c_x[i], s.c_home[i]
    camp_alive = 0 <= c < MAX_COLONIES and s.colonies[c, C_ALIVE] > 0
    # Flee nearby drones.
    for yy in range(max(0, y - 3), min(SIZE, y + 4)):
        for xx in range(max(0, x - 3), min(SIZE, x + 4)):
            if s.occ[yy, xx] > 0:
                s.c_acc[i] += s.c_speed[i]
                while s.c_acc[i] >= 1:
                    s.c_acc[i] -= 1
                    _flee(s, i, 4.0, True, False)
                return
    if not camp_alive:
        s.c_acc[i] += s.c_speed[i] * 0.5
        if s.c_acc[i] >= 1:
            s.c_acc[i] -= 1
            _wander(s, i)
        return
    cy, cx = int(s.colonies[c, C_Y]), int(s.colonies[c, C_X])
    noc = s.colonies[c, C_GENE + H_NOCTURNAL]
    agi = s.colonies[c, C_GENE + H_AGILITY]
    cargo_cap = _camp_settler_cargo(agi)
    reach = _camp_settler_reach(agi)
    night = is_night(s)
    # Drop off cargo when adjacent to camp.
    if s.c_energy[i] > 0.05 and max(abs(y - cy), abs(x - cx)) <= 2:
        delivered = s.c_energy[i]
        s.colonies[c, C_STORE] = min(COLONY_STORE_CAP, s.colonies[c, C_STORE] + delivered)
        s.colonies[c, C_HARVESTED] += delivered
        s.c_energy[i] = 0.0
        return
    # Diurnal strains shelter inside the palisade at night; nocturnal strains keep harvesting.
    if night and noc < 0.5:
        s.c_acc[i] += s.c_speed[i]
        if s.c_acc[i] >= 1:
            s.c_acc[i] -= 1
            if max(abs(y - cy), abs(x - cx)) > 2:
                _approach(s, i, cy, cx)
        return
    # Trade-off: nocturnal strains are slightly slower in bright daylight, faster at night.
    eff = (0.75 + 0.25 * noc) if night else (1.0 - 0.25 * noc)
    # Harvest here if unloaded and standing on decent food.
    if s.c_energy[i] < cargo_cap - 0.02 and s.food[y, x] > 0.15 and max(abs(y - cy), abs(x - cx)) > 2:
        take = min(s.food[y, x], SETTLER_BITE * eff, cargo_cap - s.c_energy[i])
        s.food[y, x] -= take
        s.c_energy[i] += take
        s.c_dy[i] = s.c_dx[i] = 0
        return
    s.c_acc[i] += s.c_speed[i] * eff
    if s.c_acc[i] < 1:
        return
    s.c_acc[i] -= 1
    if s.c_energy[i] >= cargo_cap * 0.75:
        _approach(s, i, cy, cx)
        return
    # Seek the best nearby food tile within camp reach.
    best_f, ty, tx = 0.18, -1, -1
    for yy in range(max(0, y - 5), min(SIZE, y + 6)):
        for xx in range(max(0, x - 5), min(SIZE, x + 6)):
            if s.terrain[yy, xx] == LAND and s.food[yy, xx] > best_f and max(abs(yy - cy), abs(xx - cx)) <= reach and max(abs(yy - cy), abs(xx - cx)) > 2:
                best_f, ty, tx = s.food[yy, xx], yy, xx
    if ty >= 0:
        _approach(s, i, ty, tx)
    elif max(abs(y - cy), abs(x - cx)) > reach:
        _approach(s, i, cy, cx)
    else:
        _wander(s, i)


@njit(cache=True)
def _collapse_core(s, c, reward, done):
    """Catastrophic Hive Core breach: wipes pantry, crushes all eggs, shocks nearby drones, ends the crusade."""
    cy, cx = s.core[0], s.core[1]
    s.store[0] = 0.0
    for e in range(MAX_EGGS):
        if s.e_alive[e]:
            _credit(s, s.e_brood[e], -RAID_LOSS)
            _remove_egg(s, e)
    for yy in range(max(0, cy - 3), min(SIZE, cy + 4)):
        for xx in range(max(0, cx - 3), min(SIZE, cx + 4)):
            s.casualties[yy, xx] = 1.0
    for u in range(MAX_UNITS):
        if s.u_alive[u] and max(abs(s.u_y[u] - cy), abs(s.u_x[u] - cx)) <= 8:
            reward[u] += REWARD_DEATH
    s.n_hp[0] = 0.20 * CORE_HP
    # Victorious warbands withdraw with their plunder: all camps enter a 1-season crusade cooldown.
    for col in range(MAX_COLONIES):
        if s.colonies[col, C_ALIVE] > 0:
            s.colonies[col, C_RAID] = -float(COLONY_CRUSADE_COOLDOWN)


@njit(cache=True)
def _tank_splash(s, i, ty, tx, skip_u, crusade, reward, done):
    """3x3 explosive cleave around a Siege Tank's impact tile; melts cheap unarmored Worker clumps."""
    for sy in range(max(0, ty - 1), min(SIZE, ty + 2)):
        for sx in range(max(0, tx - 1), min(SIZE, tx + 2)):
            if not crusade and _near_core(s, sy, sx, SANCTUARY):
                continue
            o = s.occ[sy, sx]
            if o > 0:
                u = o - 1
                if u != skip_u and s.u_alive[u]:
                    _bite_drone(s, i, u, TANK_SPLASH, reward, done)


@njit(cache=True)
def _soldier_strike(s, i, y, x, c, dmg, crusade, reward, done):
    """Attempt an adjacent strike on an intercepting Fighter, Cerebrate, Hive Core (during Crusade), egg, or Worker."""
    is_tank = s.c_kind[i] == TANK
    hit_chance = TANK_HIT_CHANCE if is_tank else SOLDIER_HIT_CHANCE
    best_u, best_is_f = -1, False
    egg_hit = -1
    for yy in range(max(0, y - 1), min(SIZE, y + 2)):
        for xx in range(max(0, x - 1), min(SIZE, x + 2)):
            if not crusade and _near_core(s, yy, xx, SANCTUARY):
                continue
            o = s.occ[yy, xx]
            if o > 0:
                u = o - 1
                is_f = s.u_kind[u] == FIGHTER
                if best_u < 0 or (is_f and not best_is_f):
                    best_u, best_is_f = u, is_f
            if egg_hit < 0 and s.egg[yy, xx] > 0:
                egg_hit = s.egg[yy, xx] - 1
    outpost_hit = -1
    for n in range(1, MAX_NODES):
        if s.n_alive[n] and max(abs(s.n_y[n] - y), abs(s.n_x[n] - x)) <= 1:
            outpost_hit = n
            break
    core_hit = crusade and max(abs(s.core[0] - y), abs(s.core[1] - x)) <= 1
    if best_u >= 0 and best_is_f:
        # An intercepting Fighter shields workers/Cerebrates/Core and earns real guard credit (3x vs Siege Tanks).
        g_mult = 3.0 if is_tank else 1.0
        reward[best_u] += g_mult * REWARD_GUARD
        if s.u_age[best_u] <= JUDGE_TICKS:
            _credit(s, s.u_brood[best_u], g_mult * GUARD_VALUE)
        owner = s.u_owner[best_u]
        if owner > 0 and s.n_alive[owner] and s.n_age[owner] <= OUTPOST_JUDGE_TICKS:
            _credit(s, s.n_brood[owner], g_mult * OUTPOST_COMBAT_SHARE * GUARD_VALUE)
        if is_tank:
            if s.c_energy[i] < 1.0:
                return True  # reloading main cannon; hold position
            s.c_energy[i] = 0.0
        if np.random.random() < hit_chance:
            by, bx = s.u_y[best_u], s.u_x[best_u]
            _bite_drone(s, i, best_u, dmg, reward, done)
            if is_tank:
                _tank_splash(s, i, by, bx, best_u, crusade, reward, done)
        return True
    if outpost_hit >= 0:
        if is_tank:
            if s.c_energy[i] < 1.0:
                return True
            s.c_energy[i] = 0.0
        if np.random.random() < hit_chance:
            ny, nx = s.n_y[outpost_hit], s.n_x[outpost_hit]
            s.n_hp[outpost_hit] -= dmg * (TANK_SIEGE_MULT if is_tank else 1.0)
            if is_tank:
                _tank_splash(s, i, ny, nx, -1, crusade, reward, done)
            if s.n_hp[outpost_hit] <= 0:
                _lose_outpost(s, outpost_hit)
        return True
    if core_hit:
        if is_tank:
            if s.c_energy[i] < 1.0:
                return True
            s.c_energy[i] = 0.0
        if np.random.random() < hit_chance:
            s.n_hp[0] -= dmg * (TANK_SIEGE_MULT if is_tank else 1.0)
            loot = min(s.store[0], CORE_LOOT * (1.5 if is_tank else 1.0))
            s.store[0] -= loot
            if loot > 0.0:
                _drop_meat(s, y, x, 0.5 * loot)
            s.casualties[s.core[0], s.core[1]] = 1.0
            if is_tank:
                _tank_splash(s, i, s.core[0], s.core[1], -1, crusade, reward, done)
            if s.n_hp[0] <= 0.0:
                _collapse_core(s, c, reward, done)
        return True
    if egg_hit >= 0:
        if is_tank:
            if s.c_energy[i] < 1.0:
                return True
            s.c_energy[i] = 0.0
        if s.e_kind[egg_hit] == OUTPOST:
            # Incubating Cerebrate eggs have a tough carapace: soldiers take many blows, Tanks crack them in ~3 shells.
            s.e_left[egg_hit] += 110.0 if is_tank else 35.0
            if s.e_left[egg_hit] > EGG_TICKS[OUTPOST] * 2.5:
                _credit(s, s.e_brood[egg_hit], -RAID_LOSS)
                _remove_egg(s, egg_hit)
        else:
            _credit(s, s.e_brood[egg_hit], -RAID_LOSS)
            _remove_egg(s, egg_hit)
        return True
    if best_u >= 0:
        if is_tank:
            if s.c_energy[i] < 1.0:
                return True
            s.c_energy[i] = 0.0
        if np.random.random() < hit_chance:
            by, bx = s.u_y[best_u], s.u_x[best_u]
            _bite_drone(s, i, best_u, dmg, reward, done)
            if is_tank:
                _tank_splash(s, i, by, bx, best_u, crusade, reward, done)
        return True
    return False


@njit(cache=True)
def _soldier_act(s, i, reward, done):
    """Patrols the camp, hunts nearby drones/Cerebrates, rallies to alarms, and marches in warband/heavy crusades."""
    y, x, c = s.c_y[i], s.c_x[i], s.c_home[i]
    is_tank = s.c_kind[i] == TANK
    camp_alive = 0 <= c < MAX_COLONIES and s.colonies[c, C_ALIVE] > 0
    cy, cx = (int(s.colonies[c, C_Y]), int(s.colonies[c, C_X])) if camp_alive else (y, x)
    mil = s.colonies[c, C_GENE + H_MILITANCY] if camp_alive else 0.5
    noc = s.colonies[c, C_GENE + H_NOCTURNAL] if camp_alive else 0.0
    agi = s.colonies[c, C_GENE + H_AGILITY] if camp_alive else 0.5
    leash = _camp_soldier_leash(agi)
    dmg = TANK_DAMAGE if is_tank else _camp_soldier_damage(agi)
    raid_store = _camp_raid_store(mil)
    night = is_night(s)
    can_raid_now = (not night) or (noc >= 0.60)
    crusade = camp_alive and s.colonies[c, C_RAID] > 0
    on_cooldown = camp_alive and s.colonies[c, C_RAID] < 0
    raider = crusade or (not is_tank and camp_alive and not on_cooldown and can_raid_now and s.c_bold[i] > 0.65
                         and s.colonies[c, C_STORE] >= raid_store and s.colonies[c, C_ALARM] <= 0)

    if _soldier_strike(s, i, y, x, c, dmg, crusade, reward, done):
        s.c_acc[i] = min(s.c_acc[i], 0.99)
        return

    night_pen = int(round(2.0 * (1.0 - noc))) if night else 0
    r = max(3, int(s.c_vision[i]) - night_pen)
    s.c_acc[i] = min(2.0, s.c_acc[i] + s.c_speed[i])
    while s.c_acc[i] >= 1.0:
        s.c_acc[i] -= 1.0
        y, x = s.c_y[i], s.c_x[i]
        # Scan nearest drone (and nearby eggs when raiding); only active Crusades breach inside SANCTUARY.
        target, best = -1, 99
        egg_y, egg_x, egg_d = -1, -1, 99
        for yy in range(max(0, y - r), min(SIZE, y + r + 1)):
            for xx in range(max(0, x - r), min(SIZE, x + r + 1)):
                if not crusade and _near_core(s, yy, xx, SANCTUARY):
                    continue
                o = s.occ[yy, xx]
                if o > 0:
                    if camp_alive and not raider and max(abs(yy - cy), abs(xx - cx)) > leash:
                        continue
                    d = max(abs(yy - y), abs(xx - x))
                    if d < best:
                        target, best = o - 1, d
                if raider and s.egg[yy, xx] > 0:
                    d = max(abs(yy - y), abs(xx - x))
                    if d <= 3 and d < egg_d:
                        egg_y, egg_x, egg_d = yy, xx, d
        # Scan nearest visible Cerebrate (patrollers also sally out against Cerebrates inside camp leash).
        node_seen, node_dist = -1, 99
        for n in range(1, MAX_NODES):
            if s.n_alive[n]:
                ny, nx = s.n_y[n], s.n_x[n]
                d = max(abs(ny - y), abs(nx - x))
                in_sight = d <= r + (4 if raider else 0)
                in_leash = (not camp_alive) or raider or max(abs(ny - cy), abs(nx - cx)) <= leash
                if in_sight and in_leash and d < node_dist:
                    node_seen, node_dist = n, d

        if node_seen >= 0 and (raider or target < 0 or node_dist <= best + 1) and not (target >= 0 and best <= 2):
            _approach(s, i, s.n_y[node_seen], s.n_x[node_seen])
        elif egg_y >= 0 and not (target >= 0 and best <= 1):
            _approach(s, i, egg_y, egg_x)
        elif target >= 0 and (not raider or best <= 4 or node_seen < 0):
            _approach(s, i, s.u_y[target], s.u_x[target])
        elif camp_alive and s.colonies[c, C_ALARM] > 0 and not crusade:
            _approach(s, i, int(s.colonies[c, C_AY]), int(s.colonies[c, C_AX]))
        elif raider:
            # March as an extermination warband onto the nearest Cerebrate; if none remain, Crusades siege the Core!
            ry, rx = s.core[0], s.core[1]
            best_nd = 1e9
            for n in range(1, MAX_NODES):
                if s.n_alive[n]:
                    d = abs(s.n_y[n] - y) + abs(s.n_x[n] - x)
                    if d < best_nd:
                        best_nd, ry, rx = d, s.n_y[n], s.n_x[n]
            if crusade or best_nd < 1e8 or max(abs(y - s.core[0]), abs(x - s.core[1])) > SANCTUARY + 3:
                _approach(s, i, ry, rx)
            else:
                _wander(s, i)
        elif camp_alive:
            dist = max(abs(y - cy), abs(x - cx))
            if dist > 7:
                _approach(s, i, cy, cx)
            elif dist < 4:
                _approach(s, i, y + (y - cy), x + (x - cx))
            else:
                _wander(s, i)
        else:
            _wander(s, i)

        # Sprint tackle: if a step closes into melee range, strike immediately and stop moving.
        if _soldier_strike(s, i, s.c_y[i], s.c_x[i], c, dmg, crusade, reward, done):
            s.c_acc[i] = min(s.c_acc[i], 0.99)
            break


@njit(cache=True)
def _colonies_live(s):
    """Manage human colony alarms, camp repairs, training, Darwinian expansion, and heavy crusades."""
    settlers = np.zeros(MAX_COLONIES, np.int64)
    soldiers = np.zeros(MAX_COLONIES, np.int64)
    tanks = np.zeros(MAX_COLONIES, np.int64)
    for i in range(MAX_CRITTERS):
        k = s.c_kind[i]
        if k == SETTLER or k == SOLDIER or k == TANK:
            c = s.c_home[i]
            if 0 <= c < MAX_COLONIES:
                if k == SETTLER:
                    settlers[c] += 1
                elif k == SOLDIER:
                    soldiers[c] += 1
                else:
                    tanks[c] += 1
    active = 0
    for c in range(MAX_COLONIES):
        if s.colonies[c, C_ALIVE] > 0:
            cy, cx = int(s.colonies[c, C_Y]), int(s.colonies[c, C_X])
            o = s.occ[cy, cx]
            if o < 0 and s.c_kind[-o - 1] == CAMP:
                active += 1
            else:
                # Camp was cleared externally (e.g. empty_field / smite); sync state cleanly.
                s.colonies[c, :] = 0.0
                _orphan_colony(s, c)
    for c in range(MAX_COLONIES):
        if s.colonies[c, C_ALIVE] == 0:
            continue
        cy, cx = int(s.colonies[c, C_Y]), int(s.colonies[c, C_X])
        o = s.occ[cy, cx]
        if not (o < 0 and s.c_kind[-o - 1] == CAMP):
            continue
        ci = -o - 1
        s.colonies[c, C_AGE] += 1.0
        if int(s.colonies[c, C_AGE]) % HUMAN_MILESTONE_TICKS == 0:
            _record_colony_fitness(s, c)
        mil = s.colonies[c, C_GENE + H_MILITANCY]
        fort = s.colonies[c, C_GENE + H_FORTIFY]
        max_hp = _camp_max_hp(fort)
        # Real garrison food upkeep: camps burn winter pantries and collapse if left in barren steppe.
        upkeep = (COLONY_UPKEEP_BASE + COLONY_UPKEEP_SETTLER * settlers[c]
                  + COLONY_UPKEEP_SOLDIER * soldiers[c] + COLONY_UPKEEP_TANK * tanks[c])
        if s.colonies[c, C_STORE] >= upkeep:
            s.colonies[c, C_STORE] -= upkeep
        else:
            s.colonies[c, C_STORE] = 0.0
            s.c_hp[ci] -= 0.004
            if s.c_hp[ci] <= 0:
                _record_colony_fitness(s, c)
                _palisade(s, cy, cx, False)
                s.colonies[c, :] = 0.0
                _orphan_colony(s, c)
                s.occ[cy, cx] = 0
                s.c_kind[ci] = NONE
                active -= 1
                continue
        tier = human_escalation_tier(s)
        crusade_cd = COLONY_CRUSADE_COOLDOWN // 2 if tier >= 2 else COLONY_CRUSADE_COOLDOWN
        if s.colonies[c, C_ALARM] > 0:
            s.colonies[c, C_ALARM] -= 1.0
        elif settlers[c] > 0 and s.colonies[c, C_STORE] > 0.2 and s.c_hp[ci] < max_hp:
            s.c_hp[ci] = min(max_hp, s.c_hp[ci] + _camp_repair_rate(fort))
        if s.colonies[c, C_RAID] > 0:
            s.colonies[c, C_RAID] -= 1.0
            if s.colonies[c, C_RAID] <= 0.0:
                s.colonies[c, C_RAID] = -float(crusade_cd)
        elif s.colonies[c, C_RAID] < 0:
            s.colonies[c, C_RAID] = min(0.0, s.colonies[c, C_RAID] + 1.0)
        if s.clock[TICK] % 20 == 0:
            max_set = _camp_max_settlers(mil)
            max_sol = _camp_max_soldiers(mil) + (1 if tier >= 2 else 0)
            exp_cost = _camp_expand_cost(fort)
            noc = s.colonies[c, C_GENE + H_NOCTURNAL]
            can_crusade = (tier >= 1) and ((not is_night(s)) or (noc >= 0.60))
            if (can_crusade and soldiers[c] >= 2 and s.colonies[c, C_RAID] == 0.0
                    and s.colonies[c, C_ALARM] <= 0
                    and s.colonies[c, C_STORE] >= max(_camp_raid_store(mil), COLONY_CRUSADE_COST)):
                s.colonies[c, C_STORE] -= COLONY_CRUSADE_COST
                # Escalated camps (after losing a camp) roll out a Siege Tank to spearhead Heavy Crusades!
                heavy = (tanks[c] > 0)
                if tanks[c] == 0 and s.colonies[c, C_STORE] >= COLONY_TANK_COST:
                    if _spawn_human(s, c, TANK, cy, cx):
                        s.colonies[c, C_STORE] -= COLONY_TANK_COST
                        tanks[c] += 1
                        heavy = True
                s.colonies[c, C_RAID] = float(COLONY_HEAVY_CRUSADE_TICKS if heavy else COLONY_CRUSADE_TICKS)
            if settlers[c] < max_set and s.colonies[c, C_STORE] >= COLONY_SETTLER_COST:
                if _spawn_human(s, c, SETTLER, cy, cx):
                    s.colonies[c, C_STORE] -= COLONY_SETTLER_COST
                    settlers[c] += 1
            elif soldiers[c] < max_sol and s.colonies[c, C_STORE] >= COLONY_SOLDIER_COST:
                if _spawn_human(s, c, SOLDIER, cy, cx):
                    s.colonies[c, C_STORE] -= COLONY_SOLDIER_COST
                    soldiers[c] += 1
            elif active < ACTIVE_COLONIES_CAP and s.colonies[c, C_STORE] >= exp_cost:
                if _found_colony(s, c):
                    s.colonies[c, C_STORE] -= exp_cost
                    s.colonies[c, C_OFFSPRING] += 1.0
                    active += 1


@njit(cache=True)
def _critters_live(s, reward, done):
    grazers, stalkers = count_critters(s, GRAZER), count_critters(s, STALKER)
    for i in range(MAX_CRITTERS):
        kind = s.c_kind[i]
        if kind == NONE:
            continue
        if kind == CAMP:
            continue
        if kind == SETTLER:
            _settler_act(s, i)
            c = s.c_home[i]
            if 0 <= c < MAX_COLONIES and s.colonies[c, 0] > 0:
                s.c_hp[i] = min(CRITTER_HP[kind], s.c_hp[i] + 0.005)
            else:
                s.c_hp[i] -= 0.004  # orphaned settlers scatter and fade
                if s.c_hp[i] <= 0:
                    s.occ[s.c_y[i], s.c_x[i]] = 0
                    s.c_kind[i] = NONE
            continue
        if kind == SOLDIER or kind == TANK:
            if kind == TANK and s.c_energy[i] < 1.0:
                s.c_energy[i] = min(1.0, s.c_energy[i] + TANK_RELOAD)
            _soldier_act(s, i, reward, done)
            c = s.c_home[i]
            if 0 <= c < MAX_COLONIES and s.colonies[c, C_ALIVE] > 0:
                fort = s.colonies[c, C_GENE + H_FORTIFY]
                max_hp = _camp_tank_hp(fort) if kind == TANK else _camp_soldier_hp(fort)
                s.c_hp[i] = min(max_hp, s.c_hp[i] + (0.008 if kind == TANK else 0.006))
            else:
                s.c_hp[i] -= 0.004  # orphaned soldiers and tanks fade without a camp
                if s.c_hp[i] <= 0:
                    s.occ[s.c_y[i], s.c_x[i]] = 0
                    s.c_kind[i] = NONE
            continue
        if kind == GUARDIAN:
            _guardian_act(s, i, reward, done)
            s.c_hp[i] = min(CRITTER_HP[kind], s.c_hp[i] + 0.01)
            continue
        if kind == BEHEMOTH:
            _behemoth_act(s, i, reward, done)
            s.c_hp[i] = min(CRITTER_HP[kind] * _bulk(s, i), s.c_hp[i] + BEHEMOTH_REGEN * _bulk(s, i))
            s.c_energy[i] = min(1.0, s.c_energy[i] + (1 - CALF) / GROWING_UP)
            continue
        if kind == GRAZER:
            _grazer_act(s, i)
            chill = winter_chill(s)
            upkeep = GRAZER_UPKEEP * (1.0 - 0.50 * chill)  # winter torpor halves metabolic burn
            birth = 1.15 + 0.45 * chill  # no blizzard births; spring/summer breeding boom
            limit, crowd = MAX_GRAZERS, grazers
        else:
            _stalker_act(s, i, reward, done)
            # A dwindling hive can't feed a full pack, and spring/summer give the hive a calmer boom window.
            limit = min(MAX_STALKERS, 3 + s.u_alive.sum() // 7)
            if growth_factor(s) >= 1.0:
                limit = max(2, limit // 2)
            upkeep, birth, crowd = STALKER_UPKEEP, 1.4, stalkers
        # Speed and eyesight are not free, or evolution would just max them out.
        s.c_energy[i] -= upkeep * (0.4 + 0.45 * s.c_speed[i] ** 2 + 0.15 * s.c_vision[i] / 6)
        s.c_hp[i] = min(CRITTER_HP[kind], s.c_hp[i] + 0.004)
        if s.c_energy[i] <= 0:
            _event(s, WILD_DEATH, 0, -i - 1, s.c_y[i], s.c_x[i], s.c_y[i], s.c_x[i], kind)
            s.occ[s.c_y[i], s.c_x[i]] = 0
            s.c_kind[i] = NONE
        elif s.c_energy[i] >= birth and crowd < limit and (kind != GRAZER or np.random.random() < 0.025):
            split = 0.42 if kind == GRAZER else 0.5  # gestation costs real energy (no free binary fission)
            for k in range(4):
                dy, dx = _direction(k)
                if place_critter(
                    s, kind, s.c_y[i] + dy, s.c_x[i] + dx,
                    s.c_speed[i] * (1 + np.random.normal(0, MUTATION)),
                    s.c_vision[i] * (1 + np.random.normal(0, MUTATION)),
                    s.c_bold[i] + np.random.normal(0, MUTATION),
                    s.c_energy[i] * split,
                ):
                    s.c_energy[i] *= split
                    if kind == GRAZER:
                        grazers += 1
                    else:
                        stalkers += 1
                    break


@njit(cache=True)
def _land_lives(s, dt=1.0):
    day_boost = 0.55 + 0.90 * daylight(s)  # average 1.0x: lush sunlit days, slower nights
    g = GROWTH * growth_factor(s) * day_boost * dt
    seed = SEEDING * growth_factor(s) * day_boost * dt
    strength = pressure(s)
    meat_d = MEAT_DECAY ** dt
    cas_d = CASUALTY_DECAY ** dt
    com_d = COMBAT_DECAY ** dt
    for y in range(SIZE):
        for x in range(SIZE):
            cap = s.fertility[y, x]
            if cap > 0 and s.terrain[y, x] == LAND:
                f = s.food[y, x]
                rain, storm = s.weather[0, y, x], s.weather[1, y, x]
                cap = min(1.0, cap + 0.5 * rain)
                # Food withers when the rain moves on. Waiting on an old
                # stockpile becomes less attractive than finding the next one.
                f *= max(0.0, 1 - dt * (0.0016 * max(0.0, strength - 2 * rain) + 0.018 * storm))
                growth = 1 - 0.72 * strength + 3.8 * rain
                if f < cap:
                    f = min(cap, f + growth * (g * f * (1 - f / cap) + seed) * (0.3 + cap))
                s.food[y, x] = f
            s.meat[y, x] *= meat_d
            cv = s.casualties[y, x] * cas_d
            s.casualties[y, x] = cv if cv > 0.004 else 0.0
            cm = s.combat[y, x] * com_d
            s.combat[y, x] = cm if cm > 0.004 else 0.0


@njit(cache=True)
def _pheromones_drift(s, dt=1.0):
    last = SIZE - 1
    spread = PHER_SPREAD * dt
    decay = PHER_DECAY ** dt
    for c in range(PHEROMONES):
        src = s.pher[c].copy()
        for y in range(SIZE):
            up, down = max(0, y - 1), min(last, y + 1)
            for x in range(SIZE):
                here = src[y, x]
                around = src[up, x] + src[down, x] + src[y, max(0, x - 1)] + src[y, min(last, x + 1)]
                v = here + spread * (around - 4 * here)
                s.pher[c, y, x] = v * decay if v > 0.004 else 0.0


@njit(cache=True)
def _arrivals(s):
    pop = s.u_alive.sum()
    # The spore bank: the hive can crash hard to a tiny remnant, but never freeze at zero.
    if pop + s.e_alive.sum() < SPORE_FLOOR and s.clock[TICK] % SPORE_INTERVAL == 0:
        for _try in range(60):
            y = s.core[0] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            x = s.core[1] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            if _open_for_egg(s, y, x):
                b = 0.20 + 0.30 * np.random.random()
                sh = 0.20 + 0.30 * np.random.random()
                h = 0.20 + 0.30 * np.random.random()
                si = 0.20 + 0.30 * np.random.random()
                if _add_egg(s, WORKER, y, x, SPORE_TICKS, 0, 0, b, sh, h, si, owner=0):
                    s.counters[SPORES] += 1
                break

    if s.drill[0] > 0 and s.clock[TICK] % 8 == 0:
        fighters = 0
        for i in range(MAX_UNITS):
            fighters += s.u_alive[i] and s.u_kind[i] == FIGHTER
        for i in range(MAX_EGGS):
            fighters += s.e_alive[i] and s.e_kind[i] == FIGHTER
        if fighters < s.drill[0]:
            y = s.core[0] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            x = s.core[1] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            if _open_for_egg(s, y, x):
                b = 0.25 + 0.45 * np.random.random()
                sh = 0.20 + 0.50 * np.random.random()
                h = 0.20 + 0.30 * np.random.random()
                si = 0.15 + 0.35 * np.random.random()
                _add_egg(s, FIGHTER, y, x, SPORE_TICKS, 0, 0, b, sh, h, si, owner=0)

    if pop >= OUTPOST_HIVE_SIZE:
        s.clock[OUTPOSTS_ON] = 1
    if s.clock[GUARDIANS_ON] == 0 and s.counters[KILLED_STALKERS] >= GUARDIANS_AFTER and pressure(s) > 0:
        s.clock[GUARDIANS_ON] = 1
        for i in range(GUARDED_BLOOMS):
            _settle_guardian(s, i)

    if s.clock[STALKERS_ON] == 0:
        s.clock[STABLE] = s.clock[STABLE] + 1 if (
            pop >= STALKER_HIVE_SIZE and s.counters[DELIVERIES] >= STALKER_DELIVERIES) else 0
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

    if s.clock[COLONIES_ON] == 0:
        s.clock[NO_COLONIES] = s.clock[NO_COLONIES] + 1 if (
            pop >= COLONY_HIVE_SIZE and s.counters[DELIVERIES] >= COLONY_DELIVERIES) else 0
        if s.clock[NO_COLONIES] >= COLONY_PATIENCE:
            s.clock[COLONIES_ON] = 1
            s.clock[NO_COLONIES] = 0
            for _ in range(2):
                _found_colony(s)
    else:
        camps = count_critters(s, CAMP)
        s.clock[NO_COLONIES] = 0 if camps >= COLONY_MIN_ACTIVE else s.clock[NO_COLONIES] + 1
        wait_ticks = COLONY_RETURN_TICKS if camps == 0 else COLONY_INFLUX_TICKS
        if s.clock[NO_COLONIES] > wait_ticks:
            s.clock[NO_COLONIES] = 0
            _found_colony(s)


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


@njit(cache=True, nogil=True)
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
        s.u_hp[i] = min(trait_hp(s.u_kind[i], s.u_traits[i, T_SHELL]), s.u_hp[i] + UNIT_REGEN)
        if s.u_age[i] <= JUDGE_TICKS:
            _credit(s, s.u_brood[i], LIFE_VALUE / JUDGE_TICKS)
        if s.u_energy[i] <= 0:
            if s.u_age[i] <= JUDGE_TICKS:
                _credit(s, s.u_brood[i], -STARVE_LOSS)
            _kill_unit(s, i, reward, done, STARVED)
        elif s.u_age[i] >= s.u_max_age[i]:
            _kill_unit(s, i, reward, done, AGED_OUT)

    _share_rewards(s, acted, reward)
    _brood_lives(s, acted)
    _outposts_live(s)
    # Alternate full-grid plant/pheromone scans at 2x step rate to keep 256x256 CPU fast.
    if (s.clock[TICK] & 1) == 0:
        _land_lives(s, 2.0)
    else:
        _pheromones_drift(s, 2.0)
    _blooms_drift(s)
    _herds_live(s)
    _colonies_live(s)
    _arrivals(s)
    s.clock[TICK] += 1
    update_weather(s)


# ---------------------------------------------------------------------------
# What the units sense
# ---------------------------------------------------------------------------


@njit(cache=True)
def _within_reach(s, i):
    """Is there anything to eat, to bite, or to pick up right here?"""
    y, x, kind = s.u_y[i], s.u_x[i], s.u_kind[i]
    haul = s.u_traits[i, T_HAUL]
    ground = s.meat[y, x] if kind == FIGHTER else max(s.food[y, x], s.meat[y, x])
    eat = s.u_energy[i] < trait_max_energy(kind, haul) - 0.02 and (
        ground > 0.01 or (s.store[0] > snack_floor(s, i) + 0.01 and _at_nest(s, y, x)))
    gather = kind == WORKER and s.u_cargo[i] < trait_cargo(kind, haul) - 0.01 and max(s.food[y, x], s.meat[y, x]) > 0.01
    attack = False
    for yy in range(max(0, y - 1), min(SIZE, y + 2)):
        for xx in range(max(0, x - 1), min(SIZE, x + 2)):
            attack |= s.occ[yy, xx] < 0
    return eat, attack, gather


@njit(cache=True, nogil=True)
def survey(s, maps):
    """Paint the whole world into byte maps. The Overmind sees them wherever it has drones.

    There is no "enemy" channel on purpose: critters show size, speed and motion, and it
    takes experience to work out what is dangerous.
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
            maps[2, py, px] = int(min(1.0, s.meat[y, x] / 3.0) * 255)
            maps[ELEVATION_CHANNEL, py, px] = int(min(1.0, max(0.0, s.elevation[y, x])) * 255)
            for c in range(PHEROMONES):
                maps[9 + c, py, px] = int(min(1.0, s.pher[c, y, x]) * 255)
            if s.egg[y, x] > 0:
                maps[EGG_CHANNEL, py, px] = 255
                egg = s.egg[y, x] - 1
                progress = 1 - s.e_left[egg] / EGG_TICKS[s.e_kind[egg]]
                maps[EGG_PROGRESS_CHANNEL, py, px] = int(255 * min(1.0, max(0.0, progress)))
            if s.casualties[y, x] > 0.004:
                maps[CASUALTY_CHANNEL, py, px] = int(min(1.0, s.casualties[y, x]) * 255)
            if s.combat[y, x] > 0.004:
                maps[COMBAT_CHANNEL, py, px] = int(min(1.0, s.combat[y, x]) * 255)
            o = s.occ[y, x]
            if o > 0:
                u = o - 1
                linked = s.u_owner[u] >= 0
                if s.u_kind[u] == FIGHTER:
                    maps[FIGHTER_CHANNEL, py, px] = 255
                haul = s.u_traits[u, T_HAUL]
                max_e = trait_max_energy(s.u_kind[u], haul)
                max_hp = trait_hp(s.u_kind[u], s.u_traits[u, T_SHELL])
                e_frac = min(1.0, max(0.0, s.u_energy[u] / max_e))
                hp_frac = min(1.0, max(0.0, s.u_hp[u] / max_hp))
                maps[4, py, px] = int(e_frac * 255)
                if linked:
                    maps[3, py, px] = 255
                    maps[STRAIN_CHANNEL + s.u_strain[u], py, px] = 255
                    remaining = max(0, s.u_max_age[u] - s.u_age[u])
                    maps[AGE_CHANNEL, py, px] = int(255 * s.u_age[u] / max(1, s.u_max_age[u]))
                    maps[MAX_AGE_CHANNEL, py, px] = int(255 * min(1.0, s.u_max_age[u] / MAX_DRONE_AGE))
                    maps[LIFE_CHANNEL, py, px] = int(255 * min(1.0, remaining / MAX_DRONE_AGE))
                    if remaining <= REPLACEMENT_WINDOW:
                        maps[DUE_CHANNEL + s.u_kind[u] * STRAINS + s.u_strain[u], py, px] = 255
                    # High ground grants a +3-tile vision boost through the Overmind's sight rings.
                    eff_sight = s.u_traits[u, T_SIGHT] + (0.38 if s.elevation[y, x] >= ELEVATION_HIGH else 0.0)
                    maps[SIGHT_CHANNEL, py, px] = int(min(1.0, max(0.0, eff_sight)) * 255)
                else:
                    maps[FERAL_CHANNEL, py, px] = 255
                if s.u_kind[u] == WORKER and s.u_cargo[u] > 0:
                    cap = trait_cargo(WORKER, haul)
                    maps[CARGO_CHANNEL, py, px] = int(min(1.0, s.u_cargo[u] / max(1e-6, cap)) * 255)
                distress = max(1.0 - hp_frac, max(0.0, 0.5 - e_frac) * 2.0)
                if distress > 0.02:
                    maps[HURT_CHANNEL, py, px] = int(min(1.0, distress) * 255)
            elif o < 0:
                j = -o - 1
                ck = s.c_kind[j]
                maps[5, py, px] = int(CRITTER_SIZE[ck] * _bulk(s, j) * 255)
                flesh = CRITTER_MEAT[ck] * _bulk(s, j)
                if ck == CAMP:
                    c = s.c_home[j]
                    if 0 <= c < MAX_COLONIES and s.colonies[c, 0] > 0:
                        flesh += s.colonies[c, 3] * COLONY_PLUNDER_SCALE
                        maps[COLONY_CHANNEL, py, px] = int(min(1.0, 0.35 + 0.65 * s.colonies[c, 3] / COLONY_STORE_CAP) * 255)
                maps[FLESH_CHANNEL, py, px] = int(min(1.0, flesh / CRITTER_MEAT[BEHEMOTH]) * 255)
                maps[6, py, px] = int(min(1.0, s.c_speed[j] / 2) * 255)
                maps[7, py, px] = 128 + 100 * s.c_dy[j]
                maps[8, py, px] = 128 + 100 * s.c_dx[j]

    for n in range(MAX_NODES):
        if s.n_alive[n]:
            py, px = s.n_y[n] + VIEW, s.n_x[n] + VIEW
            maps[NEST_CHANNEL, py, px] = 255
            maps[NODE_HP_CHANNEL, py, px] = int(255 * min(1.0, max(0.0, s.n_hp[n] / (CORE_HP if n == 0 else OUTPOST_HP))))
            maps[INFLOW_CHANNEL, py, px] = int(min(1.0, s.n_inflow[n] / 20.0) * 255)
            if n > 0 and 1 <= s.n_role[n] <= CEREBRATE_BROODS:
                maps[NODE_ROLE_CHANNEL + s.n_role[n] - 1, py, px] = 255


@njit(cache=True, nogil=True)
def feel(s, stats):
    """What every drone feels right now, followed by what only its teacher knows."""
    pop = s.u_alive.sum() / MAX_UNITS
    angle = 2 * np.pi * s.clock[TICK] / YEAR
    last = SIZE - 1
    for i in range(MAX_UNITS):
        if not s.u_alive[i]:
            continue
        y, x, kind = s.u_y[i], s.u_x[i], s.u_kind[i]
        stats[i, ENERGY] = s.u_energy[i]
        stats[i, HEALTH] = s.u_hp[i] / trait_hp(kind, s.u_traits[i, T_SHELL])
        stats[i, LOAD] = s.u_cargo[i] / trait_cargo(kind, s.u_traits[i, T_HAUL]) if kind == WORKER else 0.0
        stats[i, KIND] = kind
        stats[i, FOOD_HERE] = s.food[y, x]
        stats[i, MEAT_HERE] = min(1.0, s.meat[y, x])
        for d in range(4):
            dy, dx = _direction(d)
            yy, xx, k = y + dy, x + dx, AROUND + 4 * d
            stats[i, k:k + 4] = 0
            stats[i, k] = not _free(s, yy, xx)
            if 0 <= yy <= last and 0 <= xx <= last:
                stats[i, k + 1] = s.food[yy, xx]
                stats[i, k + 2] = min(1.0, s.meat[yy, xx])
                if s.occ[yy, xx] < 0:
                    j = -s.occ[yy, xx] - 1
                    stats[i, k + 3] = CRITTER_SIZE[s.c_kind[j]] * _bulk(s, j)
        for c in range(PHEROMONES):
            here, k = s.pher[c, y, x], TRAIL + 3 * c
            down = s.pher[c, min(last, y + 1), x] - s.pher[c, max(0, y - 1), x]
            right = s.pher[c, y, min(last, x + 1)] - s.pher[c, y, max(0, x - 1)]
            stats[i, k] = here
            stats[i, k + 1] = max(-1.0, min(1.0, down / (here + 0.05)))
            stats[i, k + 2] = max(-1.0, min(1.0, right / (here + 0.05)))
        home, dist = nearest_node(s, y, x)
        dy, dx = (s.n_y[home] - y) / (dist + 1), (s.n_x[home] - x) / (dist + 1)
        near = dist <= NEST_SMELL
        stats[i, HOME] = 1 - dist / NEST_SMELL if near else 0.0
        stats[i, HOME + 1] = dy if near else 0.0
        stats[i, HOME + 2] = dx if near else 0.0
        allies, fighters = 0, 0
        for yy in range(max(0, y - PACK_RADIUS), min(SIZE, y + PACK_RADIUS + 1)):
            for xx in range(max(0, x - PACK_RADIUS), min(SIZE, x + PACK_RADIUS + 1)):
                o = s.occ[yy, xx]
                if o > 0 and o - 1 != i:
                    allies += 1
                    if s.u_kind[o - 1] == FIGHTER:
                        fighters += 1
        stats[i, ALLIES_NEAR] = min(1.0, allies / 4.0)
        stats[i, FIGHTERS_NEAR] = min(1.0, fighters / 3.0)
        for tr in range(N_TRAITS):
            stats[i, TRAIT_SENSE + tr] = s.u_traits[i, tr]
        stats[i, ELEVATION_HERE] = s.elevation[y, x]
        stats[i, CAN_EAT], stats[i, CAN_ATTACK], stats[i, CAN_GATHER] = _within_reach(s, i)

        stats[i, N_SENSES] = np.sin(angle)
        stats[i, N_SENSES + 1] = np.cos(angle)
        stats[i, N_SENSES + 2] = pop
        stats[i, N_SENSES + 3] = s.store[0] / STORE_CAP
        stats[i, N_SENSES + 4] = dy
        stats[i, N_SENSES + 5] = dx
        stats[i, N_SENSES + 6] = dist / SIZE
        stats[i, STRAIN] = s.u_strain[i]
        owner = s.u_owner[i]
        stats[i, LINK] = 1.0 if owner >= 0 else 0.0
        if owner > 0 and s.n_alive[owner]:
            cdist = np.hypot(s.n_y[owner] - y, s.n_x[owner] - x)
            inner = float(CEREBRATE_RADIUS - 8)
            outer = float(CEREBRATE_RADIUS)
            stats[i, CEREB_AURA] = min(1.0, max(0.0, (outer - cdist) / max(1.0, outer - inner)))
        else:
            stats[i, CEREB_AURA] = 0.0
        stats[i, OWNER] = float(owner)


# ---------------------------------------------------------------------------
# God tools
# ---------------------------------------------------------------------------


@njit(cache=True)
def _on_node(s, y, x):
    for n in range(MAX_NODES):
        if s.n_alive[n] and s.n_y[n] == y and s.n_x[n] == x:
            return True
    return False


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
            elif s.occ[yy, xx] == 0 and s.egg[yy, xx] == 0 and not _on_node(s, yy, xx):
                s.terrain[yy, xx] = WALL if what == 1 else WATER
                s.food[yy, xx] = 0
                s.meat[yy, xx] = 0


@njit(cache=True)
def smite(s, y, x, radius, reward, done):
    """Lightning. Units hit here are marked dead for the learner by the caller."""
    s.events[0, 0] = 0
    for yy in range(max(0, y - radius), min(SIZE, y + radius + 1)):
        for xx in range(max(0, x - radius), min(SIZE, x + radius + 1)):
            if s.egg[yy, xx] > 0:
                _remove_egg(s, s.egg[yy, xx] - 1)
            for n in range(1, MAX_NODES):
                if s.n_alive[n] and s.n_y[n] == yy and s.n_x[n] == xx:
                    _lose_outpost(s, n)
            o = s.occ[yy, xx]
            if o > 0:
                _kill_unit(s, o - 1, reward, done, SMITTEN)
            elif o < 0:
                _event(s, LIGHTNING, 0, o, yy, xx, yy, xx, s.c_kind[-o - 1])
                kill_critter(s, -o - 1)


def make_sparring(s, fighters):
    """Turn a dream into a training ground: predators and prey close by, and fighters to meet them."""
    s.drill[0] = fighters
    for i in np.flatnonzero(s.c_kind == BEHEMOTH):
        s.occ[s.c_y[i], s.c_x[i]] = s.c_kind[i] = 0
    for h in range(HERDS):
        _found_herd(s, h)
    s.clock[STALKERS_ON] = s.clock[GUARDIANS_ON] = s.clock[COLONIES_ON] = 1
    immigrate(s, STALKER, 6)
    _found_colony(s)


def toggle_drought(s):
    now = s.clock[TICK]
    s.clock[DROUGHT_UNTIL] = 0 if now < s.clock[DROUGHT_UNTIL] else now + DROUGHT_TICKS
