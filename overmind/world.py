"""The rules of the world. Pure CPU, compiled with numba, knows nothing about learning.

All tunable numbers live at the top of this file on purpose: numba bakes them into
the compiled code and only recompiles when *this* file changes.
"""

from typing import NamedTuple

import numpy as np
from numba import njit

# --- sizes -----------------------------------------------------------------
SIZE = 256
REGION_SIZE = 16  # tiles per Overmind macro region (map_size must be a multiple of REGION_SIZE in [64, 256])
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
START_STORE = 45.0  # enough to live until the first Cerebrates have grown
STORE_CAP = 80.0
RESERVE = 0.5  # emergency floor, even a starving drone leaves this much
BROOD_RESERVE = RESERVE + 1.0
SAVING_RESERVE = RESERVE + 5.5

# --- eggs --------------------------------------------------------------------
MAX_EGGS = 160
BASE_EGG_COST = (0.70, 0.95, 2.50)  # worker base, fighter base, high-stakes territorial Cerebrate
OUTPOST_FEED = 0.015  # an outpost egg also eats this much per tick while it grows (11.50 total biomass)
EGG_TICKS = (150.0, 200.0, 600.0)  # a lost Cerebrate leaves a long gap
OUTPOST_TOTAL_COST = BASE_EGG_COST[OUTPOST] + EGG_TICKS[OUTPOST] * OUTPOST_FEED
CLUTCH = 4  # eggs per laying decision; outposts come one at a time
DISTANCE_COST = 1 / 55  # an egg 55 tiles from the nearest nest costs twice as much
CROWD_RADIUS = 2
CROWDING = 0.15  # each egg this close slows hatching by 15%

# --- cerebrates (outposts) ----------------------------------------------------
MAX_NODES = 10  # slot 0 is the Overmind itself; slots 1..9 are grown Cerebrates
OUTPOST_HP = 18.0
CORE_HP = 25.0  # Hive Core health; raiders can siege, loot food, and collapse the Core
CORE_REGEN = 0.015  # slow recovery when unattacked
CORE_LOOT = 0.6  # stored food looted per raid blow on the Hive Core
OUTPOST_UPKEEP = 0.010  # stored food per tick while rooted; an unpaid Cerebrate withers
CEREBRATE_MOVE_UPKEEP = 0.030  # 3x upkeep while uprooted & crawling (and HP regen pauses)
CEREBRATE_SPEED = 0.14  # tiles/tick at full pull (~7 ticks/tile: moves 1+ tile per 8-tick thought, ~8 per rollout)
CEREBRATE_DEADZONE = 0.60  # pull below this keeps Cerebrate rooted (immune to SCATTER=0.3 noise so Creep harvests cleanly)
CEREBRATE_MIN_SEP = 18  # minimum tile spacing between migrating nodes
OUTPOST_SPACING = 32
OUTPOST_HIVE_SIZE = 32
CEREBRATE_RADIUS = 32  # tiles of sharp local tactical aura around each grown Cerebrate
CREEP_RADIUS = CEREBRATE_RADIUS  # rooted Cerebrate mycelium spans its full control aura
CREEP_STUBBLE = 0.12  # Creep thins meadows instead of stripping bare dirt
CREEP_PLANT_RATE = 0.00040  # raw grass siphoned per visited tile (4-phase sweep -> ~0.00010/tile/tick, ~0.20/t on full meadow)
CREEP_MEAT_RATE = 0.032  # raw meat dissolved per visited tile (4-phase sweep -> ~0.008/tile/tick)
CREEP_CAP = 0.20  # max stored grass food/tick a single lush rooted Cerebrate siphons (replaces local grass workers)
CREEP_MEAT_CAP = 0.35  # max stored food/tick when dissolving battlefield carcasses on Creep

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

CARGO_EAT_THRESHOLD = 0.25  # critical hunger fraction below which a worker may eat its own cargo
CAMP_CHIP_LOOT = 0.45  # max meat spilled per nonlethal camp hit (strictly bounded by camp C_STORE)
CAMP_REPAIR_FOOD_COST = 0.25  # real colony food spent per 1.0 camp HP repaired

# --- clock slots -----------------------------------------------------------
(TICK, DROUGHT_UNTIL, STABLE, STALKERS_ON, NO_GRAZERS, NO_STALKERS, GUARDIANS_ON,
 OUTPOSTS_ON, COLONIES_ON, NO_COLONIES, STRICT_EPISODE, DEFEATED) = range(12)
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
    u_morph: np.ndarray  # morph template slot: 0..1 = Worker W0/W1, 2..4 = Fighter F0/F1/F2
    u_owner: np.ndarray  # owning node slot: 0 = Core, 1..MAX_NODES-1 = Cerebrate, -1 = Feral
    u_traits: np.ndarray  # (MAX_UNITS, N_TRAITS): Bite, Shell, Haul, Sight in [0, 1]
    u_uid: np.ndarray  # monotonic per-drone birth identity (0 when dead; prevents slot-reuse credit leaks)
    next_uid: np.ndarray  # (1,) monotonic birth counter for u_uid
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
    e_morph: np.ndarray  # morph template slot (0..4) inherited on hatch
    e_owner: np.ndarray  # owning node slot: 0 = Core, 1..MAX_NODES-1 = Cerebrate, -1 = Feral
    e_traits: np.ndarray  # (MAX_EGGS, N_TRAITS)
    e_mass: np.ndarray  # exact conserved food mass invested in each incubating egg (0 for free spores)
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
    bio_delta: np.ndarray  # (R, R) exact per-region conserved net biomass delta (diagnostic ledger)
    bio_acquired: np.ndarray  # (R, R) exact per-region NEW external biomass accepted into store since last thought
    total_acquired: np.ndarray  # (1,) cumulative NEW external biomass acquired over the episode


BLOCK_SHIFT = 3  # 8x8 tile spatial blocks -> (map_size // 8) coarse grid
N_BLOCKS = SIZE // (1 << BLOCK_SHIFT)
SPARSE_CAP = MAX_UNITS + MAX_CRITTERS + MAX_EGGS + MAX_NODES + 16


@njit(cache=True)
def _outpost_spacing(sz):
    return OUTPOST_SPACING if sz >= 128 else max(18, sz // 4)


@njit(cache=True)
def _outpost_hive_size(sz):
    return max(10, min(OUTPOST_HIVE_SIZE, (OUTPOST_HIVE_SIZE * sz + 128) // 256))


@njit(cache=True)
def _creep_radius(sz):
    return min(CREEP_RADIUS, max(16, sz // 4))


@njit(cache=True)
def _cerebrate_radius(sz):
    return min(CEREBRATE_RADIUS, max(16, sz // 4))


@njit(cache=True)
def _colony_distance(sz):
    return min(COLONY_DISTANCE, max(16, sz // 3))


@njit(cache=True)
def _colony_spacing(sz):
    return min(COLONY_SPACING, max(14, sz // 4))


@njit(cache=True)
def _colony_cap(sz):
    return max(1, min(ACTIVE_COLONIES_CAP, (ACTIVE_COLONIES_CAP * sz + 128) // 256))


@njit(cache=True)
def _colony_min_active(sz):
    return min(COLONY_MIN_ACTIVE, _colony_cap(sz))


@njit(cache=True)
def _colony_hive_size(sz):
    return max(12, min(COLONY_HIVE_SIZE, (COLONY_HIVE_SIZE * sz + 128) // 256))


@njit(cache=True)
def _colony_deliveries(sz):
    return max(40, min(COLONY_DELIVERIES, (COLONY_DELIVERIES * sz + 128) // 256))


@njit(cache=True)
def _stalker_hive_size(sz):
    return max(10, min(STALKER_HIVE_SIZE, (STALKER_HIVE_SIZE * sz + 128) // 256))


@njit(cache=True)
def _stalker_deliveries(sz):
    return max(12, min(STALKER_DELIVERIES, (STALKER_DELIVERIES * sz + 128) // 256))


@njit(cache=True)
def _spore_floor(sz):
    return max(6, min(SPORE_FLOOR, (SPORE_FLOOR * sz + 128) // 256))


@njit(cache=True)
def _add_bio_delta(s, y, x, delta):
    if delta == 0.0:
        return
    ry = y >> 4
    rx = x >> 4
    nr = s.bio_delta.shape[0]
    if 0 <= ry < nr and 0 <= rx < nr:
        s.bio_delta[ry, rx] += np.float32(delta)


@njit(cache=True)
def _add_bio_acquired(s, y, x, amount):
    """Record NEW external biomass accepted into hive store (worker deposits + Creep intake only)."""
    if amount <= 0.0:
        return
    s.total_acquired[0] += amount
    ry = y >> 4
    rx = x >> 4
    nr = s.bio_acquired.shape[0]
    if 0 <= ry < nr and 0 <= rx < nr:
        s.bio_acquired[ry, rx] += np.float32(amount)


@njit(cache=True)
def _check_defeat(s):
    """In strict finite curriculum episodes, mark genuine extinction or Core destruction as terminal defeat."""
    if s.clock[STRICT_EPISODE] == 0 or s.clock[DEFEATED] != 0:
        return
    if (not s.n_alive[0]) or s.n_hp[0] <= 0.0:
        s.clock[DEFEATED] = 1
        return
    if s.u_alive.sum() == 0 and s.n_alive[1:].sum() == 0:
        if s.store[0] >= BASE_EGG_COST[WORKER]:
            return
        # Survives only if a drone egg is incubating or an OUTPOST egg can actually finish with remaining store.
        for e in range(MAX_EGGS):
            if s.e_alive[e]:
                if s.e_kind[e] != OUTPOST:
                    return
                if float(s.e_left[e]) * OUTPOST_FEED <= s.store[0] + 1e-6:
                    return
        s.clock[DEFEATED] = 1


def total_acquired(s) -> float:
    """Cumulative NEW external biomass acquired over the episode (in /100 units)."""
    return float(s.total_acquired[0]) / 100.0


@njit(cache=True)
def _laid_mass(kinds, traits):
    mass = 0.0
    for i in range(len(kinds)):
        mass += trait_egg_cost(kinds[i], traits[i, T_BITE], traits[i, T_SHELL], traits[i, T_HAUL], traits[i, T_SIGHT])
    return mass


def earned_biomass(s) -> float:
    """Exact conserved living earned biomass in food units (excludes free emergency spores)."""
    mass = 0.0
    paid_u = s.u_alive & (s.u_brood > 0)
    if paid_u.any():
        k = s.u_kind[paid_u]
        t = s.u_traits[paid_u]
        mass += _laid_mass(k, t)
    paid_e = s.e_alive & (s.e_brood > 0)
    if paid_e.any():
        mass += float(s.e_mass[paid_e].sum())
    mass += float(s.n_alive[1:].sum()) * OUTPOST_TOTAL_COST
    return mass


def total_biomass(s) -> float:
    """Total conserved hive biomass (earned living biomass + stored food), scaled by /100."""
    return (earned_biomass(s) + float(s.store[0])) / 100.0


class WorldCache(NamedTuple):
    """Derived RAM caches & scratch buffers for one world (never saved in checkpoints)."""
    # Cached nearest-node field (auto-refreshed via 10-element snapshot check).
    node_snap_alive: np.ndarray
    node_snap_y: np.ndarray
    node_snap_x: np.ndarray
    node_id: np.ndarray
    node_dist: np.ndarray
    at_nest: np.ndarray
    # Cached immutable per-drone trait stats (auto-refreshed on birth or mutation).
    u_snap_kind: np.ndarray
    u_snap_traits: np.ndarray
    u_max_hp: np.ndarray
    u_max_energy: np.ndarray
    u_max_cargo: np.ndarray
    u_damage: np.ndarray
    u_gather: np.ndarray
    u_upkeep: np.ndarray
    u_move_cost: np.ndarray
    u_pack_weight: np.ndarray
    # Preallocated per-tick scratch buffers (zero heap allocations in step).
    acted: np.ndarray
    alive_order: np.ndarray
    reward_sum: np.ndarray
    reward_cnt: np.ndarray
    pher_buf: np.ndarray
    pher_row_active: np.ndarray
    blk_units: np.ndarray
    blk_hunters: np.ndarray
    blk_grazers: np.ndarray
    blk_eggs: np.ndarray
    pack_grid: np.ndarray
    flee_ty: np.ndarray
    flee_tx: np.ndarray
    # Sparse survey state (tracks previously stamped sparse coords + static channel init).
    survey_init: np.ndarray
    prev_y: np.ndarray
    prev_x: np.ndarray
    prev_n: np.ndarray


def new_cache(map_size: int = SIZE) -> WorldCache:
    nb = map_size // (1 << BLOCK_SHIFT)
    return WorldCache(
        node_snap_alive=np.zeros(MAX_NODES, np.bool_),
        node_snap_y=np.full(MAX_NODES, -1, np.int64),
        node_snap_x=np.full(MAX_NODES, -1, np.int64),
        node_id=np.zeros((map_size, map_size), np.int8),
        node_dist=np.full((map_size, map_size), 1e9, np.float32),
        at_nest=np.zeros((map_size, map_size), np.bool_),
        u_snap_kind=np.full(MAX_UNITS, -1, np.int8),
        u_snap_traits=np.full((MAX_UNITS, N_TRAITS), -1.0, np.float32),
        u_max_hp=np.zeros(MAX_UNITS, np.float32),
        u_max_energy=np.zeros(MAX_UNITS, np.float32),
        u_max_cargo=np.zeros(MAX_UNITS, np.float32),
        u_damage=np.zeros(MAX_UNITS, np.float32),
        u_gather=np.zeros(MAX_UNITS, np.float32),
        u_upkeep=np.zeros(MAX_UNITS, np.float32),
        u_move_cost=np.zeros(MAX_UNITS, np.float32),
        u_pack_weight=np.zeros(MAX_UNITS, np.int8),
        acted=np.zeros(MAX_UNITS, np.bool_),
        alive_order=np.zeros(MAX_UNITS, np.int32),
        reward_sum=np.zeros((map_size + 1, map_size + 1), np.float32),
        reward_cnt=np.zeros((map_size + 1, map_size + 1), np.float32),
        pher_buf=np.zeros((map_size, map_size), np.float32),
        pher_row_active=np.zeros(map_size, np.bool_),
        blk_units=np.zeros((nb, nb), np.int16),
        blk_hunters=np.zeros((nb, nb), np.int16),
        blk_grazers=np.zeros((nb, nb), np.int16),
        blk_eggs=np.zeros((nb, nb), np.int16),
        pack_grid=np.zeros((map_size, map_size), np.int16),
        flee_ty=np.zeros(512, np.int16),
        flee_tx=np.zeros(512, np.int16),
        survey_init=np.zeros(1, np.bool_),
        prev_y=np.zeros(SPARSE_CAP, np.int16),
        prev_x=np.zeros(SPARSE_CAP, np.int16),
        prev_n=np.zeros(1, np.int32),
    )


def invalidate_cache(cache: WorldCache):
    """Force full refresh of node, trait, and static survey caches (e.g. after loading a save)."""
    cache.node_snap_alive[:] = False
    cache.node_snap_y[:] = -1
    cache.u_snap_kind[:] = -1
    cache.survey_init[0] = False
    cache.prev_n[0] = 0


@njit(cache=True)
def _sync_node_cache(n_alive, n_y, n_x, snap_alive, snap_y, snap_x, node_id, node_dist, at_nest):
    dirty = False
    for n in range(MAX_NODES):
        a = n_alive[n]
        if a != snap_alive[n] or (a and (n_y[n] != snap_y[n] or n_x[n] != snap_x[n])):
            dirty = True
            break
    if not dirty:
        return
    ids = np.empty(MAX_NODES, np.int8)
    ys = np.empty(MAX_NODES, np.int64)
    xs = np.empty(MAX_NODES, np.int64)
    cnt = 0
    for n in range(MAX_NODES):
        a = n_alive[n]
        snap_alive[n] = a
        snap_y[n] = n_y[n]
        snap_x[n] = n_x[n]
        if a:
            ids[cnt] = n
            ys[cnt] = n_y[n]
            xs[cnt] = n_x[n]
            cnt += 1
    if cnt == 0:
        node_id[:, :] = 0
        node_dist[:, :] = np.float32(1e9)
        at_nest[:, :] = False
        return
    sz = node_id.shape[0]
    if cnt == 1:
        nid = ids[0]
        ny0 = ys[0]
        nx0 = xs[0]
        for y in range(sz):
            dy = y - ny0
            ady = dy if dy >= 0 else -dy
            dy2 = dy * dy
            for x in range(sz):
                dx = x - nx0
                adx = dx if dx >= 0 else -dx
                node_id[y, x] = nid
                node_dist[y, x] = np.float32(np.sqrt(float(dy2 + dx * dx)))
                at_nest[y, x] = (ady if ady > adx else adx) <= DROP_RADIUS
        return
    for y in range(sz):
        for x in range(sz):
            best_id = ids[0]
            dy0 = ys[0] - y
            dx0 = xs[0] - x
            best_d2 = dy0 * dy0 + dx0 * dx0
            best_ny = ys[0]
            best_nx = xs[0]
            for m in range(1, cnt):
                dy = ys[m] - y
                dx = xs[m] - x
                d2 = dy * dy + dx * dx
                if d2 < best_d2:
                    best_d2 = d2
                    best_id = ids[m]
                    best_ny = ys[m]
                    best_nx = xs[m]
            node_id[y, x] = best_id
            node_dist[y, x] = np.float32(np.sqrt(float(best_d2)))
            ady = best_ny - y
            if ady < 0:
                ady = -ady
            adx = best_nx - x
            if adx < 0:
                adx = -adx
            at_nest[y, x] = (ady if ady > adx else adx) <= DROP_RADIUS


@njit(cache=True)
def _sync_trait_cache(u_alive, u_kind, u_traits, snap_kind, snap_traits,
                      max_hp, max_energy, max_cargo, damage, gather, upkeep, move_cost, pack_weight):
    for i in range(MAX_UNITS):
        if not u_alive[i]:
            continue
        k = u_kind[i]
        b = u_traits[i, T_BITE]
        sh = u_traits[i, T_SHELL]
        h = u_traits[i, T_HAUL]
        si = u_traits[i, T_SIGHT]
        if (snap_kind[i] != k or snap_traits[i, 0] != b or snap_traits[i, 1] != sh
                or snap_traits[i, 2] != h or snap_traits[i, 3] != si):
            snap_kind[i] = k
            snap_traits[i, 0] = b
            snap_traits[i, 1] = sh
            snap_traits[i, 2] = h
            snap_traits[i, 3] = si
            max_hp[i] = np.float32(trait_hp(k, sh, h))
            max_energy[i] = np.float32(trait_max_energy(k, h))
            max_cargo[i] = np.float32(trait_cargo(k, h))
            damage[i] = np.float32(trait_damage(k, b, h))
            gather[i] = np.float32(trait_gather(k, h))
            upkeep[i] = np.float32(trait_upkeep(k, b, sh, h, si))
            move_cost[i] = np.float32(trait_move_cost(k, b, sh, h))
            pack_weight[i] = trait_pack_weight(k, b, sh, h)


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------


def _noise(rng, octaves=(4, 8, 16, 32), falloff=0.55, map_size=SIZE):
    """Smooth 0..1 value noise."""
    out = np.zeros((map_size, map_size))
    amp = 1.0
    t = np.arange(map_size) / map_size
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
    span = out.max() - out.min()
    return (out - out.min()) / (span if span > 1e-9 else 1.0)


def _largest_landmass(land):
    sz = land.shape[0]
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
                if 0 <= ny < sz and 0 <= nx < sz and land[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if mask.sum() > best.sum():
            best = mask
    return best


def new_world(seed=0, map_size=SIZE):
    if map_size < 64 or map_size > SIZE or map_size % REGION_SIZE != 0:
        raise ValueError(f"map_size must be a multiple of {REGION_SIZE} in [64, {SIZE}], got {map_size}")
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1, 1, map_size)
    edge = np.maximum(np.abs(axis[:, None]), np.abs(axis[None, :]))
    raw_h = _noise(rng, (3, 6, 12, 24), map_size=map_size) - 0.72 * np.clip(edge - 0.72, 0, 1) / 0.28
    # Carve meandering river valleys so islands naturally form basins, rolling plains, and highlands.
    valley = np.abs(_noise(rng, (3, 6), map_size=map_size) - 0.5) * 2.0
    height = raw_h - 0.16 * np.clip(1.0 - valley * 3.2, 0, 1)
    terrain = np.where(height < 0.33, WATER, LAND).astype(np.uint8)
    elevation = np.zeros((map_size, map_size), np.float32)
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
    base_fert = np.clip(_noise(rng, (6, 12, 24), map_size=map_size) * 1.35 - 0.15, 0.10, 1.0)
    # Lush lowlands vs. sparse highlands: workers must farm valleys while fighters contest ridges.
    elev_factor = np.clip(1.25 - 0.95 * elevation, 0.18, 1.25)
    fertility = np.clip(base_fert * elev_factor, 0.05, 1.0).astype(np.float32)
    fertility[terrain != LAND] = 0

    # The core settles anywhere on the mainland with food and room around it. If it were always
    # in the same area, the Overmind could learn where home is without ever looking.
    elbow = min(ELBOW_ROOM, max(4, map_size // 16))
    total = np.pad(np.where(main, fertility, 0), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    land = np.pad(main.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    side, inside = 2 * elbow + 1, slice(elbow, map_size - elbow)

    def around(t):
        return (t[side:, side:] - t[:-side, side:] - t[side:, :-side] + t[:-side, :-side]) / side**2

    good = np.zeros_like(main)
    good[inside, inside] = main[inside, inside] & (around(land) > 0.75)
    if not good.any():
        good = main
    plenty = np.zeros((map_size, map_size))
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

    area_scale = (map_size / float(SIZE)) ** 2
    n_blooms = max(1, min(N_BLOOMS, int(round(N_BLOOMS * area_scale))))
    n_herds = max(1, min(HERDS, int(round(HERDS * area_scale))))
    n_grazers = max(8, min(START_GRAZERS, int(round(START_GRAZERS * area_scale))))
    n_drones = max(12, min(START_DRONES, int(round(START_DRONES * (map_size / float(SIZE))))))
    n_regions = map_size // REGION_SIZE

    s = State(
        terrain=terrain,
        elevation=elevation,
        fertility=fertility,
        mainland=main,
        food=(fertility * 0.7).astype(np.float32),
        meat=np.zeros((map_size, map_size), np.float32),
        pher=np.zeros((PHEROMONES, map_size, map_size), np.float32),
        occ=np.zeros((map_size, map_size), np.int32),
        core=core,
        clock=np.zeros(12, np.int64),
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
        u_morph=units(np.int8),
        u_owner=units(np.int64),
        u_traits=np.full((MAX_UNITS, N_TRAITS), DEFAULT_TRAIT, np.float32),
        u_uid=units(np.int64),
        next_uid=np.zeros(1, np.int64),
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
        e_morph=eggs(np.int8),
        e_owner=eggs(np.int64),
        e_traits=np.full((MAX_EGGS, N_TRAITS), DEFAULT_TRAIT, np.float32),
        e_mass=eggs(np.float32),
        egg=np.zeros((map_size, map_size), np.int32),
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
        reserve=np.array([RESERVE], np.float64),
        delivered=np.zeros(1, np.float64),
        losses=np.zeros((2 * STRAINS, 3), np.int64),
        ledger=np.zeros((LEDGER, 2), np.float64),
        blooms=np.zeros((n_blooms, 6), np.float64),
        herds=np.zeros((n_herds, 5), np.float64),
        colonies=np.zeros((MAX_COLONIES, COLONY_COLS), np.float64),
        human_pool=np.zeros((HUMAN_POOL_SIZE, POOL_COLS), np.float64),
        casualties=np.zeros((map_size, map_size), np.float32),
        combat=np.zeros((map_size, map_size), np.float32),
        gathered=np.zeros(2, np.float64),
        drill=np.zeros(1, np.int64),
        # At most one action and one death per drone, plus critter actions,
        # starvation, eggs and outposts. Row zero holds the write cursor.
        events=np.zeros((1 + 2 * MAX_UNITS + 2 * MAX_CRITTERS + 3 * MAX_EGGS, 8), np.int32),
        challenge=np.array([MIGRATION], np.int64),
        weather=np.zeros((2, map_size, map_size), np.float32),
        bio_delta=np.zeros((n_regions, n_regions), np.float32),
        bio_acquired=np.zeros((n_regions, n_regions), np.float32),
        total_acquired=np.zeros(1, np.float64),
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
    for i in range(n_blooms):
        _new_bloom(s, i)
        s.blooms[i, 4] = rng.uniform(200, 900)  # don't let them all fade together
    update_weather(s)
    immigrate(s, GRAZER, n_grazers)
    for h in range(n_herds):
        _found_herd(s, h)
    _scatter_drones(s, n_drones)
    s.counters[:] = 0
    s.bio_delta[:] = 0.0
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
def _inside(s, y, x):
    sz = s.terrain.shape[0]
    return 0 <= y < sz and 0 <= x < sz


@njit(cache=True)
def _free(s, y, x):
    return _inside(s, y, x) and s.terrain[y, x] == LAND and s.occ[y, x] == 0


@njit(cache=True)
def _direction(k):
    if k == 0:
        return -1, 0
    if k == 1:
        return 1, 0
    if k == 2:
        return 0, -1
    return 0, 1


# Fighters carry nothing, so for them the third trait is size: from a zergling at 0 to an ultralisk at 1. Big ones are
# dear to lay and slow to hatch, but strong, and they eat little for their strength.
ULTRALISK = 0.6  # size from which people would call it one
SIZE_HP, SIZE_DAMAGE, SIZE_EGG, SIZE_UPKEEP, SIZE_TICKS, SIZE_PACK = 3.0, 1.5, 3.0, 0.6, 1.0, 4.0


@njit(cache=True)
def _bulk_of(kind, size):
    """0 for workers and the smallest fighters, 1 for a full-grown ultralisk."""
    return size ** 1.5 if kind == FIGHTER else 0.0


@njit(cache=True)
def trait_hp(kind, shell, size=0.0):
    return (0.70 + 1.40 * shell) if kind == WORKER else (1.15 + 2.45 * shell) * (1 + SIZE_HP * _bulk_of(kind, size))


@njit(cache=True)
def trait_damage(kind, bite, size=0.0):
    return (0.12 + 0.28 * bite) if kind == WORKER else (0.32 + 0.48 * bite) * (1 + SIZE_DAMAGE * _bulk_of(kind, size))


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
def trait_pack_weight(kind, bite, shell, size=0.0):
    if kind == FIGHTER:
        return (3 if shell >= 0.55 else 2) + int(SIZE_PACK * _bulk_of(kind, size))
    return 2 if bite + shell >= 1.2 else 1


@njit(cache=True)
def trait_upkeep(kind, bite, shell, haul, sight):
    cost = 0.0026 + 0.0018 * (bite ** 1.5) + 0.0018 * (shell ** 1.5) + 0.0003 * (sight ** 1.5)
    return cost * (1 + SIZE_UPKEEP * _bulk_of(kind, haul)) if kind == FIGHTER else cost + 0.0010 * (haul ** 1.5)


@njit(cache=True)
def trait_move_cost(kind, bite, shell, haul):
    cost = 0.0005 + 0.0015 * (shell ** 1.5) + 0.0004 * (bite ** 1.5)
    return cost * (1 + SIZE_UPKEEP * _bulk_of(kind, haul)) if kind == FIGHTER else cost + 0.0008 * (haul ** 1.5)


@njit(cache=True)
def trait_egg_cost(kind, bite, shell, haul, sight):
    if kind == OUTPOST:
        return BASE_EGG_COST[OUTPOST]
    load = 0.55 * (bite ** 1.6) + 0.50 * (shell ** 1.6) + 0.10 * (sight ** 1.6)
    if kind == FIGHTER:
        return (BASE_EGG_COST[kind] + load + 0.12 * (bite + shell) ** 2) * (1 + SIZE_EGG * _bulk_of(kind, haul))
    return BASE_EGG_COST[kind] + load + 0.45 * (haul ** 1.6) + 0.12 * (bite + shell + haul) ** 2


@njit(cache=True)
def trait_egg_ticks(kind, haul):
    return EGG_TICKS[kind] * (1 + SIZE_TICKS * _bulk_of(kind, haul))


@njit(cache=True)
def _pack_count(s, y, x):
    """How intimidating the drones around this tile are."""
    sz = s.terrain.shape[0]
    n = 0
    for yy in range(max(0, y - PACK_RADIUS), min(sz, y + PACK_RADIUS + 1)):
        for xx in range(max(0, x - PACK_RADIUS), min(sz, x + PACK_RADIUS + 1)):
            o = s.occ[yy, xx]
            if o > 0:
                j = o - 1
                n += trait_pack_weight(s.u_kind[j], s.u_traits[j, T_BITE], s.u_traits[j, T_SHELL], s.u_traits[j, T_HAUL])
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
    sz = s.terrain.shape[0]
    pad = min(8, sz // 8)
    y, x = s.core[0], s.core[1]
    guard_r = min(24, sz // 4) if i < GUARDED_BLOOMS else min(14, sz // 6)
    for _ in range(300):
        yy, xx = np.random.randint(pad, sz - pad), np.random.randint(pad, sz - pad)
        if s.terrain[yy, xx] == LAND and not _near_core(s, yy, xx, guard_r):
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
    sz = s.terrain.shape[0]
    n_blooms = s.blooms.shape[0]
    for i in range(n_blooms):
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
            if b[k] < 6 or b[k] > sz - 7:
                b[k] = min(sz - 7.0, max(6.0, b[k]))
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
    sz = s.terrain.shape[0]
    weather = s.weather
    ch = s.challenge[0]
    strength = 0.0 if ch == CLASSIC else min(1.0, max(0.0, (s.clock[TICK] - 600) / 1000.0))
    w0 = weather[0]
    w1 = weather[1]
    w0[:, :] = np.float32(0.0)
    if ch != TEMPEST:
        for y in range(sz):
            if w1[y, 0] != np.float32(0.0):
                w1[:, :] = np.float32(0.0)
                break
    if strength == 0.0:
        return
    blooms = s.blooms
    n_blooms = blooms.shape[0]
    r2_f = np.float32(BLOOM_RADIUS * BLOOM_RADIUS)
    inv_r = np.float32(1.4 / BLOOM_RADIUS)
    for i in range(n_blooms):
        cy = np.float32(blooms[i, 0])
        cx = np.float32(blooms[i, 1])
        age = blooms[i, 4]
        life = blooms[i, 5]
        peak = np.float32(
            strength * (1.0 if i < GUARDED_BLOOMS else 0.7) * max(0.0, min(1.0, age / 200.0, (life - age) / 200.0))
        )
        if peak <= np.float32(0.0):
            continue
        y0 = max(0, int(cy) - BLOOM_RADIUS)
        y1 = min(sz, int(cy) + BLOOM_RADIUS + 2)
        for y in range(y0, y1):
            dy = np.float32(y) - cy
            dy2 = dy * dy
            if dy2 >= r2_f:
                continue
            span = int(np.sqrt(r2_f - dy2)) + 1
            x0 = max(0, int(cx) - span)
            x1 = min(sz, int(cx) + span + 2)
            for x in range(x0, x1):
                dx = np.float32(x) - cx
                d2 = dy2 + dx * dx
                if d2 < r2_f:
                    t = np.float32(1.4) - np.sqrt(d2) * inv_r
                    if t > np.float32(1.0):
                        t = np.float32(1.0)
                    rain = peak * t
                    if rain > w0[y, x]:
                        w0[y, x] = rain
    if ch == TEMPEST:
        storm_y = np.float32((s.clock[TICK] % 800) / 800.0 * (sz + 24) - 12.0)
        str32 = np.float32(strength)
        inv12 = np.float32(1.0 / 12.0)
        for y in range(sz):
            v = str32 * max(np.float32(0.0), np.float32(1.0) - abs(np.float32(y) - storm_y) * inv12)
            w1[y, :] = v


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
    sz = s.terrain.shape[0]
    min_r = min(10, sz // 6) if kind == GRAZER else min(30, sz // 3)
    placed = 0
    for _ in range(count * 200):
        if placed >= count:
            break
        y, x = np.random.randint(0, sz), np.random.randint(0, sz)
        if _near_core(s, y, x, min_r):
            continue
        if place_wild_critter(s, kind, y, x):
            placed += 1
    return placed


@njit(cache=True)
def _place_unit(s, acted, y, x, kind, brood, strain, bite=DEFAULT_TRAIT, shell=DEFAULT_TRAIT,
                haul=DEFAULT_TRAIT, sight=DEFAULT_TRAIT, owner=0, morph=-1):
    # Slots that acted this tick stay reserved so their last reward isn't mixed up.
    m_slot = morph if morph >= 0 else (2 if kind == FIGHTER else 0)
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
            s.u_hp[i] = trait_hp(kind, shell, haul)
            s.u_age[i] = 0
            s.u_max_age[i] = np.random.randint(MIN_DRONE_AGE, MAX_DRONE_AGE + 1)
            s.u_cargo[i] = 0
            s.u_brood[i], s.u_strain[i], s.u_owner[i] = brood, strain, owner
            s.u_morph[i] = np.int8(m_slot)
            s.next_uid[0] += 1
            s.u_uid[i] = s.next_uid[0]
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
    return _inside(s, y, x) and s.terrain[y, x] == LAND and s.egg[y, x] == 0


@njit(cache=True)
def _add_egg(s, kind, y, x, left, brood, strain=0, bite=DEFAULT_TRAIT, shell=DEFAULT_TRAIT,
             haul=DEFAULT_TRAIT, sight=DEFAULT_TRAIT, owner=0, mass=0.0, morph=-1):
    m_slot = morph if morph >= 0 else (2 if kind == FIGHTER else 0)
    for i in range(MAX_EGGS):
        if not s.e_alive[i]:
            s.e_alive[i] = True
            s.e_y[i], s.e_x[i] = y, x
            s.e_kind[i], s.e_left[i], s.e_brood[i], s.e_strain[i] = kind, left, brood, strain
            s.e_morph[i] = np.int8(m_slot)
            s.e_owner[i] = owner
            s.e_traits[i, T_BITE] = bite
            s.e_traits[i, T_SHELL] = shell
            s.e_traits[i, T_HAUL] = haul
            s.e_traits[i, T_SIGHT] = sight
            s.e_mass[i] = np.float32(mass)
            s.egg[y, x] = i + 1
            return True
    return False


@njit(cache=True)
def _remove_egg(s, i):
    s.e_alive[i] = False
    s.e_mass[i] = np.float32(0.0)
    s.egg[s.e_y[i], s.e_x[i]] = 0


@njit(cache=True)
def _destroy_egg(s, i):
    """Destroy an incubating egg (eaten/crushed/smitten) and account for its exact lost biomass."""
    if s.e_brood[i] > 0 and s.e_mass[i] > 0.0:
        _add_bio_delta(s, s.e_y[i], s.e_x[i], -float(s.e_mass[i]))
    _remove_egg(s, i)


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
def lay_options_for_cached(s, cache, seen, region, costs):
    """Exact per-tile affordability & spacing check per region (cached).

    Guarantees that if out[kind, ry, rx] is True, at least one visible open land tile in (ry, rx)
    is strictly affordable at `costs[kind, ry, rx]` (and spacing-valid for OUTPOST).
    """
    sz = s.terrain.shape[0]
    n = sz // region
    out = np.zeros((N_BROODS, n, n), np.bool_)
    e_alive = s.e_alive
    if e_alive.sum() > MAX_EGGS - CLUTCH - _spore_floor(sz):  # leave slots for emergency eggs
        return out
    _sync_node_cache(
        s.n_alive, s.n_y, s.n_x,
        cache.node_snap_alive, cache.node_snap_y, cache.node_snap_x,
        cache.node_id, cache.node_dist, cache.at_nest,
    )
    terrain = s.terrain
    egg = s.egg
    e_kind = s.e_kind
    e_y = s.e_y
    e_x = s.e_x
    node_dist = cache.node_dist
    store0 = s.store[0]
    spacing = float(_outpost_spacing(sz))
    oe_y = np.empty(MAX_NODES, np.int64)
    oe_x = np.empty(MAX_NODES, np.int64)
    n_oe = 0
    for i in range(MAX_EGGS):
        if e_alive[i] and e_kind[i] == OUTPOST:
            if n_oe < MAX_NODES:
                oe_y[n_oe] = e_y[i]
                oe_x[n_oe] = e_x[i]
            n_oe += 1
    outpost_ok = (s.clock[OUTPOSTS_ON] != 0) and (int(s.n_alive.sum()) + n_oe < MAX_NODES)
    oe_check = n_oe if n_oe < MAX_NODES else MAX_NODES
    for ry in range(n):
        y0 = ry * region
        y1 = y0 + region
        for rx in range(n):
            x0 = rx * region
            x1 = x0 + region
            min_dist = 1e9
            outpost_spot = False
            cw = float(costs[WORKER, ry, rx])
            cf = float(costs[FIGHTER, ry, rx])
            co = float(costs[OUTPOST, ry, rx])
            for y in range(y0, y1):
                for x in range(x0, x1):
                    if seen[y, x] and terrain[y, x] == LAND and egg[y, x] == 0:
                        d = float(node_dist[y, x])
                        if d < min_dist:
                            min_dist = d
                        if outpost_ok and not outpost_spot and d >= spacing:
                            if store0 >= co * (1.0 + DISTANCE_COST * d):
                                ok_oe = True
                                for m in range(oe_check):
                                    if np.hypot(float(oe_y[m] - y), float(oe_x[m] - x)) < spacing:
                                        ok_oe = False
                                        break
                                if ok_oe:
                                    outpost_spot = True
            if min_dist >= 1e8:
                continue
            mult = 1.0 + DISTANCE_COST * min_dist
            if store0 >= cw * mult:
                out[WORKER, ry, rx] = True
            if store0 >= cf * mult:
                out[FIGHTER, ry, rx] = True
            if outpost_spot:
                out[OUTPOST, ry, rx] = True
    return out


@njit(cache=True, nogil=True)
def lay_options_for(s, seen, region, costs):
    """Exact per-tile affordability & spacing check per region."""
    sz = s.terrain.shape[0]
    n = sz // region
    out = np.zeros((N_BROODS, n, n), np.bool_)
    e_alive = s.e_alive
    if e_alive.sum() > MAX_EGGS - CLUTCH - _spore_floor(sz):  # leave slots for emergency eggs
        return out
    terrain = s.terrain
    egg = s.egg
    n_alive = s.n_alive
    n_y = s.n_y
    n_x = s.n_x
    e_kind = s.e_kind
    e_y = s.e_y
    e_x = s.e_x
    store0 = s.store[0]
    spacing = float(_outpost_spacing(sz))
    ny_a = np.empty(MAX_NODES, np.int64)
    nx_a = np.empty(MAX_NODES, np.int64)
    n_nodes = 0
    for nd in range(MAX_NODES):
        if n_alive[nd]:
            ny_a[n_nodes] = n_y[nd]
            nx_a[n_nodes] = n_x[nd]
            n_nodes += 1
    oe_y = np.empty(MAX_NODES, np.int64)
    oe_x = np.empty(MAX_NODES, np.int64)
    n_oe = 0
    for i in range(MAX_EGGS):
        if e_alive[i] and e_kind[i] == OUTPOST:
            if n_oe < MAX_NODES:
                oe_y[n_oe] = e_y[i]
                oe_x[n_oe] = e_x[i]
            n_oe += 1
    outpost_ok = (s.clock[OUTPOSTS_ON] != 0) and (n_nodes + n_oe < MAX_NODES)
    oe_check = n_oe if n_oe < MAX_NODES else MAX_NODES
    for ry in range(n):
        y0 = ry * region
        y1 = y0 + region
        for rx in range(n):
            x0 = rx * region
            x1 = x0 + region
            min_dist = 1e9
            outpost_spot = False
            cw = float(costs[WORKER, ry, rx])
            cf = float(costs[FIGHTER, ry, rx])
            co = float(costs[OUTPOST, ry, rx])
            for y in range(y0, y1):
                for x in range(x0, x1):
                    if seen[y, x] and terrain[y, x] == LAND and egg[y, x] == 0:
                        best_d2 = 1e18
                        for nd in range(n_nodes):
                            dy = ny_a[nd] - y
                            dx = nx_a[nd] - x
                            d2 = float(dy * dy + dx * dx)
                            if d2 < best_d2:
                                best_d2 = d2
                        d = np.sqrt(best_d2) if n_nodes > 0 else 1e9
                        if d < min_dist:
                            min_dist = d
                        if outpost_ok and not outpost_spot and d >= spacing:
                            if store0 >= co * (1.0 + DISTANCE_COST * d):
                                ok_oe = True
                                for m in range(oe_check):
                                    if np.hypot(float(oe_y[m] - y), float(oe_x[m] - x)) < spacing:
                                        ok_oe = False
                                        break
                                if ok_oe:
                                    outpost_spot = True
            if min_dist >= 1e8:
                continue
            mult = 1.0 + DISTANCE_COST * min_dist
            if store0 >= cw * mult:
                out[WORKER, ry, rx] = True
            if store0 >= cf * mult:
                out[FIGHTER, ry, rx] = True
            if outpost_spot:
                out[OUTPOST, ry, rx] = True
    return out


@njit(cache=True, nogil=True)
def lay_options(s, seen, region):
    """Which regions the Overmind could lay each kind of egg in: visible, open and affordable."""
    n = s.terrain.shape[0] // region
    costs = np.empty((N_BROODS, n, n), np.float32)
    for k in range(N_BROODS):
        costs[k, :, :] = trait_egg_cost(k, DEFAULT_TRAIT, DEFAULT_TRAIT, DEFAULT_TRAIT, DEFAULT_TRAIT)
    return lay_options_for(s, seen, region, costs)


@njit(cache=True)
def lay(s, kind, ry, rx, region, seen, brood, strain=0, bite=DEFAULT_TRAIT, shell=DEFAULT_TRAIT,
        haul=DEFAULT_TRAIT, sight=DEFAULT_TRAIT, morph=-1):
    """Lay a clutch on random visible, open, strictly affordable (and spacing-valid) tiles in one region."""
    sz = s.terrain.shape[0]
    spacing = float(_outpost_spacing(sz))
    base = trait_egg_cost(kind, bite, shell, haul, sight)
    oe_y = np.empty(MAX_NODES, np.int64)
    oe_x = np.empty(MAX_NODES, np.int64)
    n_oe = 0
    if kind == OUTPOST:
        for i in range(MAX_EGGS):
            if s.e_alive[i] and s.e_kind[i] == OUTPOST:
                if n_oe < MAX_NODES:
                    oe_y[n_oe] = s.e_y[i]
                    oe_x[n_oe] = s.e_x[i]
                n_oe += 1
        if int(s.n_alive.sum()) + n_oe >= MAX_NODES:
            return 0
    oe_check = n_oe if n_oe < MAX_NODES else MAX_NODES

    laid = 0
    for _ in range(1 if kind == OUTPOST else CLUTCH):
        store0 = s.store[0]
        n, ty, tx, tcost = 0, -1, -1, 0.0
        for y in range(ry * region, (ry + 1) * region):
            for x in range(rx * region, (rx + 1) * region):
                if not (seen[y, x] and _open_for_egg(s, y, x)):
                    continue
                _, dist = nearest_node(s, y, x)
                cost = base * (1.0 + DISTANCE_COST * dist)
                if store0 < cost:
                    continue
                if kind == OUTPOST:
                    if dist < spacing:
                        continue
                    ok_oe = True
                    for m in range(oe_check):
                        if np.hypot(float(oe_y[m] - y), float(oe_x[m] - x)) < spacing:
                            ok_oe = False
                            break
                    if not ok_oe:
                        continue
                n += 1
                if np.random.randint(n) == 0:
                    ty, tx, tcost = y, x, cost
        if n == 0:
            break
        paid = tcost
        if kind == OUTPOST:
            owner = 0
            egg_strain = max(1, min(CEREBRATE_BROODS, strain if strain > 0 else 1))
        else:
            node, _ = nearest_node(s, ty, tx)
            owner = node
            egg_strain = s.n_role[node] if node > 0 else 0
        egg_mass = base if brood > 0 else 0.0
        if not _add_egg(s, kind, ty, tx, trait_egg_ticks(kind, haul), brood, egg_strain, bite, shell, haul, sight, owner, egg_mass, morph):
            break
        s.store[0] -= paid
        # Conserved biomass delta: store paid `paid`, egg holds `egg_mass`, distance surcharge is lost food.
        _add_bio_delta(s, ty, tx, egg_mass - paid)
        s.ledger[brood, 1] += paid
        s.counters[LAID_WORKERS + kind] += 1
        laid += 1
    return laid


@njit(cache=True)
def _brood_lives(s, acted):
    """Eggs ripen, slower in a crowd, and hatch where there is room."""
    sz = s.terrain.shape[0]
    for i in range(MAX_EGGS):
        if not s.e_alive[i]:
            continue
        y, x, kind = s.e_y[i], s.e_x[i], s.e_kind[i]
        crowd = -1
        for yy in range(max(0, y - CROWD_RADIUS), min(sz, y + CROWD_RADIUS + 1)):
            for xx in range(max(0, x - CROWD_RADIUS), min(sz, x + CROWD_RADIUS + 1)):
                crowd += s.egg[yy, xx] > 0
        if kind == OUTPOST:
            if s.store[0] < OUTPOST_FEED:
                continue
            s.store[0] -= OUTPOST_FEED
            if s.e_brood[i] > 0:
                s.e_mass[i] += np.float32(OUTPOST_FEED)
            else:
                _add_bio_delta(s, y, x, -OUTPOST_FEED)
            s.ledger[s.e_brood[i], 1] += OUTPOST_FEED
        s.e_left[i] -= 1 / (1 + CROWDING * crowd)
        if s.e_left[i] > 0:
            continue
        if kind == OUTPOST:
            placed_node = False
            for n in range(1, MAX_NODES):
                if not s.n_alive[n]:
                    s.n_alive[n] = True
                    s.n_y[n], s.n_x[n], s.n_hp[n] = y, x, OUTPOST_HP
                    s.n_brood[n], s.n_age[n] = s.e_brood[i], 0
                    s.n_role[n] = max(1, min(CEREBRATE_BROODS, s.e_strain[i] if s.e_strain[i] > 0 else 1))
                    s.n_inflow[n] = 0
                    s.n_pull[n, 0], s.n_pull[n, 1] = 0.0, 0.0
                    s.n_acc[n], s.n_moving[n] = 0.0, False
                    # Reconcile any tiny crowding/damage feed difference between egg mass and living Cerebrate mass.
                    _add_bio_delta(s, y, x, OUTPOST_TOTAL_COST - float(s.e_mass[i]))
                    s.counters[FOUNDED_OUTPOSTS] += 1
                    _event(s, FOUNDED, 0, 0, y, x, y, x)
                    placed_node = True
                    break
            if not placed_node:
                _destroy_egg(s, i)
            else:
                _remove_egg(s, i)
            continue
        spot = np.random.randint(9)
        for k in range(10):
            dy, dx = (0, 0) if k == 0 else ((spot + k) % 9 // 3 - 1, (spot + k) % 9 % 3 - 1)
            if _free(s, y + dy, x + dx):
                if _place_unit(s, acted, y + dy, x + dx, kind, s.e_brood[i], s.e_strain[i],
                               s.e_traits[i, T_BITE], s.e_traits[i, T_SHELL],
                               s.e_traits[i, T_HAUL], s.e_traits[i, T_SIGHT], s.e_owner[i], int(s.e_morph[i])):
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
    if s.n_alive[n]:
        _add_bio_delta(s, s.n_y[n], s.n_x[n], -OUTPOST_TOTAL_COST)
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
            if not _inside(s, ty, tx) or s.terrain[ty, tx] != LAND:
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
    """Rooted Cerebrate mycelium dissolves carcasses & siphons ripe grass uniformly across CREEP_RADIUS."""
    sz = s.terrain.shape[0]
    cy, cx = int(s.n_y[n]), int(s.n_x[n])
    r = _creep_radius(sz)
    r2 = r * r
    phase = (int(s.clock[TICK]) + n) & 3
    y_off = phase & 1
    x_off = (phase >> 1) & 1
    y0, y1 = max(0, cy - r), min(sz, cy + r + 1)
    x0, x1 = max(0, cx - r), min(sz, cx + r + 1)
    if (y0 & 1) != y_off:
        y0 += 1
    if (x0 & 1) != x_off:
        x0 += 1

    gained = 0.0
    # Pass 1: dissolve fallen meat anywhere on Creep first (defensive wins fuel immediate counter-waves)
    for y in range(y0, y1, 2):
        dy2 = (y - cy) * (y - cy)
        for x in range(x0, x1, 2):
            dx = x - cx
            if dy2 + dx * dx > r2 or s.terrain[y, x] != LAND:
                continue
            m = s.meat[y, x]
            if m > 0.02:
                rem = CREEP_MEAT_CAP - gained
                if rem <= 1e-6:
                    break
                take = min(m, CREEP_MEAT_RATE, rem / MEAT_VALUE)
                if take > 0.0:
                    s.meat[y, x] = m - take
                    val = take * MEAT_VALUE
                    gained += val
                    s.gathered[1] += val
        if gained >= CREEP_MEAT_CAP - 1e-6:
            break

    # Pass 2: uniform gentle grass siphon across the whole disk up to CREEP_CAP (no north-edge bias)
    plant_room = CREEP_CAP - gained
    if plant_room > 1e-6:
        avail_val = 0.0
        for y in range(y0, y1, 2):
            dy2 = (y - cy) * (y - cy)
            for x in range(x0, x1, 2):
                dx = x - cx
                if dy2 + dx * dx > r2 or s.terrain[y, x] != LAND:
                    continue
                f = s.food[y, x] - CREEP_STUBBLE
                if f > 0.0:
                    avail_val += (f if f < CREEP_PLANT_RATE else CREEP_PLANT_RATE) * PLANT_VALUE
        if avail_val > 1e-6:
            scale = 1.0 if avail_val <= plant_room else (plant_room / avail_val)
            plant_gained = 0.0
            for y in range(y0, y1, 2):
                dy2 = (y - cy) * (y - cy)
                for x in range(x0, x1, 2):
                    dx = x - cx
                    if dy2 + dx * dx > r2 or s.terrain[y, x] != LAND:
                        continue
                    f = s.food[y, x] - CREEP_STUBBLE
                    if f > 0.0:
                        take = (f if f < CREEP_PLANT_RATE else CREEP_PLANT_RATE) * scale
                        s.food[y, x] -= take
                        plant_gained += take * PLANT_VALUE
            gained += plant_gained
            s.gathered[0] += plant_gained

    if gained > 0.0:
        space = max(0.0, STORE_CAP - s.store[0])
        stored = min(gained, space)
        s.store[0] += stored
        _add_bio_delta(s, cy, cx, stored)
        _add_bio_acquired(s, cy, cx, stored)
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
            _add_bio_delta(s, s.n_y[n], s.n_x[n], -CEREBRATE_MOVE_UPKEEP)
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
                _add_bio_delta(s, s.n_y[n], s.n_x[n], -OUTPOST_UPKEEP)
                if s.n_age[n] <= OUTPOST_JUDGE_TICKS:
                    s.ledger[s.n_brood[n], 1] += OUTPOST_UPKEEP
                s.n_hp[n] = min(OUTPOST_HP, s.n_hp[n] + 0.01)
            else:
                s.n_hp[n] -= 0.02
        if s.n_hp[n] <= 0:
            _lose_outpost(s, n)


@njit(cache=True)
def _drop_meat(s, y, x, amount, radius=1):
    sz = s.terrain.shape[0]
    side = 2 * radius + 1
    per_tile = amount / (side * side)
    for yy in range(max(0, y - radius), min(sz, y + radius + 1)):
        for xx in range(max(0, x - radius), min(sz, x + radius + 1)):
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
            if not _inside(s, yy, xx):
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
    if counter != AGED_OUT:
        s.casualties[y, x] = min(1.0, s.casualties[y, x] + (1.0 if counter == HUNTED else 0.45))
    if s.u_brood[i] > 0:
        mass = trait_egg_cost(
            s.u_kind[i], s.u_traits[i, T_BITE], s.u_traits[i, T_SHELL],
            s.u_traits[i, T_HAUL], s.u_traits[i, T_SIGHT],
        )
        _add_bio_delta(s, y, x, -mass)
    s.u_alive[i] = False
    s.u_uid[i] = 0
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
    """Deprecated legacy helper; independent behavioral nudges are removed in v20."""
    return 0.0


@njit(cache=True)
def snack_floor(s, i):
    # A critically hungry drone can break rationing. Always use this same rule in the action mask.
    maximum = trait_max_energy(s.u_kind[i], s.u_traits[i, T_HAUL])
    return RESERVE if s.u_energy[i] < 0.2 * maximum else s.reserve[0]


@njit(cache=True)
def _unit_act(s, i, action, signal, reward):
    sz = s.terrain.shape[0]
    y, x, kind = s.u_y[i], s.u_x[i], s.u_kind[i]
    bite = s.u_traits[i, T_BITE]
    shell = s.u_traits[i, T_SHELL]
    haul = s.u_traits[i, T_HAUL]
    sight = s.u_traits[i, T_SIGHT]
    cost = trait_upkeep(kind, bite, shell, haul, sight)

    if action == EAT:
        max_e = trait_max_energy(kind, haul)
        room = max(0.0, max_e - s.u_energy[i])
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
            if more > 0.0:
                s.store[0] -= more
                _add_bio_delta(s, y, x, -more)
                take += more
                gain += more * STORE_ENERGY
        if (kind == WORKER and take < BITE and s.u_cargo[i] > 0.01
                and s.u_energy[i] < CARGO_EAT_THRESHOLD * max_e and room - gain > 1e-6):
            c_take = min(float(s.u_cargo[i]), BITE - take, (room - gain) / STORE_ENERGY)
            if c_take > 0.0:
                s.u_cargo[i] -= c_take
                take += c_take
                gain += c_take * STORE_ENERGY
        s.u_energy[i] += gain

    elif action <= RIGHT:
        cost += trait_move_cost(kind, bite, shell, haul)
        dy, dx = _direction(action - 1)
        if _free(s, y + dy, x + dx):
            up = s.elevation[y + dy, x + dx] - s.elevation[y, x]
            if up > 0:
                cost += UPHILL_COST * up
            s.occ[y, x] = 0
            y, x = y + dy, x + dx
            s.occ[y, x] = i + 1
            s.u_y[i], s.u_x[i] = y, x

    elif action == ATTACK:
        cost += ATTACK_COST
        target, weakest = -1, 99.0
        for yy in range(max(0, y - 1), min(sz, y + 2)):
            for xx in range(max(0, x - 1), min(sz, x + 2)):
                j = -s.occ[yy, xx] - 1
                if j >= 0 and s.c_hp[j] < weakest:
                    target, weakest = j, s.c_hp[j]
        if target >= 0:
            prey = s.c_kind[target]
            ty, tx = s.c_y[target], s.c_x[target]
            raw_dmg = trait_damage(kind, bite, haul) * elev_combat_mult(s, y, x, ty, tx)
            if prey == TANK:
                raw_dmg = max(TANK_MIN_DAMAGE, raw_dmg - TANK_ARMOR)
            damage = min(raw_dmg, s.c_hp[target])
            s.c_hp[target] -= damage
            killed = s.c_hp[target] <= 1e-6
            s.combat[ty, tx] = min(1.0, s.combat[ty, tx] + (1.0 if killed else 0.5))
            if prey == SETTLER or prey == SOLDIER or prey == CAMP or prey == TANK:
                c = s.c_home[target]
                if 0 <= c < MAX_COLONIES and s.colonies[c, 0] > 0:
                    s.colonies[c, 4] = COLONY_ALARM_TICKS
                    s.colonies[c, 5], s.colonies[c, 6] = y, x
                if prey == CAMP and not killed and 0 <= c < MAX_COLONIES and s.colonies[c, 0] > 0:
                    spill = min(CAMP_CHIP_LOOT, max(0.0, float(s.colonies[c, C_STORE])))
                    if spill > 0.0:
                        s.colonies[c, C_STORE] -= spill
                        _drop_meat(s, ty, tx, spill)  # chipping a camp spills real camp stockpile only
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

    if s.u_cargo[i] > 0:
        if _at_nest(s, y, x):
            n, _ = nearest_node(s, y, x)
            load = min(s.u_cargo[i], max(0.0, STORE_CAP - s.store[0]))
            s.n_inflow[n] += load
            s.delivered[0] += load
            s.counters[DELIVERIES] += 1
            s.u_cargo[i] = 0
            s.store[0] = min(STORE_CAP, s.store[0] + load)
            _add_bio_delta(s, y, x, load)
            _add_bio_acquired(s, y, x, load)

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
    sz = s.terrain.shape[0]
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
        for yy in range(max(0, y - r), min(sz, y + r + 1)):
            for xx in range(max(0, x - r), min(sz, x + r + 1)):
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
    sz = s.terrain.shape[0]
    y, x = s.c_y[i], s.c_x[i]
    chill = winter_chill(s)
    r = int(s.c_vision[i])
    nearest = 99
    for yy in range(max(0, y - r), min(sz, y + r + 1)):
        for xx in range(max(0, x - r), min(sz, x + r + 1)):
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
                if yy < 0 or yy >= sz or xx < 0 or xx >= sz or s.terrain[yy, xx] != LAND:
                    break
                score += s.food[yy, xx] * (1.0 - 0.15 * (step - 1))
            # Smell distant rain / lush pasture 8 and 16 tiles out (wildebeest migration).
            for far in (8, 16):
                yy, xx = y + dy * far, x + dx * far
                if 0 <= yy < sz and 0 <= xx < sz and s.terrain[yy, xx] == LAND:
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
    """Legacy no-op: independent guard rewards are replaced by Overmind centralized credit."""
    return


@njit(cache=True)
def _stalker_act(s, i, reward, done):
    sz = s.terrain.shape[0]
    y, x = s.c_y[i], s.c_x[i]
    respected = PACK_SIZE + int(s.c_bold[i] * 2)
    night = is_night(s)
    # Stalkers are nocturnal: sluggish and cautious by day, fast and aggressive at night.
    s.c_acc[i] += s.c_speed[i] * (1.20 if night else 0.55)
    hungry = STALKER_HUNGRY if night else STALKER_HUNGRY * 0.75

    if _pack_count(s, y, x) >= respected:
        while s.c_acc[i] >= 1:
            s.c_acc[i] -= 1
            _flee(s, i, s.c_vision[i], True, False)
        return

    # What to hunt: 1 drone, 2 grazer, 3 egg, 4 outpost. Guarded prey is left alone.
    prey, j, best, spared = 0, 0, 1e9, False
    if s.c_energy[i] < hungry:
        r = int(s.c_vision[i])
        for yy in range(max(0, y - r), min(sz, y + r + 1)):
            for xx in range(max(0, x - r), min(sz, x + r + 1)):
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
        _destroy_egg(s, j)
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
    sz = s.terrain.shape[0]
    y, x = s.c_y[i], s.c_x[i]
    hy, hx = int(s.blooms[s.c_home[i], 0]), int(s.blooms[s.c_home[i], 1])
    target, best = -1, 99
    r = int(s.c_vision[i])
    for yy in range(max(0, y - r), min(sz, y + r + 1)):
        for xx in range(max(0, x - r), min(sz, x + r + 1)):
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
    sz = s.terrain.shape[0]
    y, x = s.c_y[i], s.c_x[i]
    if s.c_hp[i] < CRITTER_HP[BEHEMOTH] * _bulk(s, i) - 0.01:
        n, target = 0, -1
        for yy in range(max(0, y - 1), min(sz, y + 2)):
            for xx in range(max(0, x - 1), min(sz, x + 2)):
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
    sz = s.terrain.shape[0]
    pad = min(8, sz // 8)
    near = DRILL_DISTANCE if s.drill[0] else min(HERD_DISTANCE, max(12, sz // 4))
    reach = DRILL_REACH if s.drill[0] else (min(FIRST_REACH, sz) if s.clock[TICK] == 0 else sz)
    y, x = s.core[0], s.core[1]
    for _ in range(1000):
        yy, xx = np.random.randint(pad, sz - pad), np.random.randint(pad, sz - pad)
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
        if _inside(s, yy, xx) and s.mainland[yy, xx]:
            placed += _join_herd(s, h, yy, xx, CALF if placed < CALVES else 1.0)


@njit(cache=True)
def _herds_live(s):
    """Herds move on with the seasons, grow slowly, and take long to come back once wiped out."""
    n_herds = s.herds.shape[0]
    size = np.zeros(n_herds, np.int64)
    for i in range(MAX_CRITTERS):
        if s.c_kind[i] == BEHEMOTH:
            hh = s.c_home[i]
            if 0 <= hh < n_herds:
                size[hh] += 1
    for h in range(n_herds):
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
        if _inside(s, yy, xx) and place_wild_critter(s, kind, yy, xx):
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
    sz = s.terrain.shape[0]
    pad = min(10, sz // 8)
    genes, gen = _pick_human_genome(s, parent_slot)
    highland = genes[H_HIGHLAND]
    near = COLONY_DRILL_DISTANCE if s.drill[0] else _colony_distance(sz)
    reach = COLONY_DRILL_REACH if s.drill[0] else sz
    c_space = _colony_spacing(sz)
    best_score = -1e9
    best_y, best_x = -1, -1
    found = 0
    for _ in range(500):
        yy, xx = np.random.randint(pad, sz - pad), np.random.randint(pad, sz - pad)
        if not (s.mainland[yy, xx] and _free(s, yy, xx) and s.fertility[yy, xx] > 0.22):
            continue
        if _near_core(s, yy, xx, near) or not _near_core(s, yy, xx, reach):
            continue
        far_enough = True
        for c in range(MAX_COLONIES):
            if s.colonies[c, C_ALIVE] > 0 and max(abs(yy - int(s.colonies[c, C_Y])), abs(xx - int(s.colonies[c, C_X]))) < c_space:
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
    sz = s.terrain.shape[0]
    y, x, c = s.c_y[i], s.c_x[i], s.c_home[i]
    camp_alive = 0 <= c < MAX_COLONIES and s.colonies[c, C_ALIVE] > 0
    # Flee nearby drones.
    for yy in range(max(0, y - 3), min(sz, y + 4)):
        for xx in range(max(0, x - 3), min(sz, x + 4)):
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
    for yy in range(max(0, y - 5), min(sz, y + 6)):
        for xx in range(max(0, x - 5), min(sz, x + 6)):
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
    """Catastrophic Hive Core breach: wipes pantry, crushes all eggs, ends the crusade."""
    sz = s.terrain.shape[0]
    cy, cx = s.core[0], s.core[1]
    lost_store = float(s.store[0])
    s.store[0] = 0.0
    if lost_store > 0.0:
        _add_bio_delta(s, cy, cx, -lost_store)
    for e in range(MAX_EGGS):
        if s.e_alive[e]:
            _destroy_egg(s, e)
    for yy in range(max(0, cy - 3), min(sz, cy + 4)):
        for xx in range(max(0, cx - 3), min(sz, cx + 4)):
            s.casualties[yy, xx] = 1.0
    if s.clock[STRICT_EPISODE] != 0:
        s.n_hp[0] = 0.0
        s.n_alive[0] = False
        s.clock[DEFEATED] = 1
    else:
        s.n_hp[0] = 0.20 * CORE_HP
    # Victorious warbands withdraw with their plunder: all camps enter a 1-season crusade cooldown.
    for col in range(MAX_COLONIES):
        if s.colonies[col, C_ALIVE] > 0:
            s.colonies[col, C_RAID] = -float(COLONY_CRUSADE_COOLDOWN)


@njit(cache=True)
def _tank_splash(s, i, ty, tx, skip_u, crusade, reward, done):
    """3x3 explosive cleave around a Siege Tank's impact tile; melts cheap unarmored Worker clumps."""
    sz = s.terrain.shape[0]
    for sy in range(max(0, ty - 1), min(sz, ty + 2)):
        for sx in range(max(0, tx - 1), min(sz, tx + 2)):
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
    sz = s.terrain.shape[0]
    is_tank = s.c_kind[i] == TANK
    hit_chance = TANK_HIT_CHANCE if is_tank else SOLDIER_HIT_CHANCE
    best_u, best_is_f = -1, False
    egg_hit = -1
    for yy in range(max(0, y - 1), min(sz, y + 2)):
        for xx in range(max(0, x - 1), min(sz, x + 2)):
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
            if loot > 0.0:
                s.store[0] -= loot
                _add_bio_delta(s, s.core[0], s.core[1], -loot)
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
                _destroy_egg(s, egg_hit)
        else:
            _destroy_egg(s, egg_hit)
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
        sz = s.terrain.shape[0]
        target, best = -1, 99
        egg_y, egg_x, egg_d = -1, -1, 99
        for yy in range(max(0, y - r), min(sz, y + r + 1)):
            for xx in range(max(0, x - r), min(sz, x + r + 1)):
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
            avail_rep = max(0.0, (s.colonies[c, C_STORE] - 0.2) / CAMP_REPAIR_FOOD_COST)
            rep = min(max_hp - s.c_hp[ci], _camp_repair_rate(fort), avail_rep)
            if rep > 0.0:
                s.c_hp[ci] += rep
                s.colonies[c, C_STORE] -= rep * CAMP_REPAIR_FOOD_COST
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
            elif active < _colony_cap(s.terrain.shape[0]) and s.colonies[c, C_STORE] >= exp_cost:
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
def _flee_dir(y, x, r, kind, from_units, from_stalkers, core_y, core_x,
              terrain, occ, c_kind, blk_units, blk_hunters, flee_ty, flee_tx):
    """Single-scan flee: gather visible threats once via coarse blocks, then score all 5 moves."""
    sz = terrain.shape[0]
    y0 = 0 if y - r < 0 else y - r
    y1 = sz if y + r + 1 > sz else y + r + 1
    x0 = 0 if x - r < 0 else x - r
    x1 = sz if x + r + 1 > sz else x + r + 1
    by0, by1 = y0 >> BLOCK_SHIFT, (y1 - 1) >> BLOCK_SHIFT
    bx0, bx1 = x0 >> BLOCK_SHIFT, (x1 - 1) >> BLOCK_SHIFT
    n_th = 0
    cap = len(flee_ty)
    for by in range(by0, by1 + 1):
        ry0 = by << BLOCK_SHIFT
        ry1 = ry0 + (1 << BLOCK_SHIFT)
        if ry0 < y0:
            ry0 = y0
        if ry1 > y1:
            ry1 = y1
        for bx in range(bx0, bx1 + 1):
            if (not from_units or blk_units[by, bx] == 0) and (not from_stalkers or blk_hunters[by, bx] == 0):
                continue
            rx0 = bx << BLOCK_SHIFT
            rx1 = rx0 + (1 << BLOCK_SHIFT)
            if rx0 < x0:
                rx0 = x0
            if rx1 > x1:
                rx1 = x1
            for yy in range(ry0, ry1):
                for xx in range(rx0, rx1):
                    o = occ[yy, xx]
                    if o > 0:
                        if from_units and n_th < cap:
                            flee_ty[n_th] = yy
                            flee_tx[n_th] = xx
                            n_th += 1
                    elif o < 0 and from_stalkers:
                        ck = c_kind[-o - 1]
                        if (ck == STALKER or ck == GUARDIAN or ck == SOLDIER or ck == TANK) and n_th < cap:
                            flee_ty[n_th] = yy
                            flee_tx[n_th] = xx
                            n_th += 1
    best, best_fear = -1, 1e18
    offset = np.random.randint(4)
    for n in range(5):
        k = 4 if n == 0 else (n + offset) % 4
        dy, dx = (0, 0) if k == 4 else _direction(k)
        if k != 4:
            ny, nx = y + dy, x + dx
            if ny < 0 or ny >= sz or nx < 0 or nx >= sz or terrain[ny, nx] != LAND or occ[ny, nx] != 0:
                continue
            if kind == STALKER:
                ady = ny - core_y
                if ady < 0:
                    ady = -ady
                adx = nx - core_x
                if adx < 0:
                    adx = -adx
                if (ady if ady > adx else adx) <= SANCTUARY:
                    continue
            elif (kind == SOLDIER or kind == TANK) and ny == core_y and nx == core_x:
                continue
        fear = 0.0
        cy = y + dy
        cx = x + dx
        for m in range(n_th):
            dd_y = flee_ty[m] - cy
            dd_x = flee_tx[m] - cx
            fear += 1.0 / (float(dd_y * dd_y + dd_x * dd_x) + 0.1)
        if fear < best_fear:
            best, best_fear = k, fear
    if best != 4 and best >= 0:
        return _direction(best)
    return 0, 0


@njit(cache=True)
def _move_c(i, dy, dx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters):
    sz = terrain.shape[0]
    oy, ox = c_y[i], c_x[i]
    ny, nx = oy + dy, ox + dx
    if ny < 0 or ny >= sz or nx < 0 or nx >= sz or terrain[ny, nx] != LAND or occ[ny, nx] != 0:
        return False
    if kind == STALKER:
        ady = ny - core_y
        if ady < 0:
            ady = -ady
        adx = nx - core_x
        if adx < 0:
            adx = -adx
        if (ady if ady > adx else adx) <= SANCTUARY:
            return False
    elif (kind == SOLDIER or kind == TANK) and ny == core_y and nx == core_x:
        return False
    occ[oy, ox] = 0
    occ[ny, nx] = -(i + 1)
    c_y[i], c_x[i] = ny, nx
    c_dy[i], c_dx[i] = dy, dx
    oby, obx = oy >> BLOCK_SHIFT, ox >> BLOCK_SHIFT
    nby, nbx = ny >> BLOCK_SHIFT, nx >> BLOCK_SHIFT
    if oby != nby or obx != nbx:
        if kind == GRAZER:
            blk_grazers[oby, obx] -= 1
            blk_grazers[nby, nbx] += 1
        elif kind == STALKER or kind == GUARDIAN or kind == SOLDIER or kind == TANK:
            blk_hunters[oby, obx] -= 1
            blk_hunters[nby, nbx] += 1
    return True


@njit(cache=True)
def _wander_c(i, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters):
    cdy, cdx = c_dy[i], c_dx[i]
    if (cdy != 0 or cdx != 0) and np.random.random() < 0.85:
        if _move_c(i, cdy, cdx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters):
            return
    dy, dx = _direction(np.random.randint(4))
    _move_c(i, dy, dx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)


@njit(cache=True)
def _approach_c(i, ty, tx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters):
    y, x = c_y[i], c_x[i]
    dy0, dx0 = ty - y, tx - x
    ady = dy0 if dy0 >= 0 else -dy0
    adx = dx0 if dx0 >= 0 else -dx0
    vertical = ady > adx or (ady == adx and np.random.random() < 0.5)
    sy = 1 if dy0 > 0 else (-1 if dy0 < 0 else 0)
    sx = 1 if dx0 > 0 else (-1 if dx0 < 0 else 0)
    if vertical:
        moved = _move_c(i, sy, 0, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        if not moved and sx != 0:
            moved = _move_c(i, 0, sx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
    else:
        moved = _move_c(i, 0, sx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        if not moved and sy != 0:
            moved = _move_c(i, sy, 0, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
    if not moved:
        _wander_c(i, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)


@njit(cache=True)
def _pack_count_grid(y, x, blk_units, pack_grid):
    sz = pack_grid.shape[0]
    y0 = 0 if y - PACK_RADIUS < 0 else y - PACK_RADIUS
    y1 = sz if y + PACK_RADIUS + 1 > sz else y + PACK_RADIUS + 1
    x0 = 0 if x - PACK_RADIUS < 0 else x - PACK_RADIUS
    x1 = sz if x + PACK_RADIUS + 1 > sz else x + PACK_RADIUS + 1
    by0, by1 = y0 >> BLOCK_SHIFT, (y1 - 1) >> BLOCK_SHIFT
    bx0, bx1 = x0 >> BLOCK_SHIFT, (x1 - 1) >> BLOCK_SHIFT
    has_u = False
    for by in range(by0, by1 + 1):
        for bx in range(bx0, bx1 + 1):
            if blk_units[by, bx] > 0:
                has_u = True
                break
        if has_u:
            break
    if not has_u:
        return 0
    n = 0
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            n += pack_grid[yy, xx]
    return n


@njit(cache=True)
def _grazer_act_fast(i, chill, core_y, core_x, terrain, food, weather0, occ,
                     c_kind, c_y, c_x, c_energy, c_speed, c_vision, c_bold, c_acc, c_dy, c_dx,
                     blk_units, blk_hunters, blk_grazers, flee_ty, flee_tx):
    sz = terrain.shape[0]
    y, x = c_y[i], c_x[i]
    r = int(c_vision[i])
    y0 = 0 if y - r < 0 else y - r
    y1 = sz if y + r + 1 > sz else y + r + 1
    x0 = 0 if x - r < 0 else x - r
    x1 = sz if x + r + 1 > sz else x + r + 1
    by0, by1 = y0 >> BLOCK_SHIFT, (y1 - 1) >> BLOCK_SHIFT
    bx0, bx1 = x0 >> BLOCK_SHIFT, (x1 - 1) >> BLOCK_SHIFT
    has_threat = False
    for by in range(by0, by1 + 1):
        for bx in range(bx0, bx1 + 1):
            if blk_units[by, bx] > 0 or blk_hunters[by, bx] > 0:
                has_threat = True
                break
        if has_threat:
            break
    nearest = 99
    if has_threat:
        for by in range(by0, by1 + 1):
            ry0 = by << BLOCK_SHIFT
            ry1 = ry0 + (1 << BLOCK_SHIFT)
            if ry0 < y0:
                ry0 = y0
            if ry1 > y1:
                ry1 = y1
            for bx in range(bx0, bx1 + 1):
                if blk_units[by, bx] == 0 and blk_hunters[by, bx] == 0:
                    continue
                rx0 = bx << BLOCK_SHIFT
                rx1 = rx0 + (1 << BLOCK_SHIFT)
                if rx0 < x0:
                    rx0 = x0
                if rx1 > x1:
                    rx1 = x1
                for yy in range(ry0, ry1):
                    dy = yy - y
                    if dy < 0:
                        dy = -dy
                    if dy >= nearest:
                        continue
                    for xx in range(rx0, rx1):
                        o = occ[yy, xx]
                        if o > 0 or (o < 0 and _hunts(c_kind[-o - 1])):
                            dx = xx - x
                            if dx < 0:
                                dx = -dx
                            d = dy if dy > dx else dx
                            if d < nearest:
                                nearest = d
    if nearest <= c_vision[i] * (1.0 - 0.5 * c_bold[i]) and np.random.random() > 0.08:
        c_acc[i] += c_speed[i] * (1.0 - 0.35 * chill)
        while c_acc[i] >= 1.0:
            c_acc[i] -= 1.0
            fdy, fdx = _flee_dir(c_y[i], c_x[i], int(c_vision[i]), GRAZER, True, True, core_y, core_x,
                                 terrain, occ, c_kind, blk_units, blk_hunters, flee_ty, flee_tx)
            if fdy != 0 or fdx != 0:
                _move_c(i, fdy, fdx, GRAZER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
            ny, nx = c_y[i], c_x[i]
            if c_energy[i] < 0.95 and food[ny, nx] > GRAZER_STUBBLE:
                take = min(food[ny, nx] - GRAZER_STUBBLE, GRAZER_MOVE_BITE)
                food[ny, nx] -= take
                c_energy[i] = min(1.25, c_energy[i] + take * GRAZER_FOOD_ENERGY * 0.5)
        return
    if chill > 0.0 and np.random.random() < 0.55 * chill:
        c_dy[i] = c_dx[i] = 0
        return
    if food[y, x] > GRAZER_STUBBLE + 0.01 and c_energy[i] < 1.2:
        take = min(food[y, x] - GRAZER_STUBBLE, GRAZER_BITE)
        food[y, x] -= take
        c_energy[i] += take * GRAZER_FOOD_ENERGY
        c_dy[i] = c_dx[i] = 0
        return
    if np.random.random() < 0.55:
        best, best_food = -1, food[y, x] * 2.2 + 0.04
        for k in range(4):
            dy, dx = _direction(k)
            ny, nx = y + dy, x + dx
            if ny < 0 or ny >= sz or nx < 0 or nx >= sz or terrain[ny, nx] != LAND or occ[ny, nx] != 0:
                continue
            score = 0.0
            for step_k in range(1, 5):
                yy, xx = y + dy * step_k, x + dx * step_k
                if yy < 0 or yy >= sz or xx < 0 or xx >= sz or terrain[yy, xx] != LAND:
                    break
                score += food[yy, xx] * (1.0 - 0.15 * (step_k - 1))
            yy8, xx8 = y + dy * 8, x + dx * 8
            if 0 <= yy8 < sz and 0 <= xx8 < sz and terrain[yy8, xx8] == LAND:
                score += 0.35 * food[yy8, xx8] + 0.45 * weather0[yy8, xx8]
            yy16, xx16 = y + dy * 16, x + dx * 16
            if 0 <= yy16 < sz and 0 <= xx16 < sz and terrain[yy16, xx16] == LAND:
                score += 0.35 * food[yy16, xx16] + 0.45 * weather0[yy16, xx16]
            if score > best_food:
                best, best_food = k, score
        if best >= 0:
            dy, dx = _direction(best)
            _move_c(i, dy, dx, GRAZER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        else:
            _wander_c(i, GRAZER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        ny, nx = c_y[i], c_x[i]
        if c_energy[i] < 0.95 and food[ny, nx] > GRAZER_STUBBLE:
            take = min(food[ny, nx] - GRAZER_STUBBLE, GRAZER_MOVE_BITE)
            food[ny, nx] -= take
            c_energy[i] = min(1.25, c_energy[i] + take * GRAZER_FOOD_ENERGY)


@njit(cache=True)
def _settler_act_fast(i, night, core_y, core_x, terrain, food, occ, colonies,
                      c_kind, c_y, c_x, c_energy, c_speed, c_acc, c_dy, c_dx, c_home,
                      blk_units, blk_hunters, blk_grazers, flee_ty, flee_tx):
    sz = terrain.shape[0]
    y, x, c = c_y[i], c_x[i], c_home[i]
    camp_alive = 0 <= c < MAX_COLONIES and colonies[c, C_ALIVE] > 0
    y0 = 0 if y - 3 < 0 else y - 3
    y1 = sz if y + 4 > sz else y + 4
    x0 = 0 if x - 3 < 0 else x - 3
    x1 = sz if x + 4 > sz else x + 4
    by0, by1 = y0 >> BLOCK_SHIFT, (y1 - 1) >> BLOCK_SHIFT
    bx0, bx1 = x0 >> BLOCK_SHIFT, (x1 - 1) >> BLOCK_SHIFT
    saw_drone = False
    for by in range(by0, by1 + 1):
        for bx in range(bx0, bx1 + 1):
            if blk_units[by, bx] > 0:
                ry0 = by << BLOCK_SHIFT
                ry1 = ry0 + (1 << BLOCK_SHIFT)
                if ry0 < y0:
                    ry0 = y0
                if ry1 > y1:
                    ry1 = y1
                rx0 = bx << BLOCK_SHIFT
                rx1 = rx0 + (1 << BLOCK_SHIFT)
                if rx0 < x0:
                    rx0 = x0
                if rx1 > x1:
                    rx1 = x1
                for yy in range(ry0, ry1):
                    for xx in range(rx0, rx1):
                        if occ[yy, xx] > 0:
                            saw_drone = True
                            break
                    if saw_drone:
                        break
            if saw_drone:
                break
        if saw_drone:
            break
    if saw_drone:
        c_acc[i] += c_speed[i]
        while c_acc[i] >= 1.0:
            c_acc[i] -= 1.0
            fdy, fdx = _flee_dir(c_y[i], c_x[i], 4, SETTLER, True, False, core_y, core_x,
                                 terrain, occ, c_kind, blk_units, blk_hunters, flee_ty, flee_tx)
            if fdy != 0 or fdx != 0:
                _move_c(i, fdy, fdx, SETTLER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        return camp_alive
    if not camp_alive:
        c_acc[i] += c_speed[i] * 0.5
        if c_acc[i] >= 1.0:
            c_acc[i] -= 1.0
            _wander_c(i, SETTLER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        return False
    cy, cx = int(colonies[c, C_Y]), int(colonies[c, C_X])
    noc = colonies[c, C_GENE + H_NOCTURNAL]
    agi = colonies[c, C_GENE + H_AGILITY]
    cargo_cap = _camp_settler_cargo(agi)
    reach = _camp_settler_reach(agi)
    d_camp = max(abs(y - cy), abs(x - cx))
    if c_energy[i] > 0.05 and d_camp <= 2:
        delivered = c_energy[i]
        colonies[c, C_STORE] = min(COLONY_STORE_CAP, colonies[c, C_STORE] + delivered)
        colonies[c, C_HARVESTED] += delivered
        c_energy[i] = 0.0
        return True
    if night and noc < 0.5:
        c_acc[i] += c_speed[i]
        if c_acc[i] >= 1.0:
            c_acc[i] -= 1.0
            if d_camp > 2:
                _approach_c(i, cy, cx, SETTLER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        return True
    eff = (0.75 + 0.25 * noc) if night else (1.0 - 0.25 * noc)
    if c_energy[i] < cargo_cap - 0.02 and food[y, x] > 0.15 and d_camp > 2:
        take = min(food[y, x], SETTLER_BITE * eff, cargo_cap - c_energy[i])
        food[y, x] -= take
        c_energy[i] += take
        c_dy[i] = c_dx[i] = 0
        return True
    c_acc[i] += c_speed[i] * eff
    if c_acc[i] < 1.0:
        return True
    c_acc[i] -= 1.0
    if c_energy[i] >= cargo_cap * 0.75:
        _approach_c(i, cy, cx, SETTLER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        return True
    best_f, ty, tx = 0.18, -1, -1
    fy0 = 0 if y - 5 < 0 else y - 5
    fy1 = sz if y + 6 > sz else y + 6
    fx0 = 0 if x - 5 < 0 else x - 5
    fx1 = sz if x + 6 > sz else x + 6
    for yy in range(fy0, fy1):
        ady = yy - cy
        if ady < 0:
            ady = -ady
        if ady > reach:
            continue
        for xx in range(fx0, fx1):
            if terrain[yy, xx] == LAND and food[yy, xx] > best_f:
                adx = xx - cx
                if adx < 0:
                    adx = -adx
                dc = ady if ady > adx else adx
                if 2 < dc <= reach:
                    best_f, ty, tx = food[yy, xx], yy, xx
    if ty >= 0:
        _approach_c(i, ty, tx, SETTLER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
    elif d_camp > reach:
        _approach_c(i, cy, cx, SETTLER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
    else:
        _wander_c(i, SETTLER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
    return True


@njit(cache=True)
def _soldier_scan_move(i, kind, night, core_y, core_x, terrain, occ, egg, colonies,
                       u_y, u_x, n_alive, n_y, n_x,
                       c_y, c_x, c_speed, c_vision, c_bold, c_acc, c_dy, c_dx, c_home,
                       blk_units, blk_eggs, blk_grazers, blk_hunters):
    """Returns (needs_strike, camp_alive, crusade, dmg)."""
    y, x, c = c_y[i], c_x[i], c_home[i]
    is_tank = kind == TANK
    camp_alive = 0 <= c < MAX_COLONIES and colonies[c, C_ALIVE] > 0
    cy, cx = (int(colonies[c, C_Y]), int(colonies[c, C_X])) if camp_alive else (y, x)
    mil = colonies[c, C_GENE + H_MILITANCY] if camp_alive else 0.5
    noc = colonies[c, C_GENE + H_NOCTURNAL] if camp_alive else 0.0
    agi = colonies[c, C_GENE + H_AGILITY] if camp_alive else 0.5
    leash = _camp_soldier_leash(agi)
    dmg = TANK_DAMAGE if is_tank else _camp_soldier_damage(agi)
    raid_store = _camp_raid_store(mil)
    can_raid_now = (not night) or (noc >= 0.60)
    crusade = camp_alive and colonies[c, C_RAID] > 0
    on_cooldown = camp_alive and colonies[c, C_RAID] < 0
    raider = crusade or (not is_tank and camp_alive and not on_cooldown and can_raid_now and c_bold[i] > 0.65
                         and colonies[c, C_STORE] >= raid_store and colonies[c, C_ALARM] <= 0)
    # Check adjacent before stepping.
    if crusade and max(abs(core_y - y), abs(core_x - x)) <= 1:
        return 1, camp_alive, crusade, dmg
    for nd in range(1, MAX_NODES):
        if n_alive[nd] and max(abs(n_y[nd] - y), abs(n_x[nd] - x)) <= 1:
            return 1, camp_alive, crusade, dmg
    sz = terrain.shape[0]
    ay0 = 0 if y - 1 < 0 else y - 1
    ay1 = sz if y + 2 > sz else y + 2
    ax0 = 0 if x - 1 < 0 else x - 1
    ax1 = sz if x + 2 > sz else x + 2
    for yy in range(ay0, ay1):
        for xx in range(ax0, ax1):
            if occ[yy, xx] > 0 or egg[yy, xx] > 0:
                return 1, camp_alive, crusade, dmg
    night_pen = int(round(2.0 * (1.0 - noc))) if night else 0
    r = max(3, int(c_vision[i]) - night_pen)
    c_acc[i] = min(2.0, c_acc[i] + c_speed[i])
    while c_acc[i] >= 1.0:
        c_acc[i] -= 1.0
        y, x = c_y[i], c_x[i]
        target, best = -1, 99
        egg_y, egg_x, egg_d = -1, -1, 99
        y0 = 0 if y - r < 0 else y - r
        y1 = sz if y + r + 1 > sz else y + r + 1
        x0 = 0 if x - r < 0 else x - r
        x1 = sz if x + r + 1 > sz else x + r + 1
        by0, by1 = y0 >> BLOCK_SHIFT, (y1 - 1) >> BLOCK_SHIFT
        bx0, bx1 = x0 >> BLOCK_SHIFT, (x1 - 1) >> BLOCK_SHIFT
        for by in range(by0, by1 + 1):
            ry0 = by << BLOCK_SHIFT
            ry1 = ry0 + (1 << BLOCK_SHIFT)
            if ry0 < y0:
                ry0 = y0
            if ry1 > y1:
                ry1 = y1
            for bx in range(bx0, bx1 + 1):
                if blk_units[by, bx] == 0 and (not raider or blk_eggs[by, bx] == 0):
                    continue
                rx0 = bx << BLOCK_SHIFT
                rx1 = rx0 + (1 << BLOCK_SHIFT)
                if rx0 < x0:
                    rx0 = x0
                if rx1 > x1:
                    rx1 = x1
                for yy in range(ry0, ry1):
                    cdy_c = yy - core_y
                    if cdy_c < 0:
                        cdy_c = -cdy_c
                    for xx in range(rx0, rx1):
                        if not crusade:
                            cdx_c = xx - core_x
                            if cdx_c < 0:
                                cdx_c = -cdx_c
                            if (cdy_c if cdy_c > cdx_c else cdx_c) <= SANCTUARY:
                                continue
                        o = occ[yy, xx]
                        if o > 0:
                            if not camp_alive or raider or max(abs(yy - cy), abs(xx - cx)) <= leash:
                                d = max(abs(yy - y), abs(xx - x))
                                if d < best:
                                    target, best = o - 1, d
                        if raider and egg[yy, xx] > 0:
                            d = max(abs(yy - y), abs(xx - x))
                            if d <= 3 and d < egg_d:
                                egg_y, egg_x, egg_d = yy, xx, d
        node_seen, node_dist = -1, 99
        for nd in range(1, MAX_NODES):
            if n_alive[nd]:
                ny, nx = n_y[nd], n_x[nd]
                d = max(abs(ny - y), abs(nx - x))
                in_sight = d <= r + (4 if raider else 0)
                in_leash = (not camp_alive) or raider or max(abs(ny - cy), abs(nx - cx)) <= leash
                if in_sight and in_leash and d < node_dist:
                    node_seen, node_dist = nd, d
        if node_seen >= 0 and (raider or target < 0 or node_dist <= best + 1) and not (target >= 0 and best <= 2):
            _approach_c(i, n_y[node_seen], n_x[node_seen], kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        elif egg_y >= 0 and not (target >= 0 and best <= 1):
            _approach_c(i, egg_y, egg_x, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        elif target >= 0 and (not raider or best <= 4 or node_seen < 0):
            _approach_c(i, u_y[target], u_x[target], kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        elif camp_alive and colonies[c, C_ALARM] > 0 and not crusade:
            _approach_c(i, int(colonies[c, C_AY]), int(colonies[c, C_AX]), kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        elif raider:
            ry, rx = core_y, core_x
            best_nd = 1e9
            for nd in range(1, MAX_NODES):
                if n_alive[nd]:
                    d = abs(n_y[nd] - y) + abs(n_x[nd] - x)
                    if d < best_nd:
                        best_nd, ry, rx = d, n_y[nd], n_x[nd]
            if crusade or best_nd < 1e8 or max(abs(y - core_y), abs(x - core_x)) > SANCTUARY + 3:
                _approach_c(i, ry, rx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
            else:
                _wander_c(i, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        elif camp_alive:
            dist = max(abs(y - cy), abs(x - cx))
            if dist > 7:
                _approach_c(i, cy, cx, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
            elif dist < 4:
                _approach_c(i, y + (y - cy), x + (x - cx), kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
            else:
                _wander_c(i, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        else:
            _wander_c(i, kind, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        ny, nx = c_y[i], c_x[i]
        if crusade and max(abs(core_y - ny), abs(core_x - nx)) <= 1:
            return 2, camp_alive, crusade, dmg
        for nd in range(1, MAX_NODES):
            if n_alive[nd] and max(abs(n_y[nd] - ny), abs(n_x[nd] - nx)) <= 1:
                return 2, camp_alive, crusade, dmg
        ay0 = 0 if ny - 1 < 0 else ny - 1
        ay1 = sz if ny + 2 > sz else ny + 2
        ax0 = 0 if nx - 1 < 0 else nx - 1
        ax1 = sz if nx + 2 > sz else nx + 2
        for yy in range(ay0, ay1):
            for xx in range(ax0, ax1):
                if occ[yy, xx] > 0 or egg[yy, xx] > 0:
                    return 2, camp_alive, crusade, dmg
    return 0, camp_alive, crusade, dmg


@njit(cache=True)
def _stalker_scan_target(y, x, r, respected, core_y, core_x, occ, egg, c_kind,
                         n_alive, n_y, n_x, blk_units, blk_grazers, blk_eggs, pack_grid):
    """Returns (prey, slot, spared_y, spared_x) where spared_y >= 0 means call _thank_guards."""
    prey, slot, best = 0, 0, 1e9
    sz = occ.shape[0]
    sp_y, sp_x = -1, -1
    y0 = 0 if y - r < 0 else y - r
    y1 = sz if y + r + 1 > sz else y + r + 1
    x0 = 0 if x - r < 0 else x - r
    x1 = sz if x + r + 1 > sz else x + r + 1
    by0, by1 = y0 >> BLOCK_SHIFT, (y1 - 1) >> BLOCK_SHIFT
    bx0, bx1 = x0 >> BLOCK_SHIFT, (x1 - 1) >> BLOCK_SHIFT
    for by in range(by0, by1 + 1):
        ry0 = by << BLOCK_SHIFT
        ry1 = ry0 + (1 << BLOCK_SHIFT)
        if ry0 < y0:
            ry0 = y0
        if ry1 > y1:
            ry1 = y1
        for bx in range(bx0, bx1 + 1):
            if blk_units[by, bx] == 0 and blk_grazers[by, bx] == 0 and blk_eggs[by, bx] == 0:
                continue
            rx0 = bx << BLOCK_SHIFT
            rx1 = rx0 + (1 << BLOCK_SHIFT)
            if rx0 < x0:
                rx0 = x0
            if rx1 > x1:
                rx1 = x1
            for yy in range(ry0, ry1):
                for xx in range(rx0, rx1):
                    o = occ[yy, xx]
                    found, sl = 0, 0
                    if o > 0:
                        found, sl = 1, o - 1
                    elif o < 0 and c_kind[-o - 1] == GRAZER:
                        found, sl = 2, -o - 1
                    elif egg[yy, xx] > 0:
                        found, sl = 3, egg[yy, xx] - 1
                    if found == 0:
                        continue
                    d = abs(yy - y) + abs(xx - x)
                    if d >= best:
                        continue
                    if found != 2:
                        if max(abs(yy - core_y), abs(xx - core_x)) <= SANCTUARY:
                            continue
                        if _pack_count_grid(yy, xx, blk_units, pack_grid) >= respected:
                            if sp_y < 0:
                                sp_y, sp_x = yy, xx
                            continue
                    prey, slot, best = found, sl, d
    for nd in range(1, MAX_NODES):
        if n_alive[nd]:
            ny, nx = n_y[nd], n_x[nd]
            d = abs(ny - y) + abs(nx - x)
            if d <= r and d < best:
                if _pack_count_grid(ny, nx, blk_units, pack_grid) < respected:
                    prey, slot, best = 4, nd, d
                elif sp_y < 0:
                    sp_y, sp_x = ny, nx
    return prey, slot, sp_y, sp_x


@njit(cache=True)
def _guardian_find_target(y, x, r, hy, hx, occ, blk_units):
    sz = occ.shape[0]
    target, best = -1, 99
    y0 = 0 if y - r < 0 else y - r
    y1 = sz if y + r + 1 > sz else y + r + 1
    x0 = 0 if x - r < 0 else x - r
    x1 = sz if x + r + 1 > sz else x + r + 1
    by0, by1 = y0 >> BLOCK_SHIFT, (y1 - 1) >> BLOCK_SHIFT
    bx0, bx1 = x0 >> BLOCK_SHIFT, (x1 - 1) >> BLOCK_SHIFT
    for by in range(by0, by1 + 1):
        ry0 = by << BLOCK_SHIFT
        ry1 = ry0 + (1 << BLOCK_SHIFT)
        if ry0 < y0:
            ry0 = y0
        if ry1 > y1:
            ry1 = y1
        for bx in range(bx0, bx1 + 1):
            if blk_units[by, bx] == 0:
                continue
            rx0 = bx << BLOCK_SHIFT
            rx1 = rx0 + (1 << BLOCK_SHIFT)
            if rx0 < x0:
                rx0 = x0
            if rx1 > x1:
                rx1 = x1
            for yy in range(ry0, ry1):
                for xx in range(rx0, rx1):
                    if occ[yy, xx] > 0 and max(abs(yy - hy), abs(xx - hx)) <= GUARDIAN_LEASH:
                        d = max(abs(yy - y), abs(xx - x))
                        if d < best:
                            target, best = occ[yy, xx] - 1, d
    return target, best


@njit(cache=True)
def _build_critter_grids(u_alive, u_y, u_x, u_pw, c_kind, c_y, c_x, e_alive, e_y, e_x,
                         blk_units, blk_hunters, blk_grazers, blk_eggs, pack_grid):
    blk_units[:, :] = 0
    blk_hunters[:, :] = 0
    blk_grazers[:, :] = 0
    blk_eggs[:, :] = 0
    pack_grid[:, :] = 0
    pop = 0
    for i in range(MAX_UNITS):
        if u_alive[i]:
            pop += 1
            uy, ux = u_y[i], u_x[i]
            blk_units[uy >> BLOCK_SHIFT, ux >> BLOCK_SHIFT] += 1
            pack_grid[uy, ux] = u_pw[i]
    grazers = 0
    stalkers = 0
    for i in range(MAX_CRITTERS):
        k = c_kind[i]
        if k == NONE:
            continue
        cy, cx = c_y[i], c_x[i]
        if k == GRAZER:
            grazers += 1
            blk_grazers[cy >> BLOCK_SHIFT, cx >> BLOCK_SHIFT] += 1
        elif k == STALKER:
            stalkers += 1
            blk_hunters[cy >> BLOCK_SHIFT, cx >> BLOCK_SHIFT] += 1
        elif k == GUARDIAN or k == SOLDIER or k == TANK:
            blk_hunters[cy >> BLOCK_SHIFT, cx >> BLOCK_SHIFT] += 1
    for i in range(MAX_EGGS):
        if e_alive[i]:
            blk_eggs[e_y[i] >> BLOCK_SHIFT, e_x[i] >> BLOCK_SHIFT] += 1
    return pop, grazers, stalkers


@njit(cache=True)
def _resync_unit_egg_grids(u_alive, u_y, u_x, u_pw, e_alive, e_y, e_x, blk_units, blk_eggs, pack_grid):
    blk_units[:, :] = 0
    pack_grid[:, :] = 0
    pop = 0
    for ui in range(MAX_UNITS):
        if u_alive[ui]:
            pop += 1
            blk_units[u_y[ui] >> BLOCK_SHIFT, u_x[ui] >> BLOCK_SHIFT] += 1
            pack_grid[u_y[ui], u_x[ui]] = u_pw[ui]
    blk_eggs[:, :] = 0
    for ei in range(MAX_EGGS):
        if e_alive[ei]:
            blk_eggs[e_y[ei] >> BLOCK_SHIFT, e_x[ei] >> BLOCK_SHIFT] += 1
    return pop


@njit(cache=True)
def _behemoth_step_fast(i, core_y, core_x, terrain, food, occ, herds,
                        c_y, c_x, c_energy, c_hp, c_speed, c_acc, c_dy, c_dx, c_home,
                        blk_grazers, blk_hunters):
    """Returns target drone slot to kick (>=0) or -1 if it ambled instead."""
    y, x = c_y[i], c_x[i]
    bulk = c_energy[i]
    if c_hp[i] < CRITTER_HP[BEHEMOTH] * bulk - 0.01:
        sz = terrain.shape[0]
        n_adj, target = 0, -1
        ay0 = 0 if y - 1 < 0 else y - 1
        ay1 = sz if y + 2 > sz else y + 2
        ax0 = 0 if x - 1 < 0 else x - 1
        ax1 = sz if x + 2 > sz else x + 2
        for yy in range(ay0, ay1):
            for xx in range(ax0, ax1):
                if occ[yy, xx] > 0:
                    n_adj += 1
                    if np.random.randint(n_adj) == 0:
                        target = occ[yy, xx] - 1
        if target >= 0:
            return target
    c_acc[i] += c_speed[i]
    if c_acc[i] >= 1.0:
        c_acc[i] -= 1.0
        hy, hx = int(herds[c_home[i], 0]), int(herds[c_home[i], 1])
        if max(abs(y - hy), abs(x - hx)) > HERD_SPREAD:
            _approach_c(i, hy, hx, BEHEMOTH, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        elif np.random.random() < 0.3:
            _wander_c(i, BEHEMOTH, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
        ny, nx = c_y[i], c_x[i]
        if food[ny, nx] > 0.03:
            food[ny, nx] -= min(food[ny, nx] - 0.03, BEHEMOTH_BITE * bulk)
    return -1


@njit(cache=True)
def _stalker_chase_fast(i, prey, j, core_y, core_x, terrain, occ,
                        u_y, u_x, c_y, c_x, c_acc, c_dy, c_dx, e_y, e_x, n_y, n_x,
                        blk_grazers, blk_hunters):
    """Advance stalker steps; returns (should_bite, ty, tx)."""
    while c_acc[i] >= 1.0:
        c_acc[i] -= 1.0
        y, x = c_y[i], c_x[i]
        if prey == 0:
            if np.random.random() < 0.4:
                _wander_c(i, STALKER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
            continue
        if prey == 1:
            ty, tx = u_y[j], u_x[j]
        elif prey == 2:
            ty, tx = c_y[j], c_x[j]
        elif prey == 3:
            ty, tx = e_y[j], e_x[j]
        else:
            ty, tx = n_y[j], n_x[j]
        if max(abs(ty - y), abs(tx - x)) <= 1:
            c_acc[i] = 0.0
            return True, ty, tx
        _approach_c(i, ty, tx, STALKER, core_y, core_x, terrain, occ, c_y, c_x, c_dy, c_dx, blk_grazers, blk_hunters)
    return False, 0, 0


@njit(cache=True)
def _step_soldier_cached(s, i, kind, night, core_y, core_x, u_pw, blk_units, blk_eggs, blk_grazers, blk_hunters,
                         pack_grid, pop, reward, done):
    is_tank = kind == TANK
    if is_tank and s.c_energy[i] < 1.0:
        s.c_energy[i] = min(1.0, s.c_energy[i] + TANK_RELOAD)
    status, camp_alive, crusade, dmg = _soldier_scan_move(
        i, kind, night, core_y, core_x, s.terrain, s.occ, s.egg, s.colonies,
        s.u_y, s.u_x, s.n_alive, s.n_y, s.n_x,
        s.c_y, s.c_x, s.c_speed, s.c_vision, s.c_bold, s.c_acc, s.c_dy, s.c_dx, s.c_home,
        blk_units, blk_eggs, blk_grazers, blk_hunters,
    )
    if status > 0:
        struck = _soldier_strike(s, i, s.c_y[i], s.c_x[i], s.c_home[i], dmg, crusade, reward, done)
        if struck:
            s.c_acc[i] = min(s.c_acc[i], 0.99)
            pop = _resync_unit_egg_grids(
                s.u_alive, s.u_y, s.u_x, u_pw, s.e_alive, s.e_y, s.e_x, blk_units, blk_eggs, pack_grid,
            )
        elif status == 1:
            _soldier_act(s, i, reward, done)
            pop = _resync_unit_egg_grids(
                s.u_alive, s.u_y, s.u_x, u_pw, s.e_alive, s.e_y, s.e_x, blk_units, blk_eggs, pack_grid,
            )
    if camp_alive:
        fort = s.colonies[s.c_home[i], C_GENE + H_FORTIFY]
        max_hp = _camp_tank_hp(fort) if is_tank else _camp_soldier_hp(fort)
        s.c_hp[i] = min(max_hp, s.c_hp[i] + (0.008 if is_tank else 0.006))
    else:
        s.c_hp[i] -= 0.004
        if s.c_hp[i] <= 0.0:
            cy, cx = s.c_y[i], s.c_x[i]
            s.occ[cy, cx] = 0
            s.c_kind[i] = NONE
            blk_hunters[cy >> BLOCK_SHIFT, cx >> BLOCK_SHIFT] -= 1
    return pop


@njit(cache=True)
def _step_guardian_cached(s, i, core_y, core_x, blk_units, blk_grazers, blk_hunters, pack_grid, pop, reward, done):
    y, x = s.c_y[i], s.c_x[i]
    hy, hx = int(s.blooms[s.c_home[i], 0]), int(s.blooms[s.c_home[i], 1])
    target, best = _guardian_find_target(y, x, int(s.c_vision[i]), hy, hx, s.occ, blk_units)
    if target >= 0 and best <= 1:
        if np.random.random() < GUARDIAN_BITE_CHANCE:
            ty, tx = s.u_y[target], s.u_x[target]
            if _bite_drone(s, i, target, GUARDIAN_DAMAGE, reward, done):
                blk_units[ty >> BLOCK_SHIFT, tx >> BLOCK_SHIFT] -= 1
                pack_grid[ty, tx] = 0
                pop -= 1
    else:
        s.c_acc[i] += s.c_speed[i]
        if s.c_acc[i] >= 1.0:
            s.c_acc[i] -= 1.0
            if target >= 0:
                _approach_c(i, s.u_y[target], s.u_x[target], GUARDIAN, core_y, core_x, s.terrain, s.occ,
                            s.c_y, s.c_x, s.c_dy, s.c_dx, blk_grazers, blk_hunters)
            elif max(abs(y - hy), abs(x - hx)) > 3:
                _approach_c(i, hy, hx, GUARDIAN, core_y, core_x, s.terrain, s.occ,
                            s.c_y, s.c_x, s.c_dy, s.c_dx, blk_grazers, blk_hunters)
    s.c_hp[i] = min(CRITTER_HP[GUARDIAN], s.c_hp[i] + 0.01)
    return pop


@njit(cache=True)
def _step_stalker_cached(s, i, gf, night, core_y, core_x, blk_units, blk_grazers, blk_hunters, blk_eggs,
                         pack_grid, flee_ty, flee_tx, pop, grazers, stalkers, reward, done):
    y, x = s.c_y[i], s.c_x[i]
    respected = PACK_SIZE + int(s.c_bold[i] * 2.0)
    s.c_acc[i] += s.c_speed[i] * (1.20 if night else 0.55)
    hungry = STALKER_HUNGRY if night else STALKER_HUNGRY * 0.75
    if _pack_count_grid(y, x, blk_units, pack_grid) >= respected:
        if s.c_energy[i] < hungry:
            _thank_guards(s, y, x, respected, reward)
        while s.c_acc[i] >= 1.0:
            s.c_acc[i] -= 1.0
            fdy, fdx = _flee_dir(s.c_y[i], s.c_x[i], int(s.c_vision[i]), STALKER, True, False, core_y, core_x,
                                 s.terrain, s.occ, s.c_kind, blk_units, blk_hunters, flee_ty, flee_tx)
            if fdy != 0 or fdx != 0:
                _move_c(i, fdy, fdx, STALKER, core_y, core_x, s.terrain, s.occ,
                        s.c_y, s.c_x, s.c_dy, s.c_dx, blk_grazers, blk_hunters)
    else:
        prey, j = 0, 0
        if s.c_energy[i] < hungry:
            prey, j, sp_y, sp_x = _stalker_scan_target(
                y, x, int(s.c_vision[i]), respected, core_y, core_x, s.occ, s.egg, s.c_kind,
                s.n_alive, s.n_y, s.n_x, blk_units, blk_grazers, blk_eggs, pack_grid,
            )
            if sp_y >= 0:
                _thank_guards(s, sp_y, sp_x, respected, reward)
        should_bite, ty, tx = _stalker_chase_fast(
            i, prey, j, core_y, core_x, s.terrain, s.occ,
            s.u_y, s.u_x, s.c_y, s.c_x, s.c_acc, s.c_dy, s.c_dx, s.e_y, s.e_x, s.n_y, s.n_x,
            blk_grazers, blk_hunters,
        )
        if should_bite and np.random.random() < STALKER_BITE_CHANCE:
            _stalker_bite(s, i, prey, j, ty, tx, reward, done)
            if prey == 1 and not s.u_alive[j]:
                blk_units[ty >> BLOCK_SHIFT, tx >> BLOCK_SHIFT] -= 1
                pack_grid[ty, tx] = 0
                pop -= 1
            elif prey == 2 and s.c_kind[j] == NONE:
                blk_grazers[ty >> BLOCK_SHIFT, tx >> BLOCK_SHIFT] -= 1
                grazers -= 1
            elif prey == 3 and not s.e_alive[j]:
                blk_eggs[ty >> BLOCK_SHIFT, tx >> BLOCK_SHIFT] -= 1
    limit = min(MAX_STALKERS, 3 + pop // 7)
    if gf >= 1.0:
        limit = max(2, limit // 2)
    s.c_energy[i] -= STALKER_UPKEEP * (0.4 + 0.45 * s.c_speed[i] ** 2 + 0.15 * s.c_vision[i] / 6.0)
    s.c_hp[i] = min(CRITTER_HP[STALKER], s.c_hp[i] + 0.004)
    if s.c_energy[i] <= 0.0:
        cy, cx = s.c_y[i], s.c_x[i]
        _event(s, WILD_DEATH, 0, -i - 1, cy, cx, cy, cx, STALKER)
        s.occ[cy, cx] = 0
        s.c_kind[i] = NONE
        blk_hunters[cy >> BLOCK_SHIFT, cx >> BLOCK_SHIFT] -= 1
        stalkers -= 1
    elif s.c_energy[i] >= 1.4 and stalkers < limit:
        cy, cx = s.c_y[i], s.c_x[i]
        for k in range(4):
            dy, dx = _direction(k)
            ny, nx = cy + dy, cx + dx
            if place_critter(
                s, STALKER, ny, nx,
                s.c_speed[i] * (1.0 + np.random.normal(0.0, MUTATION)),
                s.c_vision[i] * (1.0 + np.random.normal(0.0, MUTATION)),
                s.c_bold[i] + np.random.normal(0.0, MUTATION),
                s.c_energy[i] * 0.5,
            ):
                s.c_energy[i] *= 0.5
                stalkers += 1
                blk_hunters[ny >> BLOCK_SHIFT, nx >> BLOCK_SHIFT] += 1
                break
    return pop, grazers, stalkers


@njit(cache=True)
def _critters_live_cached(s, cache, reward, done):
    """Fast critter simulation using coarse 32x32 spatial grids, pack_grid, and modular per-kind kernels."""
    core_y, core_x = s.core[0], s.core[1]
    u_pw = cache.u_pack_weight
    blk_units = cache.blk_units
    blk_hunters = cache.blk_hunters
    blk_grazers = cache.blk_grazers
    blk_eggs = cache.blk_eggs
    pack_grid = cache.pack_grid
    flee_ty = cache.flee_ty
    flee_tx = cache.flee_tx
    pop, grazers, stalkers = _build_critter_grids(
        s.u_alive, s.u_y, s.u_x, u_pw,
        s.c_kind, s.c_y, s.c_x, s.e_alive, s.e_y, s.e_x,
        blk_units, blk_hunters, blk_grazers, blk_eggs, pack_grid,
    )
    tick = s.clock[TICK]
    gf = DROUGHT_GROWTH if tick < s.clock[DROUGHT_UNTIL] else (1.0 + SEASON_STRENGTH * np.sin(2 * np.pi * tick / YEAR))
    chill = min(1.0, max(0.0, (0.85 - gf) / 0.50))
    night = (0.5 + 0.5 * np.sin(2 * np.pi * tick / DAY_LENGTH)) < 0.35
    grazer_upkeep = GRAZER_UPKEEP * (1.0 - 0.50 * chill)
    grazer_birth = 1.15 + 0.45 * chill

    for i in range(MAX_CRITTERS):
        kind = s.c_kind[i]
        if kind == NONE or kind == CAMP:
            continue

        if kind == GRAZER:
            _grazer_act_fast(
                i, chill, core_y, core_x, s.terrain, s.food, s.weather[0], s.occ,
                s.c_kind, s.c_y, s.c_x, s.c_energy, s.c_speed, s.c_vision, s.c_bold, s.c_acc, s.c_dy, s.c_dx,
                blk_units, blk_hunters, blk_grazers, flee_ty, flee_tx,
            )
            s.c_energy[i] -= grazer_upkeep * (0.4 + 0.45 * s.c_speed[i] ** 2 + 0.15 * s.c_vision[i] / 6.0)
            s.c_hp[i] = min(CRITTER_HP[GRAZER], s.c_hp[i] + 0.004)
            if s.c_energy[i] <= 0.0:
                cy, cx = s.c_y[i], s.c_x[i]
                _event(s, WILD_DEATH, 0, -i - 1, cy, cx, cy, cx, GRAZER)
                s.occ[cy, cx] = 0
                s.c_kind[i] = NONE
                blk_grazers[cy >> BLOCK_SHIFT, cx >> BLOCK_SHIFT] -= 1
            elif s.c_energy[i] >= grazer_birth and grazers < MAX_GRAZERS and np.random.random() < 0.025:
                cy, cx = s.c_y[i], s.c_x[i]
                for k in range(4):
                    dy, dx = _direction(k)
                    ny, nx = cy + dy, cx + dx
                    if place_critter(
                        s, GRAZER, ny, nx,
                        s.c_speed[i] * (1.0 + np.random.normal(0.0, MUTATION)),
                        s.c_vision[i] * (1.0 + np.random.normal(0.0, MUTATION)),
                        s.c_bold[i] + np.random.normal(0.0, MUTATION),
                        s.c_energy[i] * 0.42,
                    ):
                        s.c_energy[i] *= 0.42
                        grazers += 1
                        blk_grazers[ny >> BLOCK_SHIFT, nx >> BLOCK_SHIFT] += 1
                        break
        elif kind == SETTLER:
            camp_alive = _settler_act_fast(
                i, night, core_y, core_x, s.terrain, s.food, s.occ, s.colonies,
                s.c_kind, s.c_y, s.c_x, s.c_energy, s.c_speed, s.c_acc, s.c_dy, s.c_dx, s.c_home,
                blk_units, blk_hunters, blk_grazers, flee_ty, flee_tx,
            )
            if camp_alive:
                s.c_hp[i] = min(CRITTER_HP[SETTLER], s.c_hp[i] + 0.005)
            else:
                s.c_hp[i] -= 0.004
                if s.c_hp[i] <= 0.0:
                    s.occ[s.c_y[i], s.c_x[i]] = 0
                    s.c_kind[i] = NONE
        elif kind == SOLDIER or kind == TANK:
            pop = _step_soldier_cached(
                s, i, kind, night, core_y, core_x, u_pw, blk_units, blk_eggs, blk_grazers, blk_hunters,
                pack_grid, pop, reward, done,
            )
        elif kind == GUARDIAN:
            pop = _step_guardian_cached(
                s, i, core_y, core_x, blk_units, blk_grazers, blk_hunters, pack_grid, pop, reward, done,
            )
        elif kind == BEHEMOTH:
            bulk = s.c_energy[i]
            target = _behemoth_step_fast(
                i, core_y, core_x, s.terrain, s.food, s.occ, s.herds,
                s.c_y, s.c_x, s.c_energy, s.c_hp, s.c_speed, s.c_acc, s.c_dy, s.c_dx, s.c_home,
                blk_grazers, blk_hunters,
            )
            if target >= 0 and np.random.random() < BEHEMOTH_KICK_CHANCE:
                ty, tx = s.u_y[target], s.u_x[target]
                if _bite_drone(s, i, target, BEHEMOTH_DAMAGE * bulk, reward, done):
                    blk_units[ty >> BLOCK_SHIFT, tx >> BLOCK_SHIFT] -= 1
                    pack_grid[ty, tx] = 0
                    pop -= 1
            s.c_hp[i] = min(CRITTER_HP[BEHEMOTH] * bulk, s.c_hp[i] + BEHEMOTH_REGEN * bulk)
            s.c_energy[i] = min(1.0, bulk + (1.0 - CALF) / GROWING_UP)
        else:
            pop, grazers, stalkers = _step_stalker_cached(
                s, i, gf, night, core_y, core_x, blk_units, blk_grazers, blk_hunters, blk_eggs,
                pack_grid, flee_ty, flee_tx, pop, grazers, stalkers, reward, done,
            )


@njit(cache=True)
def _land_lives(s, dt=1.0):
    tick = s.clock[TICK]
    gf = DROUGHT_GROWTH if tick < s.clock[DROUGHT_UNTIL] else (1.0 + SEASON_STRENGTH * np.sin(2 * np.pi * tick / YEAR))
    day_boost = 0.55 + 0.90 * (0.5 + 0.5 * np.sin(2 * np.pi * tick / DAY_LENGTH))
    g = np.float32(GROWTH * gf * day_boost * dt)
    seed = np.float32(SEEDING * gf * day_boost * dt)
    strength = np.float32(0.0 if s.challenge[0] == CLASSIC else min(1.0, max(0.0, (tick - 600) / 1000.0)))
    dt32 = np.float32(dt)
    meat_d = np.float32(MEAT_DECAY ** dt)
    cas_d = np.float32(CASUALTY_DECAY ** dt)
    com_d = np.float32(COMBAT_DECAY ** dt)
    terrain = s.terrain
    fertility = s.fertility
    food = s.food
    meat = s.meat
    casualties = s.casualties
    combat = s.combat
    w0 = s.weather[0]
    w1 = s.weather[1]
    one = np.float32(1.0)
    zero = np.float32(0.0)
    half = np.float32(0.5)
    two = np.float32(2.0)
    c_wither = np.float32(0.0016)
    c_storm = np.float32(0.018)
    c_base_g = one - np.float32(0.72) * strength
    c_rain_g = np.float32(3.8)
    c_03 = np.float32(0.3)
    thresh = np.float32(0.004)
    sz = terrain.shape[0]
    n_cells = sz * sz
    for y in range(sz):
        for x in range(sz):
            cap = fertility[y, x]
            if cap > zero and terrain[y, x] == LAND:
                f = food[y, x]
                rain = w0[y, x]
                storm = w1[y, x]
                cap = cap + half * rain
                if cap > one:
                    cap = one
                dry = strength - two * rain
                if dry < zero:
                    dry = zero
                decay = one - dt32 * (c_wither * dry + c_storm * storm)
                if decay < zero:
                    decay = zero
                f *= decay
                if f < cap:
                    growth = c_base_g + c_rain_g * rain
                    f = f + growth * (g * f * (one - f / cap) + seed) * (c_03 + cap)
                    if f > cap:
                        f = cap
                food[y, x] = f
    # Separate flat passes let LLVM auto-vectorize and avoid dirtying zero cache lines.
    meat_flat = meat.ravel()
    cas_flat = casualties.ravel()
    com_flat = combat.ravel()
    for idx in range(n_cells):
        mv = meat_flat[idx]
        if mv > zero:
            meat_flat[idx] = mv * meat_d
    for idx in range(n_cells):
        cv = cas_flat[idx]
        if cv > zero:
            cv *= cas_d
            cas_flat[idx] = cv if cv > thresh else zero
    for idx in range(n_cells):
        cm = com_flat[idx]
        if cm > zero:
            cm *= com_d
            com_flat[idx] = cm if cm > thresh else zero


@njit(cache=True)
def _pheromones_drift_buf(pher, buf, row_active, dt=1.0):
    sz = pher.shape[1]
    last = sz - 1
    spread = np.float32(PHER_SPREAD * dt)
    decay = np.float32(PHER_DECAY ** dt)
    four = np.float32(4.0)
    thresh = np.float32(0.004)
    zero = np.float32(0.0)
    for c in range(PHEROMONES):
        ch = pher[c]
        any_row = False
        for y in range(sz):
            active = False
            for x in range(sz):
                if ch[y, x] > zero:
                    active = True
                    break
            row_active[y] = active
            if active:
                any_row = True
                for x in range(sz):
                    buf[y, x] = ch[y, x]
        if not any_row:
            continue
        # Zero inactive neighbor rows that border an active row so interior reads are exact.
        for y in range(sz):
            if not row_active[y]:
                if (y > 0 and row_active[y - 1]) or (y < last and row_active[y + 1]):
                    for x in range(sz):
                        buf[y, x] = zero
        for y in range(sz):
            up = 0 if y == 0 else y - 1
            down = last if y == last else y + 1
            if not (row_active[y] or row_active[up] or row_active[down]):
                continue
            # x = 0
            here = buf[y, 0]
            around = buf[up, 0] + buf[down, 0] + here + buf[y, 1]
            v = here + spread * (around - four * here)
            ch[y, 0] = v * decay if v > thresh else zero
            # interior x = 1..sz-2 (branch-free for SIMD)
            for x in range(1, last):
                here = buf[y, x]
                around = buf[up, x] + buf[down, x] + buf[y, x - 1] + buf[y, x + 1]
                v = here + spread * (around - four * here)
                ch[y, x] = v * decay if v > thresh else zero
            # x = last
            here = buf[y, last]
            around = buf[up, last] + buf[down, last] + buf[y, last - 1] + here
            v = here + spread * (around - four * here)
            ch[y, last] = v * decay if v > thresh else zero


@njit(cache=True)
def _pheromones_drift(s, dt=1.0):
    sz = s.terrain.shape[0]
    buf = np.empty((sz, sz), np.float32)
    row_active = np.empty(sz, np.bool_)
    _pheromones_drift_buf(s.pher, buf, row_active, dt)


@njit(cache=True)
def _arrivals(s):
    sz = s.terrain.shape[0]
    pop = s.u_alive.sum()
    # The spore bank: active only in endless sandbox mode; disabled in strict finite curriculum episodes.
    if s.clock[STRICT_EPISODE] == 0 and pop + s.e_alive.sum() < _spore_floor(sz) and s.clock[TICK] % SPORE_INTERVAL == 0:
        for _try in range(60):
            y = s.core[0] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            x = s.core[1] + np.random.randint(-SPORE_RADIUS, SPORE_RADIUS + 1)
            if _open_for_egg(s, y, x):
                b = 0.20 + 0.30 * np.random.random()
                sh = 0.20 + 0.30 * np.random.random()
                h = 0.20 + 0.30 * np.random.random()
                si = 0.20 + 0.30 * np.random.random()
                if _add_egg(s, WORKER, y, x, SPORE_TICKS, 0, 0, b, sh, h, si, owner=0, mass=0.0):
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
                _add_egg(s, FIGHTER, y, x, SPORE_TICKS, 0, 0, b, sh, h, si, owner=0, mass=0.0)

    if pop >= _outpost_hive_size(sz):
        s.clock[OUTPOSTS_ON] = 1
    if s.clock[GUARDIANS_ON] == 0 and s.counters[KILLED_STALKERS] >= GUARDIANS_AFTER and pressure(s) > 0:
        s.clock[GUARDIANS_ON] = 1
        g_cnt = min(GUARDED_BLOOMS, s.blooms.shape[0])
        for i in range(g_cnt):
            _settle_guardian(s, i)

    if s.clock[STALKERS_ON] == 0:
        s.clock[STABLE] = s.clock[STABLE] + 1 if (
            pop >= _stalker_hive_size(sz) and s.counters[DELIVERIES] >= _stalker_deliveries(sz)) else 0
        if s.clock[STABLE] >= STALKER_PATIENCE:
            s.clock[STALKERS_ON] = 1
            immigrate(s, STALKER, max(2, (5 * sz + 128) // 256))

    s.clock[NO_GRAZERS] = 0 if count_critters(s, GRAZER) else s.clock[NO_GRAZERS] + 1
    if s.clock[NO_GRAZERS] > RETURN_TICKS:
        immigrate(s, GRAZER, max(4, (12 * sz + 128) // 256))
    if s.clock[STALKERS_ON]:
        s.clock[NO_STALKERS] = 0 if count_critters(s, STALKER) else s.clock[NO_STALKERS] + 1
        if s.clock[NO_STALKERS] > RETURN_TICKS:
            immigrate(s, STALKER, max(2, (4 * sz + 128) // 256))

    if s.clock[COLONIES_ON] == 0:
        s.clock[NO_COLONIES] = s.clock[NO_COLONIES] + 1 if (
            pop >= _colony_hive_size(sz) and s.counters[DELIVERIES] >= _colony_deliveries(sz)) else 0
        if s.clock[NO_COLONIES] >= COLONY_PATIENCE:
            s.clock[COLONIES_ON] = 1
            s.clock[NO_COLONIES] = 0
            for _ in range(min(2, _colony_cap(sz))):
                _found_colony(s)
    else:
        camps = count_critters(s, CAMP)
        s.clock[NO_COLONIES] = 0 if camps >= _colony_min_active(sz) else s.clock[NO_COLONIES] + 1
        wait_ticks = COLONY_RETURN_TICKS if camps == 0 else COLONY_INFLUX_TICKS
        if s.clock[NO_COLONIES] > wait_ticks:
            s.clock[NO_COLONIES] = 0
            _found_colony(s)


@njit(cache=True)
def _share_rewards_buf(u_y, u_x, acted, reward, total, count):
    """Blend each unit's reward with the average of the units around it, using a tight bbox."""
    min_y, max_y = SIZE, -1
    min_x, max_x = SIZE, -1
    for i in range(MAX_UNITS):
        if acted[i]:
            uy, ux = u_y[i], u_x[i]
            if uy < min_y:
                min_y = uy
            if uy > max_y:
                max_y = uy
            if ux < min_x:
                min_x = ux
            if ux > max_x:
                max_x = ux
    if max_y < 0:
        return
    by0 = 0 if min_y - SHARING_RADIUS < 0 else min_y - SHARING_RADIUS
    by1 = SIZE if max_y + SHARING_RADIUS + 1 > SIZE else max_y + SHARING_RADIUS + 1
    bx0 = 0 if min_x - SHARING_RADIUS < 0 else min_x - SHARING_RADIUS
    bx1 = SIZE if max_x + SHARING_RADIUS + 1 > SIZE else max_x + SHARING_RADIUS + 1
    total[by0:by1 + 1, bx0:bx1 + 1] = 0.0
    count[by0:by1 + 1, bx0:bx1 + 1] = 0.0
    for i in range(MAX_UNITS):
        if acted[i]:
            total[u_y[i] + 1, u_x[i] + 1] += reward[i]
            count[u_y[i] + 1, u_x[i] + 1] += 1.0
    for y in range(by0 + 1, by1 + 1):
        for x in range(bx0 + 1, bx1 + 1):
            total[y, x] += total[y - 1, x] + total[y, x - 1] - total[y - 1, x - 1]
            count[y, x] += count[y - 1, x] + count[y, x - 1] - count[y - 1, x - 1]
    for i in range(MAX_UNITS):
        if not acted[i]:
            continue
        y0 = 0 if u_y[i] - SHARING_RADIUS < 0 else u_y[i] - SHARING_RADIUS
        y1 = SIZE if u_y[i] + SHARING_RADIUS + 1 > SIZE else u_y[i] + SHARING_RADIUS + 1
        x0 = 0 if u_x[i] - SHARING_RADIUS < 0 else u_x[i] - SHARING_RADIUS
        x1 = SIZE if u_x[i] + SHARING_RADIUS + 1 > SIZE else u_x[i] + SHARING_RADIUS + 1
        others = count[y1, x1] - count[y0, x1] - count[y1, x0] + count[y0, x0] - 1.0
        if others > 0.5:
            around = total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0] - reward[i]
            reward[i] = (1.0 - REWARD_SHARING) * reward[i] + REWARD_SHARING * around / others


@njit(cache=True)
def _share_rewards(s, acted, reward):
    """Blend each unit's reward with the average of the units around it."""
    total = np.zeros((SIZE + 1, SIZE + 1), np.float64)
    count = np.zeros((SIZE + 1, SIZE + 1), np.float64)
    _share_rewards_buf(s.u_y, s.u_x, acted, reward, total, count)


@njit(cache=True)
def _units_act_cached(s, cache, actions, signals, reward, n_units):
    """Execute all living units' actions in shuffled order using cached node & trait arrays."""
    terrain = s.terrain
    elevation = s.elevation
    food = s.food
    meat = s.meat
    pher = s.pher
    occ = s.occ
    u_alive = s.u_alive
    u_y = s.u_y
    u_x = s.u_x
    u_energy = s.u_energy
    u_age = s.u_age
    u_kind = s.u_kind
    u_cargo = s.u_cargo
    u_brood = s.u_brood
    u_owner = s.u_owner
    c_kind = s.c_kind
    c_y = s.c_y
    c_x = s.c_x
    c_energy = s.c_energy
    c_hp = s.c_hp
    c_home = s.c_home
    n_alive = s.n_alive
    n_age = s.n_age
    n_brood = s.n_brood
    n_inflow = s.n_inflow
    store = s.store
    reserve = s.reserve
    delivered = s.delivered
    ledger = s.ledger
    colonies = s.colonies
    combat = s.combat
    gathered = s.gathered
    counters = s.counters
    events = s.events
    weather1 = s.weather[1]
    node_id = cache.node_id
    node_dist = cache.node_dist
    at_nest = cache.at_nest
    u_max_e = cache.u_max_energy
    u_max_cargo = cache.u_max_cargo
    u_damage = cache.u_damage
    u_gather = cache.u_gather
    u_upkeep = cache.u_upkeep
    u_move_cost = cache.u_move_cost
    order = cache.alive_order

    sz = terrain.shape[0]
    for idx in range(n_units):
        i = order[idx]
        if not u_alive[i]:
            continue
        action = actions[i]
        signal = signals[i]
        y, x, kind = u_y[i], u_x[i], u_kind[i]
        cost = float(u_upkeep[i])

        if action == EAT:
            max_e = float(u_max_e[i])
            room = max_e - u_energy[i]
            if room < 0.0:
                room = 0.0
            take, gain = 0.0, 0.0
            if meat[y, x] > 0.01:
                t_meat = min(float(meat[y, x]), BITE, room / MEAT_ENERGY)
                meat[y, x] -= t_meat
                take += t_meat
                gain += t_meat * MEAT_ENERGY
            if kind == WORKER and take < BITE and room - gain > 1e-6:
                t_food = min(float(food[y, x]), BITE - take, (room - gain) / FOOD_ENERGY)
                food[y, x] -= t_food
                take += t_food
                gain += t_food * FOOD_ENERGY
            if take < BITE and at_nest[y, x] and room - gain > 1e-6:
                sfloor = RESERVE if u_energy[i] < 0.2 * max_e else reserve[0]
                more = min(store[0] - sfloor, BITE - take, (room - gain) / STORE_ENERGY)
                if more > 0.0:
                    store[0] -= more
                    _add_bio_delta(s, y, x, -more)
                    take += more
                    gain += more * STORE_ENERGY
            if (kind == WORKER and take < BITE and u_cargo[i] > 0.01
                    and u_energy[i] < CARGO_EAT_THRESHOLD * max_e and room - gain > 1e-6):
                c_take = min(float(u_cargo[i]), BITE - take, (room - gain) / STORE_ENERGY)
                if c_take > 0.0:
                    u_cargo[i] -= c_take
                    take += c_take
                    gain += c_take * STORE_ENERGY
            u_energy[i] += gain

        elif action <= RIGHT:
            cost += float(u_move_cost[i])
            dy, dx = _direction(action - 1)
            ny, nx = y + dy, x + dx
            if 0 <= ny < sz and 0 <= nx < sz and terrain[ny, nx] == LAND and occ[ny, nx] == 0:
                up = float(elevation[ny, nx] - elevation[y, x])
                if up > 0.0:
                    cost += UPHILL_COST * up
                occ[y, x] = 0
                y, x = ny, nx
                occ[y, x] = i + 1
                u_y[i], u_x[i] = y, x

        elif action == ATTACK:
            cost += ATTACK_COST
            target, weakest = -1, 99.0
            ay0 = 0 if y - 1 < 0 else y - 1
            ay1 = sz if y + 2 > sz else y + 2
            ax0 = 0 if x - 1 < 0 else x - 1
            ax1 = sz if x + 2 > sz else x + 2
            for yy in range(ay0, ay1):
                for xx in range(ax0, ax1):
                    j = -occ[yy, xx] - 1
                    if j >= 0 and c_hp[j] < weakest:
                        target, weakest = j, c_hp[j]
            if target >= 0:
                prey = c_kind[target]
                ty, tx = c_y[target], c_x[target]
                elev_m = min(1.35, max(0.75, 1.0 + ELEV_COMBAT_SCALE * float(elevation[y, x] - elevation[ty, tx])))
                raw_dmg = float(u_damage[i]) * elev_m
                if prey == TANK:
                    raw_dmg = max(TANK_MIN_DAMAGE, raw_dmg - TANK_ARMOR)
                damage = min(raw_dmg, float(c_hp[target]))
                c_hp[target] -= damage
                killed = c_hp[target] <= 1e-6
                combat[ty, tx] = min(1.0, combat[ty, tx] + (1.0 if killed else 0.5))
                if prey == SETTLER or prey == SOLDIER or prey == CAMP or prey == TANK:
                    c = c_home[target]
                    if 0 <= c < MAX_COLONIES and colonies[c, 0] > 0:
                        colonies[c, 4] = COLONY_ALARM_TICKS
                        colonies[c, 5], colonies[c, 6] = y, x
                    if prey == CAMP and not killed and 0 <= c < MAX_COLONIES and colonies[c, 0] > 0:
                        spill = min(CAMP_CHIP_LOOT, max(0.0, float(colonies[c, C_STORE])))
                        if spill > 0.0:
                            colonies[c, C_STORE] -= spill
                            _drop_meat(s, ty, tx, spill)
                ev_n = events[0, 0] + 1
                if ev_n < len(events):
                    events[0, 0] = ev_n
                    events[ev_n, 0], events[ev_n, 1], events[ev_n, 2] = HIT, i + 1, -target - 1
                    events[ev_n, 3], events[ev_n, 4] = y, x
                    events[ev_n, 5], events[ev_n, 6], events[ev_n, 7] = ty, tx, (prey if killed else 0)
                if killed:
                    c_slot = (KILLED_GRAZERS if prey == GRAZER else KILLED_STALKERS if prey == STALKER
                              else KILLED_GUARDIANS if prey == GUARDIAN else KILLED_BEHEMOTHS if prey == BEHEMOTH
                              else KILLED_SETTLERS if prey == SETTLER else KILLED_SOLDIERS if prey == SOLDIER
                              else KILLED_TANKS if prey == TANK else CAMPS_SACKED)
                    counters[c_slot] += 1
                    kill_critter(s, target)

        elif kind == WORKER:  # GATHER
            room = float(u_max_cargo[i]) - float(u_cargo[i])
            gbite = float(u_gather[i])
            if meat[y, x] > 0.02:
                take = min(float(meat[y, x]), gbite, room / MEAT_VALUE)
                meat[y, x] -= take
                take *= MEAT_VALUE
                gathered[1] += take
            else:
                take = min(float(food[y, x]), gbite, room / PLANT_VALUE)
                food[y, x] -= take
                take *= PLANT_VALUE
                gathered[0] += take
            u_cargo[i] += take

        if u_cargo[i] > 0.0 and at_nest[y, x]:
            nd = int(node_id[y, x])
            space = STORE_CAP - store[0]
            if space < 0.0:
                space = 0.0
            load = min(float(u_cargo[i]), space)
            n_inflow[nd] += load
            delivered[0] += load
            counters[DELIVERIES] += 1
            u_cargo[i] = 0.0
            store[0] = min(STORE_CAP, store[0] + load)
            _add_bio_delta(s, y, x, load)
            _add_bio_acquired(s, y, x, load)

        if signal > 0:
            cost += SIGNAL_COST
            pv = pher[signal - 1, y, x] + PHER_DEPOSIT
            pher[signal - 1, y, x] = 1.0 if pv > 1.0 else pv
        u_energy[i] -= cost + STORM_COST * weather1[y, x]


@njit(cache=True, nogil=True)
def step_cached(s, cache, actions, signals, reward, done):
    """Advance one tick using persistent WorldCache buffers (zero per-tick heap allocations)."""
    s.events[0, 0] = 0
    reward[:] = 0
    done[:] = False
    if s.clock[STRICT_EPISODE] != 0 and s.clock[DEFEATED] != 0:
        return

    _sync_node_cache(
        s.n_alive, s.n_y, s.n_x,
        cache.node_snap_alive, cache.node_snap_y, cache.node_snap_x,
        cache.node_id, cache.node_dist, cache.at_nest,
    )
    _sync_trait_cache(
        s.u_alive, s.u_kind, s.u_traits,
        cache.u_snap_kind, cache.u_snap_traits,
        cache.u_max_hp, cache.u_max_energy, cache.u_max_cargo,
        cache.u_damage, cache.u_gather, cache.u_upkeep, cache.u_move_cost, cache.u_pack_weight,
    )

    u_alive = s.u_alive
    acted = cache.acted
    order = cache.alive_order
    n_alive = 0
    for i in range(MAX_UNITS):
        a = u_alive[i]
        acted[i] = a
        if a:
            order[n_alive] = i
            n_alive += 1
    # In-place Fisher-Yates shuffle over ONLY living units.
    for idx in range(n_alive - 1, 0, -1):
        j = np.random.randint(idx + 1)
        tmp = order[idx]
        order[idx] = order[j]
        order[j] = tmp

    _units_act_cached(s, cache, actions, signals, reward, n_alive)
    _critters_live_cached(s, cache, reward, done)

    u_age = s.u_age
    u_max_age = s.u_max_age
    u_hp = s.u_hp
    u_energy = s.u_energy
    u_brood = s.u_brood
    u_max_hp = cache.u_max_hp
    ledger = s.ledger
    life_step = LIFE_VALUE / JUDGE_TICKS
    for idx in range(n_alive):
        i = order[idx]
        if not u_alive[i]:
            continue
        u_age[i] += 1
        nhp = u_hp[i] + UNIT_REGEN
        mhp = u_max_hp[i]
        u_hp[i] = mhp if nhp > mhp else nhp
        if u_age[i] <= JUDGE_TICKS:
            br = u_brood[i]
            if br > 0:
                ledger[br, 0] += life_step
        if u_energy[i] <= 0.0:
            if u_age[i] <= JUDGE_TICKS:
                br = u_brood[i]
                if br > 0:
                    ledger[br, 0] -= STARVE_LOSS
            _kill_unit(s, i, reward, done, STARVED)
        elif u_age[i] >= u_max_age[i]:
            _kill_unit(s, i, reward, done, AGED_OUT)

    _brood_lives(s, acted)
    _outposts_live(s)
    # Alternate full-grid plant/pheromone scans at 2x step rate to keep CPU fast.
    if (s.clock[TICK] & 1) == 0:
        _land_lives(s, 2.0)
    else:
        _pheromones_drift_buf(s.pher, cache.pher_buf, cache.pher_row_active, 2.0)
    _blooms_drift(s)
    _herds_live(s)
    _colonies_live(s)
    _arrivals(s)
    _check_defeat(s)
    s.clock[TICK] += 1
    update_weather(s)


@njit(cache=True, nogil=True)
def step(s, actions, signals, reward, done):
    """Advance one tick. Fills reward/done for every unit that was alive at the start."""
    s.events[0, 0] = 0
    reward[:] = 0
    done[:] = False
    if s.clock[STRICT_EPISODE] != 0 and s.clock[DEFEATED] != 0:
        return
    acted = s.u_alive.copy()

    for i in np.random.permutation(MAX_UNITS):
        if s.u_alive[i]:
            _unit_act(s, i, actions[i], signals[i], reward)

    _critters_live(s, reward, done)

    for i in range(MAX_UNITS):
        if not s.u_alive[i] or not acted[i]:
            continue
        s.u_age[i] += 1
        s.u_hp[i] = min(trait_hp(s.u_kind[i], s.u_traits[i, T_SHELL], s.u_traits[i, T_HAUL]), s.u_hp[i] + UNIT_REGEN)
        if s.u_age[i] <= JUDGE_TICKS:
            _credit(s, s.u_brood[i], LIFE_VALUE / JUDGE_TICKS)
        if s.u_energy[i] <= 0:
            if s.u_age[i] <= JUDGE_TICKS:
                _credit(s, s.u_brood[i], -STARVE_LOSS)
            _kill_unit(s, i, reward, done, STARVED)
        elif s.u_age[i] >= s.u_max_age[i]:
            _kill_unit(s, i, reward, done, AGED_OUT)

    _brood_lives(s, acted)
    _outposts_live(s)
    # Alternate full-grid plant/pheromone scans at 2x step rate to keep CPU fast.
    if (s.clock[TICK] & 1) == 0:
        _land_lives(s, 2.0)
    else:
        _pheromones_drift(s, 2.0)
    _blooms_drift(s)
    _herds_live(s)
    _colonies_live(s)
    _arrivals(s)
    _check_defeat(s)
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
    max_e = trait_max_energy(kind, haul)
    eat = s.u_energy[i] < max_e - 0.02 and (
        ground > 0.01
        or (s.store[0] > snack_floor(s, i) + 0.01 and _at_nest(s, y, x))
        or (kind == WORKER and s.u_cargo[i] > 0.01 and s.u_energy[i] < CARGO_EAT_THRESHOLD * max_e))
    gather = kind == WORKER and s.u_cargo[i] < trait_cargo(kind, haul) - 0.01 and max(s.food[y, x], s.meat[y, x]) > 0.01
    sz = s.terrain.shape[0]
    attack = False
    for yy in range(max(0, y - 1), min(sz, y + 2)):
        for xx in range(max(0, x - 1), min(sz, x + 2)):
            attack |= s.occ[yy, xx] < 0
    return eat, attack, gather


@njit(cache=True)
def _survey_stamp_entities(s, maps, record_sparse, prev_y, prev_x, prev_n):
    """Stamp sparse entity channels (eggs, units, critters, nodes) directly by iterating live slots."""
    e_alive = s.e_alive
    e_y = s.e_y
    e_x = s.e_x
    e_kind = s.e_kind
    e_left = s.e_left
    u_alive = s.u_alive
    u_y = s.u_y
    u_x = s.u_x
    u_kind = s.u_kind
    u_energy = s.u_energy
    u_hp = s.u_hp
    u_age = s.u_age
    u_max_age = s.u_max_age
    u_cargo = s.u_cargo
    u_strain = s.u_strain
    u_owner = s.u_owner
    u_traits = s.u_traits
    elevation = s.elevation
    c_kind = s.c_kind
    c_y = s.c_y
    c_x = s.c_x
    c_energy = s.c_energy
    c_speed = s.c_speed
    c_dy = s.c_dy
    c_dx = s.c_dx
    c_home = s.c_home
    colonies = s.colonies
    n_alive = s.n_alive
    n_y = s.n_y
    n_x = s.n_x
    n_hp = s.n_hp
    n_inflow = s.n_inflow
    n_role = s.n_role
    occ = s.occ
    egg = s.egg

    cnt = 0
    cap = len(prev_y)

    for i in range(MAX_EGGS):
        if not e_alive[i]:
            continue
        y, x = e_y[i], e_x[i]
        if egg[y, x] != i + 1:
            continue
        py, px = y + VIEW, x + VIEW
        maps[EGG_CHANNEL, py, px] = 255
        progress = 1.0 - e_left[i] / trait_egg_ticks(e_kind[i], s.e_traits[i, T_HAUL])
        if progress < 0.0:
            progress = 0.0
        elif progress > 1.0:
            progress = 1.0
        maps[EGG_PROGRESS_CHANNEL, py, px] = int(255.0 * progress)
        if record_sparse and cnt < cap:
            prev_y[cnt] = py
            prev_x[cnt] = px
            cnt += 1

    for u in range(MAX_UNITS):
        if not u_alive[u]:
            continue
        y, x = u_y[u], u_x[u]
        if occ[y, x] != u + 1:
            continue
        py, px = y + VIEW, x + VIEW
        kind = u_kind[u]
        linked = u_owner[u] >= 0
        if kind == FIGHTER:
            maps[FIGHTER_CHANNEL, py, px] = 255
        haul = u_traits[u, T_HAUL]
        max_e = trait_max_energy(kind, haul)
        max_hp = trait_hp(kind, u_traits[u, T_SHELL], haul)
        e_frac = min(1.0, max(0.0, u_energy[u] / max_e))
        hp_frac = min(1.0, max(0.0, u_hp[u] / max_hp))
        maps[4, py, px] = int(e_frac * 255.0)
        if linked:
            maps[3, py, px] = 255
            maps[STRAIN_CHANNEL + u_strain[u], py, px] = 255
            ma = u_max_age[u]
            remaining = ma - u_age[u]
            if remaining < 0:
                remaining = 0
            maps[AGE_CHANNEL, py, px] = int(255.0 * u_age[u] / (ma if ma > 1 else 1))
            maps[MAX_AGE_CHANNEL, py, px] = int(255.0 * min(1.0, ma / MAX_DRONE_AGE))
            maps[LIFE_CHANNEL, py, px] = int(255.0 * min(1.0, remaining / MAX_DRONE_AGE))
            if remaining <= REPLACEMENT_WINDOW:
                maps[DUE_CHANNEL + kind * STRAINS + u_strain[u], py, px] = 255
            eff_sight = u_traits[u, T_SIGHT] + (0.38 if elevation[y, x] >= ELEVATION_HIGH else 0.0)
            maps[SIGHT_CHANNEL, py, px] = int(min(1.0, max(0.0, eff_sight)) * 255.0)
        else:
            maps[FERAL_CHANNEL, py, px] = 255
        if kind == WORKER and u_cargo[u] > 0.0:
            cap_c = trait_cargo(WORKER, haul)
            maps[CARGO_CHANNEL, py, px] = int(min(1.0, u_cargo[u] / max(1e-6, cap_c)) * 255.0)
        distress = max(1.0 - hp_frac, max(0.0, 0.5 - e_frac) * 2.0)
        if distress > 0.02:
            maps[HURT_CHANNEL, py, px] = int(min(1.0, distress) * 255.0)
        if record_sparse and cnt < cap:
            prev_y[cnt] = py
            prev_x[cnt] = px
            cnt += 1

    for j in range(MAX_CRITTERS):
        ck = c_kind[j]
        if ck == NONE:
            continue
        y, x = c_y[j], c_x[j]
        if occ[y, x] != -(j + 1):
            continue
        py, px = y + VIEW, x + VIEW
        bulk = c_energy[j] if ck == BEHEMOTH else 1.0
        maps[5, py, px] = int(CRITTER_SIZE[ck] * bulk * 255.0)
        flesh = CRITTER_MEAT[ck] * bulk
        if ck == CAMP:
            c = c_home[j]
            if 0 <= c < MAX_COLONIES and colonies[c, 0] > 0.0:
                flesh += colonies[c, 3] * COLONY_PLUNDER_SCALE
                maps[COLONY_CHANNEL, py, px] = int(min(1.0, 0.35 + 0.65 * colonies[c, 3] / COLONY_STORE_CAP) * 255.0)
        maps[FLESH_CHANNEL, py, px] = int(min(1.0, flesh / CRITTER_MEAT[BEHEMOTH]) * 255.0)
        maps[6, py, px] = int(min(1.0, c_speed[j] / 2.0) * 255.0)
        maps[7, py, px] = 128 + 100 * c_dy[j]
        maps[8, py, px] = 128 + 100 * c_dx[j]
        if record_sparse and cnt < cap:
            prev_y[cnt] = py
            prev_x[cnt] = px
            cnt += 1

    for n in range(MAX_NODES):
        if not n_alive[n]:
            continue
        py, px = n_y[n] + VIEW, n_x[n] + VIEW
        maps[NEST_CHANNEL, py, px] = 255
        maps[NODE_HP_CHANNEL, py, px] = int(255.0 * min(1.0, max(0.0, n_hp[n] / (CORE_HP if n == 0 else OUTPOST_HP))))
        maps[INFLOW_CHANNEL, py, px] = int(min(1.0, n_inflow[n] / 20.0) * 255.0)
        if n > 0 and 1 <= n_role[n] <= CEREBRATE_BROODS:
            maps[NODE_ROLE_CHANNEL + n_role[n] - 1, py, px] = 255
        if record_sparse and cnt < cap:
            prev_y[cnt] = py
            prev_x[cnt] = px
            cnt += 1

    if record_sparse:
        prev_n[0] = cnt


@njit(cache=True)
def _survey_dense_planes(terrain, elevation, food, meat, pher, casualties, combat, maps):
    """Write the dynamic dense planes one channel at a time for sequential L1/L2 cache locality."""
    sz = terrain.shape[0]
    m0 = maps[0]
    for y in range(sz):
        py = y + VIEW
        for x in range(sz):
            m0[py, x + VIEW] = 0 if terrain[y, x] == LAND else 255
    me = maps[ELEVATION_CHANNEL]
    f255 = np.float32(255.0)
    one = np.float32(1.0)
    zero = np.float32(0.0)
    for y in range(sz):
        py = y + VIEW
        for x in range(sz):
            v = elevation[y, x]
            me[py, x + VIEW] = np.uint8(0) if v <= zero else (np.uint8(255) if v >= one else np.uint8(v * f255))
    m1 = maps[1]
    for y in range(sz):
        py = y + VIEW
        for x in range(sz):
            v = food[y, x]
            m1[py, x + VIEW] = np.uint8(255) if v >= one else np.uint8(v * f255)
    m2 = maps[2]
    inv3 = np.float32(255.0 / 3.0)
    three = np.float32(3.0)
    for y in range(sz):
        py = y + VIEW
        for x in range(sz):
            v = meat[y, x]
            if v <= zero:
                if m2[py, x + VIEW] != 0:
                    m2[py, x + VIEW] = 0
            elif v >= three:
                m2[py, x + VIEW] = 255
            else:
                m2[py, x + VIEW] = np.uint8(v * inv3)
    for c in range(PHEROMONES):
        mc = maps[9 + c]
        pc = pher[c]
        for y in range(sz):
            py = y + VIEW
            for x in range(sz):
                v = pc[y, x]
                if v <= zero:
                    if mc[py, x + VIEW] != 0:
                        mc[py, x + VIEW] = 0
                elif v >= one:
                    mc[py, x + VIEW] = 255
                else:
                    mc[py, x + VIEW] = np.uint8(v * f255)
    m_cas = maps[CASUALTY_CHANNEL]
    thresh = np.float32(0.004)
    for y in range(sz):
        py = y + VIEW
        for x in range(sz):
            v = casualties[y, x]
            if v <= thresh:
                if m_cas[py, x + VIEW] != 0:
                    m_cas[py, x + VIEW] = 0
            elif v >= one:
                m_cas[py, x + VIEW] = 255
            else:
                m_cas[py, x + VIEW] = np.uint8(v * f255)
    m_com = maps[COMBAT_CHANNEL]
    for y in range(sz):
        py = y + VIEW
        for x in range(sz):
            v = combat[y, x]
            if v <= thresh:
                if m_com[py, x + VIEW] != 0:
                    m_com[py, x + VIEW] = 0
            elif v >= one:
                m_com[py, x + VIEW] = 255
            else:
                m_com[py, x + VIEW] = np.uint8(v * f255)


@njit(cache=True, nogil=True)
def survey_cached(s, cache, maps):
    """Paint the world into a persistent `maps` buffer, updating only dirty sparse tiles & dense planes."""
    if not cache.survey_init[0]:
        maps[:] = 0
        maps[0] = 255  # beyond the edge counts as blocked
        maps[7] = 128  # no motion
        maps[8] = 128
        cache.survey_init[0] = True
        cache.prev_n[0] = 0
    else:
        prev_y = cache.prev_y
        prev_x = cache.prev_x
        pn = cache.prev_n[0]
        for m in range(pn):
            py, px = prev_y[m], prev_x[m]
            maps[3, py, px] = 0
            maps[4, py, px] = 0
            maps[5, py, px] = 0
            maps[6, py, px] = 0
            maps[7, py, px] = 128
            maps[8, py, px] = 128
            for c in range(EGG_CHANNEL, HURT_CHANNEL + 1):
                maps[c, py, px] = 0
            maps[COLONY_CHANNEL, py, px] = 0
            for c in range(AGE_CHANNEL, N_CHANNELS):
                maps[c, py, px] = 0

    _survey_dense_planes(s.terrain, s.elevation, s.food, s.meat, s.pher, s.casualties, s.combat, maps)
    _survey_stamp_entities(s, maps, True, cache.prev_y, cache.prev_x, cache.prev_n)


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
    _survey_dense_planes(s.terrain, s.elevation, s.food, s.meat, s.pher, s.casualties, s.combat, maps)
    dummy_y = np.empty(1, np.int16)
    dummy_x = np.empty(1, np.int16)
    dummy_n = np.zeros(1, np.int32)
    _survey_stamp_entities(s, maps, False, dummy_y, dummy_x, dummy_n)


@njit(cache=True, nogil=True)
def feel_cached(s, cache, stats):
    """What every drone feels right now, followed by what only its teacher knows (cached)."""
    _sync_node_cache(
        s.n_alive, s.n_y, s.n_x,
        cache.node_snap_alive, cache.node_snap_y, cache.node_snap_x,
        cache.node_id, cache.node_dist, cache.at_nest,
    )
    _sync_trait_cache(
        s.u_alive, s.u_kind, s.u_traits,
        cache.u_snap_kind, cache.u_snap_traits,
        cache.u_max_hp, cache.u_max_energy, cache.u_max_cargo,
        cache.u_damage, cache.u_gather, cache.u_upkeep, cache.u_move_cost, cache.u_pack_weight,
    )
    u_alive = s.u_alive
    u_y = s.u_y
    u_x = s.u_x
    u_energy = s.u_energy
    u_hp = s.u_hp
    u_kind = s.u_kind
    u_cargo = s.u_cargo
    u_strain = s.u_strain
    u_owner = s.u_owner
    u_traits = s.u_traits
    terrain = s.terrain
    elevation = s.elevation
    food = s.food
    meat = s.meat
    pher = s.pher
    occ = s.occ
    c_kind = s.c_kind
    c_energy = s.c_energy
    n_alive = s.n_alive
    n_y = s.n_y
    n_x = s.n_x
    store0 = s.store[0]
    reserve0 = s.reserve[0]
    node_id = cache.node_id
    node_dist = cache.node_dist
    at_nest = cache.at_nest
    u_max_hp = cache.u_max_hp
    u_max_e = cache.u_max_energy
    u_max_cargo = cache.u_max_cargo

    sz = terrain.shape[0]
    pop = float(u_alive.sum()) / MAX_UNITS
    angle = 2.0 * np.pi * s.clock[TICK] / YEAR
    sin_a = np.sin(angle)
    cos_a = np.cos(angle)
    store_frac = store0 / STORE_CAP
    last = sz - 1
    cer_r = float(_cerebrate_radius(sz))
    inv_aura_span = 1.0 / max(1.0, cer_r - (cer_r - 8.0))
    outer_aura = cer_r

    for i in range(MAX_UNITS):
        if not u_alive[i]:
            continue
        y, x, kind = u_y[i], u_x[i], u_kind[i]
        en = float(u_energy[i])
        max_e = float(u_max_e[i])
        stats[i, ENERGY] = en
        stats[i, HEALTH] = u_hp[i] / u_max_hp[i]
        stats[i, LOAD] = (u_cargo[i] / u_max_cargo[i]) if kind == WORKER else 0.0
        stats[i, KIND] = kind
        f_here = float(food[y, x])
        m_here = float(meat[y, x])
        stats[i, FOOD_HERE] = f_here
        stats[i, MEAT_HERE] = 1.0 if m_here > 1.0 else m_here

        for d in range(4):
            dy, dx = _direction(d)
            yy, xx = y + dy, x + dx
            k = AROUND + 4 * d
            if 0 <= yy <= last and 0 <= xx <= last:
                o = occ[yy, xx]
                stats[i, k] = 0.0 if (terrain[yy, xx] == LAND and o == 0) else 1.0
                stats[i, k + 1] = food[yy, xx]
                mv = meat[yy, xx]
                stats[i, k + 2] = 1.0 if mv > 1.0 else mv
                if o < 0:
                    j = -o - 1
                    ck = c_kind[j]
                    bulk = c_energy[j] if ck == BEHEMOTH else 1.0
                    stats[i, k + 3] = CRITTER_SIZE[ck] * bulk
                else:
                    stats[i, k + 3] = 0.0
            else:
                stats[i, k] = 1.0
                stats[i, k + 1] = 0.0
                stats[i, k + 2] = 0.0
                stats[i, k + 3] = 0.0

        ym1 = 0 if y == 0 else y - 1
        yp1 = last if y == last else y + 1
        xm1 = 0 if x == 0 else x - 1
        xp1 = last if x == last else x + 1
        for c in range(PHEROMONES):
            here = float(pher[c, y, x])
            k = TRAIL + 3 * c
            down = float(pher[c, yp1, x] - pher[c, ym1, x])
            right = float(pher[c, y, xp1] - pher[c, y, xm1])
            inv_h = 1.0 / (here + 0.05)
            stats[i, k] = here
            dv = down * inv_h
            stats[i, k + 1] = -1.0 if dv < -1.0 else (1.0 if dv > 1.0 else dv)
            rv = right * inv_h
            stats[i, k + 2] = -1.0 if rv < -1.0 else (1.0 if rv > 1.0 else rv)

        home = int(node_id[y, x])
        dist = float(node_dist[y, x])
        inv_d1 = 1.0 / (dist + 1.0)
        dy_h = (n_y[home] - y) * inv_d1
        dx_h = (n_x[home] - x) * inv_d1
        if dist <= NEST_SMELL:
            stats[i, HOME] = 1.0 - dist / NEST_SMELL
            stats[i, HOME + 1] = dy_h
            stats[i, HOME + 2] = dx_h
        else:
            stats[i, HOME] = 0.0
            stats[i, HOME + 1] = 0.0
            stats[i, HOME + 2] = 0.0

        allies, fighters = 0, 0
        py0 = 0 if y - PACK_RADIUS < 0 else y - PACK_RADIUS
        py1 = sz if y + PACK_RADIUS + 1 > sz else y + PACK_RADIUS + 1
        px0 = 0 if x - PACK_RADIUS < 0 else x - PACK_RADIUS
        px1 = sz if x + PACK_RADIUS + 1 > sz else x + PACK_RADIUS + 1
        for yy in range(py0, py1):
            for xx in range(px0, px1):
                o = occ[yy, xx]
                if o > 0 and o - 1 != i:
                    allies += 1
                    if u_kind[o - 1] == FIGHTER:
                        fighters += 1
        stats[i, ALLIES_NEAR] = 1.0 if allies >= 4 else allies * 0.25
        stats[i, FIGHTERS_NEAR] = 1.0 if fighters >= 3 else fighters / 3.0

        stats[i, TRAIT_SENSE] = u_traits[i, 0]
        stats[i, TRAIT_SENSE + 1] = u_traits[i, 1]
        stats[i, TRAIT_SENSE + 2] = u_traits[i, 2]
        stats[i, TRAIT_SENSE + 3] = u_traits[i, 3]
        stats[i, ELEVATION_HERE] = elevation[y, x]

        ground = m_here if kind == FIGHTER else (f_here if f_here > m_here else m_here)
        sfloor = RESERVE if en < 0.2 * max_e else reserve0
        can_eat = en < max_e - 0.02 and (
            ground > 0.01
            or (store0 > sfloor + 0.01 and at_nest[y, x])
            or (kind == WORKER and u_cargo[i] > 0.01 and en < CARGO_EAT_THRESHOLD * max_e))
        can_gather = (kind == WORKER and u_cargo[i] < u_max_cargo[i] - 0.01
                      and (f_here > 0.01 or m_here > 0.01))
        can_attack = False
        ay0 = 0 if y == 0 else y - 1
        ay1 = sz if y == last else y + 2
        ax0 = 0 if x == 0 else x - 1
        ax1 = sz if x == last else x + 2
        for yy in range(ay0, ay1):
            for xx in range(ax0, ax1):
                if occ[yy, xx] < 0:
                    can_attack = True
                    break
            if can_attack:
                break
        stats[i, CAN_EAT] = 1.0 if can_eat else 0.0
        stats[i, CAN_ATTACK] = 1.0 if can_attack else 0.0
        stats[i, CAN_GATHER] = 1.0 if can_gather else 0.0

        stats[i, N_SENSES] = sin_a
        stats[i, N_SENSES + 1] = cos_a
        stats[i, N_SENSES + 2] = pop
        stats[i, N_SENSES + 3] = store_frac
        stats[i, N_SENSES + 4] = dy_h
        stats[i, N_SENSES + 5] = dx_h
        stats[i, N_SENSES + 6] = dist / SIZE
        stats[i, STRAIN] = u_strain[i]
        owner = u_owner[i]
        stats[i, LINK] = 1.0 if owner >= 0 else 0.0
        if owner > 0 and n_alive[owner]:
            cdist = np.hypot(float(n_y[owner] - y), float(n_x[owner] - x))
            v = (outer_aura - cdist) * inv_aura_span
            stats[i, CEREB_AURA] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
        else:
            stats[i, CEREB_AURA] = 0.0
        stats[i, OWNER] = float(owner)


@njit(cache=True, nogil=True)
def feel(s, stats):
    """What every drone feels right now, followed by what only its teacher knows."""
    u_alive = s.u_alive
    u_y = s.u_y
    u_x = s.u_x
    u_energy = s.u_energy
    u_hp = s.u_hp
    u_kind = s.u_kind
    u_cargo = s.u_cargo
    u_strain = s.u_strain
    u_owner = s.u_owner
    u_traits = s.u_traits
    terrain = s.terrain
    elevation = s.elevation
    food = s.food
    meat = s.meat
    pher = s.pher
    occ = s.occ
    c_kind = s.c_kind
    c_energy = s.c_energy
    n_alive = s.n_alive
    n_y = s.n_y
    n_x = s.n_x
    store0 = s.store[0]
    reserve0 = s.reserve[0]

    nid_a = np.empty(MAX_NODES, np.int64)
    ny_a = np.empty(MAX_NODES, np.int64)
    nx_a = np.empty(MAX_NODES, np.int64)
    n_cnt = 0
    for nd in range(MAX_NODES):
        if n_alive[nd]:
            nid_a[n_cnt] = nd
            ny_a[n_cnt] = n_y[nd]
            nx_a[n_cnt] = n_x[nd]
            n_cnt += 1

    sz = terrain.shape[0]
    pop = float(u_alive.sum()) / MAX_UNITS
    angle = 2.0 * np.pi * s.clock[TICK] / YEAR
    sin_a = np.sin(angle)
    cos_a = np.cos(angle)
    store_frac = store0 / STORE_CAP
    last = sz - 1
    cer_r = float(_cerebrate_radius(sz))
    inv_aura_span = 1.0 / max(1.0, cer_r - (cer_r - 8.0))
    outer_aura = cer_r

    for i in range(MAX_UNITS):
        if not u_alive[i]:
            continue
        y, x, kind = u_y[i], u_x[i], u_kind[i]
        en = float(u_energy[i])
        haul = float(u_traits[i, T_HAUL])
        max_e = trait_max_energy(kind, haul)
        max_c = trait_cargo(kind, haul)
        stats[i, ENERGY] = en
        stats[i, HEALTH] = u_hp[i] / trait_hp(kind, u_traits[i, T_SHELL], u_traits[i, T_HAUL])
        stats[i, LOAD] = (u_cargo[i] / max_c) if kind == WORKER else 0.0
        stats[i, KIND] = kind
        f_here = float(food[y, x])
        m_here = float(meat[y, x])
        stats[i, FOOD_HERE] = f_here
        stats[i, MEAT_HERE] = 1.0 if m_here > 1.0 else m_here

        for d in range(4):
            dy, dx = _direction(d)
            yy, xx = y + dy, x + dx
            k = AROUND + 4 * d
            if 0 <= yy <= last and 0 <= xx <= last:
                o = occ[yy, xx]
                stats[i, k] = 0.0 if (terrain[yy, xx] == LAND and o == 0) else 1.0
                stats[i, k + 1] = food[yy, xx]
                mv = meat[yy, xx]
                stats[i, k + 2] = 1.0 if mv > 1.0 else mv
                if o < 0:
                    j = -o - 1
                    ck = c_kind[j]
                    bulk = c_energy[j] if ck == BEHEMOTH else 1.0
                    stats[i, k + 3] = CRITTER_SIZE[ck] * bulk
                else:
                    stats[i, k + 3] = 0.0
            else:
                stats[i, k] = 1.0
                stats[i, k + 1] = 0.0
                stats[i, k + 2] = 0.0
                stats[i, k + 3] = 0.0

        ym1 = 0 if y == 0 else y - 1
        yp1 = last if y == last else y + 1
        xm1 = 0 if x == 0 else x - 1
        xp1 = last if x == last else x + 1
        for c in range(PHEROMONES):
            here = float(pher[c, y, x])
            k = TRAIL + 3 * c
            down = float(pher[c, yp1, x] - pher[c, ym1, x])
            right = float(pher[c, y, xp1] - pher[c, y, xm1])
            inv_h = 1.0 / (here + 0.05)
            stats[i, k] = here
            dv = down * inv_h
            stats[i, k + 1] = -1.0 if dv < -1.0 else (1.0 if dv > 1.0 else dv)
            rv = right * inv_h
            stats[i, k + 2] = -1.0 if rv < -1.0 else (1.0 if rv > 1.0 else rv)

        home = 0
        best_d2 = 1e18
        best_ny = n_y[0]
        best_nx = n_x[0]
        for m in range(n_cnt):
            ddy = ny_a[m] - y
            ddx = nx_a[m] - x
            d2 = float(ddy * ddy + ddx * ddx)
            if d2 < best_d2:
                best_d2 = d2
                home = nid_a[m]
                best_ny = ny_a[m]
                best_nx = nx_a[m]
        dist = np.sqrt(best_d2) if n_cnt > 0 else 1e9
        inv_d1 = 1.0 / (dist + 1.0)
        dy_h = (best_ny - y) * inv_d1
        dx_h = (best_nx - x) * inv_d1
        if dist <= NEST_SMELL:
            stats[i, HOME] = 1.0 - dist / NEST_SMELL
            stats[i, HOME + 1] = dy_h
            stats[i, HOME + 2] = dx_h
        else:
            stats[i, HOME] = 0.0
            stats[i, HOME + 1] = 0.0
            stats[i, HOME + 2] = 0.0

        allies, fighters = 0, 0
        py0 = 0 if y - PACK_RADIUS < 0 else y - PACK_RADIUS
        py1 = sz if y + PACK_RADIUS + 1 > sz else y + PACK_RADIUS + 1
        px0 = 0 if x - PACK_RADIUS < 0 else x - PACK_RADIUS
        px1 = sz if x + PACK_RADIUS + 1 > sz else x + PACK_RADIUS + 1
        for yy in range(py0, py1):
            for xx in range(px0, px1):
                o = occ[yy, xx]
                if o > 0 and o - 1 != i:
                    allies += 1
                    if u_kind[o - 1] == FIGHTER:
                        fighters += 1
        stats[i, ALLIES_NEAR] = 1.0 if allies >= 4 else allies * 0.25
        stats[i, FIGHTERS_NEAR] = 1.0 if fighters >= 3 else fighters / 3.0

        stats[i, TRAIT_SENSE] = u_traits[i, 0]
        stats[i, TRAIT_SENSE + 1] = u_traits[i, 1]
        stats[i, TRAIT_SENSE + 2] = u_traits[i, 2]
        stats[i, TRAIT_SENSE + 3] = u_traits[i, 3]
        stats[i, ELEVATION_HERE] = elevation[y, x]

        at_n = max(abs(best_ny - y), abs(best_nx - x)) <= DROP_RADIUS
        ground = m_here if kind == FIGHTER else (f_here if f_here > m_here else m_here)
        sfloor = RESERVE if en < 0.2 * max_e else reserve0
        can_eat = en < max_e - 0.02 and (
            ground > 0.01
            or (store0 > sfloor + 0.01 and at_n)
            or (kind == WORKER and u_cargo[i] > 0.01 and en < CARGO_EAT_THRESHOLD * max_e))
        can_gather = (kind == WORKER and u_cargo[i] < max_c - 0.01
                      and (f_here > 0.01 or m_here > 0.01))
        can_attack = False
        ay0 = 0 if y == 0 else y - 1
        ay1 = sz if y == last else y + 2
        ax0 = 0 if x == 0 else x - 1
        ax1 = sz if x == last else x + 2
        for yy in range(ay0, ay1):
            for xx in range(ax0, ax1):
                if occ[yy, xx] < 0:
                    can_attack = True
                    break
            if can_attack:
                break
        stats[i, CAN_EAT] = 1.0 if can_eat else 0.0
        stats[i, CAN_ATTACK] = 1.0 if can_attack else 0.0
        stats[i, CAN_GATHER] = 1.0 if can_gather else 0.0

        stats[i, N_SENSES] = sin_a
        stats[i, N_SENSES + 1] = cos_a
        stats[i, N_SENSES + 2] = pop
        stats[i, N_SENSES + 3] = store_frac
        stats[i, N_SENSES + 4] = dy_h
        stats[i, N_SENSES + 5] = dx_h
        stats[i, N_SENSES + 6] = dist / SIZE
        stats[i, STRAIN] = u_strain[i]
        owner = u_owner[i]
        stats[i, LINK] = 1.0 if owner >= 0 else 0.0
        if owner > 0 and n_alive[owner]:
            cdist = np.hypot(float(n_y[owner] - y), float(n_x[owner] - x))
            v = (outer_aura - cdist) * inv_aura_span
            stats[i, CEREB_AURA] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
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
    sz = s.terrain.shape[0]
    for yy in range(max(0, y - radius), min(sz, y + radius + 1)):
        for xx in range(max(0, x - radius), min(sz, x + radius + 1)):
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
    sz = s.terrain.shape[0]
    s.events[0, 0] = 0
    for yy in range(max(0, y - radius), min(sz, y + radius + 1)):
        for xx in range(max(0, x - radius), min(sz, x + radius + 1)):
            if s.egg[yy, xx] > 0:
                _destroy_egg(s, s.egg[yy, xx] - 1)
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
    for h in range(s.herds.shape[0]):
        _found_herd(s, h)
    s.clock[STALKERS_ON] = s.clock[GUARDIANS_ON] = s.clock[COLONIES_ON] = 1
    immigrate(s, STALKER, max(2, (6 * s.terrain.shape[0] + 128) // 256))
    _found_colony(s)


def toggle_drought(s):
    now = s.clock[TICK]
    s.clock[DROUGHT_UNTIL] = 0 if now < s.clock[DROUGHT_UNTIL] else now + DROUGHT_TICKS
