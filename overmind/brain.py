"""The one brain the hive shares, and the learner that rewrites it while it lives.

There are no episodes. The hive acts, remembers the last ROLLOUT ticks, and those
memories are turned into weight updates that are spread over the following ticks, so
the world never pauses to think.

Three parts learn together:
  * the drones: about a thousand numbers of reflexes, run once per unit on what it can touch.
    They know nothing of the season, the hive or the way home. For that they need a call
  * the Overmind: it looks at the hive's fading map of the world, remembers its own past
    thoughts (a recurrent state per region), and does two things with them:
      - it speaks: each region gets a mood (FiLM) and a set of calls, pulling loaded workers,
        and the empty workers and fighters of every strain, each their own way. Learned from the drones' own rewards,
        and by trying small variations and seeing how the drones who heard them fared
      - it lays eggs: when, what kind, of which strain and where, learned from what each clutch
        turned out to be worth
  * the Seer: a tiny network that does nothing but forecast how the whole hive will fare
    over the next season and year. Its forecasts, and how wrong they were, go into the
    Overmind's next thought. And because a choice that darkens the forecast is held against
    it, a famine can teach the summer that caused it.

One small colony is too little experience to learn all that from. So the same brain also
lives in a few dream worlds: full copies of the rules on other maps, never shown, whose
lessons land in the same weights. Some of them are sparring grounds with free fighters, so
fighting gets practised whatever the Overmind chooses to lay. World 0 is the real one.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import warnings

import numpy as np
from numba import njit
import torch
import torch.nn.functional as F
from torch import nn

from . import world as w

torch.set_float32_matmul_precision("high")  # plenty for this, and noticeably faster

# PyTorch's shortcut for evaluation takes the Geometry bias for a yes-or-no mask, so that no region could see another. It
# is only taken without autocast, as on the CPU: play and recordings on the GPU never were affected.
torch.backends.mha.set_fastpath_enabled(False)

SAVE_VERSION = 33  # 33: the Overmind leans towards eggs and places that paid off in copied games. 32: the Overmind no longer hears its own earlier forecasts. 31: the Overmind has usual kits that it finds in copied games. 30: fighters have a size, up to real ultralisks. 29: the Overmind senses how angry humans are. 28: Cerebrates give every drone its own order. 27: the Overmind sets what its Cerebrates are rewarded for. 26: Cerebrates have a voice of their own that calls their drones to places. 25: the Overmind sends Cerebrates places and their own minds crawl there. 24: Compact 34-float equivariant Brood Starter-Kits (13 Worker + 11 Fighter + 10 Cerebrate field, zero dead dims).
LOADABLE_VERSIONS = (13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, SAVE_VERSION)
# 7: 4 identical strains. 8: fixed 4 morphs. 9: continuous egg traits + micro.
# 10: swarm awareness + human colonies + GRU guardrail. 11: topographic elevation + day/night rhythms.
# 12: Darwinian human camp lineages + archipelago gene pool. 13: 256x256 continent + Cerebrate tactical sub-brains.
# 14: finite lives, replacement planning and nest economics. 15: True Brood-Cerebrates + feral broods.
# 16: Nomadic crawling Cerebrates steered by dedicated Overmind migration calls.
# 17: Single-objective future Swarm Biomass B(t) unified Overmind PPO. 18: Multi-caste morphs. 19: XXL KV-cached temporal memory.

EPISODE_TICKS = 5 * w.YEAR  # 20,000 ticks (5 years): finite horizon for total biomass gained
EPISODE_THOUGHTS = EPISODE_TICKS // 8
CURRICULUM_SIZES = (64, 96, 128, 192, 256)  # supported square map sizes (multiples of REGION=16)

DREAMS = 7  # hidden worlds lived alongside the real one
SPARRING = 0  # v20: pure full-ecosystem worlds optimizing 5-year biomass (no synthetic sparring bonuses)
SPARRING_FIGHTERS = 30
ROLLOUT = 64  # ticks of experience per learning round
EPOCHS = 2
MINIBATCH = 8192
MAX_SAMPLES = 40_000  # a round studies at most this many moments, dropping workers' first
FIGHTER_SHARE = 0.25  # fighters are rare; let their lessons weigh at least this much
WORLDS_PER_LESSON = 2
LEARNING_RATE = 3e-4  # of the Overmind
XL_LEARNING_RATE = LEARNING_RATE / 2  # smaller Adam steps for the double-width Overmind
RECALL_WEIGHT_DECAY = 1e-2  # keeps GRU recurrent weights from drifting into bistable latches
THINK_WEIGHT_DECAY = 1e-3  # prevents Transformer FFN weights from aligning into rank-1 DC spikes
RECALL_N_CAP = 1.45  # spectral-norm ceiling on GRU candidate gate W_hh_n (prevents pitchfork runaway)
RECALL_GATE_CAP = 2.5  # spectral-norm ceiling on GRU reset/update gates W_hh_r, W_hh_z
DRONE_LEARNING_RATE = 1e-3
GAMMA = 0.99
LAMBDA = 0.95
GAMMA_HIVE = 1.0  # undiscounted exact finite-horizon 5-year cumulative external biomass acquisition
LAMBDA_HIVE = 0.95
CLIP = 0.2
VALUE_WEIGHT = 0.5
HIVE_LOSS_WEIGHT = 1.0  # first-class PPO weight for unified 5-year acquisition laying & critics
HIVE_VALUE_WEIGHT = 4.0  # fast critic calibration so centralized credit reflects true 5-year acquisition
REGION_VALUE_WEIGHT = 2.0  # spatial regional acquisition value decomposition head weight
FORECAST_WEIGHT = 1.0  # absorbed multi-horizon Seer forecast head weight
IND_Q_WEIGHT = 1.0  # action-conditioned individual Overmind critic loss weight (drones & Cerebrates)
CRITIC_CTX = 64  # projected global & spatial Overmind representation width for individual critics
CRITIC_HIDDEN = 128  # hidden width of Overmind action-conditioned individual critics
CEREB_ALT_K = 8  # number of counterfactual policy alternatives for Cerebrate migration & tactical credit
CEREB_STATE_DIM = 4 + w.CEREBRATE_BROODS  # hp_frac, age_frac, log1p_inflow, moving, role_onehot
HIVE_CRITIC_WARMUP = 16  # critic warmup (~1k ticks) so Overmind & COMA Q-critics calibrate before actor updates
HIVE_VOICE_BLEND = 0.5  # balance between global 5-year advantage and regional spatial advantage in centralized credit
ENTROPY_WEIGHT = 0.025  # keeps the hive exploring while COMA Q-critics sharpen
TARGET_KL = 0.03  # abandon a round once the brain has moved this far
SHRINK_EVERY = 50  # gentle continual plasticity without erasing Transformer embeddings
SHRINK = 0.0005

THOUGHT_EVERY = 8  # ticks between Overmind thoughts; must divide ROLLOUT
THOUGHTS = ROLLOUT // THOUGHT_EVERY
REGION = 16  # tiles per side of one Overmind macro sector (4x4 on 64, 8x8 on 128, 16x16 on 256)
MAX_REGIONS = w.SIZE // REGION
REGIONS = MAX_REGIONS
TOKENS = 1 + REGIONS**2  # max tokens on 256x256 (dynamic per map_size in forward)
CEREBRATE_CELL = 4  # tiles per side of one Cerebrate tactical micro-cell (4x sharper than Overmind)
FINE_REGIONS = w.SIZE // CEREBRATE_CELL
CEREBRATE_WIDTH = 24  # compact ~11k-param tactical conv net per Brood (~33k total across 3 Broods)
CEREBRATE_SCALE = 0.55  # bounded local tactical amplitude inside each Brood's aura
CEREBRATE_SCATTER = 0.25  # local tactical exploration noise inside Cerebrate auras
OVERMIND_DRONE_VOICE = False  # Overmind is pure 5-year macro; Brood Cerebrates are the sole local tactical voice
USE_STARTER_KITS = True  # v24: Overmind designs compact 34-float per-node Starter-Kit DNA
KIT_REVIEW_TICKS = 512  # 64 Overmind thoughts (half-season): review & re-mutate each living node's Starter-Kit
KIT_REVIEW_THOUGHTS = KIT_REVIEW_TICKS // THOUGHT_EVERY
# Compact, zero-dead-dim, 4-way rotation-equivariant Brood Starter-Kit (34 floats total):
#   Worker  (0..12,  13 floats): dir(food, meat, home, crit_opp, rally), load*(food, home),
#                                GATHER(bias, load-0.5, food_here), EAT(bias, energy-0.5), ATTACK(bias)
#   Fighter (13..23, 11 floats): dir(meat, home, crit_opp, rally),
#                                ATTACK(bias, hp-0.5, allies_near, crit_near), EAT(bias, energy-0.5, hp-0.5)
#   Cerebrate field (24..33, 10 floats): 5 Worker spatial channels + 5 Fighter spatial channels
W_KIT_DIM = 13
F_KIT_DIM = 11
W_KIT_RALLY_IDX = 4
F_KIT_RALLY_IDX = W_KIT_DIM + 3
CEREB_W_CHANNELS = (1, 2, 5, 6, w.NEST_CHANNEL)  # food, meat, critter_size, critter_speed, nest
CEREB_F_CHANNELS = (5, 6, w.NEST_CHANNEL, w.COLONY_CHANNEL, w.FIGHTER_CHANNEL)  # c_size, c_spd, nest, colony, fighters
CEREB_KIT_OFFSET = W_KIT_DIM + F_KIT_DIM
CEREB_KIT_DIM = len(CEREB_W_CHANNELS) + len(CEREB_F_CHANNELS)  # 10 floats: 5 Worker + 5 Fighter spatial field weights
KIT_DIM = CEREB_KIT_OFFSET + CEREB_KIT_DIM  # 34 floats total (22 active for Core, 34 for Cerebrates)
KIT_LOGSTD_INIT = -1.1  # std ~0.33 raw, ~0.90 executed after KIT_BOUND * tanh
KIT_LOGSTD_RANGE = (-1.8, 0.0)
KIT_BOUND = 3.0  # smooth tanh bound on executed kit parameters
KIT_HIDDEN = 256  # Overmind per-node kit generator hidden width
DRONE_POLICIES = ("kit", "legacy")  # which drones a checkpoint was trained for: Starter-Kits or per-morph template nets
NODE_KIT_FEAT_DIM = 5 + w.CEREBRATE_BROODS  # is_core, hp_frac, age_frac, log1p_inflow/4, brood_pop/20, role_oh(3)
GRADE_MEM_DIM = 14  # global(5) + regional(4) + local_pulse(2) + worth_now(2) + core_baseline(1)
# Crawling: with every kit the Overmind orders a Cerebrate to a region (or to stay), and its own mind walks there.
PLACE_WIDTH = 64
PLACE_STAY = 3.0  # a newborn Overmind leaves Cerebrates where they hatched
MIND_VIEW = 9  # fine cells (36 tiles) across that a Cerebrate considers
MIND_WIDTH = 16
MIND_HIDDEN = 48
MIND_CHANNELS = (0, 1, 2, 3, 5, 6, w.NEST_CHANNEL, w.FIGHTER_CHANNEL, w.CASUALTY_CHANNEL, w.COMBAT_CHANNEL, w.COLONY_CHANNEL,
                 w.ELEVATION_CHANNEL, w.N_CHANNELS, w.N_CHANNELS + 1, w.N_CHANNELS + 2)  # ...then freshness, rain, storm
MIND_SCALARS = 9  # order (dy, dx, distance, any), hp, age, inflow, own drones, own fighters
MIND_STEPS = ((0, 0), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))  # stay, then clockwise
# Voice: a Cerebrate can tell each of its drones where to go and whether to fight. Drones feel it next to their instincts.
VOICE_VIEW = 13  # fine cells (52 tiles) across, each a place it can call to
VOICE_QUIET = VOICE_VIEW ** 2  # the choice after all places: nowhere in particular
STANCES = ("as it likes", "fight", "hold back")
SPOTS = VOICE_QUIET + 1
ORDERS = len(STANCES) * SPOTS  # an order is stance * SPOTS + spot. VOICE_QUIET itself, nowhere and as it likes, is none at all
DRONE_FACTS = 6  # fighter, cargo, health, energy, where it is (dy, dx)
VOICE_KEY = 16
NO_ORDER = np.array((-1.0, -1.0, 0.0), np.float32)
VOICE_WIDTH = 32
VOICE_MARGIN = 0.01  # biomass that an order must promise to be worth giving
# What a Cerebrate can be rewarded for. The Overmind says how much each is worth to it, from -1 to 1.
# Losses count negative, in the biomass it takes to replace what was hurt. Creep isn't in here: no call changes it.
REWARDS = ("harvest",  # food its drones pick up
           "delivery",  # food its drones bring to any nest
           "vitality",  # health its drones lose
           "integrity",  # health the Cerebrate loses
           "pressure",  # damage its drones deal
           "solidarity")  # health that others of the hive lose nearby
WISH_NOISE = 0.8  # how much recordings vary what the Overmind wants, before tanh
VOICE_HIDDEN = 32
VOICE_PULL = 3.0  # as strong as the strongest instinct in a kit
VOICE_NEAR = 2.0  # tiles from the spot at which a drone has arrived
MIND_TEMPLATE = Path(__file__).with_name("cerebrate_mind.pt")  # what every newborn Cerebrate mind starts from
MOODS = 3
DRONE_CALLS = 1 + 2 * w.STRAINS  # loaded workers, then empty workers and fighters by brood banner
NODE_CALLS = w.CEREBRATE_BROODS  # migration vectors for Cerebrates of Brood I, II, III
CALLS = DRONE_CALLS + NODE_CALLS
LOADED = 0.5  # cargo that makes a worker follow the call for loaded ones
PULL = 3.0  # how strongly empty workers & fighters feel the loudest call, against their own reflexes
LOADED_PULL = 1.0  # gentler Overmind nudge on loaded haulers so homeward instinct beats coastal sinks
MESSAGES = MOODS + 2 * CALLS  # each call points somewhere: dy, dx
HIDDEN = 16  # a drone's whole mind
TEACHER = 64
WIDTH = 256
LAYERS = 2  # distinct transformer layers in the Overmind...
LOOPS = 6  # ...and how many times each thought passes through them (12 effective layers)
HEADS = 8
GEOMETRY = True  # regions know each other by where they lie from one another, not by fixed addresses
PATTERNS = 32  # ways of looking around that each thought can mix
RECALL = 128  # numbers each region carries from one thought to the next
SIZES = {"standard": (WIDTH, RECALL), "large": (384, 192), "xl": (512, 256), "xxl": (640, 320)}
# (spatial_layers, heads, temporal_layers, grad_checkpoint) per size; standard/large/xl stay 100% legacy-identical.
SIZE_SPECS = {
    "standard": (LAYERS, HEADS, 0, False),
    "large": (LAYERS, HEADS, 0, False),
    "xl": (LAYERS, HEADS, 0, False),
    "xxl": (3, 10, 2, True),
}
TEMPORAL_WINDOW = 64  # thoughts of causal KV-cached executive memory (64 * 8 = 512 ticks)
# What the Overmind can lean towards, on top of what it learned from whole games: kinds of eggs (or saving up), kinds of
# fighters, new nests far from the others, and Cerebrates that stay where they are.
LEANS = ("workers", "fighters", "cerebrates", "saving", "small fighters", "medium fighters", "ultralisks", "far nests", "staying")
LEAN_LIMIT = 3.0
KNOWN = w.N_CHANNELS + 1  # the remembered map plus how fresh each memory is
# Things that fill one tile (or a small carcass). Averaged over a region they would fade to nothing, so they are counted.
SINGLES = [2, 3, 4, 5, 6, 7, 8, w.EGG_CHANNEL, w.NEST_CHANNEL, w.FIGHTER_CHANNEL, w.FLESH_CHANNEL,
           *range(w.STRAIN_CHANNEL, w.STRAIN_CHANNEL + w.STRAINS), w.SIGHT_CHANNEL,
           w.CARGO_CHANNEL, w.HURT_CHANNEL, w.CASUALTY_CHANNEL, w.COMBAT_CHANNEL, w.COLONY_CHANNEL,
           *range(w.AGE_CHANNEL, w.N_CHANNELS)]
# Moving entities, rotting meat, feral drones, and battlefield flashes fade out when unseen.
TRANSIENT_SLICES = (slice(2, 9), slice(w.FIGHTER_CHANNEL, w.COMBAT_CHANNEL + 1),
                    slice(w.FERAL_CHANNEL, w.FERAL_CHANNEL + 1))
TRANSIENT_DECAY = 0.98  # per thought (~275-tick half-life)
HORIZONS = (w.YEAR // 4, w.YEAR, EPISODE_TICKS)  # absorbed Seer horizons: 1 season, 1 year, 5 years
# Per brood: approaching old age, incubating, and three causes of death since the last thought.
# Plus free-drone share, reserve, recent deposits, feral share, and active Cerebrates per banner.
DEMOGRAPHICS = 2 * w.STRAINS * 5 + 4 + w.CEREBRATE_BROODS
SITUATION_DIM = 14  # 13 classic ecological scalars + 5-year episode progress clock
SENSES_LATER = 1  # hive-wide senses added after v28, always at the end: how angry humans are
GLOBALS = SITUATION_DIM + 2 * len(HORIZONS) + 2 * w.STRAINS + 2 * w.N_TRAITS + DEMOGRAPHICS + SENSES_LATER
OVERMIND_CHANNELS = KNOWN + 2 + GLOBALS  # remembered map, weather in sight, and hive globals (no self-echo)
CEREBRATE_CHANNELS = KNOWN + 2 + 1  # strictly local 4x4 fine map + local weather + aura mask (no globals, no memory)
CALM = 0.003  # penalty on loud moods, so they never saturate
SCATTER = 0.3  # how much the Overmind varies what it says while learning, to find out what works
VOICE_WEIGHT = 0.15  # strong enough for Overmind moods/calls to actually train Transformer embeddings
FORGETTING = 0.97  # how fast remembered places go stale, per thought

WAIT = w.N_BROODS  # the fourth laying choice: save up, until the next thought
STORE_FULL = 8.5  # with this much saved (enough for any clutch or frontier Cerebrate + pantry)...
LONGEST_FAST = ROLLOUT  # ...and no egg laid for one rollout, waiting isn't an option anymore (prevents WAIT-lock spirals)
JUDGE_AFTER = 800  # ticks until a clutch is judged: time to hatch, plus JUDGE_TICKS
OUTPOST_DEADLINE = JUDGE_AFTER + w.OUTPOST_JUDGE_TICKS  # cap the wait for stalled eggs
BROOD_BATCH = 48  # judged decisions per laying lesson
BROOD_EPOCHS = 3
BROOD_PIECE = 16  # ...taken this many at a time
LEADUP = 32  # thoughts before a decision that its lesson relives, so memory learns what to keep
HASTE = 0.8  # what a season's delay leaves of a payback
MAX_SAVERS = 150  # waits one clutch can answer for
WHAT_ENTROPY, STRAIN_ENTROPY, WHERE_ENTROPY, TRAIT_ENTROPY = 0.04, 0.02, 0.004, 0.004
MORPH_ENTROPY = 0.02  # keeps worker/fighter morph templates explored until one proves superior
WORKER_TEMPLATES = 2  # W-0 (light drone), W-1 (heavy hauler) — fully plastic
FIGHTER_TEMPLATES = 3  # F-0 (zergling), F-1 (bruiser), F-2 (ultralisk) — all 3 fully plastic
N_TEMPLATES = WORKER_TEMPLATES + FIGHTER_TEMPLATES
TEMPLATE_INIT_BIAS = (
    (-1.2, -1.8, -1.2, -1.2),  # W-0: light cheap Drone (~0.23/0.14/0.23/0.23)
    (-1.5, -0.4,  0.5,  0.2),  # W-1: heavy armored Hauler (~0.18/0.40/0.62/0.55)
    (-1.8, -1.2, -1.8,  1.5),  # F-0: fast eagle-eyed Zergling (~0.14/0.23/0.14/0.82)
    ( 0.0,  0.0, -1.0,  0.2),  # F-1: balanced medium Bruiser (~0.50/0.50/0.27/0.55)
    ( 1.4,  1.4,  1.5,  0.2),  # F-2: heavy armor-piercing Ultralisk (~0.80/0.80/0.82/0.55). The third trait of fighters is size
)
CROWD = 100  # forecasts are in hundreds of drones
SEER_YEARS = 3  # how much of every world's past the Seer keeps studying
SEER_STEPS = 16  # its lessons per round
FORESIGHT = 0.25  # say of the hive's future in judging when and what to lay; the payback has 1
SURPRISE = 20.0  # forecast errors are small per thought; scale them to be noticed


class Geometry(nn.Module):
    """Decides, from the whole situation, which way every attention head looks.

    Universal relative-offset smolgen supporting any grid side R <= MAX_REGIONS (e.g. 4x4 on 64x64
    up to 16x16 on 256x256) with identical physical tile-distance semantics for zero-shot transfer.
    """

    def __init__(self, width=WIDTH, heads=HEADS):
        super().__init__()
        self.heads = heads
        self.max_regions = MAX_REGIONS
        span = 2 * MAX_REGIONS - 1
        self._offset_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        # Patterns start as soft spots of all sizes, spread over every direction.
        step = torch.arange(span) - (MAX_REGIONS - 1.0)
        aim, size = torch.rand(PATTERNS, 2) * 2 - 1, torch.linspace(1, MAX_REGIONS / 2, PATTERNS)
        aim = aim * torch.linspace(0, MAX_REGIONS - 1, PATTERNS)[torch.randperm(PATTERNS)][:, None]
        far = (step[None, :, None] - aim[:, :1, None]) ** 2 + (step[None, None] - aim[:, 1:, None]) ** 2
        self.patterns = nn.Parameter(torch.exp(-far / (2 * size[:, None, None] ** 2)).flatten(1))
        self.hive, self.regions = nn.Linear(width, 64), nn.Linear(width, 64)
        self.mix = nn.Linear(64, heads * PATTERNS)
        nn.init.zeros_(self.mix.weight)  # a newborn looks everywhere alike
        nn.init.zeros_(self.mix.bias)

    def _offset_for(self, n_reg: int, device: torch.device) -> torch.Tensor:
        key = (n_reg, device)
        off = self._offset_cache.get(key)
        if off is None:
            span = 2 * self.max_regions - 1
            axis = torch.arange(n_reg, device=device)
            y, x = (t.flatten() for t in torch.meshgrid(axis, axis, indexing="ij"))
            dy = y[None] - y[:, None] + (self.max_regions - 1)
            dx = x[None] - x[:, None] + (self.max_regions - 1)
            off = dy * span + dx
            self._offset_cache[key] = off
        return off

    def forward(self, x):
        n_reg = int(round((x.shape[1] - 1) ** 0.5))
        gist = self.hive(x[:, 0]) + self.regions(x[:, 1:]).amax(1)
        mix = self.mix(F.gelu(gist)).unflatten(1, (self.heads, PATTERNS))
        offset = self._offset_for(n_reg, x.device)
        bias = (mix @ self.patterns)[:, :, offset]
        return F.pad(bias, (1, 0, 1, 0)).flatten(0, 1)  # the hive's own token sees all alike


class TemporalBlock(nn.Module):
    """Pre-norm causal temporal Transformer block with relative distance bias and sliding KV cache."""

    def __init__(self, width, heads, max_window=TEMPORAL_WINDOW):
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width {width} must be divisible by heads {heads}")
        self.heads = heads
        self.head_dim = width // heads
        self.max_window = max_window
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.rel_bias = nn.Parameter(torch.zeros(heads, max_window))
        self.norm2 = nn.LayerNorm(width)
        self.ff1 = nn.Linear(width, width * 2)
        self.ff2 = nn.Linear(width * 2, width)

    def forward(self, x, kv=None, kv_valid=None, reset_mask=None):
        """x: (B, T, W). kv: optional (2, B, H, L_past, D). kv_valid: optional (B, L_past) bool.
        reset_mask: optional (B, T) bool where True marks episode boundary right before step t."""
        b, t, width = x.shape
        heads, dim = self.heads, self.head_dim
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(b, t, 3, heads, dim).permute(2, 0, 3, 1, 4).unbind(0)
        keep = self.max_window - 1
        if kv is not None:
            k_past = kv[0][:, :, -keep:] if keep > 0 else kv[0][:, :, :0]
            v_past = kv[1][:, :, -keep:] if keep > 0 else kv[1][:, :, :0]
            k_all = torch.cat((k_past.to(k.dtype), k), dim=2)
            v_all = torch.cat((v_past.to(v.dtype), v), dim=2)
        else:
            k_all, v_all = k, v
        l_all = k_all.shape[2]
        l_past = l_all - t
        q_pos = torch.arange(l_past, l_all, device=x.device)[:, None]
        k_pos = torch.arange(l_all, device=x.device)[None, :]
        dist = q_pos - k_pos
        valid = (dist >= 0) & (dist < self.max_window)
        attn_bias = self.rel_bias[:, dist.clamp(0, self.max_window - 1)].to(q.dtype)
        has_reset = reset_mask is not None and bool(reset_mask.any())
        has_kv_mask = kv_valid is not None and l_past > 0 and not bool(kv_valid[:, -l_past:].all())
        if has_reset or has_kv_mask:
            q_ep = reset_mask.long().cumsum(dim=1) if has_reset else torch.zeros((b, t), device=x.device, dtype=torch.long)
            k_ep_past = torch.zeros((b, l_past), device=x.device, dtype=torch.long)
            k_ep = torch.cat((k_ep_past, q_ep), dim=1)
            same_ep = q_ep[:, None, :, None] == k_ep[:, None, None, :]
            if kv_valid is not None and l_past > 0:
                kv_p = kv_valid[:, -l_past:]
            else:
                kv_p = torch.ones((b, l_past), device=x.device, dtype=torch.bool)
            k_v = torch.cat((kv_p, torch.ones((b, t), device=x.device, dtype=torch.bool)), dim=1)
            valid_4d = valid[None, None] & same_ep & k_v[:, None, None, :]
            attn_bias = attn_bias[None].expand(b, -1, -1, -1).masked_fill(~valid_4d, float("-inf"))
            final_valid = (k_ep == q_ep[:, -1:]) & k_v
            new_kv_valid = final_valid[:, -keep:] if keep > 0 else final_valid[:, :0]
        else:
            attn_bias = attn_bias.masked_fill(~valid[None], float("-inf"))
            new_kv_valid = torch.ones((b, min(keep, l_all)), device=x.device, dtype=torch.bool)
        y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_bias)
        x = x + self.out_proj(y.transpose(1, 2).reshape(b, t, width))
        x = x + self.ff2(F.gelu(self.ff1(self.norm2(x))))
        if keep > 0:
            k_cache, v_cache = k_all[:, :, -keep:], v_all[:, :, -keep:]
        else:
            k_cache, v_cache = k_all[:, :, :0], v_all[:, :, :0]
        return x, torch.stack((k_cache, v_cache), dim=0), new_kv_valid


class TemporalMemory(nn.Module):
    """KV-cached causal Temporal Transformer over the Hive's executive thought stream."""

    def __init__(self, width, heads, layers, max_window=TEMPORAL_WINDOW):
        super().__init__()
        self.layers = nn.ModuleList([TemporalBlock(width, heads, max_window) for _ in range(layers)])
        self.norm_out = nn.LayerNorm(width)
        self.to_whole = nn.Linear(width, width)
        self.to_region = nn.Linear(width, width)
        nn.init.orthogonal_(self.to_whole.weight, 0.02)
        nn.init.zeros_(self.to_whole.bias)
        nn.init.orthogonal_(self.to_region.weight, 0.02)
        nn.init.zeros_(self.to_region.bias)

    def forward(self, seq, kv_cache=None, kv_valid=None, reset_mask=None):
        """seq: (B, T, W). kv_cache: optional (L, 2, B, H, L_past, D)."""
        h = seq
        new_kvs = []
        new_valid = None
        for idx, layer in enumerate(self.layers):
            layer_kv = None if kv_cache is None else kv_cache[idx]
            h, next_kv, new_valid = layer(h, layer_kv, kv_valid=kv_valid, reset_mask=reset_mask)
            new_kvs.append(next_kv)
        out = self.norm_out(h)
        return self.to_whole(out), self.to_region(out), torch.stack(new_kvs, dim=0), new_valid


def far_from_nests(nests):
    """How far each region is from the nearest nest, from 0 to 1 (4 regions or more). nests: (N, R*R)."""
    side = math.isqrt(nests.shape[1])
    axis = torch.arange(side, device=nests.device, dtype=torch.float32)
    spots = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).view(-1, 2)
    away = (spots[:, None] - spots[None]).norm(dim=-1)
    nearest = (away[None] + 1e3 * (nests[:, None] <= 0)).amin(-1)
    return torch.where(nearest < 1e3, nearest.clamp(max=4.0) / 4.0, 0.0)


def add_leans(laying, lean, nests):
    """Tilt egg choices. laying: what Overmind.forward returns. lean: (N, LEANS)."""
    what, where, *rest = laying
    where = where.clone()
    where[:, w.OUTPOST] = where[:, w.OUTPOST] + lean[:, 7:8] * far_from_nests(nests).to(where.dtype)
    rest[5] = rest[5] + lean[:, 4:7]
    return (what + lean[:, :4], where, *rest)


class LoopedThinker(nn.Module):
    """A small transformer block applied over and over: longer thinking, no extra weights.

    Loops tend to blow up or forget what they were asked. So instead of a running sum, every
    pass starts from an attention-weighted mix of the original input and what each earlier
    pass contributed (block-wise Attention Residuals, arXiv 2603.15031). The weights sum to
    one, and the input is always on the menu.

    The paper also mixes before every attention and MLP inside a block. This does so only between passes.

    The first token stands for the hive as a whole. Before every pass, whatever all regions
    have in common is taken out of them. Otherwise the shared part grows until the differences
    between regions, which are all that placing and speaking can use, drown in it.
    """

    def __init__(self, width=WIDTH, layers=LAYERS, heads=HEADS, grad_checkpoint=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.block = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, width * 2, dropout=0.0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(layers)
        ])
        self.key = nn.LayerNorm(width, elementwise_affine=False)
        self.queries = nn.Parameter(torch.zeros(LOOPS + 1, width))  # zero: start as a plain average
        if GEOMETRY:
            self.geometry = Geometry(width, heads)

    @staticmethod
    def settle(x):
        hive, regions = x[:, :1], x[:, 1:]
        shared = regions.mean(1, keepdim=True)
        return torch.cat((hive, regions - shared), 1)

    def gather(self, step, past, keys):
        if len(past) == 1:
            return past[0]
        q = self.queries[step] / self.queries.size(1)**0.5
        weights = torch.stack([k @ q for k in keys], dim=0).softmax(0)
        out = weights[0].unsqueeze(-1) * past[0]
        for i in range(1, len(past)):
            out = out + weights[i].unsqueeze(-1) * past[i]
        return out

    def _run_block(self, h, look):
        for layer in self.block:
            h = layer(h, src_mask=look)
        return h

    def forward(self, x):
        past, keys = [x], [self.key(x)]
        look = self.geometry(x).to(x.dtype) if GEOMETRY else None
        for step in range(LOOPS):
            start = h = self.settle(self.gather(step, past, keys))
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(self._run_block, h, look, use_reentrant=False)
            else:
                h = self._run_block(h, look)
            past.append(h - start)
            keys.append(self.key(past[-1]))
        return self.settle(self.gather(LOOPS, past, keys))


class Overmind(nn.Module):
    """Looks at everything the hive remembers, recalls what it was thinking, then decides.

    Translation-invariant across variable curriculum map sizes (64x64 through 256x256), with
    absorbed multi-horizon Seer forecast heads and centralized spatial biomass credit heads.
    """

    def __init__(self, size="standard"):
        super().__init__()
        width, recall_size = SIZES[size]
        spatial_layers, heads, temporal_layers, grad_ckpt = SIZE_SPECS[size]
        self._kernel_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.embed = nn.Linear(OVERMIND_CHANNELS - GLOBALS + (0 if GEOMETRY else 2), width)
        self.embed_hive = nn.Linear(GLOBALS, width)
        if not GEOMETRY:
            self.place = nn.Parameter(torch.randn(MAX_REGIONS**2, width) * 0.02)
        self.recall = nn.GRU(width, recall_size)
        self.recollect = nn.Linear(recall_size, width)
        self.think = LoopedThinker(width, layers=spatial_layers, heads=heads, grad_checkpoint=grad_ckpt)
        self.temporal = TemporalMemory(width, heads, temporal_layers) if temporal_layers > 0 else None
        self.norm_hive, self.norm_region = nn.LayerNorm(width), nn.LayerNorm(width)
        self.speak = nn.Linear(width, MOODS)
        # Each region can attract or repel drones elsewhere.
        self.appeal = nn.Linear(width, 3, bias=False)
        self.split = nn.Linear(width, 2 * w.STRAINS, bias=False)
        self.micro_base = nn.Linear(width, 3 * 2, bias=False)
        self.micro_split = nn.Linear(width, 2 * w.STRAINS * 2, bias=False)
        # Dedicated Overmind migration calls for nomadic Cerebrates (base + zero-mean per Brood I..III).
        self.node_appeal = nn.Linear(width, 1, bias=False)
        self.node_split = nn.Linear(width, w.CEREBRATE_BROODS, bias=False)
        self.node_micro = nn.Linear(width, (1 + w.CEREBRATE_BROODS) * 2, bias=False)

        self.what = nn.Linear(width, w.N_BROODS + 1)
        self.strain = nn.Linear(width, w.CEREBRATE_BROODS)  # which Brood Banner (I..III) a new Cerebrate leads
        self.where = nn.Linear(width, w.N_BROODS)
        # Centralized 5-year acquisition value head, spatial regional credit head, and absorbed Seer forecast head.
        self.worth = nn.Linear(width, 1)
        self.region_worth = nn.Linear(width, 1)
        self.forecast_head = nn.Linear(width, len(HORIZONS))
        # Individual Overmind action-conditioned counterfactual critics (COMA-style, shared world representation).
        self.critic_global_proj = nn.Linear(width, CRITIC_CTX)
        self.critic_spatial_proj = nn.Linear(width, CRITIC_CTX)
        self.drone_q_net = nn.Sequential(
            nn.Linear(2 * CRITIC_CTX + w.N_STATS + MESSAGES, CRITIC_HIDDEN),
            nn.SiLU(),
            nn.Linear(CRITIC_HIDDEN, CRITIC_HIDDEN),
            nn.SiLU(),
        )
        self.drone_q_act = nn.Linear(CRITIC_HIDDEN, w.N_ACTIONS)
        self.drone_q_sig = nn.Linear(CRITIC_HIDDEN, w.N_SIGNALS)
        self.cereb_move_q_net = nn.Sequential(
            nn.Linear(2 * CRITIC_CTX + CEREB_STATE_DIM + 2, CRITIC_HIDDEN),
            nn.SiLU(),
            nn.Linear(CRITIC_HIDDEN, CRITIC_HIDDEN),
            nn.SiLU(),
            nn.Linear(CRITIC_HIDDEN, 1),
        )
        self.cereb_tac_q_net = nn.Sequential(
            nn.Linear(2 * CRITIC_CTX + KNOWN + 2 + 1 + MESSAGES, CRITIC_HIDDEN),
            nn.SiLU(),
            nn.Linear(CRITIC_HIDDEN, CRITIC_HIDDEN),
            nn.SiLU(),
            nn.Linear(CRITIC_HIDDEN, 1),
        )
        self._last_kv_valid = None
        # Multi-caste morph selector + per-template bio-engineering heads:
        self.morph_w = nn.Linear(width, WORKER_TEMPLATES)
        self.morph_f = nn.Linear(width, FIGHTER_TEMPLATES)
        self.traits_mu = nn.Linear(width, N_TEMPLATES * w.N_TRAITS)
        self.traits_logstd = nn.Parameter(torch.full((N_TEMPLATES, w.N_TRAITS), -0.45))
        # v23 Overmind Brood Starter-Kit generator: outputs custom per-node DNA (Worker + Fighter + Cerebrate field)
        # conditioned on global thought, local spatial token, node state, Grade Memory, and previous kit.
        kit_in_dim = 2 * width + NODE_KIT_FEAT_DIM + GRADE_MEM_DIM + KIT_DIM
        self.kit_head = nn.Sequential(
            nn.Linear(kit_in_dim, KIT_HIDDEN),
            nn.LayerNorm(KIT_HIDDEN),
            nn.SiLU(),
            nn.Linear(KIT_HIDDEN, KIT_HIDDEN),
            nn.LayerNorm(KIT_HIDDEN),
            nn.SiLU(),
            nn.Linear(KIT_HIDDEN, KIT_DIM),
        )
        self.kit_logstd = nn.Parameter(torch.full((KIT_DIM,), KIT_LOGSTD_INIT))
        # The usual kit of the Core and of Cerebrates, before tanh, which the net above adapts to each situation. The
        # Overmind finds it by trying kits in copied games (instincts.py).
        self.register_buffer("kit_usual", torch.zeros((2, KIT_DIM)))
        # What it leans towards in which situation, also found in copied games.
        self.register_buffer("lean_weight", torch.zeros((len(LEANS), width)))
        self.register_buffer("lean_bias", torch.zeros(len(LEANS)))
        self.wish_head = nn.Sequential(nn.Linear(kit_in_dim - KIT_DIM, KIT_HIDDEN), nn.SiLU(), nn.Linear(KIT_HIDDEN, len(REWARDS)))
        nn.init.zeros_(self.wish_head[-1].weight)
        nn.init.zeros_(self.wish_head[-1].bias)
        self.place_query = nn.Sequential(nn.Linear(kit_in_dim - KIT_DIM, KIT_HIDDEN), nn.SiLU(), nn.Linear(KIT_HIDDEN, PLACE_WIDTH))
        self.place_key = nn.Linear(width, PLACE_WIDTH)
        self.place_stay = nn.Parameter(torch.tensor(PLACE_STAY))
        nn.init.zeros_(self.place_query[-1].weight)
        nn.init.zeros_(self.place_query[-1].bias)
        # A newborn Overmind has no preferences: it must earn its influence.
        nn.init.zeros_(self.kit_head[-1].weight)
        nn.init.zeros_(self.kit_head[-1].bias)
        nn.init.zeros_(self.appeal.weight)
        nn.init.zeros_(self.split.weight)
        nn.init.zeros_(self.micro_base.weight)
        nn.init.zeros_(self.micro_split.weight)
        nn.init.zeros_(self.node_appeal.weight)
        nn.init.zeros_(self.node_split.weight)
        nn.init.zeros_(self.node_micro.weight)
        nn.init.orthogonal_(self.speak.weight, 0.1)
        nn.init.zeros_(self.speak.bias)
        for head in (self.what, self.strain, self.where, self.worth, self.region_worth,
                     self.forecast_head, self.morph_w, self.morph_f,
                     self.drone_q_act, self.drone_q_sig, self.cereb_move_q_net[-1], self.cereb_tac_q_net[-1]):
            nn.init.orthogonal_(head.weight, 0.01)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            self.forecast_head.bias.zero_()
        nn.init.orthogonal_(self.traits_mu.weight, 0.01)
        with torch.no_grad():
            self.traits_mu.bias.copy_(torch.tensor(TEMPLATE_INIT_BIAS, dtype=self.traits_mu.bias.dtype).flatten())

    def _bearing_kernels(self, n_reg: int, device: torch.device, dtype: torch.dtype):
        """Physical-distance-invariant attraction kernels for any grid side `n_reg`."""
        key = (n_reg, device, dtype)
        cached = self._kernel_cache.get(key)
        if cached is None:
            # Keep physical spacing per region constant (2 / (MAX_REGIONS - 1)) across all map sizes.
            step = 2.0 / max(1, MAX_REGIONS - 1)
            axis = (torch.arange(n_reg, device=device, dtype=torch.float32) - (n_reg - 1) * 0.5) * step
            coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).view(-1, 2)
            offset = coords.view(1, -1, 2) - coords.view(-1, 1, 2)
            distance = offset.norm(dim=-1, keepdim=True)
            decay = torch.exp(-distance / 0.55)
            raw_kernel = offset / distance.clamp_min(1e-6) * decay
            kernel = raw_kernel / raw_kernel.abs().sum(dim=1, keepdim=True).clamp_min(1e-6)
            bearing = kernel.transpose(1, 2).reshape(-1, n_reg * n_reg).to(dtype)
            nest_bearing = raw_kernel.transpose(1, 2).reshape(-1, n_reg * n_reg).to(dtype)
            nest_decay = decay[:, :, 0].to(dtype)
            cached = (bearing, nest_bearing, nest_decay)
            self._kernel_cache[key] = cached
        return cached

    def drone_q(self, ctx_g, ctx_s, th_idx, pos, stats, msg):
        """Action-conditioned Overmind Q-critic for individual drones: returns (q_act, q_sig)."""
        loc = mood_at(ctx_s, th_idx, pos, cell=REGION)
        glob = ctx_g[th_idx]
        x = torch.cat((glob, loc, stats, msg), dim=-1)
        h = self.drone_q_net(x)
        return self.drone_q_act(h), self.drone_q_sig(h)

    def drone_individual_credit(self, ctx_g, ctx_s, th_idx, pos, stats, msg, act_probs, sig_probs, action, signal):
        """Exact counterfactual COMA individual credit for each drone against its policy alternatives."""
        q_act, q_sig = self.drone_q(ctx_g, ctx_s, th_idx, pos, stats, msg)
        v_act = (act_probs.detach() * q_act).sum(dim=-1)
        v_sig = (sig_probs.detach() * q_sig).sum(dim=-1)
        q_taken_act = q_act.gather(1, action[:, None])[:, 0]
        q_taken_sig = q_sig.gather(1, signal[:, None])[:, 0]
        return q_taken_act, q_taken_sig, (q_taken_act - v_act), (q_taken_sig - v_sig)

    def cereb_move_q(self, ctx_g, ctx_s, th_idx, pos, c_feat, cmd):
        """Action-conditioned Overmind Q-critic for an individual Cerebrate's migration decision."""
        loc = mood_at(ctx_s, th_idx, pos, cell=REGION)
        glob = ctx_g[th_idx]
        x = torch.cat((glob, loc, c_feat, cmd), dim=-1)
        return self.cereb_move_q_net(x)[..., 0]

    def cereb_tac_q(self, ctx_g, ctx_s, th_idx, pos, fine_obs, aura_val, c_voice):
        """Action-conditioned Overmind Q-critic for a Cerebrate's fine tactical voice command."""
        loc = mood_at(ctx_s, th_idx, pos, cell=REGION)
        glob = ctx_g[th_idx]
        x = torch.cat((glob, loc, fine_obs, aura_val, c_voice), dim=-1)
        return self.cereb_tac_q_net(x)[..., 0]

    def generate_kit(self, whole, region_tok, node_feat, grade_mem, prev_kit):
        """Generate Gaussian (mu, std) over a node's KIT_DIM-float Brood Starter-Kit DNA."""
        x = torch.cat((whole, region_tok, node_feat, grade_mem, prev_kit), dim=-1)
        mu = self.kit_head(x) + self.kit_usual[(node_feat[..., 0] < 0.5).long()]
        std = self.kit_logstd.clamp(*KIT_LOGSTD_RANGE).exp()
        return mu, std

    def leans(self, whole):
        """What to lean towards, given the Overmind's thoughts (N, width)."""
        return F.linear(whole.detach().float(), self.lean_weight, self.lean_bias).clamp(-LEAN_LIMIT, LEAN_LIMIT)

    def wishes(self, whole, region_tok, node_feat, grade_mem):
        """How much each reward should be worth to a Cerebrate, before tanh. Nothing at birth."""
        return self.wish_head(torch.cat((whole, region_tok, node_feat, grade_mem), -1))

    def place_logp(self, whole, regions, node_feat, grade_mem, here, passable, urge=0.0):
        """Where to send each Cerebrate: log-probabilities over all regions. Its own region means stay.

        whole: (N, W). regions: (N, R*R, W). here: (N,) own region. passable: (N, R*R) places it could settle.
        urge: extra will to stay, while that is tried in copied games.
        """
        rows = torch.arange(len(here), device=here.device)
        query = self.place_query(torch.cat((whole, regions[rows, here], node_feat, grade_mem), -1))
        logits = (query[:, None] * self.place_key(regions)).sum(-1) / PLACE_WIDTH ** 0.5
        own = F.one_hot(here, regions.shape[1]).bool()
        logits = logits.float() + (self.place_stay + self.leans(whole)[:, 8:9] + urge) * own
        return logits.masked_fill(~(passable | own), -1e9).log_softmax(-1)

    def forward(self, views, recall, last=False, *, kv_cache=None, kv_valid=None, reset_mask=None, return_kv=False):
        """views: (time, batch, channels, R, R). recall: (batch, 1 + R*R, memory width).
        reset_mask: optional (time, batch) bool marking episode resets right before thought t.

        Returns raw messages, laying=(what, where, worth, strain, trait_mu, trait_std, morph_w,
        morph_f, region_worth, forecast, ctx_g, ctx_s), and updated recall (+ optional KV cache).
        """
        time, batch = views.shape[:2]
        n_reg = views.shape[-1]
        n_cells = n_reg * n_reg
        n_tokens = 1 + n_cells
        seen = views.flatten(3).transpose(2, 3)
        near, hive = seen.split((KNOWN + 2, GLOBALS), -1)
        if GEOMETRY:
            x = self.embed(near)
        else:
            axis = torch.linspace(-1, 1, n_reg, device=views.device, dtype=views.dtype)
            coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).view(-1, 2)
            x = self.embed(torch.cat((near, coords.expand(time, batch, -1, -1)), -1)) + self.place[:n_cells]
        x = torch.cat((self.embed_hive(hive[:, :, :1]), x), 2)
        h_rec = recall.reshape(1, -1, self.recall.hidden_size).contiguous()
        has_reset = reset_mask is not None and bool(reset_mask.any())
        if has_reset:
            mem_steps = []
            for ti in range(time):
                if bool(reset_mask[ti].any()):
                    keep_b = (~reset_mask[ti]).view(1, batch, 1, 1).to(h_rec.dtype)
                    h_rec = (h_rec.view(1, batch, n_tokens, -1) * keep_b).reshape(1, -1, self.recall.hidden_size)
                m_step, h_rec = self.recall(x[ti:ti + 1].flatten(1, 2), h_rec)
                mem_steps.append(m_step)
            memory = torch.cat(mem_steps, dim=0).view(time, batch, n_tokens, self.recall.hidden_size)
            recall = h_rec
        else:
            memory, recall = self.recall(x.flatten(1, 2), h_rec)
            memory = memory.view(time, batch, n_tokens, self.recall.hidden_size)
        if last:
            x, memory = x[-1:], memory[-1:]
        near_use = near[-1:] if last else near
        n_t = 1 if last else time
        inp = (x + self.recollect(memory)).flatten(0, 1)
        thought = self.think(inp)
        # Preserve direct normalized globals+GRU residual into `whole` so laying & critics never go blind.
        whole = (self.norm_hive(thought[:, 0]) + F.layer_norm(inp[:, 0], (inp.shape[-1],))) * 0.70710678
        thought = self.norm_region(thought[:, 1:])
        new_kv = None
        new_kv_valid = None
        if self.temporal is not None:
            whole_seq = whole.view(n_t, batch, -1).transpose(0, 1)
            rm_bt = None if not has_reset else (reset_mask[-1:] if last else reset_mask).transpose(0, 1)
            dw, dr, new_kv, new_kv_valid = self.temporal(whole_seq, kv_cache=kv_cache, kv_valid=kv_valid, reset_mask=rm_bt)
            whole = whole + dw.transpose(0, 1).reshape(n_t * batch, -1)
            thought = thought + dr.transpose(0, 1).reshape(n_t * batch, 1, -1)
        self._last_kv_valid = new_kv_valid

        bearing, nest_bearing, nest_decay = self._bearing_kernels(n_reg, thought.device, thought.dtype)

        # Only explored/frontier passable land can attract or repel.
        n_frames = thought.shape[0]
        near_flat = near_use.reshape(n_frames, n_cells, -1)
        ch0 = near_flat[..., 0:1]
        fresh = near_flat[..., w.N_CHANNELS:w.N_CHANNELS + 1]
        nest = near_flat[..., w.NEST_CHANNEL:w.NEST_CHANNEL + 1]
        has_nest = (nest > 0).to(thought.dtype)
        pass_f = ((ch0 < 0.45) & ((fresh > 0.005) | (nest > 0))).to(thought.dtype)
        pass_n = pass_f.sum(1, keepdim=True).clamp_min(1.0)

        # Confirmed-ocean edge clamp: never push any call straight into a mapped-ocean neighbor or map edge.
        sea2d = ch0[:, :, 0].view(n_frames, n_reg, n_reg) >= 0.35
        sea_pad = F.pad(sea2d.float(), (1, 1, 1, 1), value=1.0).bool()
        sea_n = sea_pad[:, :-2, 1:-1].reshape(n_frames, 1, n_cells)
        sea_s = sea_pad[:, 2:, 1:-1].reshape(n_frames, 1, n_cells)
        sea_w = sea_pad[:, 1:-1, :-2].reshape(n_frames, 1, n_cells)
        sea_e = sea_pad[:, 1:-1, 2:].reshape(n_frames, 1, n_cells)

        def _clamp_sea(vec):
            dy, dx = vec[..., 0], vec[..., 1]
            dy = torch.where(sea_n, dy.clamp_min(0.0), dy)
            dy = torch.where(sea_s, dy.clamp_max(0.0), dy)
            dx = torch.where(sea_w, dx.clamp_min(0.0), dx)
            dx = torch.where(sea_e, dx.clamp_max(0.0), dx)
            return torch.stack((dy, dx), -1)

        loaded, empty_a, fight_a = self.appeal(thought).split(1, -1)
        mb_load, mb_w, mb_f = self.micro_base(thought).unflatten(-1, (3, 2)).unbind(2)

        nest_w = (torch.tanh(loaded) * has_nest).transpose(1, 2)
        nest_num = F.linear(nest_w, nest_bearing).unflatten(2, (-1, 2))
        nest_den = F.linear(has_nest.transpose(1, 2), nest_decay).clamp_min(1e-4).unsqueeze(-1)
        loaded_call = nest_num / nest_den + 0.25 * torch.tanh(mb_load)[:, None]

        base_ef_score = torch.cat((empty_a, fight_a), -1)
        base_ef_score = ((base_ef_score - (base_ef_score * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        base_ef = F.linear(base_ef_score, bearing).unflatten(2, (-1, 2)) + torch.stack((mb_w, mb_f), 1)

        split = self.split(thought).unflatten(-1, (2, w.STRAINS))
        split = (split - split.mean(-1, keepdim=True)).flatten(-2)
        split = ((split - (split * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        split_calls = F.linear(split, bearing).unflatten(2, (-1, 2))
        ms = self.micro_split(thought).unflatten(-1, (2, w.STRAINS, 2))
        ms = (ms - ms.mean(3, keepdim=True)).flatten(2, 3).transpose(1, 2)
        calls = torch.cat((loaded_call, base_ef.repeat_interleave(w.STRAINS, 1) + split_calls + ms), 1)

        n_base = self.node_appeal(thought)
        n_base = ((n_base - (n_base * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        nm = self.node_micro(thought).unflatten(-1, (1 + w.CEREBRATE_BROODS, 2))
        n_base_call = F.linear(n_base, bearing).unflatten(2, (-1, 2)) + nm[:, :, :1].transpose(1, 2)
        ns = self.node_split(thought)
        ns = ns - ns.mean(-1, keepdim=True)
        ns = ((ns - (ns * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        ns_calls = F.linear(ns, bearing).unflatten(2, (-1, 2))
        nm_split = (nm[:, :, 1:] - nm[:, :, 1:].mean(2, keepdim=True)).transpose(1, 2)
        n_calls = n_base_call.expand(-1, w.CEREBRATE_BROODS, -1, -1) + ns_calls + nm_split
        calls = _clamp_sea(torch.cat((calls, n_calls), 1))

        mood = self.speak(thought)
        raw = torch.cat((mood - mood.mean(1, keepdim=True), calls.transpose(1, 2).flatten(2)), -1)
        raw = raw.transpose(1, 2).unflatten(2, (n_reg, n_reg))

        # Spatial regional value decomposition + global 5-year acquisition value + absorbed multi-horizon Seer forecasts
        # + shared detached Overmind world representation for individual actor Q-critics.
        reg_worth = self.region_worth(thought)[..., 0].view(n_frames, n_reg, n_reg)
        worth = self.worth(whole)[:, 0] + reg_worth.sum(dim=(1, 2))
        forecast = self.forecast_head(whole)
        ctx_g = self.critic_global_proj(whole.detach())
        ctx_s = self.critic_spatial_proj(thought.detach()).transpose(1, 2).unflatten(2, (n_reg, n_reg))

        trait_mu = self.traits_mu(whole[:, None] + thought).unflatten(-1, (N_TEMPLATES, w.N_TRAITS))
        trait_std = self.traits_logstd.clamp(-2.0, 0.25).exp()
        laying = (self.what(whole), self.where(thought).transpose(1, 2), worth,
                  self.strain(whole), trait_mu, trait_std, self.morph_w(whole), self.morph_f(whole),
                  reg_worth, forecast, ctx_g, ctx_s, whole, thought)
        laying = add_leans(laying, self.leans(whole), nest[..., 0])
        recall_out = recall.view(batch, n_tokens, self.recall.hidden_size)
        if return_kv:
            return raw, laying, recall_out, new_kv
        return raw, laying, recall_out


def laying_logp(laying, options, may_wait):
    """Log-probabilities of what to lay, and of where given each kind, over legal choices only."""
    what, where = laying[:2]
    legal = torch.cat((options.any(2), may_wait[:, None]), 1)
    what = F.log_softmax(what.masked_fill(~legal, -1e9), 1)
    where = F.log_softmax(where.masked_fill(~options, -1e9), 2)
    return what, where


def call_for(stats):
    """Which of the calls each drone answers to."""
    strain, fighter = stats[:, w.STRAIN].long(), stats[:, w.KIND] > 0.5
    return torch.where(fighter, 1 + w.STRAINS + strain, torch.where(stats[:, w.LOAD] >= LOADED, 0, 1 + strain))


class BroodCerebrate(nn.Module):
    """Single Brood's independent local tactical sub-brain (~11k params, memoryless, blind outside its aura).

    Strictly zero-initialized output head so freshly cold-started Broods start silent and wake up
    cleanly under the Overmind's 5-year-value-shaped COMA credit.
    """

    def __init__(self, width: int = CEREBRATE_WIDTH):
        super().__init__()
        self.conv1 = nn.Conv2d(CEREBRATE_CHANNELS, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.head = nn.Conv2d(width, MESSAGES, 1)
        self.reset_head_silent()

    def reset_head_silent(self):
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, fine_obs, aura_b):
        mask = (aura_b > 0).to(fine_obs.dtype)
        x = torch.cat((fine_obs * mask, aura_b), 1)
        h = F.silu(self.conv1(x)) * mask
        h = F.silu(self.conv2(h)) * mask
        return self.head(h) * aura_b


class Cerebrate(nn.Module):
    """Bank of independent Brood Cerebrate sub-brains (one separate net per Brood I, II, III).

    Each Brood reads only tiles inside its own aura and outputs its own local tactical voice.
    The Overmind chooses which Brood (`strain`) to deploy where, enabling true specialization.
    """

    def __init__(self, width: int = CEREBRATE_WIDTH):
        super().__init__()
        self.broods = nn.ModuleList([BroodCerebrate(width) for _ in range(w.CEREBRATE_BROODS)])

    def cold_start(self):
        for b_net in self.broods:
            for layer in (b_net.conv1, b_net.conv2):
                layer.reset_parameters()
            b_net.reset_head_silent()

    def forward(self, fine_obs, brood_aura, macro_raw=None):
        if brood_aura.shape[1] == 1:
            # Backward-compatible single-channel aura routes through Brood 0.
            return self.broods[0](fine_obs, brood_aura)
        out = None
        for b_idx, b_net in enumerate(self.broods):
            a_b = brood_aura[:, b_idx:b_idx + 1]
            if bool((a_b > 0).any()):
                part = b_net(fine_obs, a_b)
                out = part if out is None else (out + part)
        if out is None:
            return fine_obs.new_zeros((fine_obs.shape[0], MESSAGES, fine_obs.shape[2], fine_obs.shape[3]))
        denom = brood_aura.sum(dim=1, keepdim=True).clamp_min(1.0).to(out.dtype)
        return out / denom


class CerebrateMind(nn.Module):
    """One brood's own mind: it sees the land around the Cerebrate and its order, and decides to stay or crawl."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(len(MIND_CHANNELS), MIND_WIDTH, 3)
        self.conv2 = nn.Conv2d(MIND_WIDTH, MIND_WIDTH, 3, stride=2)
        side = (MIND_VIEW - 2 - 3) // 2 + 1
        self.body = nn.Linear(MIND_WIDTH * side * side + MIND_SCALARS, MIND_HIDDEN)
        self.step = nn.Linear(MIND_HIDDEN, len(MIND_STEPS))
        self.worth = nn.Linear(MIND_HIDDEN, 1)
        nn.init.zeros_(self.step.weight)
        nn.init.zeros_(self.worth.weight)
        with torch.no_grad():
            self.step.bias.zero_()
            self.step.bias[0] = 1.0  # knows nothing yet, so it stays

    def forward(self, land, body):
        h = F.silu(self.conv2(F.silu(self.conv1(land)))).flatten(1)
        h = F.silu(self.body(torch.cat((h, body), 1)))
        return self.step(h).log_softmax(-1), self.worth(h)[:, 0]


class CerebrateVoice(nn.Module):
    """One brood's own voice: it gives orders to single drones.

    From the land around, its own state and that of the drone it foresees what each order would change for each
    reward, compared with saying nothing. How much it wants those rewards is up to the Overmind, so the same
    knowledge can make a farmer or a guard.
    """

    def __init__(self):
        super().__init__()
        wide = VOICE_WIDTH
        self.conv1 = nn.Conv2d(len(MIND_CHANNELS) + 1, wide, 3, padding=1)
        self.conv2 = nn.Conv2d(wide, wide, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(wide, wide, 3, padding=1)
        self.body = nn.Linear(MIND_SCALARS + KIT_DIM, VOICE_HIDDEN)
        self.mix = nn.Linear(VOICE_HIDDEN + wide, wide)
        self.key = nn.Conv2d(wide, VOICE_KEY, 1)  # what a spot is like
        self.way = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, VOICE_KEY))  # ...and how it lies from the drone
        self.nowhere = nn.Parameter(torch.randn(VOICE_KEY) * 0.5)
        self.query = nn.Sequential(nn.Linear(DRONE_FACTS + 2 * wide + VOICE_HIDDEN, 64), nn.SiLU(),
                                   nn.Linear(64, len(REWARDS) * len(STANCES) * VOICE_KEY))
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)
        axis = (torch.arange(VOICE_VIEW) - VOICE_VIEW // 2) / (VOICE_VIEW // 2)
        self.register_buffer("far", torch.hypot(axis[:, None], axis[None, :])[None, None], persistent=False)
        span = torch.arange(1 - VOICE_VIEW, VOICE_VIEW) / (VOICE_VIEW // 2)
        dy, dx = (x.flatten() for x in torch.meshgrid(span, span, indexing="ij"))
        self.register_buffer("offsets", torch.stack((dy, dx, torch.hypot(dy, dx)), 1), persistent=False)

    def look(self, land, body, node, cell, facts):
        """Keys of all spots (N, places, K) and what is asked of them for each drone (D, rewards, stances, K)."""
        h = F.silu(self.conv1(torch.cat((land, self.far.expand(len(land), -1, -1, -1)), 1)))
        h = h + F.silu(self.conv2(h))
        inner = torch.cat((F.silu(self.body(body)), h.mean((2, 3))), 1)
        h = h + F.silu(self.conv3(h) + self.mix(inner)[:, :, None, None])
        there = h.flatten(2)[node, :, cell]
        asked = self.query(torch.cat((facts, there, inner[node]), 1)).unflatten(1, (len(REWARDS), len(STANCES), VOICE_KEY))
        return self.key(h).flatten(2).transpose(1, 2), asked / VOICE_KEY ** 0.5

    @staticmethod
    def offset(cell, spot):
        """Index of the way from a cell to a spot."""
        side = 2 * VOICE_VIEW - 1
        dy = torch.div(spot, VOICE_VIEW, rounding_mode="floor") - torch.div(cell, VOICE_VIEW, rounding_mode="floor") + VOICE_VIEW - 1
        return dy * side + spot % VOICE_VIEW - cell % VOICE_VIEW + VOICE_VIEW - 1

    def forward(self, land, body, node, cell, facts):
        """Expected change (D, rewards, orders), in units of Brain.voice_scale. Saying nothing changes nothing."""
        keys, asked = self.look(land, body, node, cell, facts)
        spots = torch.arange(VOICE_QUIET, device=cell.device)
        near = keys[node] + self.way(self.offsets)[self.offset(cell[:, None], spots[None])]
        near = torch.cat((near, self.nowhere.expand(len(node), 1, -1)), 1)
        change = torch.einsum("drsk,dpk->drsp", asked, near).flatten(2)
        return change.index_fill(2, torch.tensor([VOICE_QUIET], device=cell.device), 0.0)

    def foresee(self, land, body, node, cell, facts, order):
        """The same for one order per drone (D, rewards)."""
        keys, asked = self.look(land, body, node, cell, facts)
        stance, spot = torch.div(order, SPOTS, rounding_mode="floor"), order % SPOTS
        rows, somewhere = torch.arange(len(node), device=node.device), (spot != VOICE_QUIET)[:, None]
        at = spot.clamp(max=VOICE_QUIET - 1)
        key = torch.where(somewhere, keys[node, at] + self.way(self.offsets)[self.offset(cell, at)], self.nowhere)
        return (asked[rows, :, stance] * key[:, None]).sum(2) * (order != VOICE_QUIET)[:, None]


def sensible_orders(land, node):
    """Orders (D, orders) that don't lead into water or walls."""
    return F.pad(land[node, 0].flatten(1) < 0.9, (0, 1), value=True).repeat(1, len(STANCES))


def best_orders(land, node, change, wishes):
    """For each drone, the order that promises most of what its Cerebrate wants, or none. change: in biomass. wishes: (N, rewards)."""
    value = (change * wishes[node][:, :, None]).sum(1).masked_fill(~sensible_orders(land, node), -1e9)
    value[:, VOICE_QUIET] = VOICE_MARGIN
    return value.argmax(-1)


def passable_regions(near):
    """Regions (..., R*R) the hive knows as land. near: (..., channels, R, R) in the Overmind's view."""
    return ((near[..., 0, :, :] < 0.45) & (near[..., w.N_CHANNELS, :, :] > 0.005)).flatten(-2)


class Brain(nn.Module):
    """Per-morph-template drone reflexes (W0, W1, F0, F1, F2), pure-macro Overmind, and 3 Brood Cerebrates."""

    def __init__(self, size="standard"):
        super().__init__()
        # Independent reflex + FiLM + action + signal parameters for each of the 5 morph templates:
        # slot 0 = W0, slot 1 = W1, slot 2 = F0, slot 3 = F1, slot 4 = F2.
        self.t_reflex_w = nn.Parameter(torch.empty(N_TEMPLATES, HIDDEN, w.N_SENSES))
        self.t_reflex_b = nn.Parameter(torch.empty(N_TEMPLATES, HIDDEN))
        self.t_film_w = nn.Parameter(torch.empty(N_TEMPLATES, 2 * HIDDEN, MOODS))
        self.t_act_w = nn.Parameter(torch.empty(N_TEMPLATES, w.N_ACTIONS, HIDDEN))
        self.t_act_b = nn.Parameter(torch.empty(N_TEMPLATES, w.N_ACTIONS))
        self.t_sig_w = nn.Parameter(torch.empty(N_TEMPLATES, w.N_SIGNALS, HIDDEN))
        self.t_sig_b = nn.Parameter(torch.empty(N_TEMPLATES, w.N_SIGNALS))
        self.teacher = nn.Sequential(nn.Linear(w.STRAIN, TEACHER), nn.Tanh(), nn.Linear(TEACHER, TEACHER), nn.Tanh(),
                                     nn.Linear(TEACHER, 2))
        self.overmind = Overmind(size)
        self.cerebrate = Cerebrate()
        self.minds = nn.ModuleList([CerebrateMind() for _ in range(w.CEREBRATE_BROODS)])
        self.voices = nn.ModuleList([CerebrateVoice() for _ in range(w.CEREBRATE_BROODS)])
        self.register_buffer("voice_scale", torch.zeros(len(REWARDS)))  # typical luck per reward. Zero: never taught
        self.cold_start_minds()
        self.cold_start_drones()

        # Each action needs one sense to be true; moving needs only the constant below.
        needs = torch.zeros(w.N_SENSES, w.N_ACTIONS)
        needs[w.CAN_EAT, w.EAT] = needs[w.CAN_ATTACK, w.ATTACK] = needs[w.CAN_GATHER, w.GATHER] = 1
        self.register_buffer("needs", needs, persistent=False)
        self.register_buffer("always", (needs.sum(0) == 0).float(), persistent=False)

        # Bytes to numbers; the two motion channels are centred on zero.
        scale, shift = torch.full((w.N_CHANNELS,), 1 / 255), torch.zeros(w.N_CHANNELS)
        scale[7:9], shift[7:9] = 1 / 100, -1.28
        self.register_buffer("scale", scale.view(1, -1, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, -1, 1, 1), persistent=False)

    def cold_start_drones(self):
        """Re-initialize all 5 morph-template drone reflex nets cleanly."""
        with torch.no_grad():
            bound = 1.0 / math.sqrt(w.N_SENSES)
            for k in range(N_TEMPLATES):
                nn.init.uniform_(self.t_reflex_w[k], -bound, bound)
                nn.init.uniform_(self.t_reflex_b[k], -bound, bound)
                nn.init.orthogonal_(self.t_film_w[k], 0.5)
                nn.init.orthogonal_(self.t_act_w[k], 0.01)
                nn.init.zeros_(self.t_act_b[k])
                nn.init.orthogonal_(self.t_sig_w[k], 0.01)
                nn.init.zeros_(self.t_sig_b[k])

    def cold_start_minds(self):
        """Give every brood the same basic instincts: walk where the Overmind says, and mind the soldiers."""
        if MIND_TEMPLATE.exists():
            template = torch.load(MIND_TEMPLATE, map_location="cpu", weights_only=True)
            for mind in self.minds:
                mind.load_state_dict(template)

    def think_of_steps(self, land, body, brood):
        """Step log-probabilities and worth for Cerebrates of mixed broods (0-based)."""
        logp = torch.zeros((len(brood), len(MIND_STEPS)), device=land.device)
        worth = torch.zeros(len(brood), device=land.device)
        for b_idx, mind in enumerate(self.minds):
            rows = (brood == b_idx).nonzero()[:, 0]
            if len(rows):
                own_logp, own_worth = mind(land[rows], body[rows])
                logp = logp.index_copy(0, rows, own_logp.float())
                worth = worth.index_copy(0, rows, own_worth.float())
        return logp, worth

    def think_of_orders(self, land, body, brood, node, cell, facts, order=None):
        """What orders to drones would change for each reward, in units of voice_scale: all (D, rewards, orders), or the given ones."""
        change = torch.zeros((len(node), len(REWARDS), *(() if order is not None else (ORDERS,))), device=land.device)
        for b_idx, voice in enumerate(self.voices):
            rows = (brood[node] == b_idx).nonzero()[:, 0]
            if len(rows):
                args = land, body, node[rows], cell[rows], facts[rows]
                change = change.index_copy(0, rows, (voice(*args) if order is None else voice.foresee(*args, order[rows])).float())
        return change

    def cold_start_cerebrates(self):
        """Re-initialize all 3 Brood Cerebrate nets with strictly silent zero-init heads."""
        self.cerebrate.cold_start()

    def forward(self, stats, message, morph=None):
        """Returns log-probabilities of actions and signals, routed per morph template (W0, W1, F0, F1, F2)."""
        senses = stats[:, :w.N_SENSES]
        if morph is None:
            m = torch.where(senses[:, w.KIND] > 0.5, WORKER_TEMPLATES, 0).long()
        else:
            m = morph.long().clamp(0, N_TEMPLATES - 1)
        # Batched per-template linear + FiLM + action/signal heads (zero cross-template weight sharing).
        rw = self.t_reflex_w[m]  # (N, H, S)
        rb = self.t_reflex_b[m]  # (N, H)
        fw = self.t_film_w[m]  # (N, 2H, MOODS)
        aw = self.t_act_w[m]  # (N, A, H)
        ab = self.t_act_b[m]  # (N, A)
        sw = self.t_sig_w[m]  # (N, G, H)
        sb = self.t_sig_b[m]  # (N, G)
        pre = torch.bmm(rw, senses.unsqueeze(-1)).squeeze(-1) + rb
        scale, shift = torch.bmm(fw, message[:, :MOODS].unsqueeze(-1)).squeeze(-1).chunk(2, 1)
        h = F.relu((1 + scale) * pre + shift)
        act_base = torch.bmm(aw, h.unsqueeze(-1)).squeeze(-1) + ab
        sig_logits = torch.bmm(sw, h.unsqueeze(-1)).squeeze(-1) + sb
        calls = message[:, MOODS:].unflatten(1, (CALLS, 2))
        c_idx = call_for(stats)
        dy, dx = calls[torch.arange(len(calls), device=calls.device), c_idx].unbind(1)
        strength = torch.where(c_idx == 0, LOADED_PULL, PULL).unsqueeze(1)
        pull = F.pad(strength * torch.stack((-dy, dy, -dx, dx), 1), (w.UP, w.N_ACTIONS - w.RIGHT - 1))
        logits = act_base + pull
        # Never offer impossible actions: biting air, chewing dirt, or walking into blocked water/walls/bodies.
        blocked = torch.zeros_like(logits, dtype=torch.bool)
        blocked[:, w.UP:w.RIGHT + 1] = senses[:, w.AROUND:w.AROUND + 16:4] > 0.5
        invalid = (senses @ self.needs + self.always < 0.5) | blocked
        logits = logits.masked_fill(invalid, -1e9)
        return F.log_softmax(logits, 1), F.log_softmax(sig_logits, 1)

    def judge(self, stats):
        """The teacher's guess at how much reward lies ahead of each drone."""
        value = self.teacher(stats[:, :w.STRAIN])
        return value[:, 0] + (value[:, 1] - value[:, 0]) * stats[:, w.KIND]


def _core_kit_mask() -> np.ndarray:
    """Which kit floats can influence drones of a Core kit: all 22 non-Cerebrate instincts."""
    mask = np.ones(KIT_DIM, dtype=np.bool_)
    mask[CEREB_KIT_OFFSET:] = False
    mask[W_KIT_RALLY_IDX] = False
    mask[F_KIT_RALLY_IDX] = False
    return mask


CORE_KIT_MASK = _core_kit_mask()


def kit_dim_mask(is_core: torch.Tensor) -> torch.Tensor:
    """(N, KIT_DIM) float mask of the kit floats each node's kit actually uses (Core kits have no rally field)."""
    core = torch.from_numpy(CORE_KIT_MASK).to(is_core.device)
    return (core[None] | ~is_core.bool()[:, None]).float()


def kit_action_logp(stats: torch.Tensor, kit_exec: torch.Tensor,
                    cereb_call: torch.Tensor | None = None,
                    voice: torch.Tensor | None = None, stance: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate v24 compact 34-float rotation-equivariant Brood Starter-Kit DNA in PyTorch (bit-equivalent to Numba).

    stats:      (N, >= N_SENSES)
    kit_exec:   (N, KIT_DIM=34) bounded active kit (= KIT_BOUND * tanh(kit_raw))
    cereb_call: optional (N, 2) owning Cerebrate's local rally vector (dy, dx) * aura
    voice:      optional (N, 2) pull (dy, dx) of the owning Cerebrate's voice, felt whatever the kit says
    stance:     optional (N,) order of the Cerebrate: 1 fight, 2 hold back
    """
    senses = stats[:, :w.N_SENSES]
    n = len(senses)
    dev, dtype = senses.device, senses.dtype
    is_f = senses[:, w.KIND] > 0.5
    around = senses[:, w.AROUND:w.AROUND + 16].view(n, 4, 4)
    behind = around[:, (1, 0, 3, 2)]  # opp(UP)=DOWN, opp(DOWN)=UP, opp(LEFT)=RIGHT, opp(RIGHT)=LEFT

    food_d = around[:, :, 1]
    meat_d = around[:, :, 2]
    crit_opp_d = behind[:, :, 3]
    home_s = senses[:, w.HOME]
    h_dy = home_s * senses[:, w.HOME + 1]
    h_dx = home_s * senses[:, w.HOME + 2]
    home_d = torch.stack((-h_dy, h_dy, -h_dx, h_dx), dim=-1)
    if cereb_call is None:
        rally_d = torch.zeros_like(home_d)
    else:
        rdy, rdx = cereb_call[:, 0], cereb_call[:, 1]
        rally_d = torch.stack((-rdy, rdy, -rdx, rdx), dim=-1)

    e_c = senses[:, w.ENERGY] - 0.5
    hp_c = senses[:, w.HEALTH] - 0.5
    load_c = senses[:, w.LOAD] - 0.5
    food_h = senses[:, w.FOOD_HERE]
    allies = senses[:, w.ALLIES_NEAR]
    crit_near = around[:, :, 3].amax(dim=1)

    kw = kit_exec[:, :W_KIT_DIM]
    kf = kit_exec[:, W_KIT_DIM:CEREB_KIT_OFFSET]

    # Worker logits (13 floats: 0..12).
    w_dir = (
        (kw[:, 0] + kw[:, 5] * load_c)[:, None] * food_d
        + kw[:, 1:2] * meat_d
        + (kw[:, 2] + kw[:, 6] * load_c)[:, None] * home_d
        + kw[:, 3:4] * crit_opp_d
        + kw[:, 4:5] * rally_d
    )
    w_gather = kw[:, 7] + kw[:, 8] * load_c + kw[:, 9] * food_h
    w_eat = kw[:, 10] + kw[:, 11] * e_c
    w_atk = kw[:, 12]

    # Fighter logits (11 floats: 13..23).
    f_dir = (
        kf[:, 0:1] * meat_d
        + kf[:, 1:2] * home_d
        + kf[:, 2:3] * crit_opp_d
        + kf[:, 3:4] * rally_d
    )
    f_atk = kf[:, 4] + kf[:, 5] * hp_c + kf[:, 6] * allies + kf[:, 7] * crit_near
    f_eat = kf[:, 8] + kf[:, 9] * e_c + kf[:, 10] * hp_c
    f_gather = torch.zeros(n, device=dev, dtype=dtype)

    logits = torch.empty((n, w.N_ACTIONS), device=dev, dtype=dtype)
    logits[:, w.EAT] = torch.where(is_f, f_eat, w_eat)
    logits[:, w.UP:w.RIGHT + 1] = torch.where(is_f[:, None], f_dir, w_dir)
    if voice is not None:
        logits[:, w.UP:w.RIGHT + 1] += torch.stack((-voice[:, 0], voice[:, 0], -voice[:, 1], voice[:, 1]), 1)
    logits[:, w.ATTACK] = torch.where(is_f, f_atk, w_atk)
    logits[:, w.GATHER] = torch.where(is_f, f_gather, w_gather)
    if stance is not None:
        logits[:, w.ATTACK] += VOICE_PULL * ((stance == 1).to(dtype) - (stance == 2).to(dtype))

    invalid = torch.zeros_like(logits, dtype=torch.bool)
    invalid[:, w.EAT] = senses[:, w.CAN_EAT] < 0.5
    invalid[:, w.ATTACK] = senses[:, w.CAN_ATTACK] < 0.5
    invalid[:, w.GATHER] = senses[:, w.CAN_GATHER] < 0.5
    invalid[:, w.UP:w.RIGHT + 1] = around[:, :, 0] > 0.5
    logits = logits.masked_fill(invalid, -1e9)

    # Compact v24 kits emit silence (signal 0) cleanly with zero pheromone noise.
    sig_logits = torch.full((n, w.N_SIGNALS), -1e9, device=dev, dtype=dtype)
    sig_logits[:, 0] = 0.0
    return F.log_softmax(logits, dim=1), F.log_softmax(sig_logits, dim=1)


@njit(cache=True, nogil=True)
def voice_pull(y, x, goal_y, goal_x, aura, load):
    """How a drone feels the call to a spot: (dy, dx). Full workers care less, as they have to get home."""
    dy, dx = goal_y - y, goal_x - x
    far = np.sqrt(dy * dy + dx * dx)
    if goal_y < 0.0 or aura <= 0.0 or far <= VOICE_NEAR:
        return 0.0, 0.0
    pull = VOICE_PULL * aura * (1.0 - load) / far
    return pull * dy, pull * dx


@njit(cache=True, nogil=True)
def _lot(luck, unit, action):
    """A random number that depends on nothing but this moment, the drone and the action (splitmix64)."""
    z = np.uint64(luck) + np.uint64(unit * 8 + action + 1) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return float((z ^ (z >> np.uint64(31))) >> np.uint64(11)) / 9007199254740992.0


@njit(cache=True, nogil=True)
def _drone_act_kit_cpu(
    wi, alive, ys, xs, stats_all,
    node_kits, node_rally, has_rally, orders,
    out_actions, out_signals, luck=0,
):
    """Fused CPU per-node compact 34-float equivariant Brood Starter-Kit forward + Gumbel-max sampling."""
    population = 0
    inv_fine = 1.0 / CEREBRATE_CELL
    n_fine = node_rally.shape[2]
    max_fine = n_fine - 1.0
    max_fine_lo = n_fine - 2

    for ui in range(len(alive)):
        if not alive[ui]:
            continue
        population += 1
        y = ys[ui]
        x = xs[ui]
        st = stats_all[wi, ui]
        owner = int(st[w.OWNER])
        if owner < 0 or owner >= w.MAX_NODES:
            owner = 0  # feral drones fall back to Core kit
        is_fighter = st[w.KIND] > 0.5
        kit = node_kits[wi, owner]

        # Sample owning Cerebrate's smooth local rally vector (dy, dx) inside its aura.
        rdy = 0.0
        rdx = 0.0
        if owner > 0 and has_rally[wi, owner]:
            aura = st[w.CEREB_AURA]
            if aura > 0.0:
                fpy = (float(y) + 0.5) * inv_fine - 0.5
                if fpy < 0.0:
                    fpy = 0.0
                elif fpy > max_fine:
                    fpy = max_fine
                fly = int(fpy)
                if fly > max_fine_lo:
                    fly = max_fine_lo
                ffy = fpy - fly
                fpx = (float(x) + 0.5) * inv_fine - 0.5
                if fpx < 0.0:
                    fpx = 0.0
                elif fpx > max_fine:
                    fpx = max_fine
                flx = int(fpx)
                if flx > max_fine_lo:
                    flx = max_fine_lo
                ffx = fpx - flx
                cw00 = (1.0 - ffy) * (1.0 - ffx) * aura
                cw01 = (1.0 - ffy) * ffx * aura
                cw10 = ffy * (1.0 - ffx) * aura
                cw11 = ffy * ffx * aura
                rc = 2 if is_fighter else 0
                rdy = (node_rally[wi, owner, fly, flx, rc] * cw00
                       + node_rally[wi, owner, fly, flx + 1, rc] * cw01
                       + node_rally[wi, owner, fly + 1, flx, rc] * cw10
                       + node_rally[wi, owner, fly + 1, flx + 1, rc] * cw11)
                rdx = (node_rally[wi, owner, fly, flx, rc + 1] * cw00
                       + node_rally[wi, owner, fly, flx + 1, rc + 1] * cw01
                       + node_rally[wi, owner, fly + 1, flx, rc + 1] * cw10
                       + node_rally[wi, owner, fly + 1, flx + 1, rc + 1] * cw11)

        # The voice of its Cerebrate pulls directly, without passing through the kit.
        vdy, vdx, fight = 0.0, 0.0, 0.0
        if owner > 0:
            fight = VOICE_PULL if orders[wi, ui, 2] == 1 else -VOICE_PULL if orders[wi, ui, 2] == 2 else 0.0
            vdy, vdx = voice_pull(float(y), float(x), float(orders[wi, ui, 0]), float(orders[wi, ui, 1]),
                                  float(st[w.CEREB_AURA]), 0.0 if is_fighter else float(st[w.LOAD]))

        e_c = st[w.ENERGY] - 0.5
        hp_c = st[w.HEALTH] - 0.5
        load_c = st[w.LOAD] - 0.5
        home_s = st[w.HOME]
        h_dy = home_s * st[w.HOME + 1]
        h_dx = home_s * st[w.HOME + 2]

        best_a = 0
        best_score = -1e30
        if not is_fighter:
            wf_eff = kit[0] + kit[5] * load_c
            wm_eff = kit[1]
            wh_eff = kit[2] + kit[6] * load_c
            wc_eff = kit[3]
            wr_eff = kit[4]
            for a in range(w.N_ACTIONS):
                if a == w.EAT and st[w.CAN_EAT] < 0.5:
                    continue
                if a == w.ATTACK and st[w.CAN_ATTACK] < 0.5:
                    continue
                if a == w.GATHER and st[w.CAN_GATHER] < 0.5:
                    continue
                if w.UP <= a <= w.RIGHT:
                    d = a - w.UP
                    a_off = w.AROUND + 4 * d
                    if st[a_off] > 0.5:
                        continue
                    b_off = w.AROUND + 4 * (d ^ 1)
                    if d == 0:
                        dy_d, dx_d = -1.0, 0.0
                    elif d == 1:
                        dy_d, dx_d = 1.0, 0.0
                    elif d == 2:
                        dy_d, dx_d = 0.0, -1.0
                    else:
                        dy_d, dx_d = 0.0, 1.0
                    logit = (wf_eff * st[a_off + 1]
                             + wm_eff * st[a_off + 2]
                             + wh_eff * (dy_d * h_dy + dx_d * h_dx)
                             + wc_eff * st[b_off + 3]
                             + wr_eff * (dy_d * rdy + dx_d * rdx)
                             + dy_d * vdy + dx_d * vdx)
                elif a == w.GATHER:
                    logit = kit[7] + kit[8] * load_c + kit[9] * st[w.FOOD_HERE]
                elif a == w.EAT:
                    logit = kit[10] + kit[11] * e_c
                else:
                    logit = kit[12] + fight
                u = np.random.random() if luck == 0 else _lot(luck, ui, a)
                if u < 1e-12:
                    u = 1e-12
                elif u > 1.0 - 1e-12:
                    u = 1.0 - 1e-12
                score = logit - np.log(-np.log(u))
                if score > best_score:
                    best_score = score
                    best_a = a
        else:
            crit_near = max(st[w.AROUND + 3], st[w.AROUND + 7], st[w.AROUND + 11], st[w.AROUND + 15])
            fo = W_KIT_DIM
            for a in range(w.N_ACTIONS):
                if a == w.EAT and st[w.CAN_EAT] < 0.5:
                    continue
                if a == w.ATTACK and st[w.CAN_ATTACK] < 0.5:
                    continue
                if a == w.GATHER and st[w.CAN_GATHER] < 0.5:
                    continue
                if w.UP <= a <= w.RIGHT:
                    d = a - w.UP
                    a_off = w.AROUND + 4 * d
                    if st[a_off] > 0.5:
                        continue
                    b_off = w.AROUND + 4 * (d ^ 1)
                    if d == 0:
                        dy_d, dx_d = -1.0, 0.0
                    elif d == 1:
                        dy_d, dx_d = 1.0, 0.0
                    elif d == 2:
                        dy_d, dx_d = 0.0, -1.0
                    else:
                        dy_d, dx_d = 0.0, 1.0
                    logit = (kit[fo + 0] * st[a_off + 2]
                             + kit[fo + 1] * (dy_d * h_dy + dx_d * h_dx)
                             + kit[fo + 2] * st[b_off + 3]
                             + kit[fo + 3] * (dy_d * rdy + dx_d * rdx)
                             + dy_d * vdy + dx_d * vdx)
                elif a == w.ATTACK:
                    logit = kit[fo + 4] + kit[fo + 5] * hp_c + kit[fo + 6] * st[w.ALLIES_NEAR] + kit[fo + 7] * crit_near + fight
                elif a == w.EAT:
                    logit = kit[fo + 8] + kit[fo + 9] * e_c + kit[fo + 10] * hp_c
                else:
                    logit = 0.0
                u = np.random.random() if luck == 0 else _lot(luck, ui, a)
                if u < 1e-12:
                    u = 1e-12
                elif u > 1.0 - 1e-12:
                    u = 1.0 - 1e-12
                score = logit - np.log(-np.log(u))
                if score > best_score:
                    best_score = score
                    best_a = a

        if best_score < -1e29:
            best_a = np.random.randint(w.N_ACTIONS)
        out_actions[wi, ui] = best_a
        out_signals[wi, ui] = 0
    return population


def nearest_cells(pos, cell=REGION, grid=REGIONS):
    """The top-left of the four cells around each position, and how far it is past that one."""
    p = ((pos.float() + 0.5) / cell - 0.5).clamp(0, grid - 1)
    lo = p.long().clamp(max=grid - 2)
    return lo, p - lo


def nearest_regions(pos):
    return nearest_cells(pos, REGION, REGIONS)


@njit(cache=True, nogil=True)
def _drone_act_cpu(
    wi, alive, ys, xs, u_morph, stats_all,
    macro_hwc, cereb_hwc, has_cereb,
    reflex_w, reflex_b, film_w, act_w, act_b, sig_w, sig_b,
    out_actions, out_signals,
):
    """Fused CPU per-template drone reflex forward + Gumbel-max sampling for inference mode."""
    population = 0
    inv_region = 1.0 / REGION
    inv_fine = 1.0 / CEREBRATE_CELL
    n_reg = macro_hwc.shape[1]
    n_fine = cereb_hwc.shape[1]
    max_reg = n_reg - 1.0
    max_reg_lo = n_reg - 2
    max_fine = n_fine - 1.0
    max_fine_lo = n_fine - 2
    h = np.empty(HIDDEN, np.float32)

    for ui in range(len(alive)):
        if not alive[ui]:
            continue
        population += 1
        y = ys[ui]
        x = xs[ui]
        st = stats_all[wi, ui]
        link = st[w.LINK]
        kind_f = st[w.KIND]
        is_fighter = kind_f > 0.5
        tm = int(u_morph[ui])
        if tm < 0:
            tm = WORKER_TEMPLATES if is_fighter else 0
        elif tm >= N_TEMPLATES:
            tm = N_TEMPLATES - 1
        strain = int(st[w.STRAIN])
        if is_fighter:
            c_idx = 1 + w.STRAINS + strain
        elif st[w.LOAD] >= LOADED:
            c_idx = 0
        else:
            c_idx = 1 + strain
        ch_dy = MOODS + 2 * c_idx
        ch_dx = ch_dy + 1

        # Bilinear macro voice (only the 5 channels this drone reads: 3 moods + 1 call dy/dx).
        py = (float(y) + 0.5) * inv_region - 0.5
        if py < 0.0:
            py = 0.0
        elif py > max_reg:
            py = max_reg
        ly = int(py)
        if ly > max_reg_lo:
            ly = max_reg_lo
        fy = py - ly
        px = (float(x) + 0.5) * inv_region - 0.5
        if px < 0.0:
            px = 0.0
        elif px > max_reg:
            px = max_reg
        lx = int(px)
        if lx > max_reg_lo:
            lx = max_reg_lo
        fx = px - lx
        w00 = (1.0 - fy) * (1.0 - fx) * link
        w01 = (1.0 - fy) * fx * link
        w10 = fy * (1.0 - fx) * link
        w11 = fy * fx * link
        m0 = (macro_hwc[wi, ly, lx, 0] * w00 + macro_hwc[wi, ly, lx + 1, 0] * w01
              + macro_hwc[wi, ly + 1, lx, 0] * w10 + macro_hwc[wi, ly + 1, lx + 1, 0] * w11)
        m1 = (macro_hwc[wi, ly, lx, 1] * w00 + macro_hwc[wi, ly, lx + 1, 1] * w01
              + macro_hwc[wi, ly + 1, lx, 1] * w10 + macro_hwc[wi, ly + 1, lx + 1, 1] * w11)
        m2 = (macro_hwc[wi, ly, lx, 2] * w00 + macro_hwc[wi, ly, lx + 1, 2] * w01
              + macro_hwc[wi, ly + 1, lx, 2] * w10 + macro_hwc[wi, ly + 1, lx + 1, 2] * w11)
        dy = (macro_hwc[wi, ly, lx, ch_dy] * w00 + macro_hwc[wi, ly, lx + 1, ch_dy] * w01
              + macro_hwc[wi, ly + 1, lx, ch_dy] * w10 + macro_hwc[wi, ly + 1, lx + 1, ch_dy] * w11)
        dx = (macro_hwc[wi, ly, lx, ch_dx] * w00 + macro_hwc[wi, ly, lx + 1, ch_dx] * w01
              + macro_hwc[wi, ly + 1, lx, ch_dx] * w10 + macro_hwc[wi, ly + 1, lx + 1, ch_dx] * w11)

        if has_cereb:
            aura = st[w.CEREB_AURA]
            if aura > 0.0:
                fpy = (float(y) + 0.5) * inv_fine - 0.5
                if fpy < 0.0:
                    fpy = 0.0
                elif fpy > max_fine:
                    fpy = max_fine
                fly = int(fpy)
                if fly > max_fine_lo:
                    fly = max_fine_lo
                ffy = fpy - fly
                fpx = (float(x) + 0.5) * inv_fine - 0.5
                if fpx < 0.0:
                    fpx = 0.0
                elif fpx > max_fine:
                    fpx = max_fine
                flx = int(fpx)
                if flx > max_fine_lo:
                    flx = max_fine_lo
                ffx = fpx - flx
                cw00 = (1.0 - ffy) * (1.0 - ffx) * aura
                cw01 = (1.0 - ffy) * ffx * aura
                cw10 = ffy * (1.0 - ffx) * aura
                cw11 = ffy * ffx * aura
                m0 += (cereb_hwc[wi, fly, flx, 0] * cw00 + cereb_hwc[wi, fly, flx + 1, 0] * cw01
                       + cereb_hwc[wi, fly + 1, flx, 0] * cw10 + cereb_hwc[wi, fly + 1, flx + 1, 0] * cw11)
                m1 += (cereb_hwc[wi, fly, flx, 1] * cw00 + cereb_hwc[wi, fly, flx + 1, 1] * cw01
                       + cereb_hwc[wi, fly + 1, flx, 1] * cw10 + cereb_hwc[wi, fly + 1, flx + 1, 1] * cw11)
                m2 += (cereb_hwc[wi, fly, flx, 2] * cw00 + cereb_hwc[wi, fly, flx + 1, 2] * cw01
                       + cereb_hwc[wi, fly + 1, flx, 2] * cw10 + cereb_hwc[wi, fly + 1, flx + 1, 2] * cw11)
                dy += (cereb_hwc[wi, fly, flx, ch_dy] * cw00 + cereb_hwc[wi, fly, flx + 1, ch_dy] * cw01
                       + cereb_hwc[wi, fly + 1, flx, ch_dy] * cw10 + cereb_hwc[wi, fly + 1, flx + 1, ch_dy] * cw11)
                dx += (cereb_hwc[wi, fly, flx, ch_dx] * cw00 + cereb_hwc[wi, fly, flx + 1, ch_dx] * cw01
                       + cereb_hwc[wi, fly + 1, flx, ch_dx] * cw10 + cereb_hwc[wi, fly + 1, flx + 1, ch_dx] * cw11)

        # Transposed per-template weights let the CPU vectorize across hidden units cleanly.
        for hi in range(HIDDEN):
            h[hi] = reflex_b[tm, hi]
        for si in range(w.N_SENSES):
            for hi in range(HIDDEN):
                h[hi] += reflex_w[tm, si, hi] * st[si]
        for hi in range(HIDDEN):
            scale = film_w[tm, hi, 0] * m0 + film_w[tm, hi, 1] * m1 + film_w[tm, hi, 2] * m2
            shift = film_w[tm, HIDDEN + hi, 0] * m0 + film_w[tm, HIDDEN + hi, 1] * m1 + film_w[tm, HIDDEN + hi, 2] * m2
            v = (1.0 + scale) * h[hi] + shift
            h[hi] = v if v > 0.0 else 0.0

        # Action logits + directional pull + hard validity mask + Gumbel-max sample.
        strength = LOADED_PULL if c_idx == 0 else PULL
        best_a = 0
        best_score = -1e30
        for a in range(w.N_ACTIONS):
            # Mask impossible actions cleanly.
            if a == w.EAT and st[w.CAN_EAT] < 0.5:
                continue
            if a == w.ATTACK and st[w.CAN_ATTACK] < 0.5:
                continue
            if a == w.GATHER and st[w.CAN_GATHER] < 0.5:
                continue
            if w.UP <= a <= w.RIGHT and st[w.AROUND + 4 * (a - w.UP)] > 0.5:
                continue
            logit = act_b[tm, a]
            for hi in range(HIDDEN):
                logit += act_w[tm, a, hi] * h[hi]
            if a == w.UP:
                logit += -strength * dy
            elif a == w.DOWN:
                logit += strength * dy
            elif a == w.LEFT:
                logit += -strength * dx
            elif a == w.RIGHT:
                logit += strength * dx
            u = np.random.random()
            if u < 1e-12:
                u = 1e-12
            elif u > 1.0 - 1e-12:
                u = 1.0 - 1e-12
            score = logit - np.log(-np.log(u))
            if score > best_score:
                best_score = score
                best_a = a
        if best_score < -1e29:
            best_a = np.random.randint(w.N_ACTIONS)
        out_actions[wi, ui] = best_a

        # Signal logits + Gumbel-max sample.
        best_g = 0
        best_g_score = -1e30
        for g in range(w.N_SIGNALS):
            logit = sig_b[tm, g]
            for hi in range(HIDDEN):
                logit += sig_w[tm, g, hi] * h[hi]
            u = np.random.random()
            if u < 1e-12:
                u = 1e-12
            elif u > 1.0 - 1e-12:
                u = 1.0 - 1e-12
            score = logit - np.log(-np.log(u))
            if score > best_g_score:
                best_g_score = score
                best_g = g
        out_signals[wi, ui] = best_g
    return population


def mood_at(moods, thought, pos, cell=REGION):
    """Blend the moods of the nearest cells (works for any variable-size macro or fine grid)."""
    grid = moods.shape[-1]
    lo, part = nearest_cells(pos, cell, grid)
    fy, fx = part.unbind(1)
    y, x = lo.unbind(1)
    fy, fx = fy[:, None], fx[:, None]
    m = moods.permute(0, 2, 3, 1)
    top = m[thought, y, x] * (1 - fx) + m[thought, y, x + 1] * fx
    bottom = m[thought, y + 1, x] * (1 - fx) + m[thought, y + 1, x + 1] * fx
    return top * (1 - fy) + bottom * fy


def voice_at(macro, cereb, thought, pos, link=None, cereb_aura=None):
    """Direct Overmind macro mood (linked drones only) plus Cerebrate micro (own brood inside aura)."""
    out = mood_at(macro, thought, pos, cell=REGION)
    if link is not None:
        out = out * link[:, None]
    if cereb is not None:
        delta = mood_at(cereb, thought, pos, cell=CEREBRATE_CELL)
        if cereb_aura is not None:
            delta = delta * cereb_aura[:, None]
        out = out + delta
    return out


def credit_regions(credit, group, pos, groups, cell=REGION, grid=REGIONS):
    """The reverse of mood_at: hand each drone's fortune to the cells it was listening to.

    Returns the summed credit and how many listeners each cell had, per group of drones.
    """
    lo, part = nearest_cells(pos, cell, grid)
    out = torch.zeros(2, groups * grid**2, device=pos.device)
    for dy in (0, 1):
        for dx in (0, 1):
            share = (part[:, 0] if dy else 1 - part[:, 0]) * (part[:, 1] if dx else 1 - part[:, 1])
            spot = (group * grid + lo[:, 0] + dy) * grid + lo[:, 1] + dx
            out.index_add_(1, spot, torch.stack((share * credit, share)))
    return out.view(2, groups, grid, grid)


OUTPOST_TOTAL_COST = w.OUTPOST_TOTAL_COST


def swarm_biomass(s):
    """Exact conserved total hive biomass (earned living drones + paid eggs + Cerebrates + store) / 100.

    Free emergency spores (u_brood == 0) contribute 0 so the Overmind can never farm spores;
    every drop of harvested food immediately increases total_biomass(s) and egg laying / feeding
    conserves mass identically.
    """
    return w.total_biomass(s)


class Memory:
    """One rollout in every world (supports variable curriculum map_size)."""

    def __init__(self, worlds, device, recall_size=RECALL, map_size=w.SIZE):
        slots = worlds * w.MAX_UNITS
        n_reg = map_size // REGION
        n_fine = map_size // CEREBRATE_CELL
        n_tok = 1 + n_reg * n_reg
        self.views = torch.zeros((THOUGHTS, worlds, OVERMIND_CHANNELS, n_reg, n_reg), device=device)
        self.recall = torch.zeros((worlds, n_tok, recall_size), device=device)  # as the rollout began
        self.temporal_kv = None  # optional KV cache snapshot at rollout start (XXL)
        self.temporal_kv_valid = None  # per-world valid mask for temporal_kv across resets (XXL)
        self.scatter = torch.zeros((THOUGHTS, worlds, MESSAGES, n_reg, n_reg), device=device)
        self.said = torch.zeros_like(self.scatter)
        self.fine_views = torch.zeros((THOUGHTS, worlds, KNOWN + 2, n_fine, n_fine),
                                      device=device, dtype=torch.float16)
        self.aura = torch.zeros((THOUGHTS, worlds, 1, n_fine, n_fine),
                                device=device, dtype=torch.float16)
        self.brood_aura = torch.zeros((THOUGHTS, worlds, w.CEREBRATE_BROODS, n_fine, n_fine),
                                      device=device, dtype=torch.float16)
        self.c_scatter = torch.zeros((THOUGHTS, worlds, MESSAGES, n_fine, n_fine),
                                     device=device, dtype=torch.float16)
        self.c_said = torch.zeros_like(self.c_scatter)
        self.logp = torch.zeros((ROLLOUT, slots), device=device)
        self.act_logp = torch.zeros((ROLLOUT, slots), device=device)
        self.sig_logp = torch.zeros((ROLLOUT, slots), device=device)
        self.value = torch.zeros((ROLLOUT, slots), device=device)
        self.stats = np.zeros((ROLLOUT, slots, w.N_STATS), np.float32)
        self.pos = np.zeros((ROLLOUT, slots, 2), np.int64)
        self.choice = np.zeros((ROLLOUT, slots, 2), np.int64)
        self.morph = np.zeros((ROLLOUT, slots), np.int8)
        self.uid = np.zeros((ROLLOUT, slots), np.int64)  # per-drone birth identity (prevents slot-reuse credit leaks)
        self.reward = np.zeros((ROLLOUT, slots), np.float32)
        self.done = np.zeros((ROLLOUT, slots), np.bool_)
        self.valid = np.zeros((ROLLOUT, slots), np.bool_)
        self.node_pos = np.zeros((THOUGHTS, worlds, w.MAX_NODES, 2), np.int64)
        self.node_role = np.zeros((THOUGHTS, worlds, w.MAX_NODES), np.int64)
        self.node_inflow = np.zeros((THOUGHTS, worlds, w.MAX_NODES), np.float32)
        self.node_hp = np.zeros((THOUGHTS, worlds, w.MAX_NODES), np.float32)
        self.node_age = np.zeros((THOUGHTS, worlds, w.MAX_NODES), np.float32)
        self.node_moving = np.zeros((THOUGHTS, worlds, w.MAX_NODES), np.float32)
        self.node_pull = np.zeros((THOUGHTS, worlds, w.MAX_NODES, 2), np.float32)
        # Centralized 5-year external acquisition & spatial regional credit buffers (per 8-tick thought, per world).
        self.hive_reward = torch.zeros((THOUGHTS, worlds), device=device)
        self.hive_value = torch.zeros((THOUGHTS, worlds), device=device)
        self.hive_done = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.bool)  # true terminal (Year 5 / defeat)
        self.hive_trunc = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.bool)  # warmup truncation (non-terminal)
        self.hive_biomass = torch.zeros((THOUGHTS, worlds), device=device)  # cumulative acquired biomass /100
        self.reg_reward = torch.zeros((THOUGHTS, worlds, n_reg, n_reg), device=device)
        self.reg_value = torch.zeros((THOUGHTS, worlds, n_reg, n_reg), device=device)
        self.forecast_pred = torch.zeros((THOUGHTS, worlds, len(HORIZONS)), device=device)
        self.lay_active = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.bool)
        self.lay_kind = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.long)
        self.lay_region = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.long)
        self.lay_strain = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.long)
        self.lay_morph = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.long)
        self.lay_what_lp = torch.zeros((THOUGHTS, worlds), device=device)
        self.lay_where_lp = torch.zeros((THOUGHTS, worlds), device=device)
        self.lay_strain_lp = torch.zeros((THOUGHTS, worlds), device=device)
        self.lay_morph_lp = torch.zeros((THOUGHTS, worlds), device=device)
        self.lay_trait_z = torch.zeros((THOUGHTS, worlds, w.N_TRAITS), device=device)
        self.lay_trait_lp = torch.zeros((THOUGHTS, worlds), device=device)
        self.lay_legal = torch.zeros((THOUGHTS, worlds, w.N_BROODS, n_reg * n_reg), device=device, dtype=torch.bool)
        self.lay_may_wait = torch.zeros((THOUGHTS, worlds), device=device, dtype=torch.bool)


class _ThoughtGraph:
    """Replay one fixed-shape, no-grad Overmind forward. Only the current batch is kept."""

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        self.warmups = 3
        self.graph = None

    def run(self, model, view, recall, kv):
        if self.warmups:
            # Warm up library kernels on the capture stream using real thoughts.
            current = torch.cuda.current_stream(view.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                result = model(view[None], recall, kv_cache=kv, return_kv=True)
            current.wait_stream(self.stream)
            self.warmups -= 1
            return result

        if self.graph is None:
            self.view = view.clone()
            self.recall = recall.clone()
            self.kv = None if kv is None else kv.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.result = model(self.view[None], self.recall, kv_cache=self.kv, return_kv=True)
        else:
            self.view.copy_(view)
            self.recall.copy_(recall)
            if kv is not None:
                self.kv.copy_(kv)
        self.graph.replay()
        return self.result


# Per-node Starter-Kit & Grade Memory arrays persisted in full saves (node_kit_exec is derived from node_kit_raw).
NODE_KIT_STATE = (
    "node_kit_raw", "node_kit_active", "node_kit_birth_brood", "node_last_review",
    "node_grade_mem", "node_grade_raw", "node_prev_acq", "node_prev_worth", "node_prev_reg_worth",
    "node_prev_pop", "node_reg_acq_acc", "node_reviews", "node_dest",
)


class Hive:
    """Worlds + brain + learner, advanced one tick at a time.

    Supports variable curriculum map sizes (64, 96, 128, 192, 256), finite 5-year episodic
    total-biomass optimization, absorbed multi-horizon Seer heads, and centralized credit
    assignment from the Overmind to drones and Cerebrates with zero independent rewards.
    """

    def __init__(self, seed=0, device=None, dreams=DREAMS, size="standard", *,
                 islands=None, map_size=w.SIZE, episode_ticks=EPISODE_TICKS,
                 stagger_episodes=False, use_starter_kits: bool | None = None):
        self.size = size
        self.map_size = int(map_size)
        if self.map_size < 64 or self.map_size > w.SIZE or self.map_size % REGION != 0:
            raise ValueError(f"map_size must be a multiple of {REGION} in [64, {w.SIZE}], got {self.map_size}")
        self.n_regions = self.map_size // REGION
        self.n_fine = self.map_size // CEREBRATE_CELL
        self.n_tokens = 1 + self.n_regions * self.n_regions
        self.episode_ticks = int(episode_ticks)
        self.lifetime_ticks = 0
        self._has_dreams = islands is None and dreams > 0
        _, recall_size = SIZES[size]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        if islands is None:
            self.worlds = [w.new_world(seed + 1000 * k, map_size=self.map_size) for k in range(1 + dreams)]
            self._next_seed = seed + 1000 * (1 + dreams) + 17
            for k, dream in enumerate(self.worlds[1:]):  # dreams start in different seasons if non-episodic
                if self.episode_ticks <= 0:
                    dream.clock[w.TICK] = 500 * (k + 1)
                    w.update_weather(dream)
                if k < SPARRING:
                    w.make_sparring(dream, SPARRING_FIGHTERS)
        else:  # Evaluation / recording islands start together at t=0 with no sparring bonuses.
            self.worlds = [w.new_world(s, map_size=self.map_size) for s in islands]
            self._next_seed = (max(islands) + 1000) if len(islands) else seed + 1000
        for s in self.worlds:
            s.clock[w.STRICT_EPISODE] = 1 if self.episode_ticks > 0 else 0
        self.world = self.worlds[0]
        self.caches = [w.new_cache(self.map_size) for _ in self.worlds]
        self.pool = ThreadPoolExecutor(min(os.cpu_count() or 8, len(self.worlds)))
        self.brain = Brain(size).to(self.device)
        self._graph_key = None
        self._thought_graph = None
        self._use_graph = self.device.type == "cuda"
        self._new_optimizers()
        self.learning = True
        self.rounds = 0
        self.episodes_done = 0
        self.defeats = 0
        self.completed_gains = []  # exact cumulative NEW external biomass acquired per finished episode
        self.completed_net_gains = []  # net conserved biomass diagnostic per finished episode
        self.trainer_meta = {}
        n_w = len(self.worlds)
        if stagger_episodes and self.episode_ticks > 0 and n_w > 1:
            # Phase-decorrelate parallel islands after their initial staggered partial warm-up episode
            # so every PPO batch covers Year 1 openings, winters, and Year 5 endgames simultaneously.
            self._ep_limits = [max(ROLLOUT, int(self.episode_ticks * (k + 1) / n_w)) for k in range(n_w)]
            self._ep_warmup = [k < n_w - 1 for k in range(n_w)]
        else:
            self._ep_limits = [self.episode_ticks] * n_w
            self._ep_warmup = [False] * n_w
        self.overmind_on = True
        self.cerebrates_on = True
        self.info = {"influence": 0.0, "reward": 0.0, "act_entropy": 1.0, "signal_entropy": 1.0,
                     "kl": 0.0, "value_loss": 0.0, "biomass": 0.0, "acquired": 0.0, "hive_value": 0.0,
                     "hive_value_loss": 0.0, "reg_value_loss": 0.0, "forecast_loss": 0.0,
                     "drone_q_loss": 0.0, "cereb_q_loss": 0.0,
                     "ep_acquired": 0.0, "ep_biomass_gain": 0.0}

        count, n = len(self.worlds), w.MAX_UNITS
        self.recording = Memory(count, self.device, recall_size, map_size=self.map_size)
        self.studying = Memory(count, self.device, recall_size, map_size=self.map_size)
        self.t = 0
        self.lessons = []
        self.lessons_per_tick = 0.0
        self.lesson_credit = 0.0

        padded = self.map_size + 2 * w.VIEW
        if self.device.type == "cuda":
            self._maps_buf = torch.zeros((count, w.N_CHANNELS, padded, padded), dtype=torch.uint8, pin_memory=True)
            self.maps = self._maps_buf.numpy()
        else:
            self._maps_buf = None
            self.maps = np.zeros((count, w.N_CHANNELS, padded, padded), np.uint8)
        self.stats = np.zeros((count, n, w.N_STATS), np.float32)
        self.all_actions = np.zeros((count, n), np.int64)
        self.all_signals = np.zeros((count, n), np.int64)
        self.actions = self.all_actions[0]
        self.reward = np.zeros((count, n), np.float32)
        self.done = np.zeros((count, n), np.bool_)
        self._cpu_reflex_ver = None
        self._cpu_reflex = None
        self._cpu_voice_ver = None
        self._cpu_macro_hwc = None
        self._cpu_cereb_hwc = np.zeros((1, 1, 1, MESSAGES), np.float32)
        self._cpu_has_cereb = False
        self.all_known = torch.zeros(count, KNOWN, self.map_size, self.map_size, device=self.device)
        self._singles = torch.tensor(SINGLES, device=self.device)
        self.view = torch.zeros(count, OVERMIND_CHANNELS, self.n_regions, self.n_regions, device=self.device)
        self.fine_view = torch.zeros(count, KNOWN + 2, self.n_fine, self.n_fine, device=self.device)
        self.aura = torch.zeros(count, 1, self.n_fine, self.n_fine, device=self.device)
        self.brood_aura = torch.zeros(count, w.CEREBRATE_BROODS, self.n_fine, self.n_fine, device=self.device)
        self._has_aura = False
        self.overmind_voice_on = OVERMIND_DRONE_VOICE
        # Which drones act in inference mode. None = follow each loaded checkpoint's own "drone_policy".
        self._starter_kits_override = use_starter_kits
        self.use_starter_kits = USE_STARTER_KITS if use_starter_kits is None else bool(use_starter_kits)
        self.sample_kits = False
        self.kit_noise_scale = 1.0
        self.lean_shift = None  # (worlds, LEANS) added to what the Overmind leans towards, likewise
        self.kit_shift = None  # (worlds, Core or Cerebrate, KIT_DIM) added to every kit while something is tried in copied games
        self.echo = False  # whether the Overmind hears its own earlier forecasts, as brains from before v32 learned to
        self.crawl = False  # whether Cerebrates may move. Follows the checkpoint: older brains never learned to
        self.voice = False  # whether Cerebrates call their drones to places. Follows the checkpoint too
        self.place_explore = 0.0  # share of orders sent to a random region while recording
        self.freeze_overmind = False
        self._mind_channels = torch.tensor(MIND_CHANNELS, device=self.device)
        self._cereb_w_ch = torch.tensor(CEREB_W_CHANNELS, device=self.device, dtype=torch.long)
        self._cereb_f_ch = torch.tensor(CEREB_F_CHANNELS, device=self.device, dtype=torch.long)
        centers = torch.arange(self.n_fine, device=self.device, dtype=torch.float32) * CEREBRATE_CELL + CEREBRATE_CELL * 0.5
        self._fine_y, self._fine_x = centers[:, None], centers[None, :]
        self._init_node_kit_state(count)
        self.all_moods = torch.zeros(count, MESSAGES, self.n_regions, self.n_regions, device=self.device)
        self.heard = torch.zeros_like(self.all_moods)
        self.c_moods = torch.zeros(count, MESSAGES, self.n_fine, self.n_fine, device=self.device)
        self.c_heard = torch.zeros_like(self.c_moods)
        self.raw, self.scatter = torch.zeros_like(self.all_moods), torch.zeros_like(self.all_moods)
        self.c_raw = torch.zeros_like(self.c_moods)
        self.c_scatter = torch.zeros_like(self.c_moods)
        self.recall = torch.zeros(count, self.n_tokens, recall_size, device=self.device)
        self.temporal_kv = None
        self.temporal_kv_valid = None
        self.since_thought = THOUGHT_EVERY

        # Absorbed multi-horizon Seer state (computed directly by Overmind.forecast_head).
        self.patience = 1.0 - THOUGHT_EVERY / np.array(HORIZONS, dtype=np.float64)
        self.forecast = np.zeros((count, len(HORIZONS)), dtype=np.float64)
        self.surprise = np.zeros((count, len(HORIZONS)), dtype=np.float64)
        self.crowd, self.crowd_ticks = np.zeros(count), 0
        self.last_losses = np.stack([s.losses for s in self.worlds])
        self.thoughts = 0

        self.broods = [0] * count
        self.last_laid = np.array([s.clock[w.TICK] for s in self.worlds], np.int64)
        self.brood_rounds = 0
        self.payback = [None] * w.N_BROODS  # kept as empty read-only placeholder for viewer compatibility
        self.last_clutch = None
        self.wishes = torch.zeros(w.N_BROODS, self.n_regions, self.n_regions, device=self.device)
        # Centralized Overmind 5-year external acquisition & individual credit state.
        self.ep_start_bio = np.array([swarm_biomass(s) for s in self.worlds], dtype=np.float64)
        self.ep_start_acq = np.array([w.total_acquired(s) for s in self.worlds], dtype=np.float64)
        self.last_hive_value = torch.zeros(count, device=self.device)
        self.last_reg_value = torch.zeros((count, self.n_regions, self.n_regions), device=self.device)
        self.last_forecast = torch.zeros((count, len(HORIZONS)), device=self.device)
        self.last_lay = None
        self.rollout_reset_mask = torch.zeros((THOUGHTS, count), device=self.device, dtype=torch.bool)
        self.settled_ctx_g = None
        self.settled_ctx_s = None
        self.settled_raw = None
        self.settled_c_raw = None
        self.hive_advantage = torch.zeros((THOUGHTS, count), device=self.device)
        self.hive_target = torch.zeros((THOUGHTS, count), device=self.device)
        self.reg_advantage = torch.zeros((THOUGHTS, count, self.n_regions, self.n_regions), device=self.device)
        self.reg_target = torch.zeros((THOUGHTS, count, self.n_regions, self.n_regions), device=self.device)
        self.forecast_target = torch.zeros((THOUGHTS, count, len(HORIZONS)), device=self.device)
        self.regular_mask = torch.tensor([s.drill[0] == 0 for s in self.worlds], device=self.device, dtype=torch.bool)

    def _reset_world(self, k: int, *, seed: int | None = None):
        """Reset world `k` to a fresh island at t=0 after a completed or defeated 5-year episode."""
        if seed is None:
            seed = self._next_seed
            self._next_seed += 1
        s = w.new_world(seed, map_size=self.map_size)
        s.clock[w.STRICT_EPISODE] = 1 if self.episode_ticks > 0 else 0
        self.worlds[k] = s
        if k == 0:
            self.world = s
        self.caches[k] = w.new_cache(self.map_size)
        self.all_known[k].zero_()
        self.recall[k].zero_()
        if self.temporal_kv is not None and self.temporal_kv.shape[2] > k:
            self.temporal_kv[:, :, k].zero_()
        if self.temporal_kv_valid is not None and self.temporal_kv_valid.shape[0] > k:
            self.temporal_kv_valid[k].zero_()
        self.all_moods[k].zero_()
        self.heard[k].zero_()
        self.c_moods[k].zero_()
        self.c_heard[k].zero_()
        self.forecast[k] = 0.0
        self.surprise[k] = 0.0
        self.last_losses[k] = 0
        self.last_laid[k] = 0
        self.broods[k] = 0
        self.ep_start_bio[k] = swarm_biomass(s)
        self.ep_start_acq[k] = w.total_acquired(s)
        self._reset_node_kit_world(k)
        self._cpu_voice_ver = None

    @property
    def kits_live(self) -> bool:
        """True when Starter-Kits really drive the drones (live PPO always acts with the per-morph template nets)."""
        return bool(self.use_starter_kits and not self.learning)

    @property
    def drone_policy(self) -> str:
        """The drone policy being executed right now, as persisted in checkpoints: "kit" or "legacy"."""
        return "kit" if self.kits_live else "legacy"

    def _adopt_drone_policy(self, data: dict, override: bool | None = None):
        """Run a checkpoint with the drones it was trained for, unless the caller explicitly asks otherwise."""
        if override is None:
            override = self._starter_kits_override
        self.use_starter_kits = data["drone_policy"] == "kit" if override is None else bool(override)
        self.crawl = bool(data["crawl"])
        self.voice = bool(data["voice"])
        self.echo = bool(data["echo"])

    def _init_node_kit_state(self, count: int):
        """Allocate per-world, per-node Starter-Kit DNA, Grade Memory, and local Cerebrate rally buffers."""
        self.node_kit_raw = np.zeros((count, w.MAX_NODES, KIT_DIM), dtype=np.float32)
        self.node_kit_exec = np.zeros((count, w.MAX_NODES, KIT_DIM), dtype=np.float32)
        self.node_kit_active = np.zeros((count, w.MAX_NODES), dtype=np.bool_)
        self.node_kit_birth_brood = np.full((count, w.MAX_NODES), -1, dtype=np.int64)
        self.node_last_review = np.full((count, w.MAX_NODES), -1, dtype=np.int64)
        self.node_grade_mem = np.zeros((count, w.MAX_NODES, GRADE_MEM_DIM), dtype=np.float32)
        self.node_grade_raw = np.zeros((count, w.MAX_NODES, 9), dtype=np.float32)
        # Raw grade ledger per node: [last_g, prev_g, ema_g, best_g, last_r, prev_r, ema_r, has_g, has_prev]
        self.node_prev_acq = np.zeros((count, w.MAX_NODES), dtype=np.float32)
        self.node_prev_worth = np.zeros((count, w.MAX_NODES), dtype=np.float32)
        self.node_prev_reg_worth = np.zeros((count, w.MAX_NODES), dtype=np.float32)
        self.node_prev_pop = np.zeros((count, w.MAX_NODES), dtype=np.float32)
        self.node_reg_acq_acc = np.zeros((count, w.MAX_NODES), dtype=np.float32)
        self.node_reviews = np.zeros((count, w.MAX_NODES), dtype=np.int32)
        self.node_rally = np.zeros((count, w.MAX_NODES, self.n_fine, self.n_fine, 4), dtype=np.float32)
        self.node_has_rally = np.zeros((count, w.MAX_NODES), dtype=np.bool_)
        self._last_kit_events = []
        self.unit_order = np.empty((count, w.MAX_UNITS, 3), dtype=np.float32)  # spot (y, x), -1 for none, and stance
        self.unit_order[:] = NO_ORDER
        self.node_wishes = np.zeros((count, w.MAX_NODES, len(REWARDS)), dtype=np.float32)  # what each reward is worth to it
        self.node_wishes_raw, self.node_wishes_usual = np.zeros_like(self.node_wishes), np.zeros_like(self.node_wishes)
        self.node_dest = np.full((count, w.MAX_NODES), -1, dtype=np.int64)  # ordered region, -1 = none
        self.node_places = np.zeros((count, w.MAX_NODES, self.n_regions ** 2), dtype=np.bool_)  # what it could choose from

    def _reset_node_kit_world(self, k: int):
        self.node_kit_raw[k].fill(0.0)
        self.node_kit_exec[k].fill(0.0)
        self.node_kit_active[k].fill(False)
        self.node_kit_birth_brood[k].fill(-1)
        self.node_last_review[k].fill(-1)
        self.node_grade_mem[k].fill(0.0)
        self.node_grade_raw[k].fill(0.0)
        self.node_prev_acq[k].fill(0.0)
        self.node_prev_worth[k].fill(0.0)
        self.node_prev_reg_worth[k].fill(0.0)
        self.node_prev_pop[k].fill(0.0)
        self.node_reg_acq_acc[k].fill(0.0)
        self.node_reviews[k].fill(0)
        self.node_rally[k].fill(0.0)
        self.node_has_rally[k].fill(False)
        self.node_dest[k].fill(-1)
        self.unit_order[k] = NO_ORDER

    def _retire_node_kits(self, n: int):
        """Drop kits that are not driving drones, so every living node gets a fresh one once kits act again."""
        self.node_kit_raw[:n].fill(0.0)
        self.node_kit_exec[:n].fill(0.0)
        self.node_kit_active[:n].fill(False)
        self.node_last_review[:n].fill(-1)
        self.node_has_rally[:n].fill(False)
        self.unit_order[:n] = NO_ORDER

    def _restore_node_kits(self, data: dict, pairs) -> bool:
        """Restore saved Starter-Kits and Grade Memory for (world, saved_world) index pairs."""
        raw = data.get("node_kit_raw")
        if raw is None or tuple(raw.shape[1:]) != (w.MAX_NODES, KIT_DIM):
            return False
        for attr in NODE_KIT_STATE:
            if attr not in data:
                continue
            own, saved = getattr(self, attr), data[attr].cpu().numpy()
            if saved.shape[1:] != own.shape[1:]:
                continue
            for dst, src in pairs:
                if src < len(saved):
                    own[dst] = saved[src]
        for dst, _ in pairs:
            self.node_kit_exec[dst] = (KIT_BOUND * np.tanh(self.node_kit_raw[dst])).astype(np.float32)
        return True

    def _kit_influence(self, wi: int = 0) -> float:
        """Mean strength [0, 1] of the kit weights in use by one world's living nodes (0 = drones act at random)."""
        used = [self.node_kit_exec[wi, ni][CORE_KIT_MASK] if ni == 0 else self.node_kit_exec[wi, ni]
                for ni in np.flatnonzero(self.node_kit_active[wi])]
        return float(np.abs(np.concatenate(used)).mean() / KIT_BOUND) if used else 0.0

    def kit_rally_field(self, wi: int = 0, role: int | None = None) -> np.ndarray:
        """(F, F, 4) strongest Cerebrate rally (w_dy, w_dx, f_dy, f_dx) per fine cell, optionally of one brood role."""
        out = np.zeros((self.n_fine, self.n_fine, 4), dtype=np.float32)
        s = self.worlds[wi]
        for ni in np.flatnonzero(self.node_has_rally[wi] & s.n_alive):
            if role is not None and int(s.n_role[ni]) != role:
                continue
            rally = self.node_rally[wi, ni]
            for c in (0, 2):
                stronger = np.hypot(rally[..., c], rally[..., c + 1]) > np.hypot(out[..., c], out[..., c + 1])
                out[stronger, c:c + 2] = rally[stronger, c:c + 2]
        return out

    def _accumulate_node_reg_acq(self, world_indices):
        """Accumulate each living node's regional acquired biomass since the last thought before zeroing."""
        n_reg = self.n_regions
        for wi in world_indices:
            s = self.worlds[wi]
            for ni in range(w.MAX_NODES):
                if s.n_alive[ni] and self.node_kit_active[wi, ni]:
                    ry = min(n_reg - 1, max(0, int(s.n_y[ni]) // REGION))
                    rx = min(n_reg - 1, max(0, int(s.n_x[ni]) // REGION))
                    self.node_reg_acq_acc[wi, ni] += float(s.bio_acquired[ry, rx]) / 100.0

    def _sample_kit_noise(self, n_events: int, device, dtype):
        return torch.randn((n_events, KIT_DIM), device=device, dtype=dtype)

    @torch.no_grad()
    def _review_node_kits(self, n: int, whole: torch.Tensor, thought_tok: torch.Tensor,
                          worth: torch.Tensor, reg_worth: torch.Tensor):
        """Issue birth Starter-Kits and 512-tick Grade-Memory-conditioned fresh kit replacements."""
        self._last_kit_events = []
        if not (self.kits_live and self.overmind_on):
            self._retire_node_kits(n)
            return
        n_reg = self.n_regions
        worth_np = worth.detach().float().cpu().numpy()
        reg_w_np = reg_worth.detach().float().cpu().numpy()

        pending = []  # (wi, ni, reg_idx, node_feat_np, grade_mem_np, prev_kit_np)
        for wi in range(n):
            s = self.worlds[wi]
            if s.clock[w.STRICT_EPISODE] != 0 and s.clock[w.DEFEATED] != 0:
                continue
            tick = int(s.clock[w.TICK])
            acq_now = float(w.total_acquired(s))
            w_now = float(worth_np[wi])
            # Count living drones owned by each node slot once per world.
            alive_u = s.u_alive
            owners = s.u_owner[alive_u]
            owner_counts = np.zeros(w.MAX_NODES, dtype=np.float32)
            valid_o = owners[(owners >= 0) & (owners < w.MAX_NODES)]
            if len(valid_o):
                owner_counts = np.bincount(valid_o, minlength=w.MAX_NODES).astype(np.float32)

            # Process Core (ni=0) before Cerebrates (1..9) so Cerebrates immediately see Core's latest grade.
            for ni in range(w.MAX_NODES):
                if not s.n_alive[ni]:
                    self.node_kit_active[wi, ni] = False
                    self.node_has_rally[wi, ni] = False
                    continue
                ry = min(n_reg - 1, max(0, int(s.n_y[ni]) // REGION))
                rx = min(n_reg - 1, max(0, int(s.n_x[ni]) // REGION))
                reg_idx = ry * n_reg + rx
                rw_now = float(reg_w_np[wi, ry, rx])
                brood_id = int(s.n_brood[ni]) if ni > 0 else 0
                is_new = (not self.node_kit_active[wi, ni]) or (ni > 0 and self.node_kit_birth_brood[wi, ni] != brood_id)
                is_due = (not is_new) and (tick - int(self.node_last_review[wi, ni]) >= KIT_REVIEW_TICKS)
                if not (is_new or is_due):
                    continue

                if is_new:
                    self.node_kit_raw[wi, ni].fill(0.0)
                    self.node_kit_exec[wi, ni].fill(0.0)
                    self.node_grade_raw[wi, ni].fill(0.0)
                    self.node_grade_mem[wi, ni].fill(0.0)
                    self.node_reviews[wi, ni] = 0
                    self.node_prev_acq[wi, ni] = acq_now
                    self.node_prev_worth[wi, ni] = w_now
                    self.node_prev_reg_worth[wi, ni] = rw_now
                    self.node_prev_pop[wi, ni] = owner_counts[ni]
                    self.node_reg_acq_acc[wi, ni] = 0.0
                    self.node_kit_active[wi, ni] = True
                    self.node_kit_birth_brood[wi, ni] = brood_id
                else:
                    # Close completed 512-tick window with AlphaZero-style unified global & regional grades.
                    g_grade = (acq_now - float(self.node_prev_acq[wi, ni])) + (w_now - float(self.node_prev_worth[wi, ni]))
                    r_grade = float(self.node_reg_acq_acc[wi, ni]) + (rw_now - float(self.node_prev_reg_worth[wi, ni]))
                    pop_delta = (float(owner_counts[ni]) - float(self.node_prev_pop[wi, ni])) / 20.0
                    raw = self.node_grade_raw[wi, ni]
                    has_g = raw[7] > 0.5
                    prev_g = float(raw[0]) if has_g else g_grade
                    prev_r = float(raw[4]) if has_g else r_grade
                    ema_g = (0.65 * float(raw[2]) + 0.35 * g_grade) if has_g else g_grade
                    ema_r = (0.65 * float(raw[6]) + 0.35 * r_grade) if has_g else r_grade
                    best_g = max(float(raw[3]), g_grade) if has_g else g_grade
                    raw[0], raw[1], raw[2], raw[3] = g_grade, prev_g, ema_g, best_g
                    raw[4], raw[5], raw[6] = r_grade, prev_r, ema_r
                    raw[7] = 1.0
                    raw[8] = 1.0 if has_g else 0.0
                    self.node_reviews[wi, ni] += 1
                    self.node_prev_acq[wi, ni] = acq_now
                    self.node_prev_worth[wi, ni] = w_now
                    self.node_prev_reg_worth[wi, ni] = rw_now
                    self.node_prev_pop[wi, ni] = owner_counts[ni]
                    self.node_reg_acq_acc[wi, ni] = 0.0
                    # Populate smooth O(1) Grade Memory vector (including Overmind worth & Core baseline).
                    core_last_g = float(self.node_grade_raw[wi, 0, 0])
                    delta_g = (g_grade - prev_g) if raw[8] > 0.5 else 0.0
                    delta_r = (r_grade - prev_r) if raw[8] > 0.5 else 0.0
                    gm = self.node_grade_mem[wi, ni]
                    gm[0] = math.asinh(g_grade)
                    gm[1] = math.asinh(prev_g)
                    gm[2] = math.asinh(delta_g)
                    gm[3] = math.asinh(ema_g)
                    gm[4] = math.asinh(best_g)
                    gm[5] = math.asinh(r_grade)
                    gm[6] = math.asinh(prev_r)
                    gm[7] = math.asinh(delta_r)
                    gm[8] = math.asinh(ema_r)
                    gm[9] = math.log1p(max(0.0, float(s.n_inflow[ni]))) / 4.0
                    gm[10] = float(np.clip(pop_delta, -3.0, 3.0))
                    gm[11] = math.asinh(w_now)
                    gm[12] = math.asinh(rw_now)
                    gm[13] = math.asinh(core_last_g)

                if is_new:
                    # Even at birth, feed Overmind's current global worth, local regional worth, and Core baseline.
                    gm = self.node_grade_mem[wi, ni]
                    gm[11] = math.asinh(w_now)
                    gm[12] = math.asinh(rw_now)
                    gm[13] = math.asinh(float(self.node_grade_raw[wi, 0, 0]))

                # Build node feature vector (8 floats).
                nf = np.zeros(NODE_KIT_FEAT_DIM, dtype=np.float32)
                nf[0] = 1.0 if ni == 0 else 0.0
                max_hp = w.CORE_HP if ni == 0 else w.OUTPOST_HP
                nf[1] = float(np.clip(s.n_hp[ni] / max(1e-6, max_hp), 0.0, 1.0))
                nf[2] = float(min(1.0, s.n_age[ni] / max(1.0, float(w.YEAR))))
                nf[3] = math.log1p(max(0.0, float(s.n_inflow[ni]))) / 4.0
                nf[4] = min(2.0, float(owner_counts[ni]) / 20.0)
                if ni > 0 and 1 <= int(s.n_role[ni]) <= w.CEREBRATE_BROODS:
                    nf[5 + int(s.n_role[ni]) - 1] = 1.0

                prev_k = self.node_kit_raw[wi, ni].copy()
                gm_copy = self.node_grade_mem[wi, ni].copy()
                pending.append((wi, ni, reg_idx, nf, gm_copy, prev_k, tick))

        if not pending:
            return

        w_idx = torch.tensor([p[0] for p in pending], device=self.device, dtype=torch.long)
        r_idx = torch.tensor([p[2] for p in pending], device=self.device, dtype=torch.long)
        w_tok = whole[w_idx]
        r_tok = thought_tok[w_idx, r_idx]
        nf_t = torch.from_numpy(np.stack([p[3] for p in pending])).to(self.device, dtype=w_tok.dtype)
        gm_t = torch.from_numpy(np.stack([p[4] for p in pending])).to(self.device, dtype=w_tok.dtype)
        pk_t = torch.from_numpy(np.stack([p[5] for p in pending])).to(self.device, dtype=w_tok.dtype)

        mu, std = self.brain.overmind.generate_kit(w_tok, r_tok, nf_t, gm_t, pk_t)
        if self.sample_kits and self.kit_noise_scale > 0.0:
            kit_raw = mu + (std * self.kit_noise_scale) * self._sample_kit_noise(len(pending), mu.device, mu.dtype)
        else:
            kit_raw = mu
        kit_raw_np = kit_raw.detach().float().cpu().numpy()
        if self.kit_shift is not None:
            kit_raw_np = kit_raw_np + self.kit_shift[[p[0] for p in pending], [int(p[1] > 0) for p in pending]]
        kit_exec_np = (KIT_BOUND * np.tanh(kit_raw_np)).astype(np.float32)

        for idx, (wi, ni, reg_idx, nf, gm_copy, prev_k, tick) in enumerate(pending):
            self.node_kit_raw[wi, ni] = kit_raw_np[idx]
            self.node_kit_exec[wi, ni] = kit_exec_np[idx]
            self.node_last_review[wi, ni] = tick
            self._last_kit_events.append((wi, ni, reg_idx, nf, gm_copy, prev_k, kit_raw_np[idx].copy()))
        self._order_places(pending, whole, thought_tok)
        self._set_wishes(pending, w_tok, r_tok, nf_t, gm_t)

    @torch.no_grad()
    def _compute_kit_cereb_fields(self, n: int, fine_obs: torch.Tensor):
        """Compute smooth per-Cerebrate (w_dy, w_dx, f_dy, f_dx) rally fields inside each node's aura."""
        self.node_has_rally[:n].fill(False)
        if not (self.kits_live and self.overmind_on and self.cerebrates_on):
            return
        cer_r = float(w._cerebrate_radius(self.map_size))
        w_list, n_list, y_list, x_list, ww_list, wf_list = [], [], [], [], [], []
        c_off = CEREB_KIT_OFFSET
        nw_ch = len(CEREB_W_CHANNELS)
        for wi in range(n):
            s = self.worlds[wi]
            for ni in range(1, w.MAX_NODES):
                if not s.n_alive[ni]:
                    continue
                cf = self.node_kit_exec[wi, ni, c_off:c_off + CEREB_KIT_DIM]
                if not np.any(np.abs(cf) > 1e-6):
                    continue
                w_list.append(wi)
                n_list.append(ni)
                y_list.append(float(s.n_y[ni]))
                x_list.append(float(s.n_x[ni]))
                ww_list.append(cf[:nw_ch])
                wf_list.append(cf[nw_ch:])
        if not w_list:
            return
        dev = fine_obs.device
        wi_t = torch.tensor(w_list, device=dev, dtype=torch.long)
        ys_t = torch.tensor(y_list, device=dev, dtype=torch.float32)[:, None, None]
        xs_t = torch.tensor(x_list, device=dev, dtype=torch.float32)[:, None, None]
        ww_t = torch.from_numpy(np.stack(ww_list)).to(dev, dtype=torch.float32)  # (M, 5)
        wf_t = torch.from_numpy(np.stack(wf_list)).to(dev, dtype=torch.float32)  # (M, 5)
        ch_w = fine_obs[wi_t][:, self._cereb_w_ch].float()  # (M, 5, F, F)
        ch_f = fine_obs[wi_t][:, self._cereb_f_ch].float()  # (M, 5, F, F)
        dist = torch.hypot(self._fine_y[None] - ys_t, self._fine_x[None] - xs_t)
        aura = ((cer_r - dist) / 8.0).clamp_(0.0, 1.0)  # (M, F, F)
        p_w = (ch_w * ww_t[:, :, None, None]).sum(dim=1) * aura
        p_f = (ch_f * wf_t[:, :, None, None]).sum(dim=1) * aura
        pot = torch.stack((p_w, p_f), dim=1)  # (M, 2, F, F)
        pot = F.avg_pool2d(pot, 3, stride=1, padding=1)
        pot = F.avg_pool2d(pot, 3, stride=1, padding=1)
        pad = F.pad(pot, (1, 1, 1, 1), mode="replicate")
        dy = 0.5 * (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1])
        dx = 0.5 * (pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2])
        rally = torch.tanh(2.0 * torch.stack((dy[:, 0], dx[:, 0], dy[:, 1], dx[:, 1]), dim=-1)) * aura.unsqueeze(-1)
        rally_np = rally.cpu().numpy().astype(np.float32)
        for idx, (wi, ni) in enumerate(zip(w_list, n_list)):
            self.node_rally[wi, ni] = rally_np[idx]
            self.node_has_rally[wi, ni] = True

    def _new_optimizers(self):
        """Drones and the Overmind learn at their own pace. The Overmind's gradients are tiny, so
        its epsilon has to be tinier, or most of its thinking would barely move. GRU recall weights
        get mild decoupled weight decay so recurrent eigenvalues stay contractive over long lives."""
        recall_w = [p for name, p in self.brain.named_parameters()
                    if name.startswith("overmind.recall.weight")]
        think_w = [p for name, p in self.brain.named_parameters()
                   if name.startswith(("overmind.think.block.", "overmind.temporal.layers.")) and p.ndim >= 2]
        decay_ids = {id(p) for p in recall_w} | {id(p) for p in think_w}
        mind = [p for name, p in self.brain.named_parameters()
                if name.startswith(("overmind.", "cerebrate.", "t_film_w")) and id(p) not in decay_ids]
        mind_ids = {id(p) for p in mind} | decay_ids
        drones = [p for p in self.brain.parameters() if id(p) not in mind_ids]
        mind_rate = XL_LEARNING_RATE if self.size in ("xl", "xxl") else LEARNING_RATE
        fused = self.device.type == "cuda"
        self.optimizers = [
            torch.optim.Adam(drones, DRONE_LEARNING_RATE, eps=1e-5, fused=fused),
            torch.optim.AdamW([
                {"params": mind, "weight_decay": 0.0},
                {"params": recall_w, "weight_decay": RECALL_WEIGHT_DECAY},
                {"params": think_w, "weight_decay": THINK_WEIGHT_DECAY},
            ], mind_rate, eps=1e-8, fused=fused),
        ]

    # The real world's share of the Overmind's state, for the viewer.
    @property
    def known(self):
        return self.all_known[0]

    @property
    def moods(self):
        return self.all_moods[:1]

    @property
    def tactical_moods(self):
        macro = F.interpolate(self.all_moods[:1], size=(self.n_fine, self.n_fine),
                              mode="bilinear", align_corners=False)
        return macro + self.c_moods[:1]

    @property
    def outlook(self):
        """Biomass the Overmind expects in the real world over each horizon (1 season, 1 year, 5 years)."""
        return np.maximum(0, self.forecast[0] * CROWD)

    @property
    def dread(self):
        """Danger gauge [0, 1] comparing expected 1-season remaining intake against healthy seasonal intake."""
        if self.world.clock[w.STRICT_EPISODE] != 0 and self.world.clock[w.DEFEATED] != 0:
            return 1.0
        # Healthy baseline scales gently with current stock (min 25 biomass/season).
        baseline = max(25.0, swarm_biomass(self.world) * CROWD)
        return float(np.clip(1.0 - self.outlook[0] / baseline, 0.0, 1.0))

    # --- living ------------------------------------------------------------

    def _active_worlds(self):
        """When watching with learning off, pause hidden dream worlds for a ~4x speedup."""
        return 1 if (not self.learning and self._has_dreams) else len(self.worlds)

    def _feel(self):
        n = self._active_worlds()
        # feel_cached is ~20 us/world: sequential beats ThreadPoolExecutor wakeup overhead by >2x.
        for k in range(n):
            w.feel_cached(self.worlds[k], self.caches[k], self.stats[k])

    def _survey(self):
        n = self._active_worlds()
        if n == 1:
            w.survey_cached(self.worlds[0], self.caches[0], self.maps[0])
        else:
            list(self.pool.map(w.survey_cached, self.worlds[:n], self.caches[:n], self.maps[:n]))
        if self._maps_buf is not None:
            return self._maps_buf[:n].to(self.device, non_blocking=True)
        return torch.from_numpy(self.maps[:n]).to(self.device)

    def _step(self):
        n = self._active_worlds()
        if n == 1:
            w.step_cached(self.worlds[0], self.caches[0], self.all_actions[0], self.all_signals[0],
                          self.reward[0], self.done[0])
        else:
            list(self.pool.map(w.step_cached, self.worlds[:n], self.caches[:n], self.all_actions[:n],
                               self.all_signals[:n], self.reward[:n], self.done[:n]))

    def _sync_cpu_inference(self, n):
        """Keep tiny CPU copies of per-template drone reflex weights and voices in sync via version counters."""
        b = self.brain
        rver = (b.t_reflex_w._version, b.t_reflex_b._version, b.t_film_w._version,
                b.t_act_w._version, b.t_act_b._version, b.t_sig_w._version, b.t_sig_b._version)
        if rver != self._cpu_reflex_ver:
            self._cpu_reflex = (
                np.ascontiguousarray(b.t_reflex_w.detach().float().cpu().numpy().transpose(0, 2, 1)),
                np.ascontiguousarray(b.t_reflex_b.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.t_film_w.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.t_act_w.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.t_act_b.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.t_sig_w.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.t_sig_b.detach().float().cpu().numpy()),
            )
            self._cpu_reflex_ver = rver
        has_c = self.overmind_on and self.cerebrates_on and self._has_aura
        vver = (n, self.heard._version, self.c_heard._version, has_c)
        if vver != self._cpu_voice_ver:
            self._cpu_macro_hwc = self.heard[:n].detach().permute(0, 2, 3, 1).contiguous().cpu().numpy()
            if has_c:
                self._cpu_cereb_hwc = self.c_heard[:n].detach().permute(0, 2, 3, 1).contiguous().cpu().numpy()
            self._cpu_has_cereb = has_c
            self._cpu_voice_ver = vver

    def _remember(self, maps):
        """Refresh the shared memory wherever a drone or a nest is looking right now."""
        n, v = maps.shape[0], w.VIEW
        eyes = (maps[:, 3:4] > 0) | (maps[:, w.NEST_CHANNEL:w.NEST_CHANNEL + 1] > 0)

        def expand(mask, radius, pad):
            # A square max filter is separable: two short scans give exactly the same visibility.
            width = 2 * radius + 1
            rows = F.max_pool2d(mask.float(), (1, width), stride=1, padding=(0, pad))
            return F.max_pool2d(rows, (width, 1), stride=1, padding=(pad, 0))

        seen = expand(eyes, v, 0)  # also trims the padding
        # Higher Sight traits unlock wider Overmind vision rings (7 and 10 tiles).
        sight = maps[:, w.SIGHT_CHANNEL:w.SIGHT_CHANNEL + 1, v:-v, v:-v]
        seen = torch.maximum(seen, expand(sight >= 90, w.MED_VIEW, w.MED_VIEW))
        seen = torch.maximum(seen, expand(sight >= 180, w.FAR_VIEW, w.FAR_VIEW))
        now = maps[:, :, v:-v, v:-v] * self.brain.scale
        now[:, 7:9].add_(self.brain.shift[:, 7:9])
        known = self.all_known[:n]
        for channels in TRANSIENT_SLICES:
            known[:, channels].mul_(TRANSIENT_DECAY)
        visible = seen > 0
        remembered = known[:, :w.AGE_CHANNEL]
        torch.where(visible, now[:, :w.AGE_CHANNEL], remembered, out=remembered)
        # Live nervous-system link: the Overmind always knows which Core/Cerebrate nodes are alive (no dead ghosts).
        known[:, w.NEST_CHANNEL] = now[:, w.NEST_CHANNEL]
        # Live telemetry belongs to the current linked bodies & nests. Feral drones stay seen-only.
        known[:, w.AGE_CHANNEL:w.FERAL_CHANNEL] = now[:, w.AGE_CHANNEL:w.FERAL_CHANNEL]
        known[:, w.EGG_PROGRESS_CHANNEL] *= seen[:, 0]
        feral = known[:, w.FERAL_CHANNEL]
        torch.where(visible[:, 0], now[:, w.FERAL_CHANNEL], feral, out=feral)
        known[:, w.NODE_ROLE_CHANNEL:-1] = now[:, w.NODE_ROLE_CHANNEL:]
        known[:, -1:] = torch.maximum(known[:, -1:] * FORGETTING, seen)
        return seen

    def _situation(self, s):
        angle = 2 * np.pi * s.clock[w.TICK] / w.YEAR
        day_angle = 2 * np.pi * s.clock[w.TICK] / w.DAY_LENGTH
        pop = int(s.u_alive.sum())
        camps = float((s.colonies[:, 0] > 0).sum()) / w.MAX_COLONIES
        ep_prog = min(1.0, float(s.clock[w.TICK]) / max(1, self.episode_ticks)) if self.episode_ticks > 0 else 0.0
        return (np.sin(angle), np.cos(angle), np.sin(day_angle), np.cos(day_angle),
                pop / 200, s.store[0] / w.STORE_CAP, s.e_alive.sum() / 60,
                s.u_kind[s.u_alive].sum() / max(1, pop), (s.n_alive.sum() - 1) / (w.MAX_NODES - 1),
                s.clock[w.STALKERS_ON], s.clock[w.GUARDIANS_ON], s.clock[w.COLONIES_ON], camps, ep_prog)

    @staticmethod
    def _anger(s):
        """How far humanity is on its way to total war: every camp it loses makes it angrier, from 0 to 1."""
        return min(1.0, float(s.counters[w.CAMPS_SACKED]) / w.COLONY_TOTAL_WAR_CAMPS)

    def _strains(self, worlds=None):
        """What share of the hive belongs to each caste and brood banner."""
        worlds = self.worlds if worlds is None else worlds
        out = np.zeros((len(worlds), 2 * w.STRAINS))
        for row, s in zip(out, worlds):
            linked = s.u_alive & (s.u_owner >= 0)
            who = s.u_kind[linked] * w.STRAINS + s.u_strain[linked]
            row[:] = np.bincount(who, minlength=2 * w.STRAINS) / max(1, int(s.u_alive.sum()))
        return out

    @staticmethod
    def _demographics(s, previous_losses):
        """Current replacement needs, incubating brood pipeline, feral share, and active Cerebrate banners."""
        linked = s.u_alive & (s.u_owner >= 0)
        due = linked & (s.u_max_age - s.u_age <= w.REPLACEMENT_WINDOW)
        eggs = s.e_alive & (s.e_kind != w.OUTPOST) & (s.e_owner >= 0)
        retiring = s.u_kind[due] * w.STRAINS + s.u_strain[due]
        incoming = s.e_kind[eggs] * w.STRAINS + s.e_strain[eggs]
        pop = max(1, int(s.u_alive.sum()))
        free_share = np.count_nonzero(s.u_alive & (s.u_brood == 0)) / pop
        feral_share = np.count_nonzero(s.u_alive & (s.u_owner < 0)) / pop
        roles = s.n_role[1:][s.n_alive[1:]]
        roles = roles[(roles >= 1) & (roles <= w.CEREBRATE_BROODS)]
        banners = np.bincount(roles - 1, minlength=w.CEREBRATE_BROODS) / 3.0
        losses = np.maximum(0, s.losses - previous_losses)
        previous_losses[:] = s.losses
        return np.concatenate((np.bincount(retiring, minlength=2 * w.STRAINS) / 10,
                               np.bincount(incoming, minlength=2 * w.STRAINS) / 10,
                               np.log1p(losses).ravel(),
                               [free_share, s.reserve[0] / w.SAVING_RESERVE,
                                np.log1p(s.n_inflow[s.n_alive].sum()) / 4, feral_share],
                               banners))

    def _mean_traits(self, worlds=None):
        """Average traits of living workers and living fighters in every world."""
        worlds = self.worlds if worlds is None else worlds
        out = np.full((len(worlds), 2 * w.N_TRAITS), w.DEFAULT_TRAIT, float)
        for row, s in zip(out, worlds):
            for k in (w.WORKER, w.FIGHTER):
                mine = s.u_alive & (s.u_kind == k)
                if mine.any():
                    row[k * w.N_TRAITS:(k + 1) * w.N_TRAITS] = s.u_traits[mine].mean(0)
        return out

    def _cerebrate_aura(self, n=None):
        """Per-Brood smooth [0, 1] tactical auras (n, CEREBRATE_BROODS, F, F) around grown Cerebrates."""
        n = len(self.worlds) if n is None else n
        worlds = self.worlds[:n]
        alive = np.stack([s.n_alive[1:] for s in worlds])
        if not alive.any():
            return torch.zeros(n, w.CEREBRATE_BROODS, self.n_fine, self.n_fine, device=self.device)
        cer_r = float(w._cerebrate_radius(self.map_size))
        roles = np.stack([s.n_role[1:] for s in worlds])
        coords = np.empty((*alive.shape, 2), np.float32)
        for row, s in zip(coords, worlds):
            row[:, 0], row[:, 1] = s.n_y[1:], s.n_x[1:]
        coords_t = torch.from_numpy(coords).to(self.device, non_blocking=True)
        alive_t = torch.from_numpy(alive).to(self.device, non_blocking=True)
        roles_t = torch.from_numpy(roles).to(self.device, non_blocking=True)
        y, x = coords_t.unbind(-1)
        dist = torch.hypot(self._fine_y - y[..., None, None], self._fine_x - x[..., None, None])
        brood_auras = []
        far = torch.full_like(dist, cer_r + 16.0)
        for b_idx in range(w.CEREBRATE_BROODS):
            b_mask = alive_t & (roles_t == (b_idx + 1))
            d_b = torch.where(b_mask[..., None, None], dist, far)
            a_b = ((cer_r - d_b.amin(1, keepdim=True)) / 8.0).clamp_(0.0, 1.0)
            brood_auras.append(a_b)
        return torch.cat(brood_auras, dim=1)

    def _cerebrate_voice(self, c_raw, aura):
        if not (self.overmind_on and self.cerebrates_on) or c_raw is None:
            return torch.zeros(aura.shape[0], MESSAGES, self.n_fine, self.n_fine,
                               device=aura.device, dtype=aura.dtype)
        a_total = aura.amax(dim=1, keepdim=True) if aura.shape[1] > 1 else aura
        return CEREBRATE_SCALE * c_raw.tanh() * a_total

    def _forward_thought(self, view, recall, kv, kv_valid=None):
        model = self.brain.overmind
        # XXL has a different input shape every thought until its sliding window fills, and
        # per-world reset masks bypass CUDA graphs so post-reset thoughts are strictly exact.
        all_valid = kv_valid is None or bool(kv_valid.all())
        fixed = model.temporal is None or (kv is not None and kv.shape[4] == TEMPORAL_WINDOW - 1 and all_valid)
        if self._use_graph and fixed and not torch.is_grad_enabled():
            key = (model, model.training, len(view), torch.get_float32_matmul_precision())
            if key != self._graph_key:
                self._thought_graph = _ThoughtGraph(view.device)
                self._graph_key = key
            try:
                raw, laying, new_recall, new_kv = self._thought_graph.run(model, view, recall, kv)
                # Graph replay does not execute Python side effects on model._last_kv_valid;
                # construct the exact all-valid mask directly for the fixed-shape graph path.
                new_kv_valid = (
                    torch.ones((len(view), new_kv.shape[4]), device=view.device, dtype=torch.bool)
                    if new_kv is not None else None
                )
                return raw, laying, new_recall, new_kv, new_kv_valid
            except RuntimeError as exc:
                if self._thought_graph.warmups:
                    raise
                self._thought_graph = None
                self._use_graph = False
                warnings.warn(f"CUDA graph unavailable, continuing with eager thoughts: {exc}", RuntimeWarning)
        raw, laying, new_recall, new_kv = model(view[None], recall, kv_cache=kv, kv_valid=kv_valid, return_kv=True)
        if new_kv is not None:
            new_kv_valid = model._last_kv_valid
            if new_kv_valid is None:
                new_kv_valid = torch.ones((len(view), new_kv.shape[4]), device=view.device, dtype=torch.bool)
            else:
                new_kv_valid = new_kv_valid.detach().clone()
        else:
            new_kv_valid = None
        return raw, laying, new_recall, new_kv, new_kv_valid

    def _think(self, maps):
        n = maps.shape[0]
        worlds = self.worlds[:n]
        seen = self._remember(maps)
        self.crowd[:n], self.crowd_ticks = 0, 0
        v = self.view[:n]
        v[:, :KNOWN] = F.avg_pool2d(self.all_known[:n], REGION)
        count = v[:, self._singles] * REGION**2
        v[:, self._singles] = count.sign() * count.abs().log1p()
        weather = torch.from_numpy(np.stack([s.weather for s in worlds])).to(self.device, non_blocking=True)
        weather = weather * seen
        v[:, KNOWN:KNOWN + 2] = F.avg_pool2d(weather, REGION)

        # Strictly local 4x4 view for grown Cerebrates (zero globals, zero memory).
        fv = self.fine_view[:n]
        fv[:, :KNOWN] = F.avg_pool2d(self.all_known[:n], CEREBRATE_CELL)
        fcount = fv[:, self._singles] * CEREBRATE_CELL**2
        fv[:, self._singles] = fcount.sign() * fcount.abs().log1p()
        fv[:, KNOWN:KNOWN + 2] = F.avg_pool2d(weather, CEREBRATE_CELL)
        brood_aura = self._cerebrate_aura(n)
        aura = brood_aura.amax(dim=1, keepdim=True)
        self.brood_aura[:n] = brood_aura
        self.aura[:n] = aura
        self._has_aura = any(s.n_alive[1:].any() for s in worlds)
        # The older per-tile Cerebrate voice speaks only to template drones. Kit drones follow Hive._speak.
        use_cerebrates = self.overmind_on and self.cerebrates_on and self._has_aura and not self.kits_live

        situation = np.array([self._situation(s) for s in worlds], float)
        demographics = np.stack([self._demographics(s, self.last_losses[k]) for k, s in enumerate(worlds)])
        # Hearing itself made the Overmind believe its own mistakes: a forecast that was a little too high raised the next one.
        heard = np.concatenate([self.forecast[:n], self.surprise[:n]], 1) * self.echo
        globals_ = np.concatenate([situation, heard,
                                   self._strains(worlds), self._mean_traits(worlds), demographics,
                                   np.array([[self._anger(s)] for s in worlds])], 1).astype(np.float32)
        v[:, KNOWN + 2:] = torch.from_numpy(globals_).to(self.device, non_blocking=True)[:, :, None, None]

        before = self.recall[:n].clone()
        kv_in = self.temporal_kv
        kv_valid_in = self.temporal_kv_valid
        if kv_in is not None and kv_in.shape[2] != n:
            kv_in = kv_in[:, :, :n] if kv_in.shape[2] > n else None
        if kv_valid_in is not None and kv_valid_in.shape[0] != n:
            kv_valid_in = kv_valid_in[:n] if kv_valid_in.shape[0] > n else None
        use_bf16 = torch.get_float32_matmul_precision() != "highest"
        with torch.autocast(self.device.type, torch.bfloat16, enabled=use_bf16):
            raw, laying, recall, new_kv, new_kv_valid = self._forward_thought(v, before, kv_in, kv_valid_in)
            if use_cerebrates:
                c_raw = self.brain.cerebrate(fv, brood_aura, raw)
            else:
                c_raw = torch.zeros_like(self.c_raw[:n])
        self.raw[:n], self.recall[:n], self.c_raw[:n] = raw.float(), recall.float(), c_raw.float()
        if new_kv is not None:
            if new_kv_valid is None or tuple(new_kv_valid.shape) != (n, new_kv.shape[4]):
                raise RuntimeError(
                    f"Temporal KV validity shape mismatch: expected ({n}, {new_kv.shape[4]}), "
                    f"got {None if new_kv_valid is None else tuple(new_kv_valid.shape)}"
                )
            self.temporal_kv = new_kv.float().detach()
            self.temporal_kv_valid = new_kv_valid.detach().clone()
        laying = tuple(t.float() for t in laying)
        if self.lean_shift is not None:
            laying = add_leans(laying, torch.from_numpy(self.lean_shift[:n]).to(self.device), v[:, w.NEST_CHANNEL].flatten(1))
        self.last_hive_value[:n] = laying[2]
        self.last_reg_value[:n] = laying[8]
        self.last_forecast[:n] = laying[9]
        bio_now = np.array([swarm_biomass(s) for s in worlds], dtype=np.float64)
        acq_now = np.array([w.total_acquired(s) for s in worlds], dtype=np.float64)
        self.info["biomass"] = float(bio_now[0]) * 100.0
        self.info["acquired"] = float(acq_now[0]) * 100.0
        self.scatter[:n] = torch.randn_like(self.raw[:n]) * (SCATTER if self.learning and self.overmind_on and self.overmind_voice_on else 0.0)
        if self.learning and use_cerebrates:
            self.c_scatter[:n] = torch.randn_like(self.c_raw[:n]) * CEREBRATE_SCATTER * (aura > 0).float()
        else:
            self.c_scatter[:n].zero_()
        self.all_moods[:n] = self._voice(self.raw[:n])
        self.heard[:n] = self._voice(self.raw[:n] + self.scatter[:n])
        self._steer_cerebrates(n)
        if use_cerebrates:
            self.c_moods[:n] = self._cerebrate_voice(self.c_raw[:n], aura)
            self.c_heard[:n] = self._cerebrate_voice(self.c_raw[:n] + self.c_scatter[:n], aura)
        else:
            self.c_moods[:n].zero_()
            self.c_heard[:n].zero_()
        self.info["hive_value"] = float(laying[2][0].item()) * 100.0
        # Absorbed Seer update directly from Overmind.forecast_head(whole) against cumulative acquisition.
        now_fc = laying[9].detach().cpu().numpy().astype(np.float64)
        error = (1.0 - self.patience) * acq_now[:, None] + self.patience * now_fc - self.forecast[:n]
        self.surprise[:n] = np.clip(SURPRISE * error, -2.0, 2.0) if self.thoughts else 0.0
        self.forecast[:n] = now_fc
        self.thoughts += 1
        self._review_node_kits(n, laying[12], laying[13], laying[2], laying[8])
        self._compute_kit_cereb_fields(n, fv)
        self._speak(n)
        if self.kits_live:
            self.info["influence"] = self._kit_influence()
        else:
            film = self.brain.t_film_w.mean(0)
            voice_src = self.c_moods[:1, :MOODS] if use_cerebrates else self.moods[0:1, :MOODS]
            self.info["influence"] = (voice_src[0].flatten(1).T @ film.T).abs().mean()
        self._lay(laying, seen[:, 0].cpu().numpy() > 0)

    def _voice(self, raw):
        return raw.tanh() if (self.overmind_on and self.overmind_voice_on) else raw * 0

    def _steer_cerebrates(self, n):
        """Deliver Overmind macro migration calls to every living Cerebrate (slots 1..MAX_NODES-1)."""
        worlds = self.worlds[:n]
        for s in worlds:
            s.n_pull.fill(0.0)
        if not self.overmind_on:
            return
        if self.kits_live:
            if self.crawl and self.cerebrates_on:
                self._crawl(n)
            return
        w_idx, n_idx, roles, coords = [], [], [], []
        for k, s in enumerate(worlds):
            for node in range(1, w.MAX_NODES):
                if s.n_alive[node] and 1 <= s.n_role[node] <= w.CEREBRATE_BROODS:
                    w_idx.append(k)
                    n_idx.append(node)
                    roles.append(int(s.n_role[node]) - 1)
                    coords.append((int(s.n_y[node]), int(s.n_x[node])))
        if not w_idx:
            return
        th = torch.tensor(w_idx, dtype=torch.long, device=self.device)
        pos = torch.tensor(coords, dtype=torch.long, device=self.device)
        node_field = self.heard[:n, MOODS + 2 * DRONE_CALLS:]
        sampled = mood_at(node_field, th, pos).view(-1, NODE_CALLS, 2)
        pulls = sampled[torch.arange(len(w_idx), device=self.device),
                        torch.tensor(roles, dtype=torch.long, device=self.device)].cpu().numpy()
        for k, node, pull in zip(w_idx, n_idx, pulls):
            worlds[k].n_pull[node] = pull

    def _mind_inputs(self, n, size=MIND_VIEW):
        """What every living Cerebrate sees and feels: (nodes, land, body, brood), or None without Cerebrates."""
        nodes = [(k, i) for k, s in enumerate(self.worlds[:n]) if not s.clock[w.DEFEATED]
                 for i in np.flatnonzero(s.n_alive[1:]) + 1]
        if not nodes:
            return None
        body = np.zeros((len(nodes), MIND_SCALARS), np.float32)
        cells, brood = np.zeros((len(nodes), 3), np.int64), np.zeros(len(nodes), np.int64)
        for j, (k, i) in enumerate(nodes):
            s = self.worlds[k]
            y, x = int(s.n_y[i]), int(s.n_x[i])
            dest = int(self.node_dest[k, i])
            if dest >= 0 and dest != (y // REGION) * self.n_regions + x // REGION:
                dy = (dest // self.n_regions + 0.5) * REGION - y
                dx = (dest % self.n_regions + 0.5) * REGION - x
                far = max(1e-6, math.hypot(dy, dx))
                body[j, :4] = dy / far, dx / far, min(1.0, far / 64), 1.0
            own = s.u_alive & (s.u_owner == i)
            body[j, 4:] = (s.n_hp[i] / w.OUTPOST_HP, min(1.0, s.n_age[i] / w.YEAR), math.log1p(max(0.0, float(s.n_inflow[i]))) / 4,
                           min(2.0, own.sum() / 20), min(2.0, (own & (s.u_kind == w.FIGHTER)).sum() / 10))
            cells[j] = k, y // CEREBRATE_CELL, x // CEREBRATE_CELL
            brood[j] = max(1, min(w.CEREBRATE_BROODS, int(s.n_role[i]))) - 1
        margin = size // 2
        view = F.pad(self.fine_view[:n, self._mind_channels], (margin,) * 4)
        view[:, 0] = 1.0  # beyond the edge counts as blocked
        view[:, 0, margin:-margin, margin:-margin] = self.fine_view[:n, 0]
        at = torch.from_numpy(cells).to(self.device)
        span = torch.arange(size, device=self.device)
        land = view[at[:, 0, None, None], :, (at[:, 1, None] + span)[:, :, None], (at[:, 2, None] + span)[:, None, :]]
        return nodes, land.permute(0, 3, 1, 2), torch.from_numpy(body).to(self.device), torch.from_numpy(brood).to(self.device)

    def _choose_steps(self, logp, worth, inputs):
        """The steps Cerebrates take, as indices into MIND_STEPS."""
        return logp.argmax(-1)

    def _crawl(self, n):
        """Every Cerebrate looks around, remembers its order and decides on its next steps."""
        inputs = self._mind_inputs(n)
        if inputs is None:
            return
        nodes, land, body, brood = inputs
        with torch.no_grad():
            logp, worth = self.brain.think_of_steps(land, body, brood)
        for (k, i), step in zip(nodes, self._choose_steps(logp, worth, inputs).tolist()):
            dy, dx = MIND_STEPS[step]
            far = max(1.0, math.hypot(dy, dx))
            self.worlds[k].n_pull[i] = dy / far, dx / far

    def _voice_inputs(self, n):
        """As _mind_inputs, with a wider view and the kit that the Overmind gave this Cerebrate."""
        inputs = self._mind_inputs(n, VOICE_VIEW)
        if inputs is None:
            return None
        nodes, land, body, brood = inputs
        at = np.array(nodes)
        kits = torch.from_numpy(self.node_kit_exec[at[:, 0], at[:, 1]] / KIT_BOUND).to(self.device)
        return nodes, land, torch.cat((body, kits), 1), brood

    def _voice_drones(self, nodes):
        """The drones in sight of their Cerebrates: (world, unit) as arrays, then node, cell and facts for the voices."""
        found = []
        for j, (k, i) in enumerate(nodes):
            s = self.worlds[k]
            units = np.flatnonzero(s.u_alive & (s.u_owner == i))
            cy = s.u_y[units] // CEREBRATE_CELL - int(s.n_y[i]) // CEREBRATE_CELL + VOICE_VIEW // 2
            cx = s.u_x[units] // CEREBRATE_CELL - int(s.n_x[i]) // CEREBRATE_CELL + VOICE_VIEW // 2
            seen = (cy >= 0) & (cy < VOICE_VIEW) & (cx >= 0) & (cx < VOICE_VIEW)
            units, cy, cx = units[seen], cy[seen], cx[seen]
            if len(units):
                st = self.stats[k, units]
                facts = np.stack((s.u_kind[units] == w.FIGHTER, st[:, w.LOAD], st[:, w.HEALTH], st[:, w.ENERGY],
                                  (s.u_y[units] - s.n_y[i]) / 26, (s.u_x[units] - s.n_x[i]) / 26), 1).astype(np.float32)
                found.append((np.full(len(units), k), units, np.full(len(units), j), cy * VOICE_VIEW + cx, facts))
        if not found:
            return None
        world, unit, node, cell, facts = (np.concatenate(x) for x in zip(*found))
        return world, unit, *(torch.from_numpy(x).to(self.device) for x in (node.astype(np.int64), cell.astype(np.int64), facts))

    def _choose_orders(self, inputs, drones):
        """One order for each of these drones."""
        nodes, land, body, brood = inputs
        node, cell, facts = drones[2:]
        wishes = torch.from_numpy(np.stack([self.node_wishes[k, i] for k, i in nodes])).to(self.device)
        with torch.no_grad():
            change = self.brain.think_of_orders(land, body, brood, node, cell, facts) * self.brain.voice_scale[:, None]
        return best_orders(land, node, change, wishes)

    def _speak(self, n):
        """With every thought, each Cerebrate decides what each of its drones should do."""
        self.unit_order[:n] = NO_ORDER
        if not (self.voice and self.kits_live and self.overmind_on and self.cerebrates_on):
            return
        inputs = self._voice_inputs(n)
        drones = self._voice_drones(inputs[0]) if inputs is not None else None
        if drones is not None:
            self._give_orders(inputs[0], drones, self._choose_orders(inputs, drones).cpu().numpy())

    def _give_orders(self, nodes, drones, orders):
        world, unit, node = drones[0], drones[1], drones[2].cpu().numpy()
        nest = np.array([(self.worlds[k].n_y[i], self.worlds[k].n_x[i]) for k, i in nodes])[node] // CEREBRATE_CELL - VOICE_VIEW // 2
        stance, spot = np.divmod(orders, SPOTS)
        goal = (nest + np.stack((spot // VOICE_VIEW, spot % VOICE_VIEW), 1) + 0.5) * CEREBRATE_CELL - 0.5
        self.unit_order[world, unit, :2] = np.where((spot == VOICE_QUIET)[:, None], -1.0, np.maximum(goal, 0.0))
        self.unit_order[world, unit, 2] = stance

    def _set_wishes(self, pending, whole, region_tok, node_feat, grade_mem):
        """With each new kit, tell the Cerebrate what it is rewarded for."""
        usual = self.brain.overmind.wishes(whole, region_tok, node_feat, grade_mem).float()
        raw = usual + WISH_NOISE * torch.randn_like(usual) if self.sample_kits else usual
        for (wi, ni, *_), wish, plain in zip(pending, raw.cpu().numpy(), usual.cpu().numpy()):
            self.node_wishes_usual[wi, ni] = plain
            self.node_wishes_raw[wi, ni] = wish if ni > 0 else 0.0
            self.node_wishes[wi, ni] = np.tanh(self.node_wishes_raw[wi, ni])

    def _roomy_regions(self, wi, ni):
        """Regions whose middle is far enough from every other nest for a Cerebrate to settle there."""
        s = self.worlds[wi]
        others = s.n_alive.copy()
        others[ni] = False
        middle = (np.arange(self.n_regions) + 0.5) * REGION
        dy = middle[:, None, None] - s.n_y[others]
        dx = middle[None, :, None] - s.n_x[others]
        return (np.hypot(dy, dx) >= w.CEREBRATE_MIN_SEP).all(-1).ravel()

    def _order_places(self, pending, whole, regions):
        """With each new kit, tell the Cerebrate which region to live in."""
        self.node_dest[[p[0] for p in pending], [p[1] for p in pending]] = -1
        sent = [p for p in pending if p[1] > 0]
        if not (self.crawl and sent):
            return
        worlds = torch.tensor([p[0] for p in sent], device=self.device)
        here = torch.tensor([p[2] for p in sent], device=self.device)
        feats, grades = (torch.from_numpy(np.stack([p[i] for p in sent])).to(self.device, whole.dtype) for i in (3, 4))
        places = passable_regions(self.view[worlds]).cpu().numpy()
        places &= np.stack([self._roomy_regions(p[0], p[1]) for p in sent])
        self.node_places[[p[0] for p in sent], [p[1] for p in sent]] = places
        urge = 0.0 if self.lean_shift is None else torch.from_numpy(self.lean_shift[[p[0] for p in sent], 8:9]).to(self.device)
        logp = self.brain.overmind.place_logp(whole[worlds], regions[worlds], feats, grades, here,
                                              torch.from_numpy(places).to(self.device), urge)
        dest = logp.argmax(-1)
        if self.sample_kits:
            dest = self._sample(logp)
            if self.place_explore > 0.0:
                anywhere = self._sample(torch.where(logp > -1e8, 0.0, -1e9))
                dest = torch.where(torch.rand(len(dest), device=self.device) < self.place_explore, anywhere, dest)
        for p, region in zip(sent, dest.tolist()):
            self.node_dest[p[0], p[1]] = region

    @torch.no_grad()
    def tick(self):
        n = self._active_worlds()
        worlds = self.worlds[:n]
        starting = self.learning and self.t % THOUGHT_EVERY == 0
        before = self.recall.clone() if self.learning and (self.t == 0 or self.t == ROLLOUT) else self.recall
        before_kv = (self.temporal_kv.clone()
                     if self.learning and (self.t == 0 or self.t == ROLLOUT) and self.temporal_kv is not None
                     else None)
        before_kv_valid = (self.temporal_kv_valid.clone()
                           if self.learning and (self.t == 0 or self.t == ROLLOUT) and self.temporal_kv_valid is not None
                           else None)
        if starting or self.since_thought >= THOUGHT_EVERY:
            self._accumulate_node_reg_acq(range(n))
            for s in worlds:
                s.bio_delta[:] = 0.0
                s.bio_acquired[:] = 0.0
            self._think(self._survey())
            self.since_thought = 0
        self.since_thought += 1
        # Spending and rationing can change whether a nest offers food on this very tick.
        self._feel()

        if not self.learning:
            if self.kits_live:
                for wi, s in enumerate(worlds):
                    if s.clock[w.STRICT_EPISODE] != 0 and s.clock[w.DEFEATED] != 0:
                        continue
                    self._before_drone_act_world(wi)
                    self.crowd[wi] += _drone_act_kit_cpu(
                        wi, s.u_alive, s.u_y, s.u_x, self.stats,
                        self.node_kit_exec, self.node_rally, self.node_has_rally, self.unit_order,
                        self.all_actions, self.all_signals,
                    )
            else:
                self._sync_cpu_inference(n)
                for wi, s in enumerate(worlds):
                    if s.clock[w.STRICT_EPISODE] != 0 and s.clock[w.DEFEATED] != 0:
                        continue
                    self._before_drone_act_world(wi)
                    self.crowd[wi] += _drone_act_cpu(
                        wi, s.u_alive, s.u_y, s.u_x, s.u_morph, self.stats,
                        self._cpu_macro_hwc, self._cpu_cereb_hwc, self._cpu_has_cereb,
                        *self._cpu_reflex, self.all_actions, self.all_signals,
                    )
        else:
            alive = np.stack([s.u_alive for s in worlds]).ravel()
            self.crowd[:n] += alive.reshape(n, -1).sum(1)
            slots = np.flatnonzero(alive)
            world, unit = np.divmod(slots, w.MAX_UNITS)
            senses = self.stats[world, unit]
            idx = torch.from_numpy(slots).to(self.device, non_blocking=True)
            if len(slots):
                ys, xs = np.stack([s.u_y for s in worlds]), np.stack([s.u_x for s in worlds])
                morphs_all = np.stack([s.u_morph for s in worlds])
                here = np.stack((ys[world, unit], xs[world, unit]), 1)
                slot_morphs = morphs_all[world, unit]
                pos = torch.from_numpy(here).to(self.device, non_blocking=True)
                m_t = torch.from_numpy(slot_morphs).to(self.device, non_blocking=True).long()
                index = idx // w.MAX_UNITS
                stats = torch.from_numpy(senses).to(self.device, non_blocking=True)
                c_field = self.c_heard[:n] if (self.overmind_on and self.cerebrates_on and self._has_aura) else None
                act_logp, sig_logp = self.brain(
                    stats, voice_at(self.heard[:n], c_field, index, pos, stats[:, w.LINK], stats[:, w.CEREB_AURA]),
                    morph=m_t)
                action, signal = self._sample(act_logp), self._sample(sig_logp)
                a_lp = act_logp.gather(1, action[:, None])[:, 0]
                s_lp = sig_logp.gather(1, signal[:, None])[:, 0]
                logp = a_lp + s_lp
                value = self.brain.judge(stats)
                chosen = torch.stack([action, signal]).cpu().numpy()
                self.all_actions[world, unit], self.all_signals[world, unit] = chosen

            if self.t == ROLLOUT:
                next_value = torch.zeros(alive.size, device=self.device)
                if len(slots):
                    next_value[idx] = value
                self._finish_rollout(next_value)
            m, t = self.recording, self.t
            if starting:
                k = t // THOUGHT_EVERY
                m.views[k], m.scatter[k], m.said[k] = self.view, self.scatter, self.raw + self.scatter
                m.fine_views[k] = self.fine_view.half()
                m.aura[k] = self.aura.half()
                m.brood_aura[k] = self.brood_aura.half()
                m.c_scatter[k] = self.c_scatter.half()
                m.c_said[k] = (self.c_raw + self.c_scatter).half()
                m.hive_value[k] = self.last_hive_value
                m.reg_value[k] = self.last_reg_value
                m.forecast_pred[k] = self.last_forecast
                m.hive_biomass[k] = torch.tensor([w.total_acquired(s) for s in self.worlds],
                                                 device=self.device, dtype=torch.float32)
                m.hive_done[k].zero_()
                m.hive_trunc[k].zero_()
                m.lay_active[k].zero_()
                if self.last_lay is not None:
                    (act_m, l_kind, l_reg, l_str, l_morph, l_wlp, l_plp, l_slp, l_mlp, l_tz, l_tlp, l_leg, l_mw) = self.last_lay
                    m.lay_active[k] = act_m
                    m.lay_kind[k] = l_kind
                    m.lay_region[k] = l_reg
                    m.lay_strain[k] = l_str
                    m.lay_morph[k] = l_morph
                    m.lay_what_lp[k] = l_wlp
                    m.lay_where_lp[k] = l_plp
                    m.lay_strain_lp[k] = l_slp
                    m.lay_morph_lp[k] = l_mlp
                    m.lay_trait_z[k] = l_tz
                    m.lay_trait_lp[k] = l_tlp
                    m.lay_legal[k] = l_leg
                    m.lay_may_wait[k] = l_mw
                for wi, s in enumerate(self.worlds):
                    m.node_pos[k, wi, :, 0] = s.n_y
                    m.node_pos[k, wi, :, 1] = s.n_x
                    m.node_role[k, wi] = np.where(s.n_alive, s.n_role, 0)
                    m.node_inflow[k, wi] = s.n_inflow
                    m.node_hp[k, wi] = s.n_hp
                    m.node_age[k, wi] = s.n_age
                    m.node_moving[k, wi] = s.n_moving.astype(np.float32)
                    m.node_pull[k, wi] = s.n_pull
            if t == 0:
                m.recall = before
                m.temporal_kv = before_kv
                m.temporal_kv_valid = before_kv_valid
            m.valid[t] = alive
            m.uid[t] = 0
            if len(slots):
                uids = np.stack([s.u_uid for s in worlds])
                m.stats[t, slots], m.pos[t, slots], m.choice[t, slots] = senses, here, chosen.T
                m.morph[t, slots] = slot_morphs
                m.uid[t, slots] = uids[world, unit]
                m.logp[t, idx], m.act_logp[t, idx], m.sig_logp[t, idx], m.value[t, idx] = logp, a_lp, s_lp, value

        self.crowd_ticks += 1
        self.lifetime_ticks += 1
        self._step()
        if self.learning and len(self.worlds) > 1 and int(self.worlds[0].clock[w.TICK]) % 500 == 0:
            self._migrate_human_pools()

        if self.learning:
            self.recording.reward[self.t] = self.reward.ravel()
            self.recording.done[self.t] = self.done.ravel()
            self.t += 1
            if self.t % THOUGHT_EVERY == 0:
                k_done = self.t // THOUGHT_EVERY - 1
                reg_acq = np.stack([s.bio_acquired for s in self.worlds]).astype(np.float32) / 100.0
                r_hive = reg_acq.sum(axis=(1, 2))
                self.recording.reg_reward[k_done] = torch.from_numpy(reg_acq).to(self.device)
                self.recording.hive_reward[k_done] = torch.from_numpy(r_hive).to(self.device)
                # Finite 5-year episode termination & genuine defeat (separate from warmup truncation).
                if self.episode_ticks > 0:
                    for wi, s in enumerate(self.worlds):
                        defeated = int(s.clock[w.DEFEATED]) != 0
                        time_up = int(s.clock[w.TICK]) >= self._ep_limits[wi]
                        if defeated or time_up:
                            is_trunc = (not defeated) and self._ep_warmup[wi]
                            if is_trunc:
                                self.recording.hive_trunc[k_done, wi] = True
                            else:
                                self.recording.hive_done[k_done, wi] = True
                                acq_gain = (w.total_acquired(s) - self.ep_start_acq[wi]) * 100.0
                                net_gain = (swarm_biomass(s) - self.ep_start_bio[wi]) * 100.0
                                self.info["ep_acquired"] = float(acq_gain)
                                self.info["ep_biomass_gain"] = float(net_gain)
                                self.completed_gains.append(float(acq_gain))
                                self.completed_net_gains.append(float(net_gain))
                                self.episodes_done += 1
                                if defeated:
                                    self.defeats += 1
                            self._ep_limits[wi] = self.episode_ticks
                            self._ep_warmup[wi] = False
                            self._reset_world(wi)
            self.lesson_credit += self.lessons_per_tick
            while self.lesson_credit >= 1:
                self.lesson_credit -= 1
                self._learn_one()

    def _before_drone_act_world(self, wi: int):
        """Hook for deterministic per-island RNG seeding during evaluation."""
        return None

    @staticmethod
    def _sample(logp):
        return (logp - torch.empty_like(logp).exponential_().log()).argmax(-1)

    def _migrate_human_pools(self):
        """Share top-performing human lineages across regular training islands (archipelago selection)."""
        regular = [s for s in self.worlds if s.drill[0] == 0]
        if len(regular) < 2:
            return
        champions = []
        for src in regular:
            used = src.human_pool[:, w.POOL_USED] > 0
            if not used.any():
                continue
            fits = np.where(used, src.human_pool[:, w.POOL_FIT], -1.0)
            best = int(fits.argmax())
            if fits[best] > 0.55:
                champions.append((src, src.human_pool[best].copy()))
        for src, champ in champions:
            migrant_fit = float(champ[w.POOL_FIT]) * 0.95
            for dst in regular:
                if dst is src:
                    continue
                pool = dst.human_pool
                used = pool[:, w.POOL_USED] > 0
                if used.any():
                    dists = np.abs(pool[:, :w.H_TRAITS] - champ[:w.H_TRAITS]).max(axis=1)
                    close = np.flatnonzero(used & (dists < 0.08))
                    if len(close):
                        slot = int(close[0])
                        if migrant_fit > pool[slot, w.POOL_FIT]:
                            pool[slot, w.POOL_FIT] = migrant_fit
                            pool[slot, w.POOL_GEN] = max(pool[slot, w.POOL_GEN], champ[w.POOL_GEN])
                        continue
                empty = np.flatnonzero(~used)
                slot = int(empty[0]) if len(empty) else int(pool[:, w.POOL_FIT].argmin())
                if not used[slot] or migrant_fit > pool[slot, w.POOL_FIT]:
                    pool[slot, :w.H_TRAITS] = champ[:w.H_TRAITS]
                    pool[slot, w.POOL_FIT] = migrant_fit
                    pool[slot, w.POOL_GEN] = champ[w.POOL_GEN]
                    pool[slot, w.POOL_USED] = 1.0

    # --- laying eggs ---------------------------------------------------------

    def _designed_costs(self, trait_mu):
        """Per-region base egg costs (n, N_BROODS, R, R) for the Overmind's designed genomes."""
        n_t = trait_mu.shape[-2]
        n_reg = self.n_regions
        t = trait_mu.sigmoid().view(-1, n_reg, n_reg, n_t, w.N_TRAITS)
        bite, shell, haul, sight = t.unbind(-1)
        load = 0.55 * bite.pow(1.6) + 0.50 * shell.pow(1.6) + 0.10 * sight.pow(1.6)
        worker = w.BASE_EGG_COST[w.WORKER] + load + 0.45 * haul.pow(1.6) + 0.12 * (bite + shell + haul).square()
        fighter = (w.BASE_EGG_COST[w.FIGHTER] + load + 0.12 * (bite + shell).square()) * (1 + w.SIZE_EGG * haul.pow(1.5))
        out = torch.empty((t.shape[0], w.N_BROODS, n_reg, n_reg), device=t.device, dtype=torch.float32)
        if n_t == 2:
            out[:, w.WORKER] = worker[..., 0]
            out[:, w.FIGHTER] = fighter[..., 1]
        else:
            out[:, w.WORKER] = worker[..., :WORKER_TEMPLATES].amin(-1)
            out[:, w.FIGHTER] = fighter[..., WORKER_TEMPLATES:].amin(-1)
        out[:, w.OUTPOST] = w.BASE_EGG_COST[w.OUTPOST]
        return out.detach().cpu().numpy()

    def _lay(self, laying, seen):
        self.last_lay = None
        n = len(seen)
        n_reg = self.n_regions
        worlds = self.worlds[:n]
        for s in worlds:
            s.reserve[0] = w.RESERVE
        rows_n = torch.arange(n, device=self.device)
        if self.overmind_on:
            mw_logp = F.log_softmax(laying[6], 1)
            mf_logp = F.log_softmax(laying[7], 1)
            # Drawn in play as in recordings, like everything else about an egg: always taking the likeliest kind would let
            # a tiny change of mind replace the whole army.
            w_morph = self._sample(mw_logp)
            f_morph = self._sample(mf_logp)
            w_slot = w_morph
            f_slot = WORKER_TEMPLATES + f_morph
            sel_mu = torch.stack((
                laying[4][rows_n, :, w_slot],
                laying[4][rows_n, :, f_slot],
            ), dim=2)  # (n, R*R, 2, N_TRAITS)
            costs = self._designed_costs(sel_mu)
            options = np.stack([
                w.lay_options_for_cached(worlds[k], self.caches[k], seen[k], REGION, costs[k])
                for k in range(n)
            ])
        else:
            options = np.stack([w.lay_options(worlds[k], seen[k], REGION) for k in range(n)])
        now = np.array([s.clock[w.TICK] for s in worlds])
        live_world = np.array([not (s.clock[w.STRICT_EPISODE] != 0 and s.clock[w.DEFEATED] != 0) for s in worlds])
        choosers = np.flatnonzero(options.any((1, 2, 3)) & live_world)
        for k in choosers:
            self.broods[k] = self.broods[k] % (w.LEDGER - 1) + 1
            worlds[k].ledger[self.broods[k]] = 0
        if not self.overmind_on:
            for k in choosers:
                spots = np.argwhere(options[k, w.WORKER])
                if len(spots):
                    y, x = min(spots, key=lambda p: np.hypot(*((p + 0.5) * REGION - worlds[k].core)))
                    self._place(k, w.WORKER, int(y), int(x), seen[k])
            return
        if not len(choosers):
            return

        rich = [s.store[0] >= STORE_FULL and tick - laid > LONGEST_FAST
                for s, tick, laid in zip(worlds, now, self.last_laid[:n])]
        legal = torch.from_numpy(options).to(self.device).flatten(2)
        may_wait = ~torch.tensor(rich, device=self.device)
        may_wait = may_wait | ~legal.any(2).any(1)
        what_logp, where_logp = laying_logp(laying, legal, may_wait)
        kinds = self._sample(what_logp)
        rows = torch.arange(len(kinds), device=self.device)
        place_logp = where_logp[rows, kinds.clamp(max=w.N_BROODS - 1)]
        regions = self._sample(place_logp)
        is_f = kinds == w.FIGHTER
        morphs = torch.where(is_f, f_morph, w_morph)
        morph_logp = torch.where(is_f, mf_logp[rows, f_morph], mw_logp[rows, w_morph])
        t_slot = torch.where(is_f, f_slot, w_slot)
        strain_logp = F.log_softmax(laying[3], 1)
        strains = self._sample(strain_logp)
        mu, std = laying[4][rows, regions, t_slot], laying[5][t_slot]
        trait_z = mu + std * torch.randn_like(mu) if self.learning else mu
        traits = trait_z.sigmoid()
        trait_logp = (-0.5 * ((trait_z - mu) / std).square() - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1)
        what_logp, place_logp, strain_logp = what_logp[rows, kinds], place_logp[rows, regions], strain_logp[rows, strains]
        if options[0].any():
            self.wishes = where_logp[0].exp().view(w.N_BROODS, n_reg, n_reg) * legal[0].view(
                w.N_BROODS, n_reg, n_reg)
        picks = torch.stack([kinds, regions, strains, t_slot]).tolist()
        trait_list = traits.tolist()
        executed = []
        for k in choosers:
            kind, region, strain, m_slot = (pick[k] for pick in picks)
            if kind == WAIT:
                worlds[k].reserve[0] = w.SAVING_RESERVE
                executed.append(k)
            else:
                banner = 1 + strain if kind == w.OUTPOST else 0
                laid = self._place(k, kind, region // n_reg, region % n_reg, seen[k], banner, trait_list[k],
                                   morph=0 if kind == w.OUTPOST else m_slot)
                if laid > 0:
                    self.last_laid[k] = now[k]
                    executed.append(k)
        if self.learning and n == len(self.worlds) and executed:
            active_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
            active_mask[torch.as_tensor(executed, device=self.device, dtype=torch.long)] = True
            self.last_lay = (active_mask, kinds, regions, strains, morphs, what_logp, place_logp, strain_logp,
                             morph_logp, trait_z, trait_logp, legal, may_wait)

    def _place(self, k, kind, ry, rx, seen, strain=0, traits=None, morph=-1):
        if traits is None:
            traits = (w.DEFAULT_TRAIT,) * w.N_TRAITS
        n = int(w.lay(self.worlds[k], kind, ry, rx, REGION, seen, self.broods[k], strain, *traits, morph))
        if n and k == 0:
            self.last_clutch = int(self.world.clock[w.TICK]), kind, n, ry, rx, strain, tuple(traits)
        return n

    # --- learning ----------------------------------------------------------

    def _improve(self, loss):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for optimizer in self.optimizers:
            params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
            if params:
                nn.utils.clip_grad_norm_(params, 0.5)
                optimizer.step()

    @torch.no_grad()
    def _stabilize_recall(self):
        """Keep GRU recurrent gate blocks below the pitchfork-bifurcation cliff over continual lifetimes."""
        whh = self.brain.overmind.recall.weight_hh_l0
        h = whh.shape[1]
        for idx, cap in ((0, RECALL_GATE_CAP), (1, RECALL_GATE_CAP), (2, RECALL_N_CAP)):
            block = whh[idx * h:(idx + 1) * h]
            s1 = float(torch.linalg.matrix_norm(block.float(), 2))
            if s1 > cap:
                block.mul_(cap / s1)

    @staticmethod
    def _stratified_sample_mask(ticks_n: int, fighter_mask: torch.Tensor, max_samples: int,
                                device: torch.device) -> torch.Tensor:
        """Bounded stratified subsampling: total <= max_samples and guaranteed coverage for both castes."""
        keep = torch.ones(ticks_n, device=device, dtype=torch.bool)
        if ticks_n <= max_samples:
            return keep
        f_idx = fighter_mask.nonzero().flatten()
        w_idx = (~fighter_mask).nonzero().flatten()
        n_f, n_w = len(f_idx), len(w_idx)
        if n_f == 0:
            w_keep, f_keep = max_samples, 0
        elif n_w == 0:
            w_keep, f_keep = 0, max_samples
        else:
            f_min = min(n_f, max(1, int(max_samples * FIGHTER_SHARE)))
            w_min = min(n_w, max(1, int(max_samples * (1.0 - FIGHTER_SHARE))))
            rem = max_samples - f_min - w_min
            f_extra = min(n_f - f_min, rem)
            w_extra = min(n_w - w_min, rem - f_extra)
            f_keep = f_min + f_extra
            w_keep = w_min + w_extra
        keep.zero_()
        if f_keep > 0:
            sel_f = f_idx[torch.randperm(n_f, device=device)[:f_keep]]
            keep[sel_f] = True
        if w_keep > 0:
            sel_w = w_idx[torch.randperm(n_w, device=device)[:w_keep]]
            keep[sel_w] = True
        return keep

    @torch.no_grad()
    def _compute_settled_context(self, m):
        """Run a single reset-masked no-grad pass over the rollout to obtain shared Overmind contexts."""
        n_w = len(self.worlds)
        chunk_w = min(32, 3 * max(1, (w.SIZE // self.map_size) ** 2))
        rm_all = self.rollout_reset_mask
        use_bf16 = torch.get_float32_matmul_precision() != "highest"
        raw_chunks, cg_chunks, cs_chunks = [], [], []
        with torch.autocast(self.device.type, torch.bfloat16, enabled=use_bf16):
            for s_i in range(0, n_w, chunk_w):
                e_i = min(n_w, s_i + chunk_w)
                kv_c = None if m.temporal_kv is None else m.temporal_kv[:, :, s_i:e_i]
                kvv_c = None if m.temporal_kv_valid is None else m.temporal_kv_valid[s_i:e_i]
                rm, lay, _ = self.brain.overmind(
                    m.views[:, s_i:e_i], m.recall[s_i:e_i], kv_cache=kv_c, kv_valid=kvv_c,
                    reset_mask=rm_all[:, s_i:e_i],
                )
                raw_chunks.append(rm.float().view(THOUGHTS, e_i - s_i, *rm.shape[1:]))
                cg_chunks.append(lay[10].float().view(THOUGHTS, e_i - s_i, -1))
                cs_chunks.append(lay[11].float().view(THOUGHTS, e_i - s_i, *lay[11].shape[1:]))
        settled_raw = torch.cat(raw_chunks, dim=1).flatten(0, 1)
        settled_cg = torch.cat(cg_chunks, dim=1).flatten(0, 1)
        settled_cs = torch.cat(cs_chunks, dim=1).flatten(0, 1)
        settled_moods = self._voice(settled_raw + m.scatter.flatten(0, 1))
        aura_all = m.aura.flatten(0, 1).float()
        brood_aura_all = m.brood_aura.flatten(0, 1).float()
        if self.overmind_on and self.cerebrates_on and aura_all.any():
            fv_all = m.fine_views.flatten(0, 1).float()
            settled_c_raw = self.brain.cerebrate(fv_all, brood_aura_all, settled_raw).float()
            c_sc_all = m.c_scatter.flatten(0, 1).float()
            settled_c_moods = self._cerebrate_voice(settled_c_raw + c_sc_all, aura_all)
        else:
            settled_c_raw = None
            settled_c_moods = None
        return settled_raw, settled_moods, settled_c_raw, settled_c_moods, settled_cg, settled_cs

    @staticmethod
    def _cereb_features(m, nk, nw, node_id, device):
        """Build per-Cerebrate local state vector (hp, age, inflow, moving, role_onehot)."""
        hp = torch.from_numpy(m.node_hp[nk, nw, node_id] / w.OUTPOST_HP).to(device).unsqueeze(-1)
        age = torch.from_numpy(np.minimum(1.0, m.node_age[nk, nw, node_id] / 2000.0)).to(device).unsqueeze(-1)
        inflow = torch.from_numpy(np.log1p(np.maximum(0.0, m.node_inflow[nk, nw, node_id]))).to(device).unsqueeze(-1)
        moving = torch.from_numpy(m.node_moving[nk, nw, node_id]).to(device).unsqueeze(-1)
        role_i = torch.from_numpy(m.node_role[nk, nw, node_id] - 1).to(device).long().clamp(0, w.CEREBRATE_BROODS - 1)
        role_oh = F.one_hot(role_i, num_classes=w.CEREBRATE_BROODS).float()
        return torch.cat((hp, age, inflow, moving, role_oh), dim=-1)

    def _finish_rollout(self, next_value):
        while self.lessons:
            self._learn_one()
        self.recording, self.studying = self.studying, self.recording
        self.t = 0
        m = self.studying
        not_term = (~m.hive_done).float()
        not_reset = (~(m.hive_done | m.hive_trunc)).float()

        # Build per-step reset mask for exact GRU & Temporal KV boundary isolation during replay.
        rm = torch.zeros((THOUGHTS, len(self.worlds)), device=self.device, dtype=torch.bool)
        rm[1:] = m.hive_done[:-1] | m.hive_trunc[:-1]
        self.rollout_reset_mask = rm

        # 1. Centralized Overmind global 5-year external acquisition GAE:
        #    - True terminal (Year 5 or defeat): bootstrap = 0.0 and cut trace.
        #    - Warmup truncation: bootstrap = V_k (non-terminal) and cut trace so new episode never leaks in.
        hive_adv = torch.zeros_like(m.hive_value)
        h_run = torch.zeros_like(self.last_hive_value)
        for k in reversed(range(THOUGHTS)):
            nxt = self.last_hive_value if k == THOUGHTS - 1 else m.hive_value[k + 1]
            nxt_boot = torch.where(m.hive_trunc[k], m.hive_value[k], nxt * not_term[k])
            delta = m.hive_reward[k] + GAMMA_HIVE * nxt_boot - m.hive_value[k]
            h_run = delta + GAMMA_HIVE * LAMBDA_HIVE * not_reset[k] * h_run
            hive_adv[k] = h_run
        self.hive_target = hive_adv + m.hive_value
        self.hive_adv_raw = hive_adv
        reg = self.regular_mask
        if reg.any():
            ra = hive_adv[:, reg]
            self.hive_advantage = (hive_adv - ra.mean()) / (ra.std() + 1e-4)
        else:
            self.hive_advantage = (hive_adv - hive_adv.mean()) / (hive_adv.std() + 1e-4)
        if (m.lay_active & reg[None, :]).any():
            self.brood_rounds += 1

        # 2. Centralized Overmind spatial per-region acquisition GAE (same terminal vs truncation handling).
        reg_adv = torch.zeros_like(m.reg_value)
        r_run = torch.zeros_like(self.last_reg_value)
        for k in reversed(range(THOUGHTS)):
            nxt_r = self.last_reg_value if k == THOUGHTS - 1 else m.reg_value[k + 1]
            nt = not_term[k, :, None, None]
            nr = not_reset[k, :, None, None]
            tr = m.hive_trunc[k, :, None, None]
            nxt_boot_r = torch.where(tr, m.reg_value[k], nxt_r * nt)
            delta_r = m.reg_reward[k] + GAMMA_HIVE * nxt_boot_r - m.reg_value[k]
            r_run = delta_r + GAMMA_HIVE * LAMBDA_HIVE * nr * r_run
            reg_adv[k] = r_run
        self.reg_target = reg_adv + m.reg_value
        self.reg_adv_raw = reg_adv
        self.reg_advantage = (reg_adv - reg_adv.mean()) / (reg_adv.std() + 1e-4)

        # 3. Absorbed multi-horizon Seer targets directly from cumulative external acquisition.
        pat = torch.tensor(self.patience, device=self.device, dtype=torch.float32)
        fc_t = torch.empty_like(m.forecast_pred)
        ahead = self.last_forecast.clone()
        for k in reversed(range(THOUGHTS)):
            nt = not_term[k, :, None]
            tr = m.hive_trunc[k, :, None]
            acq_k = m.hive_biomass[k, :, None]
            nxt_fc = torch.where(tr, m.forecast_pred[k], ahead * nt + (1.0 - nt) * acq_k)
            ahead = (1.0 - pat) * acq_k + pat * nxt_fc
            fc_t[k] = ahead
        self.forecast_target = fc_t

        # 4. Shared Overmind world context (reset-masked) + Individual Action-Conditioned Counterfactual Credit
        #    for EVERY living drone, Cerebrate migration decision, and Cerebrate tactical decision.
        (self.settled_raw, self.settled_moods, self.settled_c_raw,
         self.settled_c_moods, self.settled_ctx_g, self.settled_ctx_s) = self._compute_settled_context(m)

        ticks, units = np.nonzero(m.valid)
        self.info["reward"] = float(m.hive_reward.mean().item() * 100.0)
        self.sample_t = torch.from_numpy(ticks).to(self.device)
        self.sample_u = torch.from_numpy(units).to(self.device)
        keep = m.valid
        s_stats = torch.from_numpy(m.stats[keep]).to(self.device)
        s_pos = torch.from_numpy(m.pos[keep]).to(self.device)
        s_choice = torch.from_numpy(m.choice[keep]).to(self.device)
        s_morph = torch.from_numpy(m.morph[keep]).to(self.device).long()
        s_uid = torch.from_numpy(m.uid[keep]).to(self.device)
        s_act_lp = m.act_logp[self.sample_t, self.sample_u]
        s_sig_lp = m.sig_logp[self.sample_t, self.sample_u]
        s_logp = m.logp[self.sample_t, self.sample_u]
        if len(ticks):
            s_world = self.sample_u // w.MAX_UNITS
            s_th = (self.sample_t // THOUGHT_EVERY) * len(self.worlds) + s_world
            # 5-year-value-shaped advantage residual target: r_acq + gamma*V_5yr(s') - V_5yr(s)
            # (zero-mean, variance-reduced, directly shaped by the Overmind's calibrated 5-year critics).
            hive_a_flat = self.hive_adv_raw.flatten(0, 1)
            reg_a_flat = self.reg_adv_raw.flatten(0, 1).unsqueeze(1)
            q_target = hive_a_flat[s_th] + 0.5 * mood_at(reg_a_flat, s_th, s_pos, cell=REGION)[:, 0]
            with torch.no_grad():
                msg = voice_at(self.settled_moods, self.settled_c_moods, s_th, s_pos,
                               s_stats[:, w.LINK], s_stats[:, w.CEREB_AURA])
                act_lp_cur, sig_lp_cur = self.brain(s_stats, msg, morph=s_morph)
                _, _, adv_act, adv_sig = self.brain.overmind.drone_individual_credit(
                    self.settled_ctx_g, self.settled_ctx_s, s_th, s_pos, s_stats, msg,
                    act_lp_cur.exp(), sig_lp_cur.exp(), s_choice[:, 0], s_choice[:, 1],
                )
        else:
            q_target = s_logp.new_zeros(0)
            adv_act = s_logp.new_zeros(0)
            adv_sig = s_logp.new_zeros(0)

        # 5. Route Overmind individual counterfactual credit to Brood Cerebrate tactical heads.
        q_scale = float(q_target.std().item()) if len(q_target) > 1 else 0.0
        self.q_adv_scale = max(0.05, q_scale)
        self._credit_voice(s_stats, s_pos, adv_act, adv_sig, self.q_adv_scale)

        self.sample = [s_stats, s_pos, s_choice, s_act_lp, s_sig_lp, s_logp, adv_act, adv_sig, q_target, s_uid, s_morph]

        # Scale Overmind backward world-chunk cap inversely with token area so 6 GB GPUs stay under WDDM
        # at 256x256 (3 worlds) while small curriculum islands (e.g. 64x64) saturate the GPU in 1-2 passes.
        world_cap = min(32, 3 * max(1, (w.SIZE // self.map_size) ** 2))
        per_lesson = min(world_cap, max(WORLDS_PER_LESSON, len(self.worlds) // 2))
        self.lessons = []
        where = self.sample_u // w.MAX_UNITS
        fighter_mask = s_stats[:, w.KIND] > 0.5
        if len(ticks) > MAX_SAMPLES:
            strat_keep = self._stratified_sample_mask(len(ticks), fighter_mask, MAX_SAMPLES, self.device)
            where = where.masked_fill(~strat_keep, -1)
        overmind_lessons, drone_lessons = [], []
        for epoch in range(EPOCHS):
            for group in torch.randperm(len(self.worlds)).split(per_lesson):
                group = group.sort().values.to(self.device)
                rows = torch.isin(where, group).nonzero()[:, 0]
                if len(rows):
                    rows = rows[torch.randperm(len(rows), device=self.device)]
                    parts = rows.chunk(max(1, round(len(rows) / MINIBATCH)))
                    if epoch == EPOCHS - 1:
                        overmind_lessons.append((group, parts[0], True))
                        drone_lessons += [(group, part, False) for part in parts[1:]]
                    else:
                        drone_lessons += [(group, part, False) for part in parts]
        self.lessons = drone_lessons + overmind_lessons
        self.lessons_per_tick = len(self.lessons) / (ROLLOUT - 4)
        self.lesson_credit = 0.0

        self.rounds += 1
        self._stabilize_recall()
        if self.rounds % SHRINK_EVERY == 0:
            self._stay_young()

    @torch.no_grad()
    def _credit_voice(self, all_stats, all_pos, sample_adv_act, sample_adv_sig, adv_scale=0.1):
        """Route Overmind individual counterfactual credit to macro voice & Cerebrate tactical/migration heads.

        Uses zero independent drone rewards:
          * Listening drones contribute their individual action-conditioned COMA advantage.
          * Living Cerebrates contribute their individual migration counterfactual advantage
            against CEREB_ALT_K policy alternatives (including staying rooted).
          * Active Cerebrate fine tactical cells combine individual tactical counterfactual advantage
            against CEREB_ALT_K policy alternatives with listening drones' individual advantages.
        """
        m = self.studying
        n_reg, n_fine = self.n_regions, self.n_fine
        n_w = len(self.worlds)
        count = THOUGHTS * n_w
        inv_scale = 1.0 / max(0.05, float(adv_scale))

        # 1. Individual listening drone credit at thought boundaries (t % THOUGHT_EVERY == 0).
        at_th = (self.sample_t % THOUGHT_EVERY) == 0
        if at_th.any():
            idx_th = at_th.nonzero().flatten()
            th_k = self.sample_t[idx_th] // THOUGHT_EVERY
            slot = self.sample_u[idx_th]
            w_id = slot // w.MAX_UNITS
            th_flat = th_k * n_w + w_id
            pos = all_pos[idx_th]
            stats = all_stats[idx_th]
            drone_c = ((sample_adv_act[idx_th] + 0.25 * sample_adv_sig[idx_th]) * inv_scale).clamp(-2.0, 2.0)
            call = call_for(stats)
            group = th_flat * CALLS + call
            linked_idx = (stats[:, w.LINK] > 0.5).nonzero().flatten()
            both = credit_regions(drone_c[linked_idx], group[linked_idx], pos[linked_idx],
                                  count * CALLS, REGION, n_reg).unflatten(1, (count, CALLS))
            brood_in = (stats[:, w.CEREB_AURA] > 0.0).nonzero().flatten()
            fboth = credit_regions(drone_c[brood_in], group[brood_in], pos[brood_in], count * CALLS,
                                   CEREBRATE_CELL, n_fine).unflatten(1, (count, CALLS))
        else:
            both = torch.zeros((2, count, CALLS, n_reg, n_reg), device=self.device)
            fboth = torch.zeros((2, count, CALLS, n_fine, n_fine), device=self.device)

        # 2. Individual Cerebrate migration counterfactual credit (DRONE_CALLS..CALLS-1).
        active_n = m.node_role[:, :, 1:] >= 1
        nk_np, nw_np, nn_np = np.nonzero(active_n)
        if len(nk_np):
            node_id = nn_np + 1
            nk = torch.from_numpy(nk_np).to(self.device)
            nw = torch.from_numpy(nw_np).to(self.device)
            nth = nk * n_w + nw
            ncoords = torch.from_numpy(m.node_pos[nk_np, nw_np, node_id]).to(self.device)
            nrole = torch.from_numpy(m.node_role[nk_np, nw_np, node_id]).to(self.device).long()
            c_feat = self._cereb_features(m, nk_np, nw_np, node_id, self.device)
            cmd_taken = torch.from_numpy(m.node_pull[nk_np, nw_np, node_id]).to(self.device).float()
            q_taken = self.brain.overmind.cereb_move_q(
                self.settled_ctx_g, self.settled_ctx_s, nth, ncoords, c_feat, cmd_taken,
            )
            # Counterfactual baseline over CEREB_ALT_K policy alternatives (mean, stay-rooted 0, + Gaussian samples).
            raw_nodes = self.settled_raw[:, MOODS + 2 * DRONE_CALLS:]
            mu_all = mood_at(raw_nodes, nth, ncoords, cell=REGION).view(-1, NODE_CALLS, 2)
            mu_raw = mu_all[torch.arange(len(nth), device=self.device), (nrole - 1).clamp(0, NODE_CALLS - 1)]
            alts = [mu_raw.tanh(), torch.zeros_like(mu_raw)]
            for _ in range(CEREB_ALT_K - 2):
                alts.append((mu_raw + torch.randn_like(mu_raw) * SCATTER).tanh())
            alt_cmd = torch.stack(alts, dim=0)  # (K, N, 2)
            k_n = alt_cmd.shape[0]
            q_alt = self.brain.overmind.cereb_move_q(
                self.settled_ctx_g, self.settled_ctx_s,
                nth.repeat(k_n), ncoords.repeat(k_n, 1), c_feat.repeat(k_n, 1), alt_cmd.flatten(0, 1),
            ).view(k_n, -1).mean(dim=0)
            ncred = ((q_taken - q_alt) * inv_scale).clamp(-2.0, 2.0)
            ngrp = nth * CALLS + (DRONE_CALLS + nrole - 1)
            nboth = credit_regions(ncred, ngrp, ncoords, count * CALLS, REGION, n_reg).unflatten(1, (count, CALLS))
            both[:, :, DRONE_CALLS:] = both[:, :, DRONE_CALLS:] + nboth[:, :, DRONE_CALLS:]

        credit_m, listeners = torch.cat((both[:, :, :DRONE_CALLS].sum(2, keepdim=True), both), 2)
        self.listened = listeners > 0.1
        self.voice_credit = (credit_m / listeners.clamp(min=0.1)) * self.listened.float()

        # 3. Individual Cerebrate fine 4x4 tactical counterfactual credit inside grown Cerebrate auras.
        fcredit, flisteners = torch.cat((fboth[:, :, :DRONE_CALLS].sum(2, keepdim=True), fboth), 2)
        in_aura = m.aura.flatten(0, 1) > 0
        self.c_listened = (flisteners > 0.1) & in_aura
        drone_fine_c = (fcredit / flisteners.clamp(min=0.1)) * self.c_listened.float()

        if self.settled_c_raw is not None and bool(in_aura.any()):
            aura_flat = m.aura.flatten(0, 1).float()  # (count, 1, F, F)
            fv_flat = m.fine_views.flatten(0, 1).float()  # (count, C_f, F, F)
            c_said_flat = m.c_said.flatten(0, 1).float()  # (count, MESSAGES, F, F)
            act_th, _, fy, fx = (aura_flat > 0).nonzero().unbind(1)
            # Cap tactical critic evaluation to at most 8,192 fine cells per rollout to stay fast on 6 GB VRAM.
            if len(act_th) > 8192:
                perm = torch.randperm(len(act_th), device=self.device)[:8192]
                act_th, fy, fx = act_th[perm], fy[perm], fx[perm]
            fpos = torch.stack((fy * CEREBRATE_CELL + CEREBRATE_CELL // 2,
                                fx * CEREBRATE_CELL + CEREBRATE_CELL // 2), dim=-1)
            fobs = fv_flat[act_th, :, fy, fx]
            faura = aura_flat[act_th, :, fy, fx]
            c_taken = CEREBRATE_SCALE * c_said_flat[act_th, :, fy, fx].tanh() * faura
            q_tac_taken = self.brain.overmind.cereb_tac_q(
                self.settled_ctx_g, self.settled_ctx_s, act_th, fpos, fobs, faura, c_taken,
            )
            c_mu = self.settled_c_raw[act_th, :, fy, fx]
            tac_alts = [CEREBRATE_SCALE * c_mu.tanh() * faura, torch.zeros_like(c_taken)]
            for _ in range(CEREB_ALT_K - 2):
                tac_alts.append(CEREBRATE_SCALE * (c_mu + torch.randn_like(c_mu) * CEREBRATE_SCATTER).tanh() * faura)
            alt_tac = torch.stack(tac_alts, dim=0)  # (K, M, MESSAGES)
            k_t = alt_tac.shape[0]
            q_tac_alt = self.brain.overmind.cereb_tac_q(
                self.settled_ctx_g, self.settled_ctx_s,
                act_th.repeat(k_t), fpos.repeat(k_t, 1), fobs.repeat(k_t, 1),
                faura.repeat(k_t, 1), alt_tac.flatten(0, 1),
            ).view(k_t, -1).mean(dim=0)
            tac_adv = ((q_tac_taken - q_tac_alt) * inv_scale).clamp(-2.0, 2.0)
            tac_map = torch.zeros((count, 1, n_fine, n_fine), device=self.device)
            tac_mask = torch.zeros((count, 1, n_fine, n_fine), device=self.device, dtype=torch.bool)
            tac_map[act_th, 0, fy, fx] = tac_adv
            tac_mask[act_th, 0, fy, fx] = True
            self.c_listened = self.c_listened | tac_mask.expand_as(self.c_listened)
            self.c_voice_credit = torch.where(
                (flisteners > 0.1) & in_aura,
                0.5 * drone_fine_c + 0.5 * tac_map,
                tac_map * tac_mask.float(),
            )
        else:
            self.c_voice_credit = drone_fine_c

    def _cereb_q_loss(self, ctx_g, ctx_s, group):
        """Train Overmind's individual Cerebrate migration & tactical Q-critics on 5-year-shaped advantage residuals."""
        m = self.studying
        n_g = len(group)
        grp_np = group.cpu().numpy()
        hive_a = self.hive_adv_raw[:, group].flatten(0, 1)  # (T*n_g,)
        reg_a = self.reg_adv_raw[:, group].flatten(0, 1).unsqueeze(1)  # (T*n_g, 1, R, R)
        loss = ctx_g.sum() * 0.0
        n_terms = 0

        # 1. Cerebrate migration Q-critic loss
        roles_g = m.node_role[:, grp_np, 1:]
        nk_np, ng_np, nn_np = np.nonzero(roles_g >= 1)
        if len(nk_np):
            nw_np = grp_np[ng_np]
            node_id = nn_np + 1
            nth = torch.from_numpy(nk_np * n_g + ng_np).to(self.device).long()
            ncoords = torch.from_numpy(m.node_pos[nk_np, nw_np, node_id]).to(self.device)
            c_feat = self._cereb_features(m, nk_np, nw_np, node_id, self.device)
            cmd = torch.from_numpy(m.node_pull[nk_np, nw_np, node_id]).to(self.device).float()
            q_pred = self.brain.overmind.cereb_move_q(ctx_g, ctx_s, nth, ncoords, c_feat, cmd)
            q_tgt = hive_a[nth] + 0.5 * mood_at(reg_a, nth, ncoords, cell=REGION)[:, 0]
            loss = loss + F.smooth_l1_loss(q_pred, q_tgt, beta=0.5)
            n_terms += 1

        # 2. Cerebrate tactical voice Q-critic loss
        aura_g = m.aura[:, group].flatten(0, 1).float()
        if bool((aura_g > 0).any()):
            fv_g = m.fine_views[:, group].flatten(0, 1).float()
            c_said_g = m.c_said[:, group].flatten(0, 1).float()
            act_th, _, fy, fx = (aura_g > 0).nonzero().unbind(1)
            if len(act_th) > 4096:
                perm = torch.randperm(len(act_th), device=self.device)[:4096]
                act_th, fy, fx = act_th[perm], fy[perm], fx[perm]
            fpos = torch.stack((fy * CEREBRATE_CELL + CEREBRATE_CELL // 2,
                                fx * CEREBRATE_CELL + CEREBRATE_CELL // 2), dim=-1)
            fobs = fv_g[act_th, :, fy, fx]
            faura = aura_g[act_th, :, fy, fx]
            c_taken = CEREBRATE_SCALE * c_said_g[act_th, :, fy, fx].tanh() * faura
            q_tac = self.brain.overmind.cereb_tac_q(ctx_g, ctx_s, act_th, fpos, fobs, faura, c_taken)
            q_tgt = hive_a[act_th] + 0.5 * mood_at(reg_a, act_th, fpos, cell=REGION)[:, 0]
            loss = loss + F.smooth_l1_loss(q_tac, q_tgt, beta=0.5)
            n_terms += 1

        if n_terms > 0:
            self.info["cereb_q_loss"] = float(loss.detach().item() / n_terms)
        return loss

    def _voice_loss(self, raw, group):
        """Make variations likelier where the drones who heard them did well."""
        m = self.studying
        here = (torch.arange(THOUGHTS, device=self.device)[:, None] * len(self.worlds) + group).flatten()
        said, scatter = m.said.flatten(0, 1)[here], m.scatter.flatten(0, 1)[here]
        change = (scatter.square() - (said - raw).square()) / (2 * SCATTER**2)
        change = torch.cat((change[:, :MOODS].sum(1, keepdim=True), change[:, MOODS:].unflatten(1, (CALLS, 2)).sum(2)), 1)
        ratio, credit, listened = change.clamp(-5, 5).exp(), self.voice_credit[here], self.listened[here]
        loss = -torch.min(ratio * credit, ratio.clamp(1 - CLIP, 1 + CLIP) * credit)
        return (loss * listened).sum() / listened.sum().clamp(min=1)

    def _cerebrate_voice_loss(self, c_raw, group):
        """Fine-grid local tactical PPO credit for Cerebrates inside their own auras."""
        m = self.studying
        here = (torch.arange(THOUGHTS, device=self.device)[:, None] * len(self.worlds) + group).flatten()
        said = m.c_said.flatten(0, 1)[here].float()
        scatter = m.c_scatter.flatten(0, 1)[here].float()
        change = (scatter.square() - (said - c_raw).square()) / (2 * CEREBRATE_SCATTER**2)
        change = torch.cat((change[:, :MOODS].sum(1, keepdim=True), change[:, MOODS:].unflatten(1, (CALLS, 2)).sum(2)), 1)
        ratio, credit, listened = change.clamp(-5, 5).exp(), self.c_voice_credit[here], self.c_listened[here]
        loss = -torch.min(ratio * credit, ratio.clamp(1 - CLIP, 1 + CLIP) * credit)
        return (loss * listened).sum() / listened.sum().clamp(min=1)

    def _hive_ppo_loss(self, laying, group):
        """Unified 5-year Swarm Biomass PPO loss for worth, region_worth, absorbed forecast_head, and laying heads."""
        m = self.studying
        reg_g = self.regular_mask[group].unsqueeze(0).expand(THOUGHTS, -1).flatten()
        regular = reg_g.nonzero().flatten()
        if not len(regular):
            return laying[2].float().sum() * 0.0
        worth = laying[2].float()[regular]
        target_h = self.hive_target[:, group].flatten()[regular]
        val_loss = F.smooth_l1_loss(worth, target_h, beta=0.1)

        reg_w = laying[8].float()[regular]
        target_r = self.reg_target[:, group].flatten(0, 1)[regular]
        reg_loss = F.smooth_l1_loss(reg_w, target_r, beta=0.05)

        fc_pred = laying[9].float()[regular]
        target_fc = self.forecast_target[:, group].flatten(0, 1)[regular]
        fc_loss = F.smooth_l1_loss(fc_pred, target_fc, beta=0.1)

        critic_loss = HIVE_VALUE_WEIGHT * val_loss + REGION_VALUE_WEIGHT * reg_loss + FORECAST_WEIGHT * fc_loss
        self.info["hive_value_loss"] = float(val_loss.detach().item())
        self.info["reg_value_loss"] = float(reg_loss.detach().item())
        self.info["forecast_loss"] = float(fc_loss.detach().item())
        if self.rounds < HIVE_CRITIC_WARMUP:
            return critic_loss
        active = (m.lay_active[:, group].flatten() & reg_g).nonzero().flatten()
        if not len(active):
            return critic_loss
        lay_act = (*[t.float()[active] for t in laying[:5]], laying[5].float(),
                   laying[6].float()[active], laying[7].float()[active])
        legal = m.lay_legal[:, group].flatten(0, 1)[active]
        may_wait = m.lay_may_wait[:, group].flatten()[active]
        what_lp, where_lp = laying_logp(lay_act, legal, may_wait)
        kind = m.lay_kind[:, group].flatten()[active]
        region = m.lay_region[:, group].flatten()[active]
        strain = m.lay_strain[:, group].flatten()[active]
        morph = m.lay_morph[:, group].flatten()[active]
        old_what = m.lay_what_lp[:, group].flatten()[active]
        old_where = m.lay_where_lp[:, group].flatten()[active]
        old_strain = m.lay_strain_lp[:, group].flatten()[active]
        old_morph = m.lay_morph_lp[:, group].flatten()[active]
        trait_z = m.lay_trait_z[:, group].flatten(0, 1)[active]
        old_trait_lp = m.lay_trait_lp[:, group].flatten()[active]
        adv = self.hive_advantage[:, group].flatten()[active]

        rows = torch.arange(len(kind), device=self.device)
        laid = (kind != WAIT).float()
        hatches = (kind < w.OUTPOST).float()
        founded = (kind == w.OUTPOST).float()
        is_f = kind == w.FIGHTER
        place = where_lp[rows, kind.clamp(max=w.N_BROODS - 1)]
        banner_lp = F.log_softmax(lay_act[3], 1)
        mw_lp = F.log_softmax(lay_act[6], 1)
        mf_lp = F.log_softmax(lay_act[7], 1)
        w_m = morph.clamp(max=WORKER_TEMPLATES - 1)
        f_m = morph.clamp(max=FIGHTER_TEMPLATES - 1)
        m_lp = torch.where(is_f, mf_lp[rows, f_m], mw_lp[rows, w_m])
        t_slot = torch.where(is_f, WORKER_TEMPLATES + f_m, w_m)
        mu = lay_act[4][rows, region, t_slot]
        std = lay_act[5][t_slot]
        t_logp = (-0.5 * ((trait_z - mu) / std).square() - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1)
        t_ent = (std.log() + 0.5 * (1 + np.log(2 * np.pi))).sum(-1)
        m_ent = torch.where(is_f, -(mf_lp.exp() * mf_lp).sum(1), -(mw_lp.exp() * mw_lp).sum(1))

        def ppo_clip(logp, old_lp):
            ratio = (logp - old_lp).clamp(-5, 5).exp()
            return -torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv)

        p_loss = ppo_clip(what_lp[rows, kind], old_what).mean()
        p_loss = p_loss + (ppo_clip(place[rows, region], old_where) * laid).mean()
        p_loss = p_loss + (ppo_clip(banner_lp[rows, strain], old_strain) * founded).mean()
        p_loss = p_loss + (ppo_clip(m_lp, old_morph) * hatches).mean()
        p_loss = p_loss + (ppo_clip(t_logp, old_trait_lp) * hatches).mean()
        entropy = -(what_lp.exp() * what_lp).sum(1).mean() * WHAT_ENTROPY
        entropy = entropy - ((banner_lp.exp() * banner_lp).sum(1) * founded).mean() * STRAIN_ENTROPY
        entropy = entropy - ((place.exp() * place).sum(1) * laid).mean() * WHERE_ENTROPY
        entropy = entropy + (m_ent * hatches).mean() * MORPH_ENTROPY
        entropy = entropy + (t_ent * hatches).mean() * TRAIT_ENTROPY
        return p_loss + critic_loss - entropy

    @torch.enable_grad()
    def _learn_one(self):
        if not self.lessons:
            return
        # Training the Overmind through a whole rollout is the slowest part, so it studies
        # each moment once while the drones go over it again.
        group, pick, with_overmind = self.lessons.pop()
        t, world, m = self.sample_t[pick], self.sample_u[pick] // w.MAX_UNITS, self.studying
        stats, pos, choice, old_act_lp, old_sig_lp, old_logp, adv_act, adv_sig, q_target, _uid, morph = (
            a[pick] for a in self.sample
        )
        # Rethink the whole rollout in order with exact per-world reset boundaries.
        c_raw = None
        laying = None
        has_aura = False
        frozen_om = bool(self.freeze_overmind)
        with torch.autocast(self.device.type, torch.bfloat16):  # about twice as fast
            if with_overmind:
                kv_g = None if m.temporal_kv is None else m.temporal_kv[:, :, group]
                kvv_g = None if m.temporal_kv_valid is None else m.temporal_kv_valid[group]
                rm_g = self.rollout_reset_mask[:, group]
                if frozen_om:
                    with torch.no_grad():
                        raw_moods, laying, _ = self.brain.overmind(
                            m.views[:, group], m.recall[group], kv_cache=kv_g, kv_valid=kvv_g, reset_mask=rm_g,
                        )
                    ctx_g, ctx_s = laying[10].float().detach(), laying[11].float().detach()
                    raw_moods = raw_moods.float().detach()
                else:
                    raw_moods, laying, _ = self.brain.overmind(
                        m.views[:, group], m.recall[group], kv_cache=kv_g, kv_valid=kvv_g, reset_mask=rm_g,
                    )
                    ctx_g, ctx_s = laying[10].float(), laying[11].float()
                    raw_moods = raw_moods.float()
                thought = t // THOUGHT_EVERY * len(group) + torch.searchsorted(group, world)
                aura = m.aura[:, group].flatten(0, 1).float()
                brood_aura = m.brood_aura[:, group].flatten(0, 1).float()
                has_aura = bool(self.overmind_on and self.cerebrates_on and aura.any())
                if has_aura:
                    fv = m.fine_views[:, group].flatten(0, 1).float()
                    c_raw = self.brain.cerebrate(fv, brood_aura, raw_moods).float()
                    c_scatter = m.c_scatter[:, group].flatten(0, 1).float()
                    c_voice = self._cerebrate_voice(c_raw + c_scatter, aura)
                else:
                    c_voice = None
                scatter = m.scatter[:, group].flatten(0, 1)
                macro_voice = self._voice(raw_moods + scatter)
            else:
                if self.settled_moods is None or self.settled_ctx_g is None:
                    (self.settled_raw, self.settled_moods, self.settled_c_raw,
                     self.settled_c_moods, self.settled_ctx_g, self.settled_ctx_s) = self._compute_settled_context(m)
                macro_voice, c_voice = self.settled_moods, self.settled_c_moods
                ctx_g, ctx_s = self.settled_ctx_g, self.settled_ctx_s
                thought = t // THOUGHT_EVERY * len(self.worlds) + world
                raw_moods = None
            msg = voice_at(macro_voice, c_voice, thought, pos, stats[:, w.LINK], stats[:, w.CEREB_AURA])
            act_logp, sig_logp = self.brain(stats, msg, morph=morph)
            value = self.brain.judge(stats)
            q_act, q_sig = self.brain.overmind.drone_q(ctx_g, ctx_s, thought, pos, stats, msg.detach())
        act_logp, sig_logp, value = act_logp.float(), sig_logp.float(), value.float()
        q_act, q_sig = q_act.float(), q_sig.float()
        a_lp = act_logp.gather(1, choice[:, :1])[:, 0]
        s_lp = sig_logp.gather(1, choice[:, 1:])[:, 0]
        logp = a_lp + s_lp
        q_taken_act = q_act.gather(1, choice[:, :1])[:, 0]
        q_taken_sig = q_sig.gather(1, choice[:, 1:])[:, 0]
        fighter = stats[:, w.KIND] > 0.5
        share = fighter.float().mean()
        boosted = share.clamp(min=FIGHTER_SHARE) * (share > 0)
        weight = torch.where(fighter, boosted / share.clamp(min=1e-6), (1 - boosted) / (1 - share).clamp(min=1e-6))
        weight = weight.clamp(max=10.0)
        # Scale COMA individual counterfactual advantages by the realized return scale (NEVER by tiny
        # adv.std(), which amplifies random critic noise and triggers positive-feedback entropy collapse!).
        inv_q = 1.0 / max(0.05, float(getattr(self, "q_adv_scale", 0.1)))
        adv_a_scaled = (adv_act * inv_q).clamp(-2.0, 2.0)
        adv_s_scaled = (adv_sig * inv_q).clamp(-2.0, 2.0)
        ratio_a = (a_lp - old_act_lp).clamp(-5, 5).exp()
        ratio_s = (s_lp - old_sig_lp).clamp(-5, 5).exp()
        actor_ready = self.rounds >= HIVE_CRITIC_WARMUP
        if actor_ready:
            policy_a = -(torch.min(ratio_a * adv_a_scaled, ratio_a.clamp(1 - CLIP, 1 + CLIP) * adv_a_scaled) * weight).mean()
            policy_s = -(torch.min(ratio_s * adv_s_scaled, ratio_s.clamp(1 - CLIP, 1 + CLIP) * adv_s_scaled) * weight).mean()
            policy_loss = policy_a + 0.5 * policy_s
        else:
            policy_loss = a_lp.sum() * 0.0
        drone_q_loss = (
            (F.smooth_l1_loss(q_taken_act, q_target, beta=0.5, reduction="none")
             + F.smooth_l1_loss(q_taken_sig, q_target, beta=0.5, reduction="none")) * weight
        ).mean()
        value_loss = (F.smooth_l1_loss(value, q_target, reduction="none") * weight).mean()
        act_entropy = -(act_logp.exp() * act_logp).sum(1).mean()
        sig_entropy = -(sig_logp.exp() * sig_logp).sum(1).mean()
        loss = (
            policy_loss
            + IND_Q_WEIGHT * drone_q_loss
            + 0.1 * VALUE_WEIGHT * value_loss
            - (ENTROPY_WEIGHT if actor_ready else 0.0) * (act_entropy + sig_entropy)
        )
        if with_overmind and self.overmind_on:
            if not frozen_om:
                loss = loss + HIVE_LOSS_WEIGHT * self._hive_ppo_loss(laying, group)
            loss = loss + IND_Q_WEIGHT * self._cereb_q_loss(ctx_g, ctx_s, group)
            if actor_ready:
                if (not frozen_om) and self.overmind_voice_on:
                    loss = loss + VOICE_WEIGHT * self._voice_loss(raw_moods, group) + CALM * raw_moods.square().mean()
                if has_aura and c_raw is not None:
                    loss = loss + VOICE_WEIGHT * self._cerebrate_voice_loss(c_raw, group) + CALM * c_raw.square().mean()
        self._improve(loss)
        if self._starter_kits_override is not True:
            # The template nets have now been trained: pausing or saving must not swap them for untrained kits.
            self.use_starter_kits = False
        self.info["drone_q_loss"] = float(drone_q_loss.detach().item())

        change = logp - old_logp
        ratio = change.clamp(-5, 5).exp()
        if not self.lessons or len(self.lessons) % 4 == 0:  # reading values back stalls the GPU
            kl, vl, ae, se = torch.stack(
                [((ratio - 1) - change).mean(), drone_q_loss, act_entropy, sig_entropy]
            ).tolist()
            self.info.update(
                kl=kl, value_loss=vl,
                act_entropy=ae / np.log(w.N_ACTIONS), signal_entropy=se / np.log(w.N_SIGNALS),
            )
            if kl > TARGET_KL:
                self.lessons.clear()

    @torch.no_grad()
    def _stay_young(self):
        """Shrink-and-perturb: drift slightly toward a random brain so learning never sets hard."""
        newborn = Brain(self.size).to(self.device)
        for (name, old), (_, new) in zip(self.brain.named_parameters(), newborn.named_parameters()):
            if self.freeze_overmind and name.startswith("overmind.") and not name.startswith(("overmind.drone_q_", "overmind.cereb_")):
                continue
            if name.startswith("cerebrate.") and name.endswith((".head.weight", ".head.bias")):
                continue
            old.lerp_(new, SHRINK)

    # --- divine intervention -------------------------------------------------

    def smite(self, y, x, radius):
        """Units struck between ticks: end their story without blaming the brain for it."""
        before = self.world.u_alive.copy()
        w.smite(self.world, y, x, radius, np.zeros_like(self.reward[0]), np.zeros_like(self.done[0]))
        if self.t > 0:
            self.recording.done[self.t - 1, :w.MAX_UNITS] |= before & ~self.world.u_alive

    def set_challenge(self, mode):
        for s in self.worlds:
            w.set_challenge(s, mode)

    def set_learning(self, on):
        self.learning = on
        if on and self.temporal_kv is not None and self.temporal_kv.shape[2] != len(self.worlds):
            self.temporal_kv = None
            self.temporal_kv_valid = None
        self.t = 0
        self.lessons.clear()
        self.thoughts = 0
        self.crowd[:], self.crowd_ticks = 0, 0
        if self.kits_live and not self.node_kit_active[:self._active_worlds()].any(1).all():
            self.since_thought = THOUGHT_EVERY  # issue kits before the first kit-driven action

    def set_overmind(self, on):
        """Silence the Overmind, or let it speak again. Muted, eggs are laid by instinct."""
        self.overmind_on = on
        self.all_moods.zero_()
        self.heard.zero_()
        self.c_moods.zero_()
        self.c_heard.zero_()
        if not on:
            self.info["influence"] = 0.0
            self.wishes.zero_()
        self.since_thought = THOUGHT_EVERY
        self.set_learning(self.learning)  # don't mix experience from both regimes

    def set_cerebrates(self, on):
        """Toggle local Cerebrate tactical sub-brains independently for 3-way hierarchy ablation."""
        self.cerebrates_on = on
        self.c_raw.zero_()
        self.c_scatter.zero_()
        self.c_moods.zero_()
        self.c_heard.zero_()
        self.since_thought = THOUGHT_EVERY
        self.set_learning(self.learning)

    def _look(self, units):
        """What some drones of the real world feel at this moment."""
        w.feel(self.world, self.stats[0])
        return torch.as_tensor(self.stats[0][units], device=self.device)

    def _kit_rally_for(self, wi: int, units):
        """Sample owning Cerebrate's rally vector (N, 2) on GPU/CPU for diagnostics (compare_actions/explain)."""
        s = self.worlds[wi]
        out = np.zeros((len(units), 2), dtype=np.float32)
        inv_fine = 1.0 / CEREBRATE_CELL
        n_fine = self.n_fine
        for idx, u in enumerate(units):
            owner = int(s.u_owner[u])
            if owner <= 0 or owner >= w.MAX_NODES or not self.node_has_rally[wi, owner]:
                continue
            aura = float(self.stats[wi, u, w.CEREB_AURA])
            if aura <= 0.0:
                continue
            py = min(n_fine - 1.0, max(0.0, (float(s.u_y[u]) + 0.5) * inv_fine - 0.5))
            px = min(n_fine - 1.0, max(0.0, (float(s.u_x[u]) + 0.5) * inv_fine - 0.5))
            ly, lx = min(n_fine - 2, int(py)), min(n_fine - 2, int(px))
            fy, fx = py - ly, px - lx
            rc = 2 if s.u_kind[u] == w.FIGHTER else 0
            r = self.node_rally[wi, owner]
            v = ((1 - fy) * (1 - fx) * r[ly, lx, rc:rc + 2]
                 + (1 - fy) * fx * r[ly, lx + 1, rc:rc + 2]
                 + fy * (1 - fx) * r[ly + 1, lx, rc:rc + 2]
                 + fy * fx * r[ly + 1, lx + 1, rc:rc + 2]) * aura
            out[idx] = v
        return torch.from_numpy(out).to(self.device)

    def _voice_for(self, wi: int, units):
        """Pull (N, 2) and stance (N,) of the owning Cerebrates' orders to some drones, for diagnostics."""
        s, out, stance = self.worlds[wi], np.zeros((len(units), 2), np.float32), np.zeros(len(units), np.int64)
        for j, u in enumerate(units):
            if 0 < int(s.u_owner[u]) < w.MAX_NODES:
                stats, order = self.stats[wi, u], self.unit_order[wi, u]
                out[j] = voice_pull(float(s.u_y[u]), float(s.u_x[u]), float(order[0]), float(order[1]), float(stats[w.CEREB_AURA]),
                                    0.0 if s.u_kind[u] == w.FIGHTER else float(stats[w.LOAD]))
                stance[j] = int(order[2])
        return torch.from_numpy(out).to(self.device), torch.from_numpy(stance).to(self.device)

    @torch.no_grad()
    def compare_actions(self):
        """Compare the active thought (Overmind + Cerebrates) with silence, holding eyes and weights fixed."""
        s = self.world
        alive = np.flatnonzero(s.u_alive)
        if not len(alive):
            empty = np.empty((0, w.N_ACTIONS), np.float32)
            return alive, empty, empty
        stats = self._look(alive)
        if self.kits_live:
            owners = np.where((s.u_owner[alive] >= 0) & (s.u_owner[alive] < w.MAX_NODES), s.u_owner[alive], 0)
            kits = torch.from_numpy(self.node_kit_exec[0, owners]).to(self.device)
            rally = self._kit_rally_for(0, alive)
            live_lp, _ = kit_action_logp(stats, kits, rally, *self._voice_for(0, alive))
            quiet_lp, _ = kit_action_logp(stats, torch.zeros_like(kits), None)
            return alive, live_lp.exp().cpu().numpy(), quiet_lp.exp().cpu().numpy()
        pos = torch.as_tensor(np.stack((s.u_y[alive], s.u_x[alive]), 1), device=self.device)
        morph = torch.from_numpy(s.u_morph[alive]).to(self.device).long()
        c_field = self.c_moods[:1] if (self.overmind_on and self.cerebrates_on and self.aura[0].any()) else None
        active = voice_at(self.moods, c_field, torch.zeros_like(pos[:, 0]), pos, stats[:, w.LINK], stats[:, w.CEREB_AURA])
        messages = torch.cat((active, torch.zeros_like(active)))
        logp, _ = self.brain(stats.repeat(2, 1), messages, morph=morph.repeat(2))
        live, quiet = logp.exp().cpu().numpy().reshape(2, len(alive), w.N_ACTIONS)
        return alive, live, quiet

    @torch.no_grad()
    def explain(self, i):
        """What unit i currently wants to do: (action probabilities, signal probabilities)."""
        s = self.world
        stats = self._look([i])
        if self.kits_live:
            owner = int(s.u_owner[i])
            if owner < 0 or owner >= w.MAX_NODES:
                owner = 0
            kits = torch.from_numpy(self.node_kit_exec[0, owner:owner + 1]).to(self.device)
            rally = self._kit_rally_for(0, [i])
            a, g = kit_action_logp(stats, kits, rally, *self._voice_for(0, [i]))
            return a.exp()[0].tolist(), g.exp()[0].tolist()
        pos = torch.tensor([[s.u_y[i], s.u_x[i]]], device=self.device)
        morph = torch.tensor([int(s.u_morph[i])], device=self.device, dtype=torch.long)
        c_field = self.c_moods[:1] if (self.overmind_on and self.cerebrates_on and self.aura[0].any()) else None
        a, g = self.brain(
            stats, voice_at(self.moods, c_field, torch.zeros_like(pos[:, 0]), pos, stats[:, w.LINK], stats[:, w.CEREB_AURA]),
            morph=morph)
        return a.exp()[0].tolist(), g.exp()[0].tolist()

    # --- saving --------------------------------------------------------------

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        torch.save(
            {
                "version": SAVE_VERSION,
                "drone_policy": self.drone_policy,
                "crawl": self.crawl,
                "echo": self.echo,
                "voice": self.voice,
                "map_size": self.map_size,
                "episode_ticks": self.episode_ticks,
                "brain": self.brain.state_dict(),
                "optimizers": [o.state_dict() for o in self.optimizers],
                "worlds": [{k: torch.from_numpy(v) for k, v in s._asdict().items() if k != "events"}
                           for s in self.worlds],
                "known": self.all_known,
                "recall": self.recall,
                **({"temporal_kv": self.temporal_kv} if self.temporal_kv is not None else {}),
                **({"temporal_kv_valid": self.temporal_kv_valid} if self.temporal_kv_valid is not None else {}),
                "moods": self.all_moods,
                "forecast": torch.from_numpy(self.forecast),
                "surprise": torch.from_numpy(self.surprise),
                "rounds": self.rounds,
                "lifetime_ticks": int(self.lifetime_ticks),
                "episodes_done": self.episodes_done,
                "defeats": self.defeats,
                "completed_gains": list(self.completed_gains),
                "completed_net_gains": list(self.completed_net_gains),
                "ep_start_bio": torch.from_numpy(self.ep_start_bio),
                "ep_start_acq": torch.from_numpy(self.ep_start_acq),
                "ep_limits": list(self._ep_limits),
                "ep_warmup": list(self._ep_warmup),
                "next_seed": int(self._next_seed),
                "trainer_meta": dict(self.trainer_meta),
                "broods": self.broods,
                "last_laid": torch.from_numpy(self.last_laid),
                "last_losses": torch.from_numpy(self.last_losses),
                "brood_rounds": self.brood_rounds,
                "payback": self.payback,
                **{attr: torch.from_numpy(getattr(self, attr)) for attr in NODE_KIT_STATE},
            },
            partial,
        )
        partial.replace(path)

    def save_brain(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        torch.save({"version": SAVE_VERSION, "drone_policy": self.drone_policy, "crawl": self.crawl, "voice": self.voice, "echo": self.echo,
                    "map_size": self.map_size,
                    "brain": self.brain.state_dict(), "rounds": self.rounds,
                    "lifetime_ticks": int(self.lifetime_ticks)}, partial)
        partial.replace(path)

    def load(self, path, *, weights_only=False, strict_resume=False, use_starter_kits: bool | None = None):
        """Load a full save (same-run resume) or brain-only transfer onto a new/different map.

        Returns the actual restore mode: "full" or "weights_only".
        When strict_resume=True, raises ValueError instead of silently falling back to a fresh world.
        Drones follow the checkpoint's saved "drone_policy" unless use_starter_kits (here or in __init__) overrides it.
        """
        data = read_checkpoint(path, self.device)
        size = _brain_size(data["brain"])
        if size != self.size:
            raise ValueError(f"{path} requires a {size} hive, got {self.size}")
        has_worlds = "worlds" in data
        saved_map = int(data.get("map_size", w.SIZE))
        saved_worlds = len(data["worlds"]) if has_worlds else 0
        same_run = (
            (not weights_only)
            and has_worlds
            and (saved_map == self.map_size)
            and (saved_worlds == len(self.worlds))
        )
        if strict_resume and not same_run:
            reasons = []
            if weights_only:
                reasons.append("weights_only=True")
            if not has_worlds:
                reasons.append("checkpoint contains weights only (no worlds)")
            else:
                if saved_map != self.map_size:
                    reasons.append(f"map_size mismatch (saved {saved_map}, current {self.map_size})")
                if saved_worlds != len(self.worlds):
                    reasons.append(f"world count mismatch (saved {saved_worlds}, current {len(self.worlds)})")
            raise ValueError(f"Cannot strictly resume {path}: " + "; ".join(reasons))
        self.brain.load_state_dict(data["brain"])
        self._adopt_drone_policy(data, use_starter_kits)
        self.rounds = data["rounds"]
        self._new_optimizers()
        self.all_moods.zero_()
        self.heard.zero_()
        self.c_moods.zero_()
        self.c_heard.zero_()
        self.c_raw.zero_()
        self.c_scatter.zero_()
        self.recall = torch.zeros_like(self.recall)
        self.temporal_kv = None
        self.temporal_kv_valid = None
        if same_run:
            n = len(self.worlds)
            version = data["version"]
            legacy = version < 16
            pre_v15 = version < 15
            for opt_i, (optimizer, state) in enumerate(zip(self.optimizers, data["optimizers"])):
                try:
                    optimizer.load_state_dict(state)
                except ValueError as exc:
                    warnings.warn(f"Skipped incompatible optimizer[{opt_i}] state while loading {path}: {exc}",
                                  RuntimeWarning)
            if pre_v15:
                self.all_known[:n] = _migrate_known(data["known"][:n], version)
            else:
                self.all_known[:n] = data["known"][:n]
            if legacy:
                self.all_moods[:n] = _migrate_messages(data["moods"][:n], dim=1, from_version=version)
            else:
                self.all_moods[:n] = data["moods"][:n]
            if data["recall"].shape[1] == self.recall.shape[1]:
                self.recall[:n] = data["recall"][:n]
            if self.brain.overmind.temporal is not None and data.get("temporal_kv") is not None:
                saved_kv = data["temporal_kv"]
                if saved_kv.shape[2] >= n:
                    self.temporal_kv = saved_kv[:, :, :n].to(self.device).float()
                    if data.get("temporal_kv_valid") is not None:
                        self.temporal_kv_valid = data["temporal_kv_valid"][:n].to(self.device).bool()
                    else:
                        self.temporal_kv_valid = torch.ones(
                            (n, self.temporal_kv.shape[4]), device=self.device, dtype=torch.bool)
            for optimizer in self.optimizers:
                stale = [param for param, st in optimizer.state.items()
                         if any(k in st and st[k].shape != param.shape for k in ("exp_avg", "exp_avg_sq"))]
                for param in stale:
                    optimizer.state.pop(param, None)
            if "forecast" in data:
                fc = data["forecast"][:n].cpu().numpy()
                k_fc = min(fc.shape[1], self.forecast.shape[1])
                self.forecast[:n, :k_fc] = fc[:, :k_fc]
            if "surprise" in data:
                sp = data["surprise"][:n].cpu().numpy()
                k_sp = min(sp.shape[1], self.surprise.shape[1])
                self.surprise[:n, :k_sp] = sp[:, :k_sp]
            self.broods[:n] = data["broods"][:n]
            self.last_laid[:n] = data["last_laid"][:n].cpu().numpy()
            self.brood_rounds = data["brood_rounds"]
            self.payback = list(data.get("payback", [None] * w.N_BROODS))
            self.episodes_done = int(data.get("episodes_done", 0))
            self.defeats = int(data.get("defeats", 0))
            self.completed_gains = [float(x) for x in data.get("completed_gains", [])]
            self.completed_net_gains = [float(x) for x in data.get("completed_net_gains", [])]
            self.trainer_meta = dict(data.get("trainer_meta", {}))
            if "ep_limits" in data and len(data["ep_limits"]) == n:
                saved_ep = int(data.get("episode_ticks", self.episode_ticks))
                if saved_ep == self.episode_ticks:
                    self._ep_limits = [int(x) for x in data["ep_limits"]]
                elif self.episode_ticks > 0:
                    self._ep_limits = [self.episode_ticks] * n
            if "ep_warmup" in data and len(data["ep_warmup"]) == n:
                self._ep_warmup = [bool(x) for x in data["ep_warmup"]]
            if "next_seed" in data:
                self._next_seed = int(data["next_seed"])
            for index, (s, saved) in enumerate(zip(self.worlds, data["worlds"])):
                for k, v in saved.items():
                    if k == "counters" and v.shape[0] < len(w.COUNTER_NAMES):
                        s.counters.fill(0)
                        s.counters[:v.shape[0]] = v.cpu().numpy()
                    elif k == "clock" and v.shape[0] < s.clock.shape[0]:
                        s.clock.fill(0)
                        s.clock[:v.shape[0]] = v.cpu().numpy()
                    elif pre_v15 and k == "losses":
                        s.losses.fill(0)
                        old_l = v.cpu().numpy()
                        s.losses[[0, 1, w.STRAINS, w.STRAINS + 1]] = old_l
                    elif k == "colonies" and v.shape[1] < w.COLONY_COLS:
                        s.colonies.fill(0.0)
                        s.colonies[:, :v.shape[1]] = v.cpu().numpy()
                    elif hasattr(s, k):
                        dst = getattr(s, k)
                        src_np = v.cpu().numpy()
                        if dst.shape == src_np.shape:
                            dst[...] = src_np
                if "e_mass" not in saved:
                    s.e_mass.fill(0.0)
                    for ei in np.flatnonzero(s.e_alive & (s.e_brood > 0)):
                        if s.e_kind[ei] == w.OUTPOST:
                            fed = max(0.0, w.EGG_TICKS[w.OUTPOST] - float(s.e_left[ei])) * w.OUTPOST_FEED
                            s.e_mass[ei] = w.BASE_EGG_COST[w.OUTPOST] + fed
                        else:
                            s.e_mass[ei] = w.trait_egg_cost(int(s.e_kind[ei]), *map(float, s.e_traits[ei]))
                if "u_uid" not in saved:
                    s.u_uid.fill(0)
                    uid_c = 0
                    for ui in np.flatnonzero(s.u_alive):
                        uid_c += 1
                        s.u_uid[ui] = uid_c
                    s.next_uid[0] = uid_c
                if "u_morph" not in saved:
                    s.u_morph[:] = np.where(s.u_kind == w.FIGHTER, WORKER_TEMPLATES, 0).astype(np.int8)
                if "e_morph" not in saved:
                    s.e_morph[:] = np.where(s.e_kind == w.FIGHTER, WORKER_TEMPLATES, 0).astype(np.int8)
                s.bio_delta.fill(0.0)
                if "bio_acquired" not in saved:
                    s.bio_acquired.fill(0.0)
                # Otherwise keep it: the next thought credits this pending acquisition to each node, then clears it.
                s.clock[w.STRICT_EPISODE] = 1 if self.episode_ticks > 0 else 0
                if version < 21 and s.n_hp[0] <= 1.05 and s.clock[w.DEFEATED] == 0:
                    s.n_hp[0] = w.CORE_HP
                if legacy:
                    s.n_pull.fill(0.0)
                    s.n_acc.fill(0.0)
                    s.n_moving.fill(False)
                w.sanitize_colonies(s)
                w.update_weather(s)
            if "ep_start_bio" in data and len(data["ep_start_bio"]) == n:
                self.ep_start_bio[:] = data["ep_start_bio"].cpu().numpy()
            else:
                self.ep_start_bio[:] = [swarm_biomass(s) for s in self.worlds]
            if "ep_start_acq" in data and len(data["ep_start_acq"]) == n:
                self.ep_start_acq[:] = data["ep_start_acq"].cpu().numpy()
            else:
                self.ep_start_acq[:] = [w.total_acquired(s) for s in self.worlds]
            for c in self.caches:
                w.invalidate_cache(c)
            self._cpu_reflex_ver = None
            self._cpu_voice_ver = None
            self.regular_mask = torch.tensor([s.drill[0] == 0 for s in self.worlds],
                                             device=self.device, dtype=torch.bool)
            if pre_v15:
                self.last_losses[:n] = np.stack([s.losses for s in self.worlds[:n]])
            else:
                self.last_losses[:n] = data["last_losses"][:n].cpu().numpy()
            self.lifetime_ticks = int(data.get("lifetime_ticks", int(self.worlds[0].clock[w.TICK])))
            for k in range(n):
                self._reset_node_kit_world(k)
            self._restore_node_kits(data, [(k, k) for k in range(n)])
            restore_mode = "full"
        else:
            # Map transfer or brain-only snapshot load: keep fresh map state & fresh episode counters.
            for k in range(len(self.worlds)):
                self._reset_node_kit_world(k)
            self.lifetime_ticks = 0
            self.episodes_done = 0
            self.defeats = 0
            self.completed_gains = []
            self.completed_net_gains = []
            self.trainer_meta = {}
            self.ep_start_bio[:] = [swarm_biomass(s) for s in self.worlds]
            self.ep_start_acq[:] = [w.total_acquired(s) for s in self.worlds]
            restore_mode = "weights_only"
        self.since_thought = THOUGHT_EVERY
        self.set_learning(self.learning)
        return restore_mode


def _migrate_known(old, version):
    """Map v13/v14 remembered maps (N, C_old, H, W) into v15's channel layout."""
    out = old.new_zeros(old.shape[0], KNOWN, *old.shape[2:])
    out[:, :w.STRAIN_CHANNEL] = old[:, :w.STRAIN_CHANNEL]
    out[:, w.STRAIN_CHANNEL:w.STRAIN_CHANNEL + 2] = old[:, w.STRAIN_CHANNEL:w.STRAIN_CHANNEL + 2]
    out[:, w.SIGHT_CHANNEL:w.AGE_CHANNEL] = old[:, w.STRAIN_CHANNEL + 2:w.STRAIN_CHANNEL + 9]
    if version == 14:
        base = w.STRAIN_CHANNEL + 9
        out[:, w.AGE_CHANNEL:w.DUE_CHANNEL] = old[:, base:base + 3]
        out[:, w.DUE_CHANNEL:w.DUE_CHANNEL + 2] = old[:, base + 3:base + 5]
        out[:, w.DUE_CHANNEL + w.STRAINS:w.DUE_CHANNEL + w.STRAINS + 2] = old[:, base + 5:base + 7]
        out[:, w.EGG_PROGRESS_CHANNEL:w.FERAL_CHANNEL] = old[:, base + 7:base + 10]
    out[:, -1] = old[:, -1]  # freshness
    return out


def _migrate_spatial_weight(weight, version, has_aura=False):
    """Expand v13/v14 spatial input weights (overmind.embed or cerebrate.conv1) to v15."""
    tail = 4 if has_aura else 3  # freshness, rain, storm [, aura]
    out_c = (CEREBRATE_CHANNELS if has_aura else KNOWN + 2)
    out = weight.new_zeros(weight.shape[0], out_c, *weight.shape[2:])
    out[:, :w.STRAIN_CHANNEL] = weight[:, :w.STRAIN_CHANNEL]
    out[:, w.STRAIN_CHANNEL:w.STRAIN_CHANNEL + 2] = weight[:, w.STRAIN_CHANNEL:w.STRAIN_CHANNEL + 2]
    out[:, w.SIGHT_CHANNEL:w.AGE_CHANNEL] = weight[:, w.STRAIN_CHANNEL + 2:w.STRAIN_CHANNEL + 9]
    if version == 14:
        base = w.STRAIN_CHANNEL + 9
        out[:, w.AGE_CHANNEL:w.DUE_CHANNEL] = weight[:, base:base + 3]
        out[:, w.DUE_CHANNEL:w.DUE_CHANNEL + 2] = weight[:, base + 3:base + 5]
        out[:, w.DUE_CHANNEL + w.STRAINS:w.DUE_CHANNEL + w.STRAINS + 2] = weight[:, base + 5:base + 7]
        out[:, w.EGG_PROGRESS_CHANNEL:w.FERAL_CHANNEL] = weight[:, base + 7:base + 10]
    out[:, -tail:] = weight[:, -tail:]
    return out


def _copy_demographics_v14(dst, src, dst_off, src_off):
    """Map v14's 2-strain demographics (23 cols) into v15's 4-brood demographics (47 cols)."""
    old_s, new_s = 2, w.STRAINS
    # retiring (2*S), incoming (2*S)
    for block in range(2):
        for k in range(2):
            dst[..., dst_off + block * 2 * new_s + k * new_s:dst_off + block * 2 * new_s + k * new_s + old_s] = (
                src[..., src_off + block * 2 * old_s + k * old_s:src_off + block * 2 * old_s + (k + 1) * old_s])
    # losses (2*S * 3)
    l_dst, l_src = dst_off + 4 * new_s, src_off + 4 * old_s
    for k in range(2):
        dst[..., l_dst + k * new_s * 3:l_dst + (k * new_s + old_s) * 3] = (
            src[..., l_src + k * old_s * 3:l_src + (k + 1) * old_s * 3])
    # free_share, reserve, inflow (3)
    dst[..., l_dst + 6 * new_s:l_dst + 6 * new_s + 3] = src[..., l_src + 6 * old_s:l_src + 6 * old_s + 3]


def _migrate_globals_weight(weight, version):
    """Expand pre-v20 overmind.embed_hive.weight to v20 GLOBALS."""
    out = weight.new_zeros(weight.shape[0], GLOBALS)
    if version >= 15:
        # v15..v19 layout: 13 situation + 2 forecast + 2 surprise + rest (8 + 8 + 47 = 63)
        out[:, :13] = weight[:, :13]
        out[:, 14:16] = weight[:, 13:15]
        out[:, 17:19] = weight[:, 15:17]
        rest = min(weight.shape[1] - 17, GLOBALS - SENSES_LATER - 20)
        out[:, 20:20 + rest] = weight[:, 17:17 + rest]
        return out
    # v13/v14 layout
    out[:, :13] = weight[:, :13]
    out[:, 14:16] = weight[:, 13:15]
    out[:, 17:19] = weight[:, 15:17]
    old_head = 17
    new_head = SITUATION_DIM + 2 * len(HORIZONS)
    out[:, new_head:new_head + 2] = weight[:, old_head:old_head + 2]
    out[:, new_head + w.STRAINS:new_head + w.STRAINS + 2] = weight[:, old_head + 2:old_head + 4]
    out[:, new_head + 2 * w.STRAINS:new_head + 2 * w.STRAINS + 2 * w.N_TRAITS] = (
        weight[:, old_head + 4:old_head + 4 + 2 * w.N_TRAITS]
    )
    if version == 14:
        _copy_demographics_v14(out, weight, new_head + 2 * w.STRAINS + 2 * w.N_TRAITS, old_head + 4 + 2 * w.N_TRAITS)
    return out


def _migrate_messages(tensor, dim, from_version=13):
    """Map v13/v14 (13ch) or v15 (21ch) messages to v16 (27ch with Cerebrate migration calls)."""
    shape = list(tensor.shape)
    shape[dim] = MESSAGES
    out = tensor.new_zeros(*shape)
    idx_out = [slice(None)] * tensor.ndim
    idx_in = [slice(None)] * tensor.ndim
    if from_version == 15:
        idx_out[dim] = slice(0, tensor.shape[dim])
        out[tuple(idx_out)] = tensor
        return out
    for dst_s, src_s in (
        (slice(0, MOODS + 2), slice(0, MOODS + 2)),  # moods + loaded
        (slice(MOODS + 2, MOODS + 6), slice(MOODS + 2, MOODS + 6)),  # W Core & Brood I
        (slice(MOODS + 2 + 2 * w.STRAINS, MOODS + 6 + 2 * w.STRAINS), slice(MOODS + 6, MOODS + 10)),  # F Core & Brood I
    ):
        idx_out[dim], idx_in[dim] = dst_s, src_s
        out[tuple(idx_out)] = tensor[tuple(idx_in)]
    return out


def _migrate_split(weight, per_strain):
    """Map v13/v14 (2*2*per_strain, W) split weights to v15+ (2*4*per_strain, W)."""
    w_in = weight.shape[1]
    old = weight.view(2, 2, per_strain, w_in)
    out = weight.new_zeros(2, w.STRAINS, per_strain, w_in)
    out[:, :2] = old
    return out.view(2 * w.STRAINS * per_strain, w_in)


def read_checkpoint(path, device):
    """Read both snapshots and full saves. Migrates v13/v14/v15 cleanly into v16 Nomadic Cerebrates."""
    data = torch.load(path, map_location=device, weights_only=True)
    version = data.get("version")
    if version not in LOADABLE_VERSIONS:
        raise ValueError(f"{path} comes from an older kind of hive that this version can't run")
    if version in (13, 14):
        b = data["brain"]
        b["overmind.embed.weight"] = _migrate_spatial_weight(b["overmind.embed.weight"], version, has_aura=False)
        b["cerebrate.conv1.weight"] = _migrate_spatial_weight(b["cerebrate.conv1.weight"], version, has_aura=True)
        b["overmind.embed_hive.weight"] = _migrate_globals_weight(b["overmind.embed_hive.weight"], version)
        b["overmind.split.weight"] = _migrate_split(b["overmind.split.weight"], 1)
        b["overmind.micro_split.weight"] = _migrate_split(b["overmind.micro_split.weight"], 2)
        b["overmind.strain.weight"] = b["overmind.strain.weight"].new_zeros(
            w.CEREBRATE_BROODS, b["overmind.strain.weight"].shape[1])
        b["overmind.strain.bias"] = b["overmind.strain.bias"].new_zeros(w.CEREBRATE_BROODS)
        # Clear v13/v14's learned reluctance against under-credited outposts so Brood-Cerebrates get a fair trial.
        b["overmind.what.weight"][w.OUTPOST].zero_()
        b["overmind.what.bias"][w.OUTPOST].zero_()
    elif version < 20:
        b = data["brain"]
        if b["overmind.embed_hive.weight"].shape[1] != GLOBALS:
            b["overmind.embed_hive.weight"] = _migrate_globals_weight(b["overmind.embed_hive.weight"], version)
    if version in (13, 14, 15):
        b = data["brain"]
        width = b["overmind.appeal.weight"].shape[1]
        b["overmind.node_appeal.weight"] = b["overmind.appeal.weight"].new_zeros(1, width)
        b["overmind.node_split.weight"] = b["overmind.appeal.weight"].new_zeros(w.CEREBRATE_BROODS, width)
        b["overmind.node_micro.weight"] = b["overmind.appeal.weight"].new_zeros((1 + w.CEREBRATE_BROODS) * 2, width)
        b["cerebrate.film1.weight"] = _migrate_messages(b["cerebrate.film1.weight"], dim=1, from_version=version)
        b["cerebrate.film2.weight"] = _migrate_messages(b["cerebrate.film2.weight"], dim=1, from_version=version)
        b["cerebrate.head.weight"] = _migrate_messages(b["cerebrate.head.weight"], dim=0, from_version=version)
        b["cerebrate.head.bias"] = _migrate_messages(b["cerebrate.head.bias"], dim=0, from_version=version)
    b = data["brain"]
    if "overmind.morph_w.weight" not in b:
        width = b["overmind.what.weight"].shape[1]
        dtype = b["overmind.what.weight"].dtype
        dev = b["overmind.what.weight"].device
        b["overmind.morph_w.weight"] = torch.zeros((WORKER_TEMPLATES, width), dtype=dtype, device=dev)
        b["overmind.morph_w.bias"] = torch.zeros((WORKER_TEMPLATES,), dtype=dtype, device=dev)
        b["overmind.morph_f.weight"] = torch.zeros((FIGHTER_TEMPLATES, width), dtype=dtype, device=dev)
        b["overmind.morph_f.bias"] = torch.zeros((FIGHTER_TEMPLATES,), dtype=dtype, device=dev)
        old_w = b["overmind.traits_mu.weight"].view(2, w.N_TRAITS, width)
        old_b = b["overmind.traits_mu.bias"].view(2, w.N_TRAITS)
        old_ls = b["overmind.traits_logstd"]  # (2, N_TRAITS)
        new_w = torch.zeros((N_TEMPLATES, w.N_TRAITS, width), dtype=old_w.dtype, device=dev)
        new_b = torch.tensor(TEMPLATE_INIT_BIAS, dtype=old_b.dtype, device=dev)
        new_ls = torch.full((N_TEMPLATES, w.N_TRAITS), -0.45, dtype=old_ls.dtype, device=dev)
        # Preserve trained v13-v17 Worker in W-0 (slot 0) and Fighter in F-0 (slot WORKER_TEMPLATES).
        new_w[0], new_b[0], new_ls[0] = old_w[0], old_b[0], old_ls[0]
        new_w[WORKER_TEMPLATES], new_b[WORKER_TEMPLATES], new_ls[WORKER_TEMPLATES] = old_w[1], old_b[1], old_ls[1]
        b["overmind.traits_mu.weight"] = new_w.view(N_TEMPLATES * w.N_TRAITS, width)
        b["overmind.traits_mu.bias"] = new_b.view(N_TEMPLATES * w.N_TRAITS)
        b["overmind.traits_logstd"] = new_ls
    q = b.get("overmind.think.queries")
    if q is not None and q.shape[0] != LOOPS + 1:
        resized = q.new_zeros(LOOPS + 1, q.shape[1])
        keep = min(q.shape[0], LOOPS + 1)
        resized[:keep] = q[:keep]
        b["overmind.think.queries"] = resized
    width = b["overmind.what.weight"].shape[1]
    dtype = b["overmind.what.weight"].dtype
    dev = b["overmind.what.weight"].device
    if "overmind.region_worth.weight" not in b:
        b["overmind.region_worth.weight"] = torch.zeros((1, width), dtype=dtype, device=dev)
        b["overmind.region_worth.bias"] = torch.zeros((1,), dtype=dtype, device=dev)
    if "overmind.forecast_head.weight" not in b:
        b["overmind.forecast_head.weight"] = torch.zeros((len(HORIZONS), width), dtype=dtype, device=dev)
        b["overmind.forecast_head.bias"] = torch.zeros((len(HORIZONS),), dtype=dtype, device=dev)
    if "overmind.critic_global_proj.weight" not in b:
        fresh_om = Overmind(_brain_size(b)).to(device=dev, dtype=dtype).state_dict()
        for k, v in fresh_om.items():
            full_k = f"overmind.{k}"
            if full_k not in b:
                b[full_k] = v
    # v22 migration: split shared drone reflex/film/act/signal into 5 per-morph template nets (W0-W1, F0-F2).
    if "t_reflex_w" not in b and "reflex.weight" in b:
        rw = b.pop("reflex.weight")
        rb = b.pop("reflex.bias")
        fw = b.pop("film.weight")
        aw = b.pop("act.weight")
        ab = b.pop("act.bias")
        sw = b.pop("signal.weight")
        sb = b.pop("signal.bias")
        aw_w, aw_f = aw.chunk(2, 0)
        ab_w, ab_f = ab.chunk(2, 0)
        b["t_reflex_w"] = rw.unsqueeze(0).expand(N_TEMPLATES, -1, -1).clone()
        b["t_reflex_b"] = rb.unsqueeze(0).expand(N_TEMPLATES, -1).clone()
        b["t_film_w"] = fw.unsqueeze(0).expand(N_TEMPLATES, -1, -1).clone()
        b["t_act_w"] = torch.cat(
            (aw_w.unsqueeze(0).expand(WORKER_TEMPLATES, -1, -1),
             aw_f.unsqueeze(0).expand(FIGHTER_TEMPLATES, -1, -1)), dim=0
        ).clone()
        b["t_act_b"] = torch.cat(
            (ab_w.unsqueeze(0).expand(WORKER_TEMPLATES, -1),
             ab_f.unsqueeze(0).expand(FIGHTER_TEMPLATES, -1)), dim=0
        ).clone()
        b["t_sig_w"] = sw.unsqueeze(0).expand(N_TEMPLATES, -1, -1).clone()
        b["t_sig_b"] = sb.unsqueeze(0).expand(N_TEMPLATES, -1).clone()
    # v22 migration: replace legacy single shared Cerebrate net with 3 independent zero-head Brood nets.
    if "cerebrate.broods.0.conv1.weight" not in b:
        for old_k in [k for k in list(b.keys()) if k.startswith("cerebrate.")]:
            b.pop(old_k, None)
        fresh_cer = Cerebrate().to(device=dev, dtype=dtype).state_dict()
        for k, v in fresh_cer.items():
            b[f"cerebrate.{k}"] = v
    # Pre-v23 drones were trained as per-morph template nets: never silently swap them for untrained Starter-Kits.
    data.setdefault("drone_policy", _default_drone_policy(version))
    if data["drone_policy"] not in DRONE_POLICIES:
        raise ValueError(f"{path} has an unknown drone_policy {data['drone_policy']!r}")
    # v23 migration: attach a zero-initialized Overmind Brood Starter-Kit generator head to v13-v22 saves, and to
    # early v23 saves whose kits had another layout (their generator cannot be reused).
    had_kits = "overmind.kit_head.0.weight" in b
    kit_in_dim = 2 * width + NODE_KIT_FEAT_DIM + GRADE_MEM_DIM + KIT_DIM
    if not (had_kits and b["overmind.kit_head.0.weight"].shape[1] == kit_in_dim
            and b["overmind.kit_logstd"].shape == (KIT_DIM,)):
        fresh_om = Overmind(_brain_size(b)).to(device=dev, dtype=dtype).state_dict()
        for k, v in fresh_om.items():
            if k.startswith("kit_"):
                b[f"overmind.{k}"] = v
        if had_kits:
            warnings.warn(f"{path} has Starter-Kits of an incompatible size: reset its kit generator and "
                          f"fell back to its template drones", RuntimeWarning)
            data["drone_policy"] = "legacy"
    b.setdefault("overmind.lean_weight", torch.zeros((len(LEANS), width), dtype=dtype, device=dev))  # new in v33
    b.setdefault("overmind.lean_bias", torch.zeros(len(LEANS), dtype=dtype, device=dev))
    b.setdefault("overmind.kit_usual", torch.zeros((2, KIT_DIM), dtype=dtype, device=dev))  # new in v31
    # v25 migration: brains that never crawled get untrained orders and newborn minds, and keep their Cerebrates still.
    data.setdefault("crawl", False)
    data.setdefault("echo", version < 32)  # older brains rely on hearing their own forecasts
    if "overmind.place_stay" not in b:
        fresh = Brain(_brain_size(b)).to(device=dev, dtype=dtype).state_dict()
        b.update({k: v for k, v in fresh.items() if k.startswith(("overmind.place_", "minds."))})
    # v30 migration: haul meant next to nothing for fighters. Now it is size, and the third kind starts as an ultralisk.
    if version < 30:
        row = (N_TEMPLATES - 1) * w.N_TRAITS + w.T_HAUL
        b["overmind.traits_mu.weight"][row] = 0.0
        b["overmind.traits_mu.bias"][row] = TEMPLATE_INIT_BIAS[-1][w.T_HAUL]
    # v29 migration: a new sense that older brains don't listen to yet.
    hive = b["overmind.embed_hive.weight"]
    if hive.shape[1] == GLOBALS - SENSES_LATER:
        b["overmind.embed_hive.weight"] = F.pad(hive, (0, SENSES_LATER))
    # v26 migration: Cerebrates that never spoke get newborn voices and stay silent.
    data.setdefault("voice", False)
    if "overmind.wish_head.0.weight" not in b:
        fresh = Brain(_brain_size(b)).to(device=dev, dtype=dtype).state_dict()
        b.update({k: v for k, v in fresh.items() if k.startswith(("overmind.wish_head.", "voice_scale"))})
    if "voices.0.query.0.weight" not in b:  # also the voices of v26 and v27, which called whole castes to one spot
        data["voice"] = False
        b["voice_scale"] = torch.zeros(len(REWARDS), dtype=dtype, device=dev)
        for k in [k for k in b if k.startswith("voices.")]:
            del b[k]
        b.update({f"voices.{i}.{k}": v.to(device=dev, dtype=dtype) for i in range(w.CEREBRATE_BROODS)
                  for k, v in CerebrateVoice().state_dict().items()})
    return data


def _default_drone_policy(version) -> str:
    """The drone policy of saves that don't record one."""
    return "kit" if version >= 23 else "legacy"


def _brain_size(weights):
    # Infer the architecture from the GRU so original v9 saves work unchanged.
    gates, width = weights["overmind.recall.weight_ih_l0"].shape
    for name, (hidden, memory) in SIZES.items():
        if (width, gates) == (hidden, 3 * memory):
            return name
    raise ValueError(f"Unknown Overmind dimensions {width} x {gates // 3}")


def read_save_info(path) -> dict:
    """Inspect checkpoint metadata without loading tensors onto CPU/GPU."""
    data = torch.load(path, map_location="meta", weights_only=True)
    version = int(data.get("version", 1))
    has_worlds = "worlds" in data
    info = {
        "version": version,
        "loadable": version in LOADABLE_VERSIONS,
        "size": _brain_size(data["brain"]) if version in LOADABLE_VERSIONS and "brain" in data else None,
        "map_size": int(data.get("map_size", w.SIZE)),
        "has_worlds": has_worlds,
        "n_worlds": len(data["worlds"]) if has_worlds else 0,
        "episode_ticks": int(data.get("episode_ticks", EPISODE_TICKS)),
        "rounds": int(data.get("rounds", 0)),
        "drone_policy": data.get("drone_policy", _default_drone_policy(version)),
    }
    return info


def save_size(path):
    data = torch.load(path, map_location="meta", weights_only=True)
    if data.get("version") not in LOADABLE_VERSIONS:
        raise ValueError(f"{path} comes from an older kind of hive that this version can't run")
    return _brain_size(data["brain"])


def save_version(path):
    """Which kind of hive a save holds, without needing to understand the rest of it."""
    return torch.load(path, map_location="cpu", weights_only=True).get("version", 1)
