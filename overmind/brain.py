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
import os
import warnings

import numpy as np
from numba import njit
import torch
import torch.nn.functional as F
from torch import nn

from . import world as w

torch.set_float32_matmul_precision("high")  # plenty for this, and noticeably faster

SAVE_VERSION = 19  # 1: splitting hive. 2,3: early. 4: smart drones. 5: dim nests. 6: no strains/herds.
LOADABLE_VERSIONS = (13, 14, 15, 16, 17, 18, SAVE_VERSION)  # 18: Multi-caste morphs. 19: XXL KV-cached temporal memory.
# 7: 4 identical strains. 8: fixed 4 morphs. 9: continuous egg traits + micro.
# 10: swarm awareness + human colonies + GRU guardrail. 11: topographic elevation + day/night rhythms.
# 12: Darwinian human camp lineages + archipelago gene pool. 13: 256x256 continent + Cerebrate tactical sub-brains.
# 14: finite lives, replacement planning and nest economics. 15: True Brood-Cerebrates + feral broods.
# 16: Nomadic crawling Cerebrates steered by dedicated Overmind migration calls.
# 17: Single-objective future Swarm Biomass B(t) unified Overmind PPO (replaces hand-tuned ledger weights).

DREAMS = 7  # hidden worlds lived alongside the real one
SPARRING = 3  # how many of them are training grounds for fighters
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
GAMMA_HIVE = 0.995  # per 8-tick Overmind thought (~1,600-tick / full 4-season year biomass horizon)
LAMBDA_HIVE = 0.95
CLIP = 0.2
VALUE_WEIGHT = 0.5
HIVE_LOSS_WEIGHT = 1.0  # first-class PPO weight for unified Swarm Biomass laying & critic
HIVE_VALUE_WEIGHT = 4.0  # fast critic calibration so PPO advantages reflect true growth, not raw wealth
HIVE_CRITIC_WARMUP = 16  # ~1k ticks of critic-only calibration before laying PPO relies on worth(whole)
HIVE_VOICE_BLEND = 0.25  # organism Biomass advantage blended into regional voice & FiLM moods
ENTROPY_WEIGHT = 0.01  # keeps the hive a little restless
TARGET_KL = 0.03  # abandon a round once the brain has moved this far
SHRINK_EVERY = 50  # gentle continual plasticity without erasing Transformer embeddings
SHRINK = 0.0005

THOUGHT_EVERY = 8  # ticks between Overmind thoughts; must divide ROLLOUT
THOUGHTS = ROLLOUT // THOUGHT_EVERY
REGION = 16  # tiles per side of one Overmind macro sector (16x16 sectors on 256x256)
REGIONS = w.SIZE // REGION
TOKENS = 1 + REGIONS**2  # the hive as a whole, then every region
CEREBRATE_CELL = 4  # tiles per side of one Cerebrate tactical micro-cell (4x sharper than Overmind)
FINE_REGIONS = w.SIZE // CEREBRATE_CELL
CEREBRATE_WIDTH = 48  # tiny ~37k-param local tactical conv net
CEREBRATE_SCALE = 0.55  # bounded residual amplitude so Cerebrates refine, never drown out, the Overmind
CEREBRATE_SCATTER = 0.25  # local tactical exploration noise inside Cerebrate auras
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
HORIZONS = (w.YEAR // 4, w.YEAR)  # ticks each forecast looks ahead
# Per brood: approaching old age, incubating, and three causes of death since the last thought.
# Plus free-drone share, reserve, recent deposits, feral share, and active Cerebrates per banner.
DEMOGRAPHICS = 2 * w.STRAINS * 5 + 4 + w.CEREBRATE_BROODS
GLOBALS = 13 + 2 * len(HORIZONS) + 2 * w.STRAINS + 2 * w.N_TRAITS + DEMOGRAPHICS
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
    ( 1.4,  1.4, -1.8,  0.2),  # F-2: heavy armor-piercing Ultralisk (~0.80/0.80/0.14/0.55)
)
CROWD = 100  # forecasts are in hundreds of drones
SEER_YEARS = 3  # how much of every world's past the Seer keeps studying
SEER_STEPS = 16  # its lessons per round
FORESIGHT = 0.25  # say of the hive's future in judging when and what to lay; the payback has 1
SURPRISE = 20.0  # forecast errors are small per thought; scale them to be noticed


class Geometry(nn.Module):
    """Decides, from the whole situation, which way every attention head looks.

    A small take on Leela Chess Zero's smolgen. It holds a set of patterns over offsets
    ("right around me", "far to the west"), and each thought mixes its own bias from them. An
    offset means the same everywhere, so what is learned about one home holds for any other.
    """

    def __init__(self, width=WIDTH, heads=HEADS):
        super().__init__()
        self.heads = heads
        span = 2 * REGIONS - 1
        axis = torch.arange(REGIONS)
        y, x = (t.flatten() for t in torch.meshgrid(axis, axis, indexing="ij"))
        dy, dx = y[None] - y[:, None] + REGIONS - 1, x[None] - x[:, None] + REGIONS - 1
        self.register_buffer("offset", dy * span + dx, persistent=False)
        # Patterns start as soft spots of all sizes, spread over every direction.
        step = torch.arange(span) - (REGIONS - 1.0)
        aim, size = torch.rand(PATTERNS, 2) * 2 - 1, torch.linspace(1, REGIONS / 2, PATTERNS)
        aim = aim * torch.linspace(0, REGIONS - 1, PATTERNS)[torch.randperm(PATTERNS)][:, None]
        far = (step[None, :, None] - aim[:, :1, None]) ** 2 + (step[None, None] - aim[:, 1:, None]) ** 2
        self.patterns = nn.Parameter(torch.exp(-far / (2 * size[:, None, None] ** 2)).flatten(1))
        self.hive, self.regions = nn.Linear(width, 64), nn.Linear(width, 64)
        self.mix = nn.Linear(64, heads * PATTERNS)
        nn.init.zeros_(self.mix.weight)  # a newborn looks everywhere alike
        nn.init.zeros_(self.mix.bias)

    def forward(self, x):
        gist = self.hive(x[:, 0]) + self.regions(x[:, 1:]).amax(1)
        mix = self.mix(F.gelu(gist)).unflatten(1, (self.heads, PATTERNS))
        bias = (mix @ self.patterns)[:, :, self.offset]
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

    def forward(self, x, kv=None):
        """x: (B, T, W). kv: optional (2, B, H, L_past, D) with L_past < max_window."""
        b, t, width = x.shape
        heads, dim = self.heads, self.head_dim
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(b, t, 3, heads, dim).permute(2, 0, 3, 1, 4).unbind(0)
        if kv is not None:
            keep = self.max_window - 1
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
        attn_bias = attn_bias.masked_fill(~valid[None], float("-inf"))
        y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_bias)
        x = x + self.out_proj(y.transpose(1, 2).reshape(b, t, width))
        x = x + self.ff2(F.gelu(self.ff1(self.norm2(x))))
        keep = self.max_window - 1
        if keep > 0:
            k_cache, v_cache = k_all[:, :, -keep:], v_all[:, :, -keep:]
        else:
            k_cache, v_cache = k_all[:, :, :0], v_all[:, :, :0]
        return x, torch.stack((k_cache, v_cache), dim=0)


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

    def forward(self, seq, kv_cache=None):
        """seq: (B, T, W). kv_cache: optional (L, 2, B, H, L_past, D)."""
        h = seq
        new_kvs = []
        for idx, layer in enumerate(self.layers):
            layer_kv = None if kv_cache is None else kv_cache[idx]
            h, next_kv = layer(h, layer_kv)
            new_kvs.append(next_kv)
        out = self.norm_out(h)
        return self.to_whole(out), self.to_region(out), torch.stack(new_kvs, dim=0)


class LoopedThinker(nn.Module):
    """A small transformer block applied over and over: longer thinking, no extra weights.

    Loops tend to blow up or forget what they were asked. So instead of a running sum, every
    pass starts from an attention-weighted mix of the original input and what each earlier
    pass contributed (block-wise Attention Residuals, arXiv 2603.15031). The weights sum to
    one, and the input is always on the menu.

    The first token stands for the hive as a whole. Before every pass, whatever all regions
    have in common moves into it. Otherwise the shared part grows until the differences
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
    """Looks at everything the hive remembers, recalls what it was thinking, then decides."""

    def __init__(self, size="standard"):
        super().__init__()
        width, recall_size = SIZES[size]
        spatial_layers, heads, temporal_layers, grad_ckpt = SIZE_SPECS[size]
        axis = torch.linspace(-1, 1, REGIONS)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).view(-1, 2)
        self.register_buffer("coords", coords, persistent=False)
        self.embed = nn.Linear(OVERMIND_CHANNELS - GLOBALS + (0 if GEOMETRY else 2), width)
        self.embed_hive = nn.Linear(GLOBALS, width)
        if not GEOMETRY:
            self.place = nn.Parameter(torch.randn(REGIONS**2, width) * 0.02)
        self.recall = nn.GRU(width, recall_size)
        self.recollect = nn.Linear(recall_size, width)
        self.think = LoopedThinker(width, layers=spatial_layers, heads=heads, grad_checkpoint=grad_ckpt)
        self.temporal = TemporalMemory(width, heads, temporal_layers) if temporal_layers > 0 else None
        self.norm_hive, self.norm_region = nn.LayerNorm(width), nn.LayerNorm(width)
        self.speak = nn.Linear(width, MOODS)
        # Each region can attract or repel drones elsewhere. Give the policy the
        # geometry of movement, but no rules about what is worth visiting. What suits all
        # loaded workers, empty workers or fighters is learned once, and strains split off from that.
        self.appeal = nn.Linear(width, 3, bias=False)
        self.split = nn.Linear(width, 2 * w.STRAINS, bias=False)
        # Sharp per-region (dy, dx) micro residuals on top of the smooth appeal+bearing field:
        # lets the Overmind draw local detours, flanking arcs, and stalker dodges in one region
        # without disturbing the rest of the map.
        self.micro_base = nn.Linear(width, 3 * 2, bias=False)
        self.micro_split = nn.Linear(width, 2 * w.STRAINS * 2, bias=False)
        # Dedicated Overmind migration calls for nomadic Cerebrates (base + zero-mean per Brood I..III).
        self.node_appeal = nn.Linear(width, 1, bias=False)
        self.node_split = nn.Linear(width, w.CEREBRATE_BROODS, bias=False)
        self.node_micro = nn.Linear(width, (1 + w.CEREBRATE_BROODS) * 2, bias=False)
        offset = coords.view(1, -1, 2) - coords.view(-1, 1, 2)
        distance = offset.norm(dim=-1, keepdim=True)
        decay = torch.exp(-distance / 0.55)
        raw_kernel = offset / distance.clamp_min(1e-6) * decay
        kernel = raw_kernel / raw_kernel.abs().sum(dim=1, keepdim=True)
        self.register_buffer("bearing", kernel.transpose(1, 2).reshape(-1, REGIONS**2), persistent=False)
        self.register_buffer("nest_bearing", raw_kernel.transpose(1, 2).reshape(-1, REGIONS**2), persistent=False)
        self.register_buffer("nest_decay", decay[:, :, 0], persistent=False)

        self.what = nn.Linear(width, w.N_BROODS + 1)
        self.strain = nn.Linear(width, w.CEREBRATE_BROODS)  # which Brood Banner (I..III) a new Cerebrate leads
        self.where = nn.Linear(width, w.N_BROODS)
        self.worth = nn.Linear(width, 1)
        # Multi-caste morph selector + per-template bio-engineering heads:
        # 2 Worker templates (W-0, W-1) + 3 Fighter templates (F-0, F-1, F-2), each with 4 continuous traits.
        self.morph_w = nn.Linear(width, WORKER_TEMPLATES)
        self.morph_f = nn.Linear(width, FIGHTER_TEMPLATES)
        self.traits_mu = nn.Linear(width, N_TEMPLATES * w.N_TRAITS)
        self.traits_logstd = nn.Parameter(torch.full((N_TEMPLATES, w.N_TRAITS), -0.45))
        # A newborn Overmind has no preferences: it must earn its influence.
        nn.init.zeros_(self.appeal.weight)
        nn.init.zeros_(self.split.weight)
        nn.init.zeros_(self.micro_base.weight)
        nn.init.zeros_(self.micro_split.weight)
        nn.init.zeros_(self.node_appeal.weight)
        nn.init.zeros_(self.node_split.weight)
        nn.init.zeros_(self.node_micro.weight)
        nn.init.orthogonal_(self.speak.weight, 0.1)
        nn.init.zeros_(self.speak.bias)
        for head in (self.what, self.strain, self.where, self.worth, self.morph_w, self.morph_f):
            nn.init.orthogonal_(head.weight, 0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.traits_mu.weight, 0.01)
        with torch.no_grad():
            self.traits_mu.bias.copy_(torch.tensor(TEMPLATE_INIT_BIAS, dtype=self.traits_mu.bias.dtype).flatten())

    def forward(self, views, recall, last=False, *, kv_cache=None, return_kv=False):
        """views: (time, batch, channels, regions, regions). recall: (batch, TOKENS, memory width).

        Returns raw messages, (what, where, worth, strain, ...), and the new recall (plus optional
        updated temporal KV cache when `return_kv=True`). With `last`, it only remembers earlier
        moments and thinks about the final one.
        """
        time, batch = views.shape[:2]
        seen = views.flatten(3).transpose(2, 3)
        near, hive = seen.split((KNOWN + 2, GLOBALS), -1)
        if GEOMETRY:
            x = self.embed(near)
        else:
            x = self.embed(torch.cat((near, self.coords.expand(time, batch, -1, -1)), -1)) + self.place
        x = torch.cat((self.embed_hive(hive[:, :, :1]), x), 2)
        memory, recall = self.recall(x.flatten(1, 2), recall.reshape(1, -1, self.recall.hidden_size).contiguous())
        memory = memory.view(time, batch, TOKENS, self.recall.hidden_size)
        if last:
            x, memory = x[-1:], memory[-1:]
        near_use = near[-1:] if last else near
        n_t = 1 if last else time
        inp = (x + self.recollect(memory)).flatten(0, 1)
        thought = self.think(inp)
        # Preserve direct normalized globals+GRU residual into `whole` so laying & critic never go blind.
        whole = (self.norm_hive(thought[:, 0]) + F.layer_norm(inp[:, 0], (inp.shape[-1],))) * 0.70710678
        thought = self.norm_region(thought[:, 1:])
        new_kv = None
        if self.temporal is not None:
            whole_seq = whole.view(n_t, batch, -1).transpose(0, 1)
            dw, dr, new_kv = self.temporal(whole_seq, kv_cache=kv_cache)
            whole = whole + dw.transpose(0, 1).reshape(n_t * batch, -1)
            thought = thought + dr.transpose(0, 1).reshape(n_t * batch, 1, -1)

        # Only explored/frontier passable land can attract or repel: neither mapped ocean (ch0 >= 0.45)
        # nor deep unseen ocean behind the shoreline (fresh == 0) can act as a gravity sink.
        n_frames = thought.shape[0]
        near_flat = near_use.reshape(n_frames, REGIONS * REGIONS, -1)
        ch0 = near_flat[..., 0:1]
        fresh = near_flat[..., w.N_CHANNELS:w.N_CHANNELS + 1]
        nest = near_flat[..., w.NEST_CHANNEL:w.NEST_CHANNEL + 1]
        has_nest = (nest > 0).to(thought.dtype)
        pass_f = ((ch0 < 0.45) & ((fresh > 0.005) | (nest > 0))).to(thought.dtype)
        pass_n = pass_f.sum(1, keepdim=True).clamp_min(1.0)

        # Confirmed-ocean edge clamp: never push any call straight into a mapped-ocean neighbor (ch0 >= 0.35) or map edge.
        sea2d = ch0[:, :, 0].view(n_frames, REGIONS, REGIONS) >= 0.35
        sea_pad = F.pad(sea2d.float(), (1, 1, 1, 1), value=1.0).bool()
        sea_n = sea_pad[:, :-2, 1:-1].reshape(n_frames, 1, REGIONS * REGIONS)
        sea_s = sea_pad[:, 2:, 1:-1].reshape(n_frames, 1, REGIONS * REGIONS)
        sea_w = sea_pad[:, 1:-1, :-2].reshape(n_frames, 1, REGIONS * REGIONS)
        sea_e = sea_pad[:, 1:-1, 2:].reshape(n_frames, 1, REGIONS * REGIONS)

        def _clamp_sea(vec):
            dy, dx = vec[..., 0], vec[..., 1]
            dy = torch.where(sea_n, dy.clamp_min(0.0), dy)
            dy = torch.where(sea_s, dy.clamp_max(0.0), dy)
            dx = torch.where(sea_w, dx.clamp_min(0.0), dx)
            dx = torch.where(sea_e, dx.clamp_max(0.0), dx)
            return torch.stack((dy, dx), -1)

        # Only differences between regions count: nowhere is better than here if all are equal.
        # Keep squad splits zero-mean within each caste so appeal owns the shared strategy cleanly.
        loaded, empty_a, fight_a = self.appeal(thought).split(1, -1)
        mb_load, mb_w, mb_f = self.micro_base(thought).unflatten(-1, (3, 2)).unbind(2)

        # Loaded workers home strictly toward living Nests (Overmind chooses per-nest weight via tanh(loaded))
        # plus a bounded local detour around bays/threats.
        nest_w = (torch.tanh(loaded) * has_nest).transpose(1, 2)
        nest_num = F.linear(nest_w, self.nest_bearing).unflatten(2, (-1, 2))
        nest_den = F.linear(has_nest.transpose(1, 2), self.nest_decay).clamp_min(1e-4).unsqueeze(-1)
        loaded_call = nest_num / nest_den + 0.25 * torch.tanh(mb_load)[:, None]

        base_ef_score = torch.cat((empty_a, fight_a), -1)
        base_ef_score = ((base_ef_score - (base_ef_score * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        base_ef = F.linear(base_ef_score, self.bearing).unflatten(2, (-1, 2)) + torch.stack((mb_w, mb_f), 1)

        split = self.split(thought).unflatten(-1, (2, w.STRAINS))
        split = (split - split.mean(-1, keepdim=True)).flatten(-2)
        split = ((split - (split * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        split_calls = F.linear(split, self.bearing).unflatten(2, (-1, 2))
        ms = self.micro_split(thought).unflatten(-1, (2, w.STRAINS, 2))
        ms = (ms - ms.mean(3, keepdim=True)).flatten(2, 3).transpose(1, 2)
        calls = torch.cat((loaded_call, base_ef.repeat_interleave(w.STRAINS, 1) + split_calls + ms), 1)

        # Nomadic Cerebrate migration vectors (Brood I..III): smooth regional appeal + sharp local nudge.
        n_base = self.node_appeal(thought)
        n_base = ((n_base - (n_base * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        nm = self.node_micro(thought).unflatten(-1, (1 + w.CEREBRATE_BROODS, 2))
        n_base_call = F.linear(n_base, self.bearing).unflatten(2, (-1, 2)) + nm[:, :, :1].transpose(1, 2)
        ns = self.node_split(thought)
        ns = ns - ns.mean(-1, keepdim=True)
        ns = ((ns - (ns * pass_f).sum(1, keepdim=True) / pass_n) * pass_f).transpose(1, 2)
        ns_calls = F.linear(ns, self.bearing).unflatten(2, (-1, 2))
        nm_split = (nm[:, :, 1:] - nm[:, :, 1:].mean(2, keepdim=True)).transpose(1, 2)
        n_calls = n_base_call.expand(-1, w.CEREBRATE_BROODS, -1, -1) + ns_calls + nm_split
        calls = _clamp_sea(torch.cat((calls, n_calls), 1))

        mood = self.speak(thought)
        raw = torch.cat((mood - mood.mean(1, keepdim=True), calls.transpose(1, 2).flatten(2)), -1)
        raw = raw.transpose(1, 2).unflatten(2, (REGIONS, REGIONS))

        trait_mu = self.traits_mu(whole[:, None] + thought).unflatten(-1, (N_TEMPLATES, w.N_TRAITS))
        trait_std = self.traits_logstd.clamp(-2.0, 0.25).exp()
        laying = (self.what(whole), self.where(thought).transpose(1, 2), self.worth(whole)[:, 0],
                  self.strain(whole), trait_mu, trait_std, self.morph_w(whole), self.morph_f(whole))
        recall_out = recall.view(batch, TOKENS, self.recall.hidden_size)
        if return_kv:
            return raw, laying, recall_out, new_kv
        return raw, laying, recall_out


class Seer(nn.Module):
    """Forecasts the hive's average size over each horizon from a handful of plain numbers.

    It is separate on purpose. As one more output of the Overmind it was drowned out by the
    drones' lessons and learned nothing. On its own it is tiny, runs on the CPU, and can go
    over years of history again and again.
    """

    SENSES = 15 + DEMOGRAPHICS  # situation, remembered food/freshness and expected turnover

    def __init__(self, worlds):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(self.SENSES, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                 nn.Linear(64, len(HORIZONS)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, w.SPORE_FLOOR / CROWD)
        self.optimizer = torch.optim.AdamW(self.parameters(), 1e-3, weight_decay=1e-2)
        self.patience = 1 - THOUGHT_EVERY / np.array(HORIZONS)
        pages = SEER_YEARS * w.YEAR // THOUGHT_EVERY
        self.register_buffer("senses", torch.zeros(pages, worlds, self.SENSES))
        self.register_buffer("lived", torch.zeros(pages, worlds))
        self.register_buffer("written", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def forecast(self, senses, lived):
        """Note how life went since the last page, turn it, and look ahead."""
        n, pages = int(self.written), len(self.lived)
        if n:
            self.lived[(n - 1) % pages] = torch.from_numpy(lived)
        senses = torch.from_numpy(senses).float()
        self.senses[n % pages] = senses
        self.written += 1
        return self.net(senses).numpy().astype(float)

    @torch.enable_grad()
    def study(self):
        n, pages = int(self.written), len(self.lived)
        if n < 2:
            return
        # Oldest page first. The newest has no outcome yet, only its own forecast.
        order = (torch.arange(max(0, n - pages), n) % pages)
        senses, lived = self.senses[order], self.lived[order].unsqueeze(-1).numpy()
        with torch.no_grad():
            ahead = self.net(senses[-1]).numpy()
        truth = np.empty((len(order) - 1, *ahead.shape), np.float32)
        for k in reversed(range(len(truth))):
            ahead = truth[k] = (1 - self.patience) * lived[k] + self.patience * ahead
        x, y = senses[:-1].flatten(0, 1), torch.from_numpy(truth).flatten(0, 1)
        for _ in range(SEER_STEPS):
            pick = torch.randint(len(x), (512,))
            loss = F.smooth_l1_loss(self.net(x[pick]), y[pick])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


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


class Cerebrate(nn.Module):
    """Shared-weight local tactical sub-brain (~37k params, memoryless, blind outside its aura).

    Reads a 4x4-tile local view inside each grown Cerebrate's aura, FiLM-modulated by the
    Overmind's macro sector directive, and outputs a bounded local tactical residual.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(CEREBRATE_CHANNELS, CEREBRATE_WIDTH, 3, padding=1)
        self.film1 = nn.Conv2d(MESSAGES, 2 * CEREBRATE_WIDTH, 1)
        self.conv2 = nn.Conv2d(CEREBRATE_WIDTH, CEREBRATE_WIDTH, 3, padding=1)
        self.film2 = nn.Conv2d(MESSAGES, 2 * CEREBRATE_WIDTH, 1)
        self.head = nn.Conv2d(CEREBRATE_WIDTH, MESSAGES, 1)
        nn.init.zeros_(self.film1.bias)
        nn.init.zeros_(self.film2.bias)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, fine_obs, aura, macro_raw):
        # Hard information bottleneck: zero everything outside grown Cerebrate auras.
        mask = (aura > 0).to(fine_obs.dtype)
        x = torch.cat((fine_obs * mask, aura), 1)
        cond = F.interpolate(macro_raw, size=fine_obs.shape[-2:], mode="bilinear", align_corners=False)
        s1, b1 = self.film1(cond).chunk(2, 1)
        h = F.silu((1 + s1.tanh()) * self.conv1(x) + b1) * mask
        s2, b2 = self.film2(cond).chunk(2, 1)
        h = F.silu((1 + s2.tanh()) * self.conv2(h) + b2) * mask
        return self.head(h) * aura


class Brain(nn.Module):
    """One set of drone reflexes, the Overmind that calls them, and a teacher for practice.

    The teacher only judges how well a drone's life is going while the hive learns. It knows
    more than the drone does, but nothing it knows ever reaches the drone.
    """

    def __init__(self, size="standard"):
        super().__init__()
        self.reflex = nn.Linear(w.N_SENSES, HIDDEN)
        # Workers and fighters share reflexes but not instincts.
        self.act = nn.Linear(HIDDEN, 2 * w.N_ACTIONS)
        self.signal = nn.Linear(HIDDEN, w.N_SIGNALS)
        # FiLM: mood -> scale and shift. It starts faint but not at zero: with deaf drones
        # and a silent Overmind, neither has a reason to start.
        self.film = nn.Linear(MOODS, 2 * HIDDEN, bias=False)
        self.teacher = nn.Sequential(nn.Linear(w.STRAIN, TEACHER), nn.Tanh(), nn.Linear(TEACHER, TEACHER), nn.Tanh(),
                                     nn.Linear(TEACHER, 2))
        self.overmind = Overmind(size)
        self.cerebrate = Cerebrate()
        nn.init.orthogonal_(self.film.weight, 0.5)
        for head in (self.act, self.signal):
            nn.init.orthogonal_(head.weight, 0.01)
            nn.init.zeros_(head.bias)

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

    def forward(self, stats, message):
        """Returns log-probabilities of actions and signals."""
        senses = stats[:, :w.N_SENSES]
        scale, shift = self.film(message[:, :MOODS]).chunk(2, 1)
        h = F.relu((1 + scale) * self.reflex(senses) + shift)
        workers, fighters = self.act(h).chunk(2, 1)
        calls = message[:, MOODS:].unflatten(1, (CALLS, 2))
        c_idx = call_for(stats)
        dy, dx = calls[torch.arange(len(calls), device=calls.device), c_idx].unbind(1)
        strength = torch.where(c_idx == 0, LOADED_PULL, PULL).unsqueeze(1)
        pull = F.pad(strength * torch.stack((-dy, dy, -dx, dx), 1), (w.UP, w.N_ACTIONS - w.RIGHT - 1))
        logits = workers + (fighters - workers) * senses[:, w.KIND:w.KIND + 1] + pull
        # Never offer impossible actions: biting air, chewing dirt, or walking into blocked water/walls/bodies.
        blocked = torch.zeros_like(logits, dtype=torch.bool)
        blocked[:, w.UP:w.RIGHT + 1] = senses[:, w.AROUND:w.AROUND + 16:4] > 0.5
        invalid = (senses @ self.needs + self.always < 0.5) | blocked
        logits = logits.masked_fill(invalid, -1e9)
        return F.log_softmax(logits, 1), F.log_softmax(self.signal(h), 1)

    def judge(self, stats):
        """The teacher's guess at how much reward lies ahead of each drone."""
        value = self.teacher(stats[:, :w.STRAIN])
        return value[:, 0] + (value[:, 1] - value[:, 0]) * stats[:, w.KIND]


def nearest_cells(pos, cell=REGION, grid=REGIONS):
    """The top-left of the four cells around each position, and how far it is past that one."""
    p = ((pos.float() + 0.5) / cell - 0.5).clamp(0, grid - 1)
    lo = p.long().clamp(max=grid - 2)
    return lo, p - lo


def nearest_regions(pos):
    return nearest_cells(pos, REGION, REGIONS)


@njit(cache=True, nogil=True)
def _drone_act_cpu(
    wi, alive, ys, xs, stats_all,
    macro_hwc, cereb_hwc, has_cereb,
    reflex_w, reflex_b, film_w, act_w, act_b, sig_w, sig_b,
    out_actions, out_signals,
):
    """Fused CPU drone reflex forward + Gumbel-max sampling for inference mode (zero GPU launch overhead)."""
    population = 0
    inv_region = 1.0 / REGION
    inv_fine = 1.0 / CEREBRATE_CELL
    max_reg = REGIONS - 1.0
    max_reg_lo = REGIONS - 2
    max_fine = FINE_REGIONS - 1.0
    max_fine_lo = FINE_REGIONS - 2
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

        # Transposed weights let the CPU vectorize across hidden units without reordering sums.
        for hi in range(HIDDEN):
            h[hi] = reflex_b[hi]
        for si in range(w.N_SENSES):
            for hi in range(HIDDEN):
                h[hi] += reflex_w[si, hi] * st[si]
        for hi in range(HIDDEN):
            scale = film_w[hi, 0] * m0 + film_w[hi, 1] * m1 + film_w[hi, 2] * m2
            shift = film_w[HIDDEN + hi, 0] * m0 + film_w[HIDDEN + hi, 1] * m1 + film_w[HIDDEN + hi, 2] * m2
            v = (1.0 + scale) * h[hi] + shift
            h[hi] = v if v > 0.0 else 0.0

        # Action logits + Overmind directional pull + hard validity mask + Gumbel-max sample.
        row_off = w.N_ACTIONS if is_fighter else 0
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
            ra = row_off + a
            logit = act_b[ra]
            for hi in range(HIDDEN):
                logit += act_w[ra, hi] * h[hi]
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
            logit = sig_b[g]
            for hi in range(HIDDEN):
                logit += sig_w[g, hi] * h[hi]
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


def mood_at(moods, thought, pos):
    """Blend the moods of the nearest cells (works for both 16x16 macro and 64x64 fine grids)."""
    grid = moods.shape[-1]
    lo, part = nearest_cells(pos, w.SIZE // grid, grid)
    fy, fx = part.unbind(1)
    y, x = lo.unbind(1)
    fy, fx = fy[:, None], fx[:, None]
    m = moods.permute(0, 2, 3, 1)
    top = m[thought, y, x] * (1 - fx) + m[thought, y, x + 1] * fx
    bottom = m[thought, y + 1, x] * (1 - fx) + m[thought, y + 1, x + 1] * fx
    return top * (1 - fy) + bottom * fy


def voice_at(macro, cereb, thought, pos, link=None, cereb_aura=None):
    """Direct 16x16 Overmind mood (linked drones only) plus 64x64 Cerebrate micro (own brood inside aura)."""
    out = mood_at(macro, thought, pos)
    if link is not None:
        out = out * link[:, None]
    if cereb is not None:
        delta = mood_at(cereb, thought, pos)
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


OUTPOST_TOTAL_COST = w.BASE_EGG_COST[w.OUTPOST] + w.EGG_TICKS[w.OUTPOST] * w.OUTPOST_FEED


def swarm_biomass(s):
    """Exact Conserved Living Biomass (hundreds of food-equivalents embodied in the living Swarm).

    Strict conservation of mass (>= 1.0 real harvested food spent per 1.0 living biomass):
    10 food of cheap Zerglings == 10 food of heavy Ultralisks == 10 food of Creep Cerebrates,
    and paid incubating eggs count for their exact food invested so laying a 300-tick Outpost
    never creates a fake dip inside a 64-tick online PPO rollout.
    """
    alive = s.u_alive
    drone_mass = 0.0
    if alive.any():
        k = s.u_kind[alive]
        tr = s.u_traits[alive]
        base = np.where(k == w.FIGHTER, w.BASE_EGG_COST[w.FIGHTER], w.BASE_EGG_COST[w.WORKER])
        load = (0.55 * (tr[:, 0] ** 1.6) + 0.50 * (tr[:, 1] ** 1.6)
                + 0.45 * (tr[:, 2] ** 1.6) + 0.10 * (tr[:, 3] ** 1.6))
        synergy = 0.12 * (tr[:, 0] + tr[:, 1] + tr[:, 2]) ** 2
        drone_mass = float((base + load + synergy).sum())
    egg_mass = 0.0
    paid_eggs = s.e_alive & (s.e_brood > 0)
    if paid_eggs.any():
        ek = s.e_kind[paid_eggs]
        is_out = ek == w.OUTPOST
        if (~is_out).any():
            dk = ek[~is_out]
            etr = s.e_traits[paid_eggs][~is_out]
            ebase = np.where(dk == w.FIGHTER, w.BASE_EGG_COST[w.FIGHTER], w.BASE_EGG_COST[w.WORKER])
            eload = (0.55 * (etr[:, 0] ** 1.6) + 0.50 * (etr[:, 1] ** 1.6)
                     + 0.45 * (etr[:, 2] ** 1.6) + 0.10 * (etr[:, 3] ** 1.6))
            esyn = 0.12 * (etr[:, 0] + etr[:, 1] + etr[:, 2]) ** 2
            egg_mass += float((ebase + eload + esyn).sum())
        if is_out.any():
            eleft = np.clip(s.e_left[paid_eggs][is_out], 0.0, w.EGG_TICKS[w.OUTPOST])
            fed = (w.EGG_TICKS[w.OUTPOST] - eleft) * w.OUTPOST_FEED
            egg_mass += float((w.BASE_EGG_COST[w.OUTPOST] + fed).sum())
    cer_mass = float(s.n_alive[1:].sum()) * OUTPOST_TOTAL_COST
    return (drone_mass + egg_mass + cer_mass) / 100.0


class Memory:
    """One rollout in every world.

    Drones are indexed by slot: world * MAX_UNITS + unit.
    """

    def __init__(self, worlds, device, recall_size=RECALL):
        slots = worlds * w.MAX_UNITS
        self.views = torch.zeros((THOUGHTS, worlds, OVERMIND_CHANNELS, REGIONS, REGIONS), device=device)
        self.recall = torch.zeros((worlds, TOKENS, recall_size), device=device)  # as the rollout began
        self.temporal_kv = None  # optional KV cache snapshot at rollout start (XXL)
        self.scatter = torch.zeros((THOUGHTS, worlds, MESSAGES, REGIONS, REGIONS), device=device)  # variations tried
        self.said = torch.zeros_like(self.scatter)  # what was said with them, before squashing
        # Local 4x4 Cerebrate rollout buffers (half precision to keep VRAM tiny).
        self.fine_views = torch.zeros((THOUGHTS, worlds, KNOWN + 2, FINE_REGIONS, FINE_REGIONS),
                                      device=device, dtype=torch.float16)
        self.aura = torch.zeros((THOUGHTS, worlds, 1, FINE_REGIONS, FINE_REGIONS),
                                device=device, dtype=torch.float16)
        self.c_scatter = torch.zeros((THOUGHTS, worlds, MESSAGES, FINE_REGIONS, FINE_REGIONS),
                                     device=device, dtype=torch.float16)
        self.c_said = torch.zeros_like(self.c_scatter)
        self.logp = torch.zeros((ROLLOUT, slots), device=device)
        self.value = torch.zeros((ROLLOUT, slots), device=device)
        # These live on the CPU side of the world and are uploaded once per rollout.
        self.stats = np.zeros((ROLLOUT, slots, w.N_STATS), np.float32)
        self.pos = np.zeros((ROLLOUT, slots, 2), np.int64)
        self.choice = np.zeros((ROLLOUT, slots, 2), np.int64)  # action, signal
        self.reward = np.zeros((ROLLOUT, slots), np.float32)
        self.done = np.zeros((ROLLOUT, slots), np.bool_)
        self.valid = np.zeros((ROLLOUT, slots), np.bool_)
        # Living Cerebrate snapshots per thought for nomadic migration PPO credit.
        self.node_pos = np.zeros((THOUGHTS, worlds, w.MAX_NODES, 2), np.int64)
        self.node_role = np.zeros((THOUGHTS, worlds, w.MAX_NODES), np.int64)
        self.node_inflow = np.zeros((THOUGHTS, worlds, w.MAX_NODES), np.float32)
        # Unified Biomass Overmind PPO buffers (per 8-tick thought, per world).
        self.hive_reward = torch.zeros((THOUGHTS, worlds), device=device)
        self.hive_value = torch.zeros((THOUGHTS, worlds), device=device)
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
        self.lay_legal = torch.zeros((THOUGHTS, worlds, w.N_BROODS, REGIONS * REGIONS), device=device, dtype=torch.bool)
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


class Hive:
    """Worlds + brain + learner, advanced one tick at a time."""

    def __init__(self, seed=0, device=None, dreams=DREAMS, size="standard", *, islands=None):
        self.size = size
        self._has_dreams = islands is None and dreams > 0
        _, recall_size = SIZES[size]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        if islands is None:
            self.worlds = [w.new_world(seed + 1000 * k) for k in range(1 + dreams)]
            for k, dream in enumerate(self.worlds[1:]):  # dreams start in different seasons
                dream.clock[w.TICK] = 500 * (k + 1)
                w.update_weather(dream)
                if k < SPARRING:
                    w.make_sparring(dream, SPARRING_FIGHTERS)
        else:  # Evaluation islands start together with no sparring bonuses.
            self.worlds = [w.new_world(s) for s in islands]
        self.world = self.worlds[0]
        self.caches = [w.new_cache() for _ in self.worlds]
        self.pool = ThreadPoolExecutor(min(os.cpu_count() or 8, len(self.worlds)))
        self.brain = Brain(size).to(self.device)
        self._graph_key = None
        self._thought_graph = None
        self._use_graph = self.device.type == "cuda"
        self._new_optimizers()
        self.learning = True
        self.rounds = 0
        self.overmind_on = True
        self.cerebrates_on = True
        self.info = {"influence": 0.0, "reward": 0.0, "act_entropy": 1.0, "signal_entropy": 1.0,
                     "kl": 0.0, "value_loss": 0.0, "biomass": 0.0, "hive_value": 0.0, "hive_value_loss": 0.0}

        count, n = len(self.worlds), w.MAX_UNITS
        self.recording = Memory(count, self.device, recall_size)
        self.studying = Memory(count, self.device, recall_size)
        self.t = 0
        self.lessons = []  # minibatches still waiting to be learned
        self.lessons_per_tick = 0.0
        self.lesson_credit = 0.0

        if self.device.type == "cuda":
            self._maps_buf = torch.zeros((count, w.N_CHANNELS, w.PADDED, w.PADDED), dtype=torch.uint8, pin_memory=True)
            self.maps = self._maps_buf.numpy()
        else:
            self._maps_buf = None
            self.maps = np.zeros((count, w.N_CHANNELS, w.PADDED, w.PADDED), np.uint8)
        self.stats = np.zeros((count, n, w.N_STATS), np.float32)
        self.all_actions = np.zeros((count, n), np.int64)
        self.all_signals = np.zeros((count, n), np.int64)
        self.actions = self.all_actions[0]  # the real world's drones
        self.reward = np.zeros((count, n), np.float32)
        self.done = np.zeros((count, n), np.bool_)
        # Cached CPU copies of tiny drone reflex weights & voices for fast inference-only ticks.
        self._cpu_reflex_ver = None
        self._cpu_reflex = None
        self._cpu_voice_ver = None
        self._cpu_macro_hwc = None
        self._cpu_cereb_hwc = np.zeros((1, 1, 1, MESSAGES), np.float32)
        self._cpu_has_cereb = False
        # The hive's shared memory of each map: every tile as it looked when last seen.
        self.all_known = torch.zeros(count, KNOWN, w.SIZE, w.SIZE, device=self.device)
        self._singles = torch.tensor(SINGLES, device=self.device)
        self._cost_weights = torch.tensor([0.55, 0.50, 0.45, 0.10], device=self.device)
        self.view = torch.zeros(count, OVERMIND_CHANNELS, REGIONS, REGIONS, device=self.device)
        self.fine_view = torch.zeros(count, KNOWN + 2, FINE_REGIONS, FINE_REGIONS, device=self.device)
        self.aura = torch.zeros(count, 1, FINE_REGIONS, FINE_REGIONS, device=self.device)
        self._has_aura = False
        centers = torch.arange(FINE_REGIONS, device=self.device, dtype=torch.float32) * CEREBRATE_CELL + CEREBRATE_CELL * 0.5
        self._fine_y, self._fine_x = centers[:, None], centers[None, :]
        self.all_moods = torch.zeros(count, MESSAGES, REGIONS, REGIONS, device=self.device)  # Overmind macro field
        self.heard = torch.zeros_like(self.all_moods)  # Overmind macro field with exploration scatter
        self.c_moods = torch.zeros(count, MESSAGES, FINE_REGIONS, FINE_REGIONS, device=self.device)  # Cerebrate delta
        self.c_heard = torch.zeros_like(self.c_moods)  # Cerebrate delta with local exploration scatter
        self.raw, self.scatter = torch.zeros_like(self.all_moods), torch.zeros_like(self.all_moods)
        self.c_raw = torch.zeros_like(self.c_moods)
        self.c_scatter = torch.zeros_like(self.c_moods)
        self.recall = torch.zeros(count, TOKENS, recall_size, device=self.device)
        self.temporal_kv = None
        self.since_thought = THOUGHT_EVERY

        # Forecasts, per world and horizon, and the living they are checked against.
        self.seer = Seer(count)
        self.patience = self.seer.patience
        self.forecast = np.full((count, len(HORIZONS)), w.SPORE_FLOOR / CROWD)
        self.surprise = np.zeros((count, len(HORIZONS)))
        self.crowd, self.crowd_ticks = np.zeros(count), 0
        self.last_losses = np.stack([s.losses for s in self.worlds])
        self.thoughts = 0
        self.diary = deque(maxlen=OUTPOST_DEADLINE // THOUGHT_EVERY + 8)  # [forecast, how life then went]

        # Laying decisions wait here until their clutch has had time to prove itself.
        self.broods = [0] * count
        self.pending = [deque() for _ in self.worlds]
        self.saving = [deque(maxlen=MAX_SAVERS) for _ in self.worlds]  # waits since the last clutch
        self.last_laid = np.array([s.clock[w.TICK] for s in self.worlds], np.int64)
        self.album = deque(maxlen=LEADUP)  # recent views, and the recall each was met with
        self.judged = []
        self.laying_lessons = deque()
        self.brood_rounds = 0
        self.payback = [None] * w.N_BROODS  # read-only telemetry (no longer drives Overmind training)
        self.last_clutch = None  # tick, kind, eggs, region y, region x
        self.wishes = torch.zeros(w.N_BROODS, REGIONS, REGIONS, device=self.device)
        # Unified single-objective Biomass PPO state.
        self.last_hive_value = torch.zeros(count, device=self.device)
        self.last_lay = None
        self.hive_advantage = torch.zeros((THOUGHTS, count), device=self.device)
        self.hive_target = torch.zeros((THOUGHTS, count), device=self.device)
        self.regular_mask = torch.tensor([s.drill[0] == 0 for s in self.worlds], device=self.device, dtype=torch.bool)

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
                if name.startswith(("overmind.", "cerebrate.", "film.")) and id(p) not in decay_ids]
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
        macro = F.interpolate(self.all_moods[:1], size=(FINE_REGIONS, FINE_REGIONS),
                              mode="bilinear", align_corners=False)
        return macro + self.c_moods[:1]

    @property
    def outlook(self):
        """Drones the Overmind expects in the real world, on average, over each horizon."""
        return np.maximum(0, self.forecast[0] * CROWD)

    @property
    def dread(self):
        """How far below today it expects the coming season to be. 0 is calm, 1 is doom."""
        return float(np.clip(1 - self.outlook[0] / max(1, self.world.u_alive.sum()), 0, 1))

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
        """Keep tiny CPU copies of drone reflex weights and current voices in sync via version counters."""
        b = self.brain
        rver = (b.reflex.weight._version, b.reflex.bias._version, b.film.weight._version,
                b.act.weight._version, b.act.bias._version, b.signal.weight._version, b.signal.bias._version)
        if rver != self._cpu_reflex_ver:
            self._cpu_reflex = (
                np.ascontiguousarray(b.reflex.weight.detach().float().cpu().numpy().T),
                np.ascontiguousarray(b.reflex.bias.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.film.weight.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.act.weight.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.act.bias.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.signal.weight.detach().float().cpu().numpy()),
                np.ascontiguousarray(b.signal.bias.detach().float().cpu().numpy()),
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

    @staticmethod
    def _situation(s):
        angle = 2 * np.pi * s.clock[w.TICK] / w.YEAR
        day_angle = 2 * np.pi * s.clock[w.TICK] / w.DAY_LENGTH
        pop = int(s.u_alive.sum())
        camps = float((s.colonies[:, 0] > 0).sum()) / w.MAX_COLONIES
        return (np.sin(angle), np.cos(angle), np.sin(day_angle), np.cos(day_angle),
                pop / 200, s.store[0] / w.STORE_CAP, s.e_alive.sum() / 60,
                s.u_kind[s.u_alive].sum() / max(1, pop), (s.n_alive.sum() - 1) / (w.MAX_NODES - 1),
                s.clock[w.STALKERS_ON], s.clock[w.GUARDIANS_ON], s.clock[w.COLONIES_ON], camps)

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
        """Smooth [0, 1] tactical aura around grown Cerebrates (slots 1..MAX_NODES-1, never Core)."""
        n = len(self.worlds) if n is None else n
        worlds = self.worlds[:n]
        alive = np.stack([s.n_alive[1:] for s in worlds])
        if not alive.any():
            return torch.zeros(n, 1, FINE_REGIONS, FINE_REGIONS, device=self.device)
        # One batched distance calculation. Dead slots sit outside the map, beyond aura range.
        coords = np.empty((*alive.shape, 2), np.float32)
        for row, s in zip(coords, worlds):
            row[:, 0], row[:, 1] = s.n_y[1:], s.n_x[1:]
        coords[~alive] = -w.CEREBRATE_RADIUS
        y, x = torch.from_numpy(coords).to(self.device, non_blocking=True).unbind(-1)
        dist = torch.hypot(self._fine_y - y[..., None, None], self._fine_x - x[..., None, None])
        return ((w.CEREBRATE_RADIUS - dist.amin(1, keepdim=True)) / 8.0).clamp_(0.0, 1.0)

    def _cerebrate_voice(self, c_raw, aura):
        if not (self.overmind_on and self.cerebrates_on) or c_raw is None:
            return torch.zeros(aura.shape[0], MESSAGES, FINE_REGIONS, FINE_REGIONS,
                               device=aura.device, dtype=aura.dtype)
        return CEREBRATE_SCALE * c_raw.tanh() * aura

    def _forward_thought(self, view, recall, kv):
        model = self.brain.overmind
        # XXL has a different input shape every thought until its sliding window fills.
        fixed = model.temporal is None or (kv is not None and kv.shape[4] == TEMPORAL_WINDOW - 1)
        if self._use_graph and fixed and not torch.is_grad_enabled():
            key = (model, model.training, len(view), torch.get_float32_matmul_precision())
            if key != self._graph_key:
                self._thought_graph = _ThoughtGraph(view.device)
                self._graph_key = key
            try:
                return self._thought_graph.run(model, view, recall, kv)
            except RuntimeError as exc:
                if self._thought_graph.warmups:
                    raise
                self._thought_graph = None
                self._use_graph = False
                warnings.warn(f"CUDA graph unavailable, continuing with eager thoughts: {exc}", RuntimeWarning)
        return model(view[None], recall, kv_cache=kv, return_kv=True)

    def _think(self, maps):
        n = maps.shape[0]
        worlds = self.worlds[:n]
        seen = self._remember(maps)
        lived = (self.crowd[:n] / self.crowd_ticks if self.crowd_ticks
                 else np.array([s.u_alive.sum() for s in worlds])) / CROWD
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
        aura = self._cerebrate_aura(n)
        self.aura[:n] = aura
        self._has_aura = any(s.n_alive[1:].any() for s in worlds)
        use_cerebrates = self.overmind_on and self.cerebrates_on and self._has_aura

        remembered = self.all_known[:n, [1, -1]].mean((2, 3))  # food, freshness
        situation = np.array([self._situation(s) for s in worlds], float)
        demographics = np.stack([self._demographics(s, self.last_losses[k]) for k, s in enumerate(worlds)])
        globals_ = np.concatenate([situation, self.forecast[:n], self.surprise[:n],
                                   self._strains(worlds), self._mean_traits(worlds), demographics], 1).astype(np.float32)
        v[:, KNOWN + 2:] = torch.from_numpy(globals_).to(self.device, non_blocking=True)[:, :, None, None]

        before = self.recall[:n].clone()
        kv_in = self.temporal_kv
        if kv_in is not None and kv_in.shape[2] != n:
            kv_in = kv_in[:, :, :n] if kv_in.shape[2] > n else None
        use_bf16 = torch.get_float32_matmul_precision() != "highest"
        with torch.autocast(self.device.type, torch.bfloat16, enabled=use_bf16):
            raw, laying, recall, new_kv = self._forward_thought(v, before, kv_in)
            if use_cerebrates:
                c_raw = self.brain.cerebrate(fv, aura, raw)
            else:
                c_raw = torch.zeros_like(self.c_raw[:n])
        self.raw[:n], self.recall[:n], self.c_raw[:n] = raw.float(), recall.float(), c_raw.float()
        if new_kv is not None:
            self.temporal_kv = new_kv.float().detach()
        laying = tuple(t.float() for t in laying)
        self.last_hive_value[:n] = laying[2]
        self.info["biomass"] = swarm_biomass(self.worlds[0]) * 100.0
        self.scatter[:n] = torch.randn_like(self.raw[:n]) * (SCATTER if self.learning and self.overmind_on else 0.0)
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
        if self.learning:  # half precision is plenty, and hundreds of these are kept
            self.album.append((v.half(), before.half()))
        self.info["hive_value"] = float(laying[2][0].item()) * 100.0
        remembered = remembered.cpu().numpy()
        senses = np.concatenate([situation, 5 * remembered[:, :1], remembered[:, 1:], demographics], 1)
        if n == len(self.worlds):
            self._foresee(self.seer.forecast(senses, lived), lived)
        else:
            now_fc = self.seer.net(torch.from_numpy(senses).float()).numpy().astype(float)
            error = (1 - self.patience) * lived[:, None] + self.patience * now_fc - self.forecast[:n]
            self.surprise[:n] = np.clip(SURPRISE * error, -2, 2) if self.thoughts else 0.0
            self.forecast[:n] = now_fc
            self.thoughts += 1
        film = self.brain.film.weight
        self.info["influence"] = (self.moods[0, :MOODS].flatten(1).T @ film.T).abs().mean()
        self._lay(laying, seen[:, 0].cpu().numpy() > 0)

    def _foresee(self, now, lived):
        """Compare the last forecast with how things went and how they look now."""
        before = self.forecast
        error = (1 - self.patience) * lived[:, None] + self.patience * now - before
        self.surprise = np.clip(SURPRISE * error, -2, 2) if self.thoughts else np.zeros_like(now)
        if self.diary:
            self.diary[-1][1] = lived
        self.diary.append([now, lived])
        self.forecast = now
        self.thoughts += 1

    def _hindsight(self, k, thought):
        """Did life in world k go better or worse than forecast since that thought?"""
        age = self.thoughts - 1 - thought
        pages = list(self.diary)[len(self.diary) - 1 - age:]
        steps = self.patience ** np.arange(age)[:, None]
        lived = np.array([page[1][k] for page in pages[:age]]).reshape(-1, 1)
        total = ((1 - self.patience) * steps * lived).sum(0) + self.patience**age * self.forecast[k]
        return float((total - pages[0][0][k]).mean())

    def _voice(self, raw):
        return raw.tanh() if self.overmind_on else raw * 0

    def _steer_cerebrates(self, n):
        """Deliver Overmind macro migration calls to every living Cerebrate (slots 1..MAX_NODES-1)."""
        worlds = self.worlds[:n]
        for s in worlds:
            s.n_pull.fill(0.0)
        if not self.overmind_on:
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

    @torch.no_grad()
    def tick(self):
        n = self._active_worlds()
        worlds = self.worlds[:n]
        starting = self.learning and self.t % THOUGHT_EVERY == 0
        before = self.recall.clone() if self.learning and (self.t == 0 or self.t == ROLLOUT) else self.recall
        before_kv = (self.temporal_kv.clone()
                     if self.learning and (self.t == 0 or self.t == ROLLOUT) and self.temporal_kv is not None
                     else None)
        if starting or self.since_thought >= THOUGHT_EVERY:
            self._think(self._survey())
            self.since_thought = 0
        self.since_thought += 1
        # Spending and rationing can change whether a nest offers food on this very tick.
        self._feel()

        if not self.learning:
            self._sync_cpu_inference(n)
            for wi, s in enumerate(worlds):
                self.crowd[wi] += _drone_act_cpu(
                    wi, s.u_alive, s.u_y, s.u_x, self.stats,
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
                here = np.stack((ys[world, unit], xs[world, unit]), 1)
                pos = torch.from_numpy(here).to(self.device, non_blocking=True)
                index = idx // w.MAX_UNITS
                stats = torch.from_numpy(senses).to(self.device, non_blocking=True)
                c_field = self.c_heard[:n] if (self.overmind_on and self.cerebrates_on and self._has_aura) else None
                act_logp, sig_logp = self.brain(
                    stats, voice_at(self.heard[:n], c_field, index, pos, stats[:, w.LINK], stats[:, w.CEREB_AURA]))
                action, signal = self._sample(act_logp), self._sample(sig_logp)
                logp = act_logp.gather(1, action[:, None])[:, 0] + sig_logp.gather(1, signal[:, None])[:, 0]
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
                m.c_scatter[k] = self.c_scatter.half()
                m.c_said[k] = (self.c_raw + self.c_scatter).half()
                m.hive_value[k] = self.last_hive_value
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
            if t == 0:
                m.recall = before
                m.temporal_kv = before_kv
            m.valid[t] = alive
            if len(slots):
                m.stats[t, slots], m.pos[t, slots], m.choice[t, slots] = senses, here, chosen.T
                m.logp[t, idx], m.value[t, idx] = logp, value

        self.crowd_ticks += 1
        self._step()
        if self.learning and len(self.worlds) > 1 and int(self.worlds[0].clock[w.TICK]) % 500 == 0:
            self._migrate_human_pools()

        if self.learning:
            self.recording.reward[self.t] = self.reward.ravel()
            self.recording.done[self.t] = self.done.ravel()
            self.t += 1
            if self.t % THOUGHT_EVERY == 0:
                k_done = self.t // THOUGHT_EVERY - 1
                r_hive = [(1.0 - GAMMA_HIVE) * swarm_biomass(s) for s in self.worlds]
                self.recording.hive_reward[k_done] = torch.tensor(r_hive, device=self.device, dtype=torch.float32)
            self.lesson_credit += self.lessons_per_tick
            while self.lesson_credit >= 1:
                self.lesson_credit -= 1
                self._learn_one()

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
        """Per-region base egg costs (n, N_BROODS, REGIONS, REGIONS) for the Overmind's designed genomes."""
        n_t = trait_mu.shape[-2]
        t = trait_mu.sigmoid().view(-1, REGIONS, REGIONS, n_t, w.N_TRAITS)
        load = (t.pow(1.6) * self._cost_weights).sum(-1)
        synergy = 0.12 * t[..., :3].sum(-1).square()
        extra = load + synergy
        out = torch.empty((t.shape[0], w.N_BROODS, REGIONS, REGIONS), device=t.device, dtype=torch.float32)
        if n_t == 2:
            out[:, w.WORKER] = w.BASE_EGG_COST[w.WORKER] + extra[..., 0]
            out[:, w.FIGHTER] = w.BASE_EGG_COST[w.FIGHTER] + extra[..., 1]
        else:
            out[:, w.WORKER] = w.BASE_EGG_COST[w.WORKER] + extra[..., :WORKER_TEMPLATES].amin(-1)
            out[:, w.FIGHTER] = w.BASE_EGG_COST[w.FIGHTER] + extra[..., WORKER_TEMPLATES:].amin(-1)
        out[:, w.OUTPOST] = w.BASE_EGG_COST[w.OUTPOST]
        return out.detach().cpu().numpy()

    def _lay(self, laying, seen):
        self.last_lay = None
        n = len(seen)
        worlds = self.worlds[:n]
        for s in worlds:
            s.reserve[0] = w.BROOD_RESERVE if self.overmind_on else w.RESERVE
        rows_n = torch.arange(n, device=self.device)
        if self.overmind_on:
            # Sample candidate Worker (0..1) and Fighter (0..2) templates first so region costs match exact morph.
            mw_logp = F.log_softmax(laying[6], 1)
            mf_logp = F.log_softmax(laying[7], 1)
            w_morph = self._sample(mw_logp) if self.learning else mw_logp.argmax(1)
            f_morph = self._sample(mf_logp) if self.learning else mf_logp.argmax(1)
            w_slot = w_morph
            f_slot = WORKER_TEMPLATES + f_morph
            sel_mu = torch.stack((
                laying[4][rows_n, :, w_slot],
                laying[4][rows_n, :, f_slot],
            ), dim=2)  # (n, REGIONS*REGIONS, 2, N_TRAITS)
            costs = self._designed_costs(sel_mu)
            options = np.stack([
                w.lay_options_for_cached(worlds[k], self.caches[k], seen[k], REGION, costs[k])
                for k in range(n)
            ])
        else:
            options = np.stack([w.lay_options(worlds[k], seen[k], REGION) for k in range(n)])
        now = np.array([s.clock[w.TICK] for s in worlds])
        choosers = np.flatnonzero(options.any((1, 2, 3)))
        for k in choosers:
            self.broods[k] = self.broods[k] % (w.LEDGER - 1) + 1
            worlds[k].ledger[self.broods[k]] = 0
        if not self.overmind_on:
            # Muted: pure instinct. Workers, as close to home as they fit.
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
        # Worlds without any option get a harmless "wait" so the batch stays rectangular.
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
        strains = self._sample(strain_logp)  # 0..CEREBRATE_BROODS-1; passed as banner 1..CEREBRATE_BROODS on OUTPOST
        mu, std = laying[4][rows, regions, t_slot], laying[5][t_slot]
        trait_z = mu + std * torch.randn_like(mu) if self.learning else mu
        traits = trait_z.sigmoid()
        trait_logp = (-0.5 * ((trait_z - mu) / std).square() - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1)
        what_logp, place_logp, strain_logp = what_logp[rows, kinds], place_logp[rows, regions], strain_logp[rows, strains]
        if options[0].any():
            self.wishes = where_logp[0].exp().view(w.N_BROODS, REGIONS, REGIONS) * legal[0].view(
                w.N_BROODS, REGIONS, REGIONS)
        picks = torch.stack([kinds, regions, strains]).tolist()
        trait_list = traits.tolist()
        for k in choosers:
            kind, region, strain = (pick[k] for pick in picks)
            if kind == WAIT:
                # Only an intentional WAIT banks a larger reserve until the next decision.
                worlds[k].reserve[0] = w.SAVING_RESERVE
            else:
                banner = 1 + strain if kind == w.OUTPOST else 0
                self._place(k, kind, region // REGIONS, region % REGIONS, seen[k], banner, trait_list[k])
                self.last_laid[k] = now[k]
        if self.learning and n == len(self.worlds):
            active_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
            active_mask[torch.as_tensor(choosers, device=self.device, dtype=torch.long)] = True
            self.last_lay = (active_mask, kinds, regions, strains, morphs, what_logp, place_logp, strain_logp,
                             morph_logp, trait_z, trait_logp, legal, may_wait)

    def _place(self, k, kind, ry, rx, seen, strain=0, traits=None):
        if traits is None:
            traits = (w.DEFAULT_TRAIT,) * w.N_TRAITS
        n = w.lay(self.worlds[k], kind, ry, rx, REGION, seen, self.broods[k], strain, *traits)
        if n and k == 0:
            self.last_clutch = int(self.world.clock[w.TICK]), kind, n, ry, rx, strain, tuple(traits)

    def _judge(self):
        """Settle choices that have shown what they were worth, or have nothing left to show.

        A clutch is worth what it paid back. A wait is worth what the food it saved went on to
        earn: the payback of the next clutch, a little less for every tick it took. So saving
        up pays exactly when laying later beats laying now.
        """
        for k, s in enumerate(self.worlds):
            now, living = s.clock[w.TICK], w.living_broods(s)
            for d in list(self.pending[k]):
                elapsed = now - d["tick"]
                old_enough = elapsed >= JUDGE_AFTER
                if d["kind"] == w.OUTPOST:
                    mature = s.n_alive & (s.n_brood == d["brood"]) & (s.n_age >= w.OUTPOST_JUDGE_TICKS)
                    old_enough = mature.any() or elapsed >= OUTPOST_DEADLINE
                if d["kind"] == WAIT:
                    if old_enough and "foresight" not in d:
                        d["foresight"] = self._hindsight(k, d["thought"])
                    continue
                if not old_enough and living[d["brood"]]:
                    continue
                d["foresight"] = self._hindsight(k, d["thought"])
                gained, spent = s.ledger[d["brood"]]
                savers = d.pop("savers")
                if spent == 0:  # nothing was laid after all: the savings are still there
                    self.saving[k].extendleft(reversed(savers[:MAX_SAVERS - len(self.saving[k])]))
                    continue
                paid = float(gained / spent)
                d["outcome"] = min(5.0, paid - 1)
                self.judged.append(d)
                old = self.payback[d["kind"]]
                self.payback[d["kind"]] = paid if old is None else old + 0.02 * (paid - old)
                for saver in savers:
                    if "foresight" not in saver:
                        saver["foresight"] = self._hindsight(k, saver["thought"])
                    late = HASTE ** ((d["tick"] - saver["tick"]) / (w.YEAR // 4))
                    saver["outcome"] = min(5.0, paid * late - 1)
                    self.judged.append(saver)
            self.pending[k] = deque(d for d in self.pending[k] if "foresight" not in d)
        if len(self.judged) >= BROOD_BATCH:
            self._learn_laying()

    def _learn_laying(self):
        """Turn a batch of verdicts into small lessons, taken one per tick so nothing stutters."""
        batch, self.judged = self.judged, []

        def column(key, dtype=torch.float32):
            return torch.tensor([d[key] for d in batch], dtype=dtype, device=self.device)

        def stacked(key):
            return torch.stack([d[key] for d in batch])

        outcome, kind = column("outcome"), column("kind", torch.long)
        surplus, laid = outcome - stacked("worth"), kind != WAIT
        where_advantage = torch.zeros_like(surplus)
        if laid.sum() > 1:
            where_advantage[laid] = (surplus[laid] - surplus[laid].mean()) / (surplus[laid].std() + 1e-3)
        # A clutch can pay for itself and still ruin everyone, so what became of the whole hive
        # has a small say in when and what to lay. It knows nothing about where, or which strain.
        hindsight = column("foresight")
        what_advantage = (surplus - surplus.mean()) / (surplus.std() + 1e-3)
        what_advantage = what_advantage + FORESIGHT * (hindsight - hindsight.mean()) / (hindsight.std() + 1e-3)
        study = (kind, column("region", torch.long), stacked("what_logp"), stacked("where_logp"), stacked("legal"),
                 stacked("may_wait"), what_advantage, where_advantage, outcome,
                 column("strain", torch.long), stacked("strain_logp"),
                 stacked("trait_z"), stacked("trait_logp"))
        for _ in range(BROOD_EPOCHS):
            for part in torch.randperm(len(batch)).split(BROOD_PIECE):
                decisions = [batch[i] for i in part.tolist()]
                part = part.to(self.device)
                self.laying_lessons.append((decisions, tuple(x[part] for x in study)))
        self.brood_rounds += 1

    @torch.enable_grad()
    def _learn_one_clutch(self):
        decisions, study = self.laying_lessons.popleft()
        (kind, region, old_what, old_where, legal, may_wait, what_advantage, where_advantage, outcome,
         strain, old_strain, trait_z, old_trait_logp) = study
        # Relive the thoughts that led up to each choice, so its outcome teaches memory, too.
        leadup = [view[d["world"]] for d in decisions for view in d["views"]]
        views = torch.stack(leadup).unflatten(0, (len(decisions), LEADUP)).transpose(0, 1).float()
        recall = torch.stack([d["recall"][d["world"]] for d in decisions]).float()
        with torch.autocast(self.device.type, torch.bfloat16):
            _, laying, _ = self.brain.overmind(views, recall, last=True)
        what, where = laying_logp([x.float() for x in laying], legal, may_wait)
        rows, laid = torch.arange(len(kind), device=self.device), kind != WAIT
        place = where[rows, kind.clamp(max=w.N_BROODS - 1)]

        def policy(logp, old_logp, advantage):
            ratio = (logp - old_logp).exp()
            return -torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage)

        loss = policy(what[rows, kind], old_what, what_advantage).mean()
        loss = loss + (policy(place[rows, region], old_where, where_advantage) * laid).mean()
        k_idx = torch.where(kind == w.FIGHTER, WORKER_TEMPLATES, 0)
        hatches, founded = kind < w.OUTPOST, kind == w.OUTPOST
        banner_lp = F.log_softmax(laying[3].float(), 1)
        loss = loss + (policy(banner_lp[rows, strain], old_strain, where_advantage) * founded).mean()
        mu = laying[4].float()[rows, region, k_idx]
        std = laying[5].float()[k_idx]
        t_logp = (-0.5 * ((trait_z - mu) / std).square() - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1)
        loss = loss + (policy(t_logp, old_trait_logp, where_advantage) * hatches).mean()
        t_ent = (std.log() + 0.5 * (1 + np.log(2 * np.pi))).sum(-1)
        entropy = -(what.exp() * what).sum(1).mean() * WHAT_ENTROPY
        entropy = entropy - ((banner_lp.exp() * banner_lp).sum(1) * founded).mean() * STRAIN_ENTROPY
        entropy = entropy - ((place.exp() * place).sum(1) * laid).mean() * WHERE_ENTROPY
        entropy = entropy + (t_ent * hatches).mean() * TRAIT_ENTROPY
        self._improve(loss + VALUE_WEIGHT * F.smooth_l1_loss(laying[2].float(), outcome) - entropy)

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

    def _finish_rollout(self, next_value):
        while self.lessons:
            self._learn_one()
        self.recording, self.studying = self.studying, self.recording
        self.t = 0
        m = self.studying
        reward = torch.from_numpy(m.reward).to(self.device)
        going = 1.0 - torch.from_numpy(m.done).to(self.device).float()

        # A dead unit's slot may be reused by a newborn next tick; `going` cuts between them.
        advantage = torch.zeros_like(m.value)
        running = torch.zeros_like(next_value)
        for t in reversed(range(ROLLOUT)):
            following = next_value if t == ROLLOUT - 1 else m.value[t + 1]
            delta = reward[t] + GAMMA * following * going[t] - m.value[t]
            running = delta + GAMMA * LAMBDA * going[t] * running
            advantage[t] = running

        # Unified single-objective Swarm Biomass GAE across the 8-tick Overmind thought stream.
        hive_adv = torch.zeros_like(m.hive_value)
        h_run = torch.zeros_like(self.last_hive_value)
        for k in reversed(range(THOUGHTS)):
            nxt = self.last_hive_value if k == THOUGHTS - 1 else m.hive_value[k + 1]
            delta = m.hive_reward[k] + GAMMA_HIVE * nxt - m.hive_value[k]
            h_run = delta + GAMMA_HIVE * LAMBDA_HIVE * h_run
            hive_adv[k] = h_run
        self.hive_target = hive_adv + m.hive_value
        reg = self.regular_mask
        if reg.any():
            ra = hive_adv[:, reg]
            self.hive_advantage = (hive_adv - ra.mean()) / (ra.std() + 1e-4)
        else:
            self.hive_advantage = (hive_adv - hive_adv.mean()) / (hive_adv.std() + 1e-4)
        if (m.lay_active & reg[None, :]).any():
            self.brood_rounds += 1

        self._credit_voice(advantage)
        self.seer.study()
        ticks, units = np.nonzero(m.valid)
        self.info["reward"] = float(m.reward[m.valid].mean()) if len(ticks) else 0.0
        self.sample_t = torch.from_numpy(ticks).to(self.device)
        self.sample_u = torch.from_numpy(units).to(self.device)  # slots, across all worlds
        keep = m.valid
        self.sample = [
            torch.from_numpy(a[keep]).to(self.device) for a in (m.stats, m.pos, m.choice)
        ] + [a[self.sample_t, self.sample_u] for a in (m.logp, advantage, advantage + m.value)]
        # Keep Overmind backward batch capped at 3 worlds so 6 GB GPUs never spill over PCIe under WDDM.
        per_lesson = min(3, max(WORLDS_PER_LESSON, len(self.worlds) // 4))
        self.lessons = []
        self.settled_moods = None  # settled Overmind macro voice once Overmind lessons finish
        self.settled_c_moods = None  # settled Cerebrate local voice once Overmind lessons finish
        where = self.sample_u // w.MAX_UNITS
        crowd = self.sample[0][:, w.KIND] < 0.5
        if len(ticks) > MAX_SAMPLES:
            fighters = len(ticks) - int(crowd.sum())
            skip = 1 - max(0, MAX_SAMPLES - fighters) / max(1, len(ticks) - fighters)
            where = where.masked_fill(crowd & (torch.rand(len(ticks), device=self.device) < skip), -1)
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
        # Lessons are taken from the end, so Overmind updates run first (once per group) before settled_moods is cached.
        self.lessons = drone_lessons + overmind_lessons
        self.lessons_per_tick = len(self.lessons) / (ROLLOUT - 4)
        self.lesson_credit = 0.0

        self.rounds += 1
        self._stabilize_recall()
        if self.rounds % SHRINK_EVERY == 0:
            self._stay_young()

    def _credit_voice(self, advantage):
        """How much better did drones fare than their teacher expected, not knowing what they heard?

        Every thought tries a small random variation of every message. The drones listening
        there pass judgement, so good variations can be made permanent. Moods answer to all of
        them, and each call only to the drones it was meant for.
        """
        m = self.studying
        valid = m.valid[::THOUGHT_EVERY]
        k, slot = (torch.from_numpy(a).to(self.device, non_blocking=True) for a in np.nonzero(valid))
        count = THOUGHTS * len(self.worlds)
        credit = advantage[::THOUGHT_EVERY][k, slot]
        pos = torch.from_numpy(m.pos[::THOUGHT_EVERY][valid]).to(self.device, non_blocking=True)
        stats = torch.from_numpy(m.stats[::THOUGHT_EVERY][valid]).to(self.device, non_blocking=True)
        call = call_for(stats)
        linked = stats[:, w.LINK] > 0.5
        for c in range(DRONE_CALLS):
            mine = (linked & (call == c)).nonzero().flatten()
            if len(mine):
                credit[mine] -= credit[mine].mean()
        listeners_idx = linked.nonzero().flatten()
        w_id = slot // w.MAX_UNITS
        group = (k * len(self.worlds) + w_id) * CALLS + call
        both = credit_regions(credit[listeners_idx], group[listeners_idx], pos[listeners_idx],
                              count * CALLS, REGION, REGIONS).unflatten(1, (count, CALLS))

        # Route Cerebrate migration PPO credit (channels DRONE_CALLS..CALLS-1) from own brood + inflow gain.
        n_pos_t = torch.from_numpy(m.node_pos).to(self.device)
        n_role_t = torch.from_numpy(m.node_role).to(self.device)
        owner = stats[:, w.OWNER].long()
        owned = (linked & (owner > 0) & (owner < w.MAX_NODES)).nonzero().flatten()
        n_credits, n_groups, n_coords = [], [], []
        if len(owned):
            ok, ow, oo = k[owned], w_id[owned], owner[owned]
            orole = n_role_t[ok, ow, oo]
            valid_o = ((orole >= 1) & (orole <= w.CEREBRATE_BROODS)).nonzero().flatten()
            if len(valid_o):
                ok, ow, oo, orole = ok[valid_o], ow[valid_o], oo[valid_o], orole[valid_o]
                oc = credit[owned[valid_o]]
                for b_id in range(1, w.CEREBRATE_BROODS + 1):
                    mb = (orole == b_id).nonzero().flatten()
                    if len(mb):
                        oc[mb] -= oc[mb].mean()
                n_credits.append(oc)
                n_groups.append((ok * len(self.worlds) + ow) * CALLS + (DRONE_CALLS + orole - 1))
                n_coords.append(n_pos_t[ok, ow, oo])
        # Direct inflow delta over the full remaining rollout (up to 56 ticks) so crawling Cerebrates
        # are graded AFTER they actually move multiple tiles and root on fresh Creep/drop-offs.
        if THOUGHTS > 1:
            n_inflow_t = torch.from_numpy(m.node_inflow).to(self.device)
            active_n = (n_role_t[:-1, :, 1:] >= 1) & (n_role_t[-1:, :, 1:] >= 1)
            nk, nw, nn_idx = active_n.nonzero().unbind(1)
            if len(nk):
                node_id = nn_idx + 1
                delta_in = ((n_inflow_t[-1, nw, node_id] - n_inflow_t[nk, nw, node_id]) * 0.25).clamp(-1.0, 1.0)
                nrole = n_role_t[nk, nw, node_id]
                n_credits.append(delta_in)
                n_groups.append((nk * len(self.worlds) + nw) * CALLS + (DRONE_CALLS + nrole - 1))
                n_coords.append(n_pos_t[nk, nw, node_id])
        if n_credits:
            nboth = credit_regions(torch.cat(n_credits), torch.cat(n_groups), torch.cat(n_coords),
                                   count * CALLS, REGION, REGIONS).unflatten(1, (count, CALLS))
            both[:, :, DRONE_CALLS:] = both[:, :, DRONE_CALLS:] + nboth[:, :, DRONE_CALLS:]

        credit_m, listeners = torch.cat((both[:, :, :DRONE_CALLS].sum(2, keepdim=True), both), 2)  # moods, then calls
        self.listened = listeners > 0.1
        active = self.listened.sum((0, 2, 3))
        spread = ((credit_m.square() * self.listened).sum((0, 2, 3)) / active.clamp(min=1)).sqrt()
        # Damp sparse call channels so a handful of drones can't drown out the rest of the hive.
        trust = active / (active + 16.0)
        # Blend organism-level Biomass advantage into voice & FiLM moods on regular worlds once critic is warm.
        if self.rounds >= HIVE_CRITIC_WARMUP:
            h_adv = self.hive_advantage.clamp(-3.0, 3.0) * self.regular_mask[None, :].float()
            h_adv = h_adv.flatten()[:, None, None, None]
            self.voice_credit = credit_m * (trust / (spread + 0.15))[:, None, None] + HIVE_VOICE_BLEND * h_adv
        else:
            self.voice_credit = credit_m * (trust / (spread + 0.15))[:, None, None]

        # Fine 4x4 tactical voice credit: strictly a Cerebrate's own brood inside its own aura.
        brood_in = (stats[:, w.CEREB_AURA] > 0.0).nonzero().flatten()
        fboth = credit_regions(credit[brood_in], group[brood_in], pos[brood_in], count * CALLS,
                               CEREBRATE_CELL, FINE_REGIONS).unflatten(1, (count, CALLS))
        fcredit, flisteners = torch.cat((fboth[:, :, :DRONE_CALLS].sum(2, keepdim=True), fboth), 2)
        in_aura = m.aura.flatten(0, 1) > 0
        self.c_listened = (flisteners > 0.1) & in_aura
        factive = self.c_listened.sum((0, 2, 3))
        fspread = ((fcredit.square() * self.c_listened).sum((0, 2, 3)) / factive.clamp(min=1)).sqrt()
        ftrust = factive / (factive + 16.0)
        self.c_voice_credit = fcredit * (ftrust / (fspread + 0.15))[:, None, None]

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
        """Unified single-objective Swarm Biomass PPO loss for worth(whole), what, where, strain, and traits."""
        m = self.studying
        reg_g = self.regular_mask[group].unsqueeze(0).expand(THOUGHTS, -1).flatten()
        regular = reg_g.nonzero().flatten()
        if not len(regular):
            return laying[2].float().sum() * 0.0
        worth = laying[2].float()[regular]
        target_h = self.hive_target[:, group].flatten()[regular]
        val_loss = F.smooth_l1_loss(worth, target_h, beta=0.1)
        self.info["hive_value_loss"] = float(val_loss.detach().item())
        if self.rounds < HIVE_CRITIC_WARMUP:
            return HIVE_VALUE_WEIGHT * val_loss
        # Resolve the mask once. Each boolean gather would resynchronize CUDA to size its result.
        active = (m.lay_active[:, group].flatten() & reg_g).nonzero().flatten()
        if not len(active):
            return HIVE_VALUE_WEIGHT * val_loss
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
        return p_loss + HIVE_VALUE_WEIGHT * val_loss - entropy

    @torch.enable_grad()
    def _learn_one(self):
        if not self.lessons:
            return
        # Training the Overmind through a whole rollout is the slowest part, so it studies
        # each moment once while the drones go over it again.
        group, pick, with_overmind = self.lessons.pop()
        t, world, m = self.sample_t[pick], self.sample_u[pick] // w.MAX_UNITS, self.studying
        stats, pos, choice, old_logp, advantage, target = (a[pick] for a in self.sample)
        # Rethink the whole rollout in order, so recall is learned through time.
        c_raw = None
        laying = None
        has_aura = False
        with torch.autocast(self.device.type, torch.bfloat16):  # about twice as fast
            if with_overmind:
                kv_g = None if m.temporal_kv is None else m.temporal_kv[:, :, group]
                raw_moods, laying, _ = self.brain.overmind(m.views[:, group], m.recall[group], kv_cache=kv_g)
                thought = t // THOUGHT_EVERY * len(group) + torch.searchsorted(group, world)
                aura = m.aura[:, group].flatten(0, 1).float()
                has_aura = bool(self.overmind_on and self.cerebrates_on and aura.any())
                raw_moods = raw_moods.float()
                if has_aura:
                    fv = m.fine_views[:, group].flatten(0, 1).float()
                    c_raw = self.brain.cerebrate(fv, aura, raw_moods).float()
                    c_scatter = m.c_scatter[:, group].flatten(0, 1).float()
                    c_voice = self._cerebrate_voice(c_raw + c_scatter, aura)
                else:
                    c_voice = None
                scatter = m.scatter[:, group].flatten(0, 1)
                macro_voice = self._voice(raw_moods + scatter)
            else:
                if self.settled_moods is None:
                    with torch.no_grad():
                        n_w = len(self.worlds)
                        if n_w > 3:
                            chunks = []
                            for s_i in range(0, n_w, 3):
                                e_i = min(n_w, s_i + 3)
                                kv_c = None if m.temporal_kv is None else m.temporal_kv[:, :, s_i:e_i]
                                rm, _, _ = self.brain.overmind(m.views[:, s_i:e_i], m.recall[s_i:e_i], kv_cache=kv_c)
                                chunks.append(rm.float().view(THOUGHTS, e_i - s_i, *rm.shape[1:]))
                            settled_macro = torch.cat(chunks, dim=1).flatten(0, 1)
                        else:
                            settled_macro, _, _ = self.brain.overmind(m.views, m.recall, kv_cache=m.temporal_kv)
                            settled_macro = settled_macro.float()
                        self.settled_moods = self._voice(settled_macro + m.scatter.flatten(0, 1))
                        aura_all = m.aura.flatten(0, 1).float()
                        if self.overmind_on and self.cerebrates_on and aura_all.any():
                            fv_all = m.fine_views.flatten(0, 1).float()
                            settled_c = self.brain.cerebrate(fv_all, aura_all, settled_macro).float()
                            c_sc_all = m.c_scatter.flatten(0, 1).float()
                            self.settled_c_moods = self._cerebrate_voice(settled_c + c_sc_all, aura_all)
                        else:
                            self.settled_c_moods = None
                macro_voice, c_voice = self.settled_moods, self.settled_c_moods
                thought = t // THOUGHT_EVERY * len(self.worlds) + world
                raw_moods = None
            act_logp, sig_logp = self.brain(
                stats, voice_at(macro_voice, c_voice, thought, pos, stats[:, w.LINK], stats[:, w.CEREB_AURA]))
            value = self.brain.judge(stats)
        act_logp, sig_logp, value = act_logp.float(), sig_logp.float(), value.float()
        logp = act_logp.gather(1, choice[:, :1])[:, 0] + sig_logp.gather(1, choice[:, 1:])[:, 0]
        fighter = stats[:, w.KIND] > 0.5
        share = fighter.float().mean()
        boosted = share.clamp(min=FIGHTER_SHARE) * (share > 0)
        weight = torch.where(fighter, boosted / share.clamp(min=1e-6), (1 - boosted) / (1 - share).clamp(min=1e-6))
        weight = weight.clamp(max=10.0)
        # Each kind is compared with its own kind.
        for mine in (fighter, ~fighter):
            count = mine.sum().clamp(min=1)
            mean = (advantage * mine).sum() / count
            spread = ((advantage - mean).square() * mine).sum() / count
            advantage = torch.where(mine, (advantage - mean) / (spread.sqrt() + 1e-6), advantage)
        change = logp - old_logp
        ratio = change.exp()
        policy_loss = -(torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage) * weight).mean()
        value_loss = (F.smooth_l1_loss(value, target, reduction="none") * weight).mean()
        act_entropy = -(act_logp.exp() * act_logp).sum(1).mean()
        sig_entropy = -(sig_logp.exp() * sig_logp).sum(1).mean()
        loss = policy_loss + VALUE_WEIGHT * value_loss - ENTROPY_WEIGHT * (act_entropy + sig_entropy)
        if with_overmind and self.overmind_on:
            loss = loss + HIVE_LOSS_WEIGHT * self._hive_ppo_loss(laying, group)
            loss = loss + VOICE_WEIGHT * self._voice_loss(raw_moods, group) + CALM * raw_moods.square().mean()
            if has_aura and c_raw is not None:
                loss = loss + VOICE_WEIGHT * self._cerebrate_voice_loss(c_raw, group) + CALM * c_raw.square().mean()
        self._improve(loss)

        if not self.lessons or len(self.lessons) % 4 == 0:  # reading values back stalls the GPU
            kl, vl, ae, se = torch.stack(
                [((ratio - 1) - change).mean(), value_loss, act_entropy, sig_entropy]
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
        for old, new in zip(self.brain.parameters(), newborn.parameters()):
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
        self.t = 0
        self.lessons.clear()
        for pending in self.pending:
            pending.clear()
        for saving in self.saving:
            saving.clear()
        self.album.clear()
        self.judged.clear()
        self.laying_lessons.clear()
        self.diary.clear()
        self.thoughts = 0
        self.crowd[:], self.crowd_ticks = 0, 0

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

    @torch.no_grad()
    def compare_actions(self):
        """Compare the active thought (Overmind + Cerebrates) with silence, holding eyes and weights fixed."""
        s = self.world
        alive = np.flatnonzero(s.u_alive)
        if not len(alive):
            empty = np.empty((0, w.N_ACTIONS), np.float32)
            return alive, empty, empty
        pos = torch.as_tensor(np.stack((s.u_y[alive], s.u_x[alive]), 1), device=self.device)
        stats = self._look(alive)
        c_field = self.c_moods[:1] if (self.overmind_on and self.cerebrates_on and self.aura[0].any()) else None
        active = voice_at(self.moods, c_field, torch.zeros_like(pos[:, 0]), pos, stats[:, w.LINK], stats[:, w.CEREB_AURA])
        messages = torch.cat((active, torch.zeros_like(active)))
        logp, _ = self.brain(stats.repeat(2, 1), messages)
        live, quiet = logp.exp().cpu().numpy().reshape(2, len(alive), w.N_ACTIONS)
        return alive, live, quiet

    @torch.no_grad()
    def explain(self, i):
        """What unit i currently wants to do: (action probabilities, signal probabilities)."""
        s = self.world
        pos = torch.tensor([[s.u_y[i], s.u_x[i]]], device=self.device)
        c_field = self.c_moods[:1] if (self.overmind_on and self.cerebrates_on and self.aura[0].any()) else None
        stats = self._look([i])
        a, g = self.brain(
            stats, voice_at(self.moods, c_field, torch.zeros_like(pos[:, 0]), pos, stats[:, w.LINK], stats[:, w.CEREB_AURA]))
        return a.exp()[0].tolist(), g.exp()[0].tolist()

    # --- saving --------------------------------------------------------------

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        torch.save(
            {
                "version": SAVE_VERSION,
                "brain": self.brain.state_dict(),
                "optimizers": [o.state_dict() for o in self.optimizers],
                "worlds": [{k: torch.from_numpy(v) for k, v in s._asdict().items() if k != "events"}
                           for s in self.worlds],
                "known": self.all_known,
                "recall": self.recall,
                **({"temporal_kv": self.temporal_kv} if self.temporal_kv is not None else {}),
                "moods": self.all_moods,
                "seer": self.seer.state_dict(),
                "seer_optimizer": self.seer.optimizer.state_dict(),
                "forecast": torch.from_numpy(self.forecast),
                "surprise": torch.from_numpy(self.surprise),
                "rounds": self.rounds,
                "broods": self.broods,
                "last_laid": torch.from_numpy(self.last_laid),
                "last_losses": torch.from_numpy(self.last_losses),
                "brood_rounds": self.brood_rounds,
                "payback": self.payback,
            },
            partial,
        )
        partial.replace(path)

    def save_brain(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"version": SAVE_VERSION, "brain": self.brain.state_dict(), "rounds": self.rounds}, path)

    def load(self, path):
        """Load a full save, or just a brain snapshot dropped into the current world."""
        data = read_checkpoint(path, self.device)
        size = _brain_size(data["brain"])
        if size != self.size:
            raise ValueError(f"{path} requires a {size} hive, got {self.size}")
        self.brain.load_state_dict(data["brain"])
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
        if "worlds" in data:
            n = min(len(self.worlds), len(data["worlds"]))  # fewer or extra dreams are fine
            version = data["version"]
            legacy = version < 16
            pre_v15 = version < 15
            for optimizer, state in zip(self.optimizers, data["optimizers"]):
                try:
                    optimizer.load_state_dict(state)
                except ValueError:
                    pass  # optimizer param-group layout changed across revisions; start Adam fresh
            if pre_v15:
                self.all_known[:n] = _migrate_known(data["known"][:n], version)
            else:
                self.all_known[:n] = data["known"][:n]
            if legacy:
                self.all_moods[:n] = _migrate_messages(data["moods"][:n], dim=1, from_version=version)
            else:
                self.all_moods[:n] = data["moods"][:n]
            self.recall[:n] = data["recall"][:n]
            if self.brain.overmind.temporal is not None and data.get("temporal_kv") is not None:
                saved_kv = data["temporal_kv"]
                if saved_kv.shape[2] >= n:
                    self.temporal_kv = saved_kv[:, :, :n].to(self.device).float()
            if len(self.worlds) == len(data["worlds"]):
                self.seer.load_state_dict(data["seer"])
            else:
                self.seer.net.load_state_dict({key.removeprefix("net."): value for key, value in data["seer"].items()
                                               if key.startswith("net.")})
            self.seer.optimizer.load_state_dict(data["seer_optimizer"])
            # Keep Adam momentum for unchanged params; reset any resized params (e.g. legacy heads or LOOPS change).
            for optimizer in [*self.optimizers, self.seer.optimizer]:
                stale = [param for param, st in optimizer.state.items()
                         if any(k in st and st[k].shape != param.shape for k in ("exp_avg", "exp_avg_sq"))]
                for param in stale:
                    optimizer.state.pop(param, None)
            self.forecast[:n] = data["forecast"][:n].cpu().numpy()
            self.surprise[:n] = data["surprise"][:n].cpu().numpy()
            self.broods[:n] = data["broods"][:n]
            self.last_laid[:n] = data["last_laid"][:n].cpu().numpy()
            self.brood_rounds = data["brood_rounds"]
            self.payback = list(data["payback"])
            if pre_v15:
                self.payback[w.OUTPOST] = None  # judge Cerebrates fresh under v15+ brood economics
            for index, (s, saved) in enumerate(zip(self.worlds, data["worlds"])):
                for k, v in saved.items():
                    if k == "counters" and v.shape[0] < len(w.COUNTER_NAMES):
                        s.counters.fill(0)
                        s.counters[:v.shape[0]] = v.cpu().numpy()
                    elif pre_v15 and k == "losses":
                        s.losses.fill(0)
                        old_l = v.cpu().numpy()
                        s.losses[[0, 1, w.STRAINS, w.STRAINS + 1]] = old_l
                    elif k == "colonies" and v.shape[1] < w.COLONY_COLS:
                        s.colonies.fill(0.0)
                        s.colonies[:, :v.shape[1]] = v.cpu().numpy()
                    elif hasattr(s, k):
                        getattr(s, k)[...] = v.cpu().numpy()
                if s.n_hp[0] <= 1.05:
                    s.n_hp[0] = w.CORE_HP
                if version == 13:
                    # Reproducible grace for existing elders, even those older than a normal lifetime.
                    rng = np.random.default_rng([int(s.clock[w.TICK]), index, *map(int, s.core)])
                    limits = rng.integers(w.MIN_DRONE_AGE, w.MAX_DRONE_AGE + 1, w.MAX_UNITS)
                    grace = rng.integers(w.REPLACEMENT_WINDOW, w.YEAR // 4 + 1, w.MAX_UNITS)
                    s.u_max_age[:] = np.where(s.u_alive, np.maximum(limits, s.u_age + grace), 0)
                    s.n_inflow.fill(0)
                    s.losses.fill(0)
                    s.delivered.fill(0)
                    s.reserve[0] = w.BROOD_RESERVE
                if pre_v15:
                    # Partition legacy worlds cleanly into Core + Cerebrate broods by nearest living node.
                    s.n_role.fill(0)
                    for node in range(1, w.MAX_NODES):
                        if s.n_alive[node]:
                            s.n_role[node] = 1 + (node - 1) % w.CEREBRATE_BROODS
                    s.u_owner.fill(0)
                    for i in np.flatnonzero(s.u_alive):
                        owner, _ = w.nearest_node(s, int(s.u_y[i]), int(s.u_x[i]))
                        s.u_owner[i] = owner
                        s.u_strain[i] = s.n_role[owner] if owner > 0 else 0
                    s.e_owner.fill(0)
                    for i in np.flatnonzero(s.e_alive):
                        if s.e_kind[i] == w.OUTPOST:
                            s.e_owner[i] = 0
                            s.e_strain[i] = 1 + int(i) % w.CEREBRATE_BROODS
                        else:
                            owner, _ = w.nearest_node(s, int(s.e_y[i]), int(s.e_x[i]))
                            s.e_owner[i] = owner
                            s.e_strain[i] = s.n_role[owner] if owner > 0 else 0
                if legacy:
                    s.n_pull.fill(0.0)
                    s.n_acc.fill(0.0)
                    s.n_moving.fill(False)
                w.sanitize_colonies(s)
                w.update_weather(s)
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
        self.since_thought = THOUGHT_EVERY
        self.set_learning(self.learning)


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
    """Expand v13/v14 overmind.embed_hive.weight to v15 GLOBALS."""
    out = weight.new_zeros(weight.shape[0], GLOBALS)
    head = 13 + 2 * len(HORIZONS)  # 17
    out[:, :head] = weight[:, :head]
    # _strains: 2*2 -> 2*4
    out[:, head:head + 2] = weight[:, head:head + 2]
    out[:, head + w.STRAINS:head + w.STRAINS + 2] = weight[:, head + 2:head + 4]
    # _mean_traits: 8
    out[:, head + 2 * w.STRAINS:head + 2 * w.STRAINS + 2 * w.N_TRAITS] = weight[:, head + 4:head + 4 + 2 * w.N_TRAITS]
    if version == 14:
        _copy_demographics_v14(out, weight, head + 2 * w.STRAINS + 2 * w.N_TRAITS, head + 4 + 2 * w.N_TRAITS)
    return out


def _migrate_seer_tensor(tensor, version):
    """Expand v13/v14 Seer input weights or sense history along the last dimension to v15."""
    out = tensor.new_zeros(*tensor.shape[:-1], Seer.SENSES)
    out[..., :15] = tensor[..., :15]
    if version == 14:
        _copy_demographics_v14(out, tensor, 15, 15)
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
        if "seer" in data:
            seer = data["seer"]
            seer["net.0.weight"] = _migrate_seer_tensor(seer["net.0.weight"], version)
            seer["senses"] = _migrate_seer_tensor(seer["senses"], version)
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
    return data


def _brain_size(weights):
    # Infer the architecture from the GRU so original v9 saves work unchanged.
    gates, width = weights["overmind.recall.weight_ih_l0"].shape
    for name, (hidden, memory) in SIZES.items():
        if (width, gates) == (hidden, 3 * memory):
            return name
    raise ValueError(f"Unknown Overmind dimensions {width} x {gates // 3}")


def save_size(path):
    data = torch.load(path, map_location="meta", weights_only=True)
    if data.get("version") not in LOADABLE_VERSIONS:
        raise ValueError(f"{path} comes from an older kind of hive that this version can't run")
    return _brain_size(data["brain"])


def save_version(path):
    """Which kind of hive a save holds, without needing to understand the rest of it."""
    return torch.load(path, map_location="cpu", weights_only=True).get("version", 1)
