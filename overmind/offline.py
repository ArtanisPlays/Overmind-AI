"""Offline multi-lineage Replay Archive recorder and pure-GPU Advantage-Weighted Regression (AWR) trainer.

Rebuilt for v20:
  * Supports variable-sized curriculum worlds (64x64, 96x96, 128x128, 192x192, 256x256).
  * Optimizes exact finite-horizon 5-year total biomass gained (M(T_end) - M(t), zero tail bootstrap)
    plus exact spatial per-region conserved biomass deltas and absorbed multi-horizon Seer targets.
  * Fixes laying affordability/timer consistency (only records executed placements).
  * Zero separate Seer network; supports training completely from scratch or warm-starting.
"""

from __future__ import annotations

import json
import math
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import brain as b
from . import world as w
from .raids import FrontierRaids

_FC_SLICE = slice(14, 14 + len(b.HORIZONS))
_SURP_SLICE = slice(14 + len(b.HORIZONS), 14 + 2 * len(b.HORIZONS))
_FC_ALL_SLICE = slice(14, 14 + 2 * len(b.HORIZONS))
COLD_START_PROB = 0.45  # share of replay chunks forced to start at the episode opening
WARMUP_THOUGHTS = 12  # unscored thoughts that rebuild recall in chunks starting mid-episode
KIT_IW_CAP = 40.0  # ceiling on one kit event's importance weight, relative to the archive mean
WISH_SHARE = 0.25  # weight of what Cerebrates are rewarded for, next to their kits. wishes.learn has the last word
PLACE_SHARE = 0.25  # weight of where Cerebrates are sent, next to the kits they carry
WORTH_TURNS = 5  # groups of games that take turns at being judged by a forecast computed from the others
WORTH_EVERY = 8  # solve_worth reads every eighth thought. Neighbours are nearly the same
WORTH_PULL = 1.0  # size of the forecast's last step beyond which it pulls no harder on the Overmind's thoughts
WORTH_CAUTION = (1e1, 1e2, 1e3, 1e4, 1e5)  # the games choose how far the forecast may lean on single thoughts


def _pack(tensor: torch.Tensor) -> torch.Tensor:
    """Compress a tensor without loss. Values change slowly, so each one's history is stored side by side, byte by byte."""
    a = np.ascontiguousarray(np.moveaxis(tensor.numpy(), 0, -1)) if tensor.ndim else tensor.numpy()
    raw = a.reshape(-1).view(np.uint8).reshape(-1, a.itemsize).T.tobytes()
    return torch.frombuffer(bytearray(zlib.compress(raw, 1)), dtype=torch.uint8)


def _unpack(packed: torch.Tensor, dtype: str, shape: list[int]) -> torch.Tensor:
    raw = np.frombuffer(zlib.decompress(packed.numpy().tobytes()), np.uint8)
    size = np.dtype(dtype).itemsize
    moved = np.ascontiguousarray(raw.reshape(size, -1).T).view(dtype).reshape(*shape[1:], shape[0])
    return torch.from_numpy(np.array(np.moveaxis(moved, -1, 0), order="C"))


def save_shard(path: Path, data: dict):
    """Write a recording with its tensors compressed, about 15x smaller. load_shard gives back exactly the same."""
    names = [name for name, value in data.items() if torch.is_tensor(value) and value.ndim and value.numel()]
    with ThreadPoolExecutor(2) as pool:
        packed = dict(zip(names, pool.map(lambda name: _pack(data[name]), names)))
    partial = path.with_suffix(".partial")
    torch.save({**{name: value for name, value in data.items() if name not in packed},
                "packed": {name: [packed[name], data[name].numpy().dtype.str, list(data[name].shape)] for name in names}}, partial)
    partial.replace(path)


def load_shard(path: Path, mmap: bool = False, names: tuple | None = None) -> dict:
    """Read a recording, compressed or from before that. `names` limits it to some entries."""
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    packed = data.pop("packed", {})
    if names is not None:
        data = {name: value for name, value in data.items() if name in names}
        packed = {name: value for name, value in packed.items() if name in names}
    with ThreadPoolExecutor(4) as pool:
        data.update(zip(packed, pool.map(lambda value: _unpack(*value), packed.values())))
    return data


def _warmup(chunk_len: int) -> int:
    return WARMUP_THOUGHTS if chunk_len > 16 else 0


def kit_inclusion_prob(th: torch.Tensor, max_start: int, chunk_len: int,
                       cold_start_prob: float = COLD_START_PROB, mean_starts: float | None = None) -> torch.Tensor:
    """How likely `ReplayArchive.sample_batch` scores a kit event at thought `th` of a world, up to a common factor.

    Chunks from the middle of games are drawn evenly from all of them, so a world gets more the longer it lived.
    mean_starts: how many places a chunk can start at in the average world. Default: this world is the average.
    """
    th = th.long()
    inside_first = (th >= 0) & (th < chunk_len)
    p_each = (1.0 - cold_start_prob) / (mean_starts or max(0, max_start) + 1)
    if max_start <= 0:
        return inside_first.double() * (cold_start_prob + p_each)
    s_lo = (th - chunk_len + 1).clamp_min(1)
    s_hi = (th - _warmup(chunk_len)).clamp_max(max_start)
    interior = (s_hi - s_lo + 1).clamp_min(0)
    return inside_first.double() * (cold_start_prob + p_each) + interior.double() * p_each


def compute_realized_returns(biomass: torch.Tensor, gamma: float = 1.0,
                             tail_window: int = 0) -> torch.Tensor:
    """Compute exact remaining biomass gain G_t from thought t to episode end T_end.

    For finite-horizon 5-year episodes (gamma=1.0, tail_window=0):
        delta_t = biomass[t + 1] - biomass[t]  (terminal delta = 0)
        G_t = sum_{k=t}^{T-1} gamma^(k-t) * delta_k
    At gamma=1.0 this telescopes identically to `biomass[-1] - biomass[t]`.
    """
    t_len, n_w = biomass.shape
    ret = torch.zeros((t_len, n_w), dtype=torch.float32)
    if t_len <= 1:
        return ret
    deltas = biomass[1:].float() - biomass[:-1].float()
    running = torch.zeros(n_w, dtype=torch.float32)
    for t in range(t_len - 2, -1, -1):
        running = deltas[t] + gamma * running
        ret[t] = running
    return ret


def compute_regional_returns(bio_delta: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Compute exact remaining per-region conserved biomass return for (T, W, R, R) deltas (in /100 units)."""
    t_len = bio_delta.shape[0]
    ret = torch.zeros_like(bio_delta, dtype=torch.float32)
    running = torch.zeros_like(bio_delta[0], dtype=torch.float32)
    for t in range(t_len - 1, -1, -1):
        running = bio_delta[t].float() + gamma * running
        ret[t] = running
    return ret


def compute_horizon_targets(biomass: torch.Tensor) -> torch.Tensor:
    """Compute exact absorbed multi-horizon Seer targets (T, W, len(HORIZONS)) for finite episodes."""
    t_len, n_w = biomass.shape
    patience = torch.tensor(1.0 - b.THOUGHT_EVERY / np.array(b.HORIZONS, dtype=np.float64), dtype=torch.float32)
    out = torch.empty((t_len, n_w, len(b.HORIZONS)), dtype=torch.float32)
    ahead = biomass[-1].float().unsqueeze(-1).expand(n_w, len(b.HORIZONS)).clone()
    for t in range(t_len - 1, -1, -1):
        bio_t = biomass[t].float().unsqueeze(-1)
        ahead = (1.0 - patience) * bio_t + patience * ahead
        out[t] = ahead
    return out


def reconstruct_views(near: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
    """Reconstruct full (T, B, OVERMIND_CHANNELS, R, R) views from compact (near, glob)."""
    t_len, batch, _, h, width = near.shape
    g_exp = glob.unsqueeze(-1).unsqueeze(-1).expand(t_len, batch, glob.shape[-1], h, width)
    return torch.cat((near, g_exp), dim=2)


def _step_with_luck(seed, *args):
    w.seed_rng(seed)
    w.step_cached(*args)


class _RecordingHive(b.Hive):
    """Inference-only Hive subclass capturing exact thought inputs, executed actions, and conserved biomass."""

    def __init__(self, teacher_path: Path | None, *, mode: str, seeds: list[int] | None,
                 scatter: float, sample_lay: bool, sample_kit: bool | None = None,
                 kit_noise_scale: float = 1.0, map_size: int = w.SIZE,
                 size: str = "standard", episode_ticks: int = b.EPISODE_TICKS,
                 voice_rho: float = 0.85, device: str | None = None,
                 use_starter_kits: bool | None = None, place_explore: float = 0.0):
        self.teacher_path = Path(teacher_path) if teacher_path is not None else None
        self.rec_mode = mode
        self.rec_scatter = float(scatter)
        self.rec_voice_rho = float(voice_rho)
        self.rec_sample_lay = bool(sample_lay)
        self.rec_sample_kit = bool(sample_lay if sample_kit is None else sample_kit)
        self.rec_kit_noise_scale = float(kit_noise_scale)
        self._voice_noise = None
        if self.teacher_path is not None:
            size = b.save_size(self.teacher_path)
            data = b.read_checkpoint(self.teacher_path, "cpu")
        else:
            data = None
        if mode == "fresh":
            assert seeds is not None and len(seeds) > 0
            super().__init__(seeds[0], device=device, size=size, islands=seeds,
                             map_size=map_size, episode_ticks=episode_ticks, use_starter_kits=use_starter_kits)
            if data is not None:
                self.brain.load_state_dict(data["brain"])
                self._adopt_drone_policy(data)
        elif mode == "mature":
            if data is None or not data.get("worlds"):
                raise ValueError(f"{self.teacher_path} has no saved worlds for mature recording")
            saved_worlds = data["worlds"]
            saved_ms = int(data.get("map_size", w.SIZE))
            reg_indices = [i for i, sw in enumerate(saved_worlds) if int(sw["drill"][0].item()) == 0]
            if not reg_indices:
                reg_indices = list(range(len(saved_worlds)))
            if seeds is not None:
                reg_indices = reg_indices[:len(seeds)]
            super().__init__(0, device=device, size=size, islands=list(range(len(reg_indices))),
                             map_size=saved_ms, episode_ticks=episode_ticks, use_starter_kits=use_starter_kits)
            self.brain.load_state_dict(data["brain"])
            self._adopt_drone_policy(data)
            for dst_i, src_i in enumerate(reg_indices):
                sw = saved_worlds[src_i]
                s = self.worlds[dst_i]
                for k, v in sw.items():
                    if hasattr(s, k):
                        arr = getattr(s, k)
                        src_np = v.cpu().numpy()
                        if arr.shape == src_np.shape:
                            arr[...] = src_np
                w.sanitize_colonies(s)
                w.update_weather(s)
                w.invalidate_cache(self.caches[dst_i])
                if "known" in data and data["known"].shape[0] > src_i and data["known"].shape[2] == saved_ms:
                    self.all_known[dst_i] = data["known"][src_i].to(self.device)
                if "recall" in data and data["recall"].shape[0] > src_i and data["recall"].shape[1] == self.n_tokens:
                    self.recall[dst_i] = data["recall"][src_i].to(self.device)
                if "forecast" in data and data["forecast"].shape[0] > src_i:
                    fc = data["forecast"][src_i].cpu().numpy()
                    k_fc = min(len(fc), self.forecast.shape[1])
                    self.forecast[dst_i, :k_fc] = fc[:k_fc]
                if "surprise" in data and data["surprise"].shape[0] > src_i:
                    sp = data["surprise"][src_i].cpu().numpy()
                    k_sp = min(len(sp), self.surprise.shape[1])
                    self.surprise[dst_i, :k_sp] = sp[:k_sp]
                if "last_losses" in data and data["last_losses"].shape[0] > src_i:
                    self.last_losses[dst_i] = data["last_losses"][src_i].cpu().numpy()
                if "last_laid" in data and data["last_laid"].shape[0] > src_i:
                    self.last_laid[dst_i] = int(data["last_laid"][src_i].item())
                if "broods" in data and len(data["broods"]) > src_i:
                    self.broods[dst_i] = int(data["broods"][src_i])
            self._restore_node_kits(data, list(enumerate(reg_indices)))
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'fresh' or 'mature'")
        self.set_learning(False)
        self.sample_kits = self.rec_sample_kit
        self.kit_noise_scale = self.rec_kit_noise_scale
        self.place_explore = float(place_explore)
        self.brain.eval()
        self._last_rec_lay = None
        self._last_executed_raw = None

    log = None  # a choir.Ledger while something measures the Cerebrates' rewards
    luck = None  # a seed while copies of a game have to share their luck

    def _luck(self, k, stage):
        """The same for every copy of a game at the same moment."""
        return (self.luck * 7919 + k * 1000003 + int(self.worlds[k].clock[w.TICK]) * 31 + stage) % 2**32

    def _place(self, k, *args, **kwargs):
        if self.luck is not None:
            w.seed_rng(self._luck(k, 3))
        return super()._place(k, *args, **kwargs)

    def _live_indices(self):
        return [k for k in range(self._active_worlds()) if int(self.worlds[k].clock[w.DEFEATED]) == 0]

    def _feel(self):
        for k in self._live_indices():
            w.feel_cached(self.worlds[k], self.caches[k], self.stats[k])

    def _survey(self):
        n = self._active_worlds()
        live = self._live_indices()
        if len(live) == 1:
            k = live[0]
            w.survey_cached(self.worlds[k], self.caches[k], self.maps[k])
        elif len(live) > 1:
            list(self.pool.map(
                w.survey_cached,
                [self.worlds[k] for k in live],
                [self.caches[k] for k in live],
                [self.maps[k] for k in live],
            ))
        if self._maps_buf is not None:
            return self._maps_buf[:n].to(self.device, non_blocking=True)
        return torch.from_numpy(self.maps[:n]).to(self.device)

    def _step(self):
        if self.log is None:
            return self._step_worlds()
        before = self.log.before()
        self._step_worlds()
        self.log.after(before)

    def _step_worlds(self):
        if self.luck is not None:
            live = self._live_indices()
            list(self.pool.map(_step_with_luck, [self._luck(k, 1) for k in live], *([x[k] for k in live] for x in (
                self.worlds, self.caches, self.all_actions, self.all_signals, self.reward, self.done))))
            return
        live = self._live_indices()
        if len(live) == 1:
            k = live[0]
            w.step_cached(self.worlds[k], self.caches[k], self.all_actions[k], self.all_signals[k],
                          self.reward[k], self.done[k])
        elif len(live) > 1:
            list(self.pool.map(
                w.step_cached,
                [self.worlds[k] for k in live],
                [self.caches[k] for k in live],
                [self.all_actions[k] for k in live],
                [self.all_signals[k] for k in live],
                [self.reward[k] for k in live],
                [self.done[k] for k in live],
            ))

    @torch.no_grad()
    def tick(self):
        live = self._live_indices()
        if not live:
            self.since_thought = (self.since_thought + 1) % b.THOUGHT_EVERY
            return
        n = self._active_worlds()
        if self.since_thought >= b.THOUGHT_EVERY:
            self._accumulate_node_reg_acq(live)
            for k in live:
                s = self.worlds[k]
                s.bio_delta[:] = 0.0
                s.bio_acquired[:] = 0.0
            self._think(self._survey())
            self.since_thought = 0
        self.since_thought += 1
        self._feel()
        if self.kits_live:
            for wi in live:
                s = self.worlds[wi]
                if self.luck is not None:  # drones that are boxed in on all sides roll dice of their own
                    w.seed_rng(self._luck(wi, 4))
                self.crowd[wi] += b._drone_act_kit_cpu(
                    wi, s.u_alive, s.u_y, s.u_x, self.stats,
                    self.node_kit_exec, self.node_rally, self.node_has_rally, self.unit_order,
                    self.all_actions, self.all_signals, 0 if self.luck is None else self._luck(wi, 2) + 1,
                )
        else:
            self._sync_cpu_inference(n)
            for wi in live:
                s = self.worlds[wi]
                self.crowd[wi] += b._drone_act_cpu(
                    wi, s.u_alive, s.u_y, s.u_x, s.u_morph, self.stats,
                    self._cpu_macro_hwc, self._cpu_cereb_hwc, self._cpu_has_cereb,
                    *self._cpu_reflex, self.all_actions, self.all_signals,
                )
        self._step()
        self.crowd_ticks += 1
        self.info["tick"] = int(self.worlds[0].clock[w.TICK])

    def _lay(self, laying, seen):
        self._last_rec_lay = None
        n = len(seen)
        n_reg = self.n_regions
        worlds = self.worlds[:n]
        for s in worlds:
            s.reserve[0] = w.RESERVE
        rows_n = torch.arange(n, device=self.device)
        mw_logp = F.log_softmax(laying[6], 1)
        mf_logp = F.log_softmax(laying[7], 1)
        w_morph = self._sample(mw_logp) if self.rec_sample_lay else mw_logp.argmax(1)
        f_morph = self._sample(mf_logp) if self.rec_sample_lay else mf_logp.argmax(1)
        w_slot = w_morph
        f_slot = b.WORKER_TEMPLATES + f_morph
        sel_mu = torch.stack((
            laying[4][rows_n, :, w_slot],
            laying[4][rows_n, :, f_slot],
        ), dim=2)
        costs = self._designed_costs(sel_mu)
        empty_opt = np.zeros((w.N_BROODS, n_reg, n_reg), dtype=np.bool_)
        options = np.stack([
            w.lay_options_for_cached(worlds[k], self.caches[k], seen[k], b.REGION, costs[k])
            if int(worlds[k].clock[w.DEFEATED]) == 0 else empty_opt
            for k in range(n)
        ])
        now = np.array([s.clock[w.TICK] for s in worlds])
        choosers = np.flatnonzero(options.any((1, 2, 3)))
        for k in choosers:
            self.broods[k] = self.broods[k] % (w.LEDGER - 1) + 1
            worlds[k].ledger[self.broods[k]] = 0
        if not len(choosers):
            return

        rich = [s.store[0] >= b.STORE_FULL and tick - laid > b.LONGEST_FAST
                for s, tick, laid in zip(worlds, now, self.last_laid[:n])]
        legal = torch.from_numpy(options).to(self.device).flatten(2)
        may_wait = ~torch.tensor(rich, device=self.device)
        may_wait = may_wait | ~legal.any(2).any(1)
        what_logp, where_logp = b.laying_logp(laying, legal, may_wait)
        kinds = self._sample(what_logp) if self.rec_sample_lay else what_logp.argmax(1)
        rows = torch.arange(len(kinds), device=self.device)
        place_logp = where_logp[rows, kinds.clamp(max=w.N_BROODS - 1)]
        regions = self._sample(place_logp) if self.rec_sample_lay else place_logp.argmax(1)
        is_f = kinds == w.FIGHTER
        morphs = torch.where(is_f, f_morph, w_morph)
        t_slot = torch.where(is_f, f_slot, w_slot)
        strain_logp = F.log_softmax(laying[3], 1)
        strains = self._sample(strain_logp) if self.rec_sample_lay else strain_logp.argmax(1)
        mu, std = laying[4][rows, regions, t_slot], laying[5][t_slot]
        trait_z = (mu + std * torch.randn_like(mu)) if self.rec_sample_lay else mu
        traits = trait_z.sigmoid()
        picks = torch.stack([kinds, regions, strains, t_slot]).tolist()
        trait_list = traits.tolist()
        executed = []
        for k in choosers:
            kind, region, strain, m_slot = (pick[k] for pick in picks)
            if kind == b.WAIT:
                worlds[k].reserve[0] = w.SAVING_RESERVE
                executed.append(k)
            else:
                banner = 1 + strain if kind == w.OUTPOST else 0
                laid = self._place(k, kind, region // n_reg, region % n_reg, seen[k], banner, trait_list[k],
                                   morph=0 if kind == w.OUTPOST else m_slot)
                if laid > 0:
                    self.last_laid[k] = now[k]
                    executed.append(k)
        if executed:
            active_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
            active_mask[torch.as_tensor(executed, device=self.device, dtype=torch.long)] = True
            self._last_rec_lay = (active_mask, kinds, regions, strains, morphs, trait_z, legal, may_wait)

    def _think(self, maps):
        super()._think(maps)
        n = maps.shape[0]
        if self.rec_scatter > 0.0 and self.overmind_on:
            eps = torch.randn_like(self.raw[:n]) * self.rec_scatter
            rho = self.rec_voice_rho
            if rho > 0.0 and self._voice_noise is not None and self._voice_noise.shape == eps.shape:
                self._voice_noise = rho * self._voice_noise + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps
            else:
                self._voice_noise = eps
            self._last_executed_raw = self.raw[:n] + self._voice_noise
            self.heard[:n] = self._voice(self._last_executed_raw)
            self._steer_cerebrates(n)
        else:
            self._last_executed_raw = self.raw[:n]


@torch.no_grad()
def record_shard(
    teacher_path: Path | None,
    out_path: Path,
    *,
    mode: str = "fresh",
    seeds: list[int] | None = None,
    thoughts: int = b.EPISODE_THOUGHTS,
    scatter: float = 0.0,
    voice_rho: float = 0.85,
    sample_lay: bool = True,
    sample_kit: bool | None = None,
    kit_noise_scale: float = 1.0,
    gamma: float = b.GAMMA_HIVE,
    tail_window: int = 0,
    map_size: int = w.SIZE,
    size: str = "standard",
    device: str | None = None,
    log_every: int = 250,
    use_starter_kits: bool | None = None,
    frontier_raids: bool = False,
    place_explore: float = 0.0,
    clones: int = 0,
) -> dict:
    """Roll out a teacher (or fresh brain) over 5-year curriculum episodes and save a v23 replay shard.

    The teacher acts with its own saved drone policy. Pass use_starter_kits=True to bootstrap v23 Starter-Kits
    from a pre-v23 teacher. Set frontier_raids=True to allow funded infantry assaults after year one.
    place_explore sends that share of Cerebrates to a random region, so the archive shows what other places are worth.
    clones copies every game that many times for a year, in which hives live in opposite ways (instincts.Clones).
    """
    t0 = time.perf_counter()
    ep_ticks = thoughts * b.THOUGHT_EVERY
    kind = _RecordingHive
    if clones:
        from .instincts import Clones, Explorer
        kind = Explorer
    hive = kind(teacher_path, mode=mode, seeds=seeds, scatter=scatter,
                          sample_lay=sample_lay, sample_kit=sample_kit,
                          kit_noise_scale=kit_noise_scale, map_size=map_size, size=size,
                          episode_ticks=ep_ticks, voice_rho=voice_rho, device=device,
                          use_starter_kits=use_starter_kits, place_explore=place_explore)
    n_w = len(hive.worlds)
    if hive.voice:
        from .choir import Lessons
        lessons = Lessons(hive, seed=(seeds or [0])[0])
    taught = bool(hive.brain.voice_scale.any())
    if clones:
        copies = Clones(hive, thoughts, clones, seed=(seeds or [0])[0])
    raids = FrontierRaids(hive.worlds) if frontier_raids else None
    n_reg = hive.n_regions
    near_c = b.KNOWN + 2
    buf_near = torch.empty((thoughts, n_w, near_c, n_reg, n_reg), dtype=torch.float16)
    buf_glob = torch.empty((thoughts, n_w, b.GLOBALS), dtype=torch.float16)
    # What the Overmind says to drones is worth keeping only while they can hear it.
    buf_raw = torch.empty((thoughts, n_w, b.MESSAGES, n_reg, n_reg), dtype=torch.float16) if hive.overmind_voice_on else None
    buf_lay_active = torch.zeros((thoughts, n_w), dtype=torch.bool)
    buf_lay_kind = torch.zeros((thoughts, n_w), dtype=torch.int8)
    buf_lay_region = torch.zeros((thoughts, n_w), dtype=torch.int16)
    buf_lay_strain = torch.zeros((thoughts, n_w), dtype=torch.int8)
    buf_lay_morph = torch.zeros((thoughts, n_w), dtype=torch.int8)
    buf_lay_trait_z = torch.zeros((thoughts, n_w, w.N_TRAITS), dtype=torch.float16)
    buf_lay_legal = torch.zeros((thoughts, n_w, w.N_BROODS, n_reg * n_reg), dtype=torch.bool)
    buf_lay_may_wait = torch.zeros((thoughts, n_w), dtype=torch.bool)
    buf_acquired = torch.zeros((thoughts, n_w), dtype=torch.float32)
    buf_bio_acquired = torch.zeros((thoughts, n_w, n_reg, n_reg), dtype=torch.float16)
    buf_biomass = torch.zeros((thoughts, n_w), dtype=torch.float32)
    buf_bio_delta = torch.zeros((thoughts, n_w, n_reg, n_reg), dtype=torch.float16)
    buf_valid_ep = torch.ones((thoughts, n_w), dtype=torch.bool)
    buf_pop = torch.zeros((thoughts, n_w), dtype=torch.int16)
    buf_cer = torch.zeros((thoughts, n_w), dtype=torch.int8)
    start_biomass = torch.tensor([b.swarm_biomass(s) for s in hive.worlds], dtype=torch.float32)
    start_acquired = torch.tensor([w.total_acquired(s) for s in hive.worlds], dtype=torch.float32)
    defeated_w = np.zeros(n_w, dtype=np.bool_)
    # Sparse per-node Starter-Kit review/birth events (~40 per node per 5yr episode).
    # kit_end_th is exclusive, in [1..T]: a kit issued at thought a and ended at b is credited with thoughts a..b-1.
    open_kit_event = np.full((n_w, w.MAX_NODES), -1, dtype=np.int64)
    kit_th_l, kit_w_l, kit_n_l, kit_reg_l, kit_end_l = [], [], [], [], []
    kit_nf_l, kit_gm_l, kit_prev_l, kit_z_l, kit_dest_l, kit_places_l, kit_wish_l, kit_usual_l = [], [], [], [], [], [], [], []

    try:
        for th in range(thoughts):
            for wi, s in enumerate(hive.worlds):
                buf_acquired[th, wi] = w.total_acquired(s)
                buf_biomass[th, wi] = b.swarm_biomass(s)
                buf_valid_ep[th, wi] = not bool(defeated_w[wi])
            for sub in range(b.THOUGHT_EVERY):
                if raids is not None:
                    raids.before_tick(hive.worlds)
                hive.tick()
                if sub == 0:
                    buf_near[th].copy_(hive.view[:, :near_c].half().cpu())
                    buf_glob[th].copy_(hive.view[:, near_c:, 0, 0].half().cpu())
                    if buf_raw is not None:
                        buf_raw[th].copy_(hive._last_executed_raw.half().cpu())
                    if hive._last_rec_lay is not None:
                        act, knd, reg, stn, mph, tz, leg, mw = hive._last_rec_lay
                        buf_lay_active[th].copy_(act.cpu())
                        buf_lay_kind[th].copy_(knd.to(torch.int8).cpu())
                        buf_lay_region[th].copy_(reg.to(torch.int16).cpu())
                        buf_lay_strain[th].copy_(stn.to(torch.int8).cpu())
                        buf_lay_morph[th].copy_(mph.to(torch.int8).cpu())
                        buf_lay_trait_z[th].copy_(tz.half().cpu())
                        buf_lay_legal[th].copy_(leg.cpu())
                        buf_lay_may_wait[th].copy_(mw.cpu())
                    # Close kit events for any dead nodes and record newly issued Starter-Kits.
                    for wi, s in enumerate(hive.worlds):
                        if int(s.clock[w.DEFEATED]) != 0:
                            continue  # a world lost on this very tick closes its kits as terminal below
                        for ni in range(w.MAX_NODES):
                            ev_i = int(open_kit_event[wi, ni])
                            if ev_i >= 0 and not s.n_alive[ni]:
                                kit_end_l[ev_i] = th
                                open_kit_event[wi, ni] = -1
                    for wi, ni, reg_idx, nf, gm, prev_k, kit_raw in hive._last_kit_events:
                        if defeated_w[wi]:
                            continue
                        prev_ev = int(open_kit_event[wi, ni])
                        if prev_ev >= 0:
                            kit_end_l[prev_ev] = th
                        new_ev = len(kit_th_l)
                        kit_th_l.append(th)
                        kit_w_l.append(wi)
                        kit_n_l.append(ni)
                        kit_reg_l.append(reg_idx)
                        kit_end_l.append(-1)
                        kit_nf_l.append(nf)
                        kit_gm_l.append(gm)
                        kit_prev_l.append(prev_k)
                        kit_z_l.append(kit_raw)
                        kit_dest_l.append(int(hive.node_dest[wi, ni]))
                        kit_places_l.append(hive.node_places[wi, ni].copy())
                        # Wishes teach the Overmind something only if there was a Cerebrate that knew how to act on them.
                        heeded = hive.voice and taught and ni > 0
                        kit_usual_l.append(hive.node_wishes_usual[wi, ni].copy())
                        kit_wish_l.append(hive.node_wishes_raw[wi, ni].copy() if heeded else np.full(len(b.REWARDS), np.nan, np.float32))
                        open_kit_event[wi, ni] = new_ev
            if hive.voice:
                lessons.maybe(th)
            if clones:
                copies.maybe(th)
            for wi, s in enumerate(hive.worlds):
                if not defeated_w[wi]:
                    buf_bio_acquired[th, wi].copy_(torch.from_numpy(s.bio_acquired / 100.0).half())
                    buf_bio_delta[th, wi].copy_(torch.from_numpy(s.bio_delta / 100.0).half())
                    if int(s.clock[w.DEFEATED]) != 0:
                        defeated_w[wi] = True
                        for ni in range(w.MAX_NODES):
                            ev_i = int(open_kit_event[wi, ni])
                            if ev_i >= 0:
                                kit_end_l[ev_i] = th + 1
                                open_kit_event[wi, ni] = -1
                buf_pop[th, wi] = int(s.u_alive.sum())
                buf_cer[th, wi] = int(s.n_alive[1:].sum())
            if log_every and ((th + 1) % log_every == 0 or th + 1 == thoughts):
                dt = time.perf_counter() - t0
                tps = (th + 1) * b.THOUGHT_EVERY / max(dt, 1e-6)
                end_a = np.mean([w.total_acquired(s) for s in hive.worlds]) * 100.0
                end_b = np.mean([b.swarm_biomass(s) for s in hive.worlds]) * 100.0
                print(f"  [{out_path.stem}] th {th + 1:4d}/{thoughts} ({(th + 1) * b.THOUGHT_EVERY:5d}t) "
                      f"pop={buf_pop[th].float().mean():.1f} acq={end_a:.1f} bio={end_b:.1f} "
                      f"cer={buf_cer[th].float().mean():.2f} | {tps:.1f} t/s ({tps * n_w:.0f} wt/s)", flush=True)
    finally:
        hive.pool.shutdown()

    for ev_i in range(len(kit_end_l)):
        if kit_end_l[ev_i] < 0:
            kit_end_l[ev_i] = thoughts
    if kit_th_l:
        kit_tensors = {
            "kit_th": torch.tensor(kit_th_l, dtype=torch.int16),
            "kit_world": torch.tensor(kit_w_l, dtype=torch.int16),
            "kit_node": torch.tensor(kit_n_l, dtype=torch.int8),
            "kit_region": torch.tensor(kit_reg_l, dtype=torch.int16),
            "kit_end_th": torch.tensor(kit_end_l, dtype=torch.int16),
            "kit_node_feat": torch.from_numpy(np.stack(kit_nf_l)).half(),
            "kit_grade_mem": torch.from_numpy(np.stack(kit_gm_l)).half(),
            "kit_prev": torch.from_numpy(np.stack(kit_prev_l)).half(),
            "kit_z": torch.from_numpy(np.stack(kit_z_l)).half(),
            "kit_dest": torch.tensor(kit_dest_l, dtype=torch.int16),
            "kit_places": torch.from_numpy(np.stack(kit_places_l)),
            "kit_wish": torch.from_numpy(np.stack(kit_wish_l)).half(),
            "kit_wish_usual": torch.from_numpy(np.stack(kit_usual_l)).half(),
        }
    else:
        kit_tensors = {}

    end_biomass = torch.tensor([b.swarm_biomass(s) for s in hive.worlds], dtype=torch.float32)
    end_acquired = torch.tensor([w.total_acquired(s) for s in hive.worlds], dtype=torch.float32)
    # Exact remaining NEW external biomass acquired until simulation ends or defeat (gamma=1.0 aligned with PPO).
    reg_returns = compute_regional_returns(buf_bio_acquired, gamma=gamma)
    returns = reg_returns.sum(dim=(2, 3))
    horizon_targets = compute_horizon_targets(buf_acquired)
    ep_acquired = (end_acquired - start_acquired) * 100.0
    ep_gain = (end_biomass - start_biomass) * 100.0
    camps_total = int(sum(int(s.counters[w.CAMPS_SACKED]) for s in hive.worlds))
    tanks_total = int(sum(int(s.counters[w.KILLED_TANKS]) for s in hive.worlds))
    meta = {
        "version": b.SAVE_VERSION,
        "map_size": hive.map_size,
        "teacher": str(teacher_path) if teacher_path is not None else "scratch",
        "mode": mode,
        "seeds": list(seeds) if seeds is not None else [],
        "n_worlds": n_w,
        "thoughts": thoughts,
        "scatter": scatter,
        "sample_lay": sample_lay,
        "sample_kit": bool(hive.sample_kits and hive.kit_noise_scale > 0.0),
        "kit_noise_scale": float(kit_noise_scale),
        "drone_policy": hive.drone_policy,
        "crawl": hive.crawl,
        "voice": hive.voice,
        "place_explore": float(place_explore),
        "clones": int(clones),
        "gamma": gamma,
        "mean_pop": float(buf_pop.float().mean().item()),
        "end_pop": float(buf_pop[-32:].float().mean().item()),
        "mean_acquired": float(buf_acquired.mean().item() * 100.0),
        "end_acquired": float(end_acquired.mean().item() * 100.0),
        "mean_ep_acquired": float(ep_acquired.mean().item()),
        "max_ep_acquired": float(ep_acquired.max().item()),
        "mean_biomass": float(buf_biomass.mean().item() * 100.0),
        "end_biomass": float(end_biomass.mean().item() * 100.0),
        "mean_ep_gain": float(ep_acquired.mean().item()),
        "max_ep_gain": float(ep_acquired.max().item()),
        "mean_ep_net_gain": float(ep_gain.mean().item()),
        "defeats": int(defeated_w.sum()),
        "mean_return": float(returns.mean().item() * 100.0),
        "max_return": float(returns.max().item() * 100.0),
        "mean_cer": float(buf_cer.float().mean().item()),
        "kit_events": len(kit_th_l),
        "frontier_raids": frontier_raids,
        "frontier_raids_launched": sum(raids.launched) if raids is not None else 0,
        "cores_destroyed": sum(int(not s.n_alive[0] or s.n_hp[0] <= 0) for s in hive.worlds),
        "camps_sacked_per_world": round(camps_total / max(1, n_w), 2),
        "tanks_killed_per_world": round(tanks_total / max(1, n_w), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if hive.voice:
        save_shard(out_path.with_suffix(".calls"), lessons.finish())
    if clones:
        save_shard(out_path.with_suffix(".clones"), copies.finish())
    save_shard(out_path, {
        "version": b.SAVE_VERSION,
        "map_size": hive.map_size,
        "near": buf_near,
        "globals": buf_glob,
        **({"raw_voice": buf_raw} if buf_raw is not None else {}),
        "lay_active": buf_lay_active,
        "lay_kind": buf_lay_kind,
        "lay_region": buf_lay_region,
        "lay_strain": buf_lay_strain,
        "lay_morph": buf_lay_morph,
        "lay_trait_z": buf_lay_trait_z,
        "lay_legal": buf_lay_legal,
        "lay_may_wait": buf_lay_may_wait,
        "acquired": buf_acquired,
        "end_acquired": end_acquired,  # acquisition after the final thought: the T+1'th boundary of `acquired`
        "bio_acquired": buf_bio_acquired,
        "biomass": buf_biomass,
        "bio_delta": buf_bio_delta,
        "valid_ep": buf_valid_ep,
        "returns": returns,
        "reg_returns": reg_returns,
        "horizon_targets": horizon_targets,
        "pop": buf_pop,
        "cer": buf_cer,
        **kit_tensors,
        "meta": meta,
    })
    return meta


# --- Pure-GPU Advantage-Weighted Regression (AWR) Trainer -------------------

class ReplayArchive:
    """Variable-size multi-lineage replay archive serving causal 5-year sequence chunks to the GPU."""

    def __init__(self, shard_paths: list[Path], *, tail_guard: int = 0, chunk_len: int = b.TEMPORAL_WINDOW,
                 return_gamma: float | None = None, tail_window: int = 0, mmap: bool | None = None,
                 voice_top_frac: float = 0.15, cold_start_prob: float = COLD_START_PROB):
        self.shards = []
        self.chunk_len = int(chunk_len)
        self.tail_guard = int(tail_guard)
        self.voice_top_frac = float(voice_top_frac)
        self.cold_start_prob = float(cold_start_prob)
        self.global_w_mean = 1.0
        self.kit_w_mean = 1.0
        self.worth_turns = None  # see solve_worth
        self.windows = []  # (shard_idx, world_idx, max_start, live_len)
        if not shard_paths:
            raise ValueError("ReplayArchive requires at least one shard path")
        required_keys = (
            "near", "globals", "biomass",
            "lay_active", "lay_kind", "lay_region", "lay_strain",
            "lay_morph", "lay_trait_z", "lay_legal", "lay_may_wait",
        )
        total_bytes = sum(Path(p).stat().st_size for p in shard_paths)
        use_mmap = (total_bytes > 6_000_000_000) if mmap is None else bool(mmap)
        total_thoughts = 0
        for si, path in enumerate(shard_paths):
            d = load_shard(path, mmap=use_mmap)
            if d["globals"].shape[-1] == b.GLOBALS - b.SENSES_LATER:  # from before v29
                d["globals"] = F.pad(d["globals"], (0, b.SENSES_LATER))
            if not b.OVERMIND_DRONE_VOICE:
                d.pop("raw_voice", None)  # recordings from before v26 kept what no drone could hear
            missing = [k for k in required_keys if k not in d]
            if missing:
                raise ValueError(f"Shard {path} is missing required keys: {missing}")
            n_reg = int(d["near"].shape[-1])
            d["n_reg"] = n_reg
            src_delta_key = "bio_acquired" if "bio_acquired" in d else ("bio_delta" if "bio_delta" in d else None)
            src_series = d["acquired"] if "acquired" in d else d["biomass"]
            if src_delta_key is not None:
                if return_gamma is not None:
                    d["reg_returns"] = compute_regional_returns(d[src_delta_key], gamma=return_gamma)
                    d["returns"] = d["reg_returns"].sum(dim=(2, 3))
            else:
                if return_gamma is not None:
                    d["returns"] = compute_realized_returns(src_series, gamma=return_gamma, tail_window=tail_window)
                d["reg_returns"] = torch.zeros((*src_series.shape, n_reg, n_reg), dtype=torch.float32)
            if "horizon_targets" not in d:
                d["horizon_targets"] = compute_horizon_targets(src_series)
            t_len, n_w = src_series.shape
            usable = t_len - self.tail_guard
            if usable < self.chunk_len:
                raise ValueError(
                    f"Shard {path} has only {usable} usable thoughts after tail_guard={self.tail_guard}, "
                    f"which is shorter than chunk_len={self.chunk_len}"
                )
            max_start = usable - self.chunk_len
            name = path.stem
            if any(prev["name"] == name for prev in self.shards):
                parent_tag = path.parent.parent.name if path.parent.name == "shards" else path.parent.name
                name = f"{parent_tag}/{path.stem}"
                if any(prev["name"] == name for prev in self.shards):
                    name = f"{name}#{si}"
            d["name"] = name
            d["globals_orig"] = d["globals"].clone()
            d["v_ref"] = torch.zeros_like(d["returns"])
            d["adv"] = torch.zeros_like(d["returns"])
            has_kits = "kit_th" in d and len(d["kit_th"]) > 0
            if has_kits and d["kit_z"].shape[1] != b.KIT_DIM:
                warnings.warn(f"Shard {path} holds {d['kit_z'].shape[1]}-float Starter-Kits (now {b.KIT_DIM}): "
                              f"ignoring its kit events", RuntimeWarning)
                has_kits = False
            if has_kits:
                k_th = d["kit_th"].long()
                k_w = d["kit_world"].long()
                by_w = []
                th_by_w = []
                for wi in range(n_w):
                    idxs = (k_w == wi).nonzero().flatten()
                    if len(idxs) > 1:
                        order = torch.argsort(k_th[idxs])
                        idxs = idxs[order]
                    by_w.append(idxs)
                    th_by_w.append(k_th[idxs])
                d["kit_by_world"] = by_w
                d["kit_th_by_world"] = th_by_w
                d["kit_adv"] = torch.zeros(len(k_th), dtype=torch.float32)
            else:
                d["kit_by_world"] = None
                d["kit_th_by_world"] = None
                d["kit_adv"] = None
            self.shards.append(d)
            v_ep = d.get("valid_ep")
            for wi in range(n_w):
                if v_ep is not None and bool(v_ep[:usable, wi].any()):
                    last_v = int(v_ep[:usable, wi].nonzero()[-1].item()) + 1
                    w_max_start = max(0, min(max_start, last_v - chunk_len))
                    w_live = max(1, int(v_ep[:usable, wi].sum().item()))
                else:
                    w_max_start = max_start
                    w_live = usable
                self.windows.append((si, wi, w_max_start, w_live))
            total_thoughts += usable * n_w
        self.total_usable_thoughts = total_thoughts
        # Per map size: its windows, and how many chunk starts they offer in total up to each of them, and on average.
        self.same_size = {}
        for n_reg in {d["n_reg"] for d in self.shards}:
            mine = np.array([i for i, (si, *_) in enumerate(self.windows) if self.shards[si]["n_reg"] == n_reg])
            starts = np.array([self.windows[i][2] + 1 for i in mine], dtype=np.float64)
            self.same_size[n_reg] = mine, starts.cumsum(), float(starts.mean())
        # Mark elite top-K% 5-year episodes per map size so voice_loss learns only from top winners.
        scores_by_reg: dict[int, list[float]] = {}
        for d in self.shards:
            ep_scores = d["returns"][0].float().tolist()
            scores_by_reg.setdefault(d["n_reg"], []).extend(ep_scores)
        q_by_reg = {}
        for n_reg, sc in scores_by_reg.items():
            if self.voice_top_frac >= 1.0 or not sc:
                q_by_reg[n_reg] = -1e18
            else:
                q_by_reg[n_reg] = float(np.quantile(sc, max(0.0, 1.0 - self.voice_top_frac)))
        for d in self.shards:
            thr = q_by_reg[d["n_reg"]]
            ep_sc = d["returns"][0].float()
            d["voice_elite"] = ep_sc >= thr
        self._weigh_kit_events(self.cold_start_prob)

    def silence_echo(self):
        """Hide earlier forecasts and surprises from the student. A teacher that needs them still finds them in globals_orig."""
        for d in self.shards:
            d["globals"] = d["globals"].clone()
            d["globals"][..., _FC_ALL_SLICE] = 0

    @property
    def has_kit_events(self) -> bool:
        return any(d["kit_by_world"] is not None for d in self.shards)

    @property
    def has_deterministic_kits(self) -> bool:
        """True when kit events were recorded without exploration noise, so they carry no evidence about kit_logstd."""
        return any(d["kit_by_world"] is not None and d.get("meta", {}).get("sample_kit") is False for d in self.shards)

    @property
    def has_orders(self) -> bool:
        """True when Cerebrates were sent places, so that the Overmind can learn where they do well."""
        return any(d["kit_by_world"] is not None and "kit_dest" in d and bool((d["kit_dest"] >= 0).any()) for d in self.shards)

    def _weigh_kit_events(self, cold_start_prob: float):
        """Weigh kit events by inverse inclusion probability (mean 1), so replay favours no part of the episode.

        Cold starts replay tick-0 birth kits ~38x more often than any later review.
        """
        self._kit_iw_prob = float(cold_start_prob)
        seen = []
        for d in self.shards:
            if d["kit_by_world"] is not None:
                d["kit_p_inc"] = torch.zeros(len(d["kit_th"]), dtype=torch.float64)
        for si, wi, max_start, _ in self.windows:
            d = self.shards[si]
            if d["kit_by_world"] is not None:
                d["kit_p_inc"][d["kit_by_world"][wi]] = kit_inclusion_prob(
                    d["kit_th_by_world"][wi], max_start, self.chunk_len, cold_start_prob, self.same_size[d["n_reg"]][2])
        for d in self.shards:
            if d["kit_by_world"] is not None:
                # Events no chunk can ever score (inside the tail guard) get no weight and don't skew the mean.
                reachable = d["kit_p_inc"] > 0.0
                d["kit_iw"] = torch.where(reachable, 1.0 / d["kit_p_inc"].clamp_min(1e-6), 0.0)
                seen.append(d["kit_iw"][reachable])
        if not seen or not sum(len(x) for x in seen):
            return
        # The cap is relative to the mean: a raw cap of 40 would clip nearly every review of a 5-year episode.
        all_iw = torch.cat(seen)
        mean = all_iw.mean()
        capped_mean = (all_iw / mean).clamp_max(KIT_IW_CAP).mean()
        for d in self.shards:
            if d["kit_by_world"] is not None:
                d["kit_iw"] = ((d["kit_iw"] / mean).clamp_max(KIT_IW_CAP) / capped_mean).float()

    def sample_batch(self, batch_size: int | None, rng: np.random.Generator, device: torch.device,
                     cold_start_prob: float | None = None):
        """Sample (T=chunk_len, B=batch_size) causal chunks (same map_size within a microbatch)."""
        t_len = self.chunk_len
        cold_start_prob = self.cold_start_prob if cold_start_prob is None else float(cold_start_prob)
        if cold_start_prob != self._kit_iw_prob:
            self._weigh_kit_events(cold_start_prob)
        first_idx = int(rng.integers(0, len(self.windows)))
        target_reg = self.shards[self.windows[first_idx][0]]["n_reg"]
        if batch_size is None:
            batch_size = 8 if target_reg <= 4 else (4 if target_reg <= 8 else (2 if target_reg <= 12 else 1))
        # Openings are drawn evenly from all games. Every other moment is as likely as any other, so long lives count for
        # more than short ones. Drawing games evenly there too would show the early years almost only through hives that
        # were about to die, and the Overmind used to expect half of what really came.
        mine, up_to, _ = self.same_size[target_reg]
        picks, starts = [], []
        for _ in range(batch_size):
            if rng.random() < cold_start_prob:
                picks.append(int(mine[int(rng.integers(0, len(mine)))]))
                starts.append(0)
            else:
                place = rng.random() * up_to[-1]
                k = min(int(np.searchsorted(up_to, place, side="right")), len(mine) - 1)
                picks.append(int(mine[k]))
                starts.append(int(rng.integers(0, self.windows[picks[-1]][2] + 1)))

        nears, globs, globs_t, raws = [], [], [], []
        act_l, knd_l, reg_l, stn_l, mph_l, tz_l, leg_l, mw_l = [], [], [], [], [], [], [], []
        rets, reg_rets, h_targs, advs, masks, v_elites = [], [], [], [], [], []
        kt_l, kb_l, kn_l, kr_l, knf_l, kgm_l, kprev_l, kz_l, kadv_l, kiw_l, kd_l, kpl_l, kwi_l = [], [], [], [], [], [], [], [], [], [], [], [], []
        for bi, idx in enumerate(picks):
            si, wi, max_start, _ = self.windows[int(idx)]
            d = self.shards[si]
            start = starts[bi]
            sl = slice(start, start + t_len)
            nears.append(d["near"][sl, wi])
            globs.append(d["globals"][sl, wi])
            globs_t.append(d["globals_orig"][sl, wi])
            if "raw_voice" in d:
                raws.append(d["raw_voice"][sl, wi])
            act_l.append(d["lay_active"][sl, wi])
            knd_l.append(d["lay_kind"][sl, wi])
            reg_l.append(d["lay_region"][sl, wi])
            stn_l.append(d["lay_strain"][sl, wi])
            mph_l.append(d["lay_morph"][sl, wi])
            tz_l.append(d["lay_trait_z"][sl, wi])
            leg_l.append(d["lay_legal"][sl, wi])
            mw_l.append(d["lay_may_wait"][sl, wi])
            rets.append(d["returns"][sl, wi])
            reg_rets.append(d["reg_returns"][sl, wi])
            h_targs.append(d["horizon_targets"][sl, wi])
            advs.append(d["adv"][sl, wi])
            m = torch.ones(t_len, dtype=torch.bool)
            if "valid_ep" in d:
                m = m & d["valid_ep"][sl, wi]
            if start > 0:
                m[:_warmup(t_len)] = False
            masks.append(m)
            v_elites.append(torch.full((t_len,), bool(d["voice_elite"][wi].item()), dtype=torch.bool))
            if d["kit_by_world"] is not None:
                th_arr = d["kit_th_by_world"][wi]
                if len(th_arr):
                    lo = int(torch.searchsorted(th_arr, start, right=False).item())
                    hi = int(torch.searchsorted(th_arr, start + t_len, right=False).item())
                    if hi > lo:
                        ev_ids = d["kit_by_world"][wi][lo:hi]
                        rel_t = th_arr[lo:hi] - start
                        keep = m[rel_t]
                        if bool(keep.any()):
                            ev_ids = ev_ids[keep]
                            rel_t = rel_t[keep]
                            kt_l.append(rel_t)
                            kb_l.append(torch.full((len(ev_ids),), bi, dtype=torch.long))
                            kn_l.append(d["kit_node"][ev_ids].long())
                            kr_l.append(d["kit_region"][ev_ids].long())
                            knf_l.append(d["kit_node_feat"][ev_ids])
                            kgm_l.append(d["kit_grade_mem"][ev_ids])
                            kprev_l.append(d["kit_prev"][ev_ids])
                            kz_l.append(d["kit_z"][ev_ids])
                            kadv_l.append(d["kit_adv"][ev_ids])
                            kiw_l.append(d["kit_iw"][ev_ids])
                            kd_l.append(d["kit_dest"][ev_ids].long() if "kit_dest" in d else torch.full((len(ev_ids),), -1))
                            kwi_l.append(d["kit_wish"][ev_ids] if "kit_wish" in d else torch.full((len(ev_ids), len(b.REWARDS)), torch.nan))
                            kpl_l.append(d["kit_places"][ev_ids] if "kit_dest" in d else torch.zeros((len(ev_ids), target_reg ** 2), dtype=torch.bool))

        def _stack(lst, dtype=None):
            t = torch.stack(lst, dim=1)
            t = t.to(device, non_blocking=True)
            return t if dtype is None else t.to(dtype)

        batch = {
            "near": _stack(nears, torch.float32),
            "globals": _stack(globs, torch.float32),
            "globals_teacher": _stack(globs_t, torch.float32),
            **({"raw_voice": _stack(raws, torch.float32)} if len(raws) == len(picks) else {}),
            "lay_active": _stack(act_l),
            "lay_kind": _stack(knd_l, torch.long),
            "lay_region": _stack(reg_l, torch.long),
            "lay_strain": _stack(stn_l, torch.long),
            "lay_morph": _stack(mph_l, torch.long),
            "lay_trait_z": _stack(tz_l, torch.float32),
            "lay_legal": _stack(leg_l),
            "lay_may_wait": _stack(mw_l),
            "returns": _stack(rets, torch.float32),
            "reg_returns": _stack(reg_rets, torch.float32),
            "horizon_targets": _stack(h_targs, torch.float32),
            "adv": _stack(advs, torch.float32),
            "valid": _stack(masks),
            "voice_elite": _stack(v_elites),
        }
        if kt_l:
            batch["kit_t"] = torch.cat(kt_l, dim=0).to(device, non_blocking=True)
            batch["kit_b"] = torch.cat(kb_l, dim=0).to(device, non_blocking=True)
            batch["kit_node"] = torch.cat(kn_l, dim=0).to(device, non_blocking=True)
            batch["kit_region"] = torch.cat(kr_l, dim=0).to(device, non_blocking=True)
            batch["kit_node_feat"] = torch.cat(knf_l, dim=0).to(device, non_blocking=True).float()
            batch["kit_grade_mem"] = torch.cat(kgm_l, dim=0).to(device, non_blocking=True).float()
            batch["kit_prev"] = torch.cat(kprev_l, dim=0).to(device, non_blocking=True).float()
            batch["kit_z"] = torch.cat(kz_l, dim=0).to(device, non_blocking=True).float()
            batch["kit_adv"] = torch.cat(kadv_l, dim=0).to(device, non_blocking=True).float()
            batch["kit_iw"] = torch.cat(kiw_l, dim=0).to(device, non_blocking=True).float()
            batch["kit_dest"] = torch.cat(kd_l, dim=0).to(device, non_blocking=True)
            batch["kit_wish"] = torch.cat(kwi_l, dim=0).to(device, non_blocking=True).float()
            batch["kit_places"] = torch.cat(kpl_l, dim=0).to(device, non_blocking=True)
        return batch

    def advantages(self) -> dict:
        """Everything training reads from calibrate_advantages, for saving in the middle of a run."""
        return {"global_w_mean": self.global_w_mean, "kit_w_mean": self.kit_w_mean,
                "shards": [{key: d[key] for key in ("v_ref", "adv", "kit_adv")} for d in self.shards]}

    def restore_advantages(self, saved: dict):
        self.global_w_mean, self.kit_w_mean = saved["global_w_mean"], saved["kit_w_mean"]
        for d, own in zip(self.shards, saved["shards"], strict=True):
            d.update(own)

    @torch.no_grad()
    def _read_through(self, overmind: b.Overmind, d: dict, device: torch.device, chunk_len: int, refresh_forecasts: bool = False):
        """Let the Overmind live through every game of a recording once, with its memory running all along.

        Returns what its regions expect together (T, W), its thoughts (T, W, width) and, if asked for, its forecasts.
        Adding `overmind.worth` of the thoughts to the first gives how much biomass it still expects.
        """
        t_len, n_w = d["biomass"].shape
        n_reg = d["n_reg"]
        n_tok = 1 + n_reg * n_reg
        recall_size = overmind.recall.hidden_size
        regions = torch.zeros((t_len, n_w), dtype=torch.float32)
        thoughts = torch.zeros((t_len, n_w, overmind.worth.in_features), dtype=torch.float16)
        fc_pred = torch.zeros((t_len, n_w, len(b.HORIZONS)), dtype=torch.float32) if refresh_forecasts else None
        # Smaller maps fit more worlds per pass cleanly within VRAM (keep XXL <= 4.2GB even at chunk_len=128).
        if n_reg <= 4:
            step_w = 16 if chunk_len > 64 else 32
        elif n_reg <= 8:
            step_w = 4 if chunk_len > 64 else 8
        else:
            step_w = 2
        v_ep = d.get("valid_ep")
        if v_ep is not None:
            # Group worlds by survival length so early-defeat batches stop early (exact, 2-4x faster).
            w_lens = torch.tensor([
                int(v_ep[:, wi].nonzero()[-1].item()) + 1 if bool(v_ep[:, wi].any()) else 0
                for wi in range(n_w)
            ], dtype=torch.long)
            w_order = torch.argsort(w_lens).tolist()
        else:
            w_lens = torch.full((n_w,), t_len, dtype=torch.long)
            w_order = list(range(n_w))
        for i0 in range(0, n_w, step_w):
            idx_w = w_order[i0:i0 + step_w]
            t_stop = int(max(int(w_lens[wi].item()) for wi in idx_w))
            if t_stop <= 0:
                continue
            bw = len(idx_w)
            idx_t = torch.tensor(idx_w, dtype=torch.long)
            rec = torch.zeros((bw, n_tok, recall_size), device=device)
            kv = None
            for t0 in range(0, t_stop, chunk_len):
                t1 = min(t_stop, t0 + chunk_len)
                near = d["near"][t0:t1, idx_t].to(device, non_blocking=True).float()
                glob = d["globals"][t0:t1, idx_t].to(device, non_blocking=True).float()
                views = reconstruct_views(near, glob)
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    _, lay, rec, kv = overmind(views, rec, kv_cache=kv, return_kv=True)
                regions[t0:t1, idx_t] = lay[8].float().sum(dim=(1, 2)).view(t1 - t0, bw).cpu()
                thoughts[t0:t1, idx_t] = lay[12].half().view(t1 - t0, bw, -1).cpu()
                if fc_pred is not None:
                    fc_pred[t0:t1, idx_t] = lay[9].float().view(t1 - t0, bw, len(b.HORIZONS)).cpu()
                rec = rec.float()
                if kv is not None:
                    kv = kv.float()
        return regions, thoughts, fc_pred

    @torch.no_grad()
    def solve_worth(self, overmind: b.Overmind, device: torch.device, readings: list | None = None, every: int = 1) -> dict | None:
        """Set the last step of the 5-year forecast exactly.

        Training moves each weight a tiny bit at a time, and the noise of 5-year results keeps pushing them back and forth.
        After six generations the forecast was still worse than just knowing the year, although the Overmind's thoughts
        held all it needed. This last step is linear, so its best weights can simply be computed.

        The games take turns: each group is judged by weights computed from the other groups, as a game's own ending would
        give its forecast away. These weights also grade it (`worth_turns`), while the Overmind keeps those from all games.
        Returns how much of the results is explained: before (flattered if it trained on these games), after, and by the
        year alone. None with too few games.
        """
        self.worth_turns = None
        shards = self.shards[::every]
        rows, n_games = [], 0
        for i, d in enumerate(shards):
            regions, thoughts, _ = readings[i] if readings is not None else self._read_through(overmind, d, device, self.chunk_len)
            t_len, n_w = regions.shape
            d["turn"] = (n_games + torch.arange(n_w)) % WORTH_TURNS
            n_games += n_w
            alive = d["valid_ep"].clone() if "valid_ep" in d else torch.ones((t_len, n_w), dtype=torch.bool)
            alive[t_len - self.tail_guard:] = False
            alive = alive[::WORTH_EVERY]
            when = (torch.arange(0, t_len, WORTH_EVERY) * 5 // t_len)[:, None].expand(-1, n_w)
            rows.append([x[::WORTH_EVERY][alive] for x in (thoughts, regions, d["returns"])]
                        + [when[alive], torch.full((int(alive.sum()),), d["n_reg"]), d["turn"].expand(len(alive), -1)[alive]])
        x, regions, real, year, n_reg, turn = (torch.cat(part).to(device) for part in zip(*rows))
        x, regions, real = x.double(), regions.double(), real.double()
        width = x.shape[1]
        if n_games < 4 * WORTH_TURNS or len(x) < 2 * width:
            return None

        def explained(guess, where=slice(None)):
            return float(1.0 - (real[where] - guess[where]).square().mean() / real[where].var().clamp_min(1e-9))

        def solve(where, caution):
            middle, usual = x[where].mean(0), owed[where].mean()
            lean = x[where] - middle
            weight = torch.linalg.solve(lean.T @ lean + caution * torch.eye(width, device=device, dtype=lean.dtype),
                                        lean.T @ (owed[where] - usual))
            return weight, usual - middle @ weight

        owed = real - regions  # what the hive-wide thoughts must add to the regions' own forecasts
        before = explained(regions + x @ overmind.worth.weight[0].double() + overmind.worth.bias.double())
        best = -math.inf
        for caution in WORTH_CAUTION:
            turns = [solve(turn != k, caution) for k in range(WORTH_TURNS)]
            guess = regions.clone()
            for k, (weight, bias) in enumerate(turns):
                guess[turn == k] += x[turn == k] @ weight + bias
            if explained(guess) > best:
                best, self.worth_turns, chosen = explained(guess), turns, caution
        # The old weights may have learned from these very games, so their score is no reason to keep them.
        weight, bias = solve(slice(None), chosen)
        overmind.worth.weight.copy_(weight[None].to(overmind.worth.weight))
        overmind.worth.bias.fill_(float(bias))
        by_year = torch.zeros_like(real)
        for size in n_reg.unique():
            for part in range(5):
                here = (n_reg == size) & (year == part)
                for k in range(WORTH_TURNS):
                    if bool((here & (turn != k)).any()):
                        by_year[here & (turn == k)] = real[here & (turn != k)].mean()
        report = {"games": n_games, "before": before, "after": best, "year_only": explained(by_year)}
        print(f"  The 5-year forecast explains {100 * before:.0f}% of the results before and {100 * best:.0f}% after solving its last "
              f"step, just knowing the year {100 * report['year_only']:.0f}% ({n_games} games, judged in turns)", flush=True)
        return report

    @torch.no_grad()
    def calibrate_advantages(self, overmind: b.Overmind, device: torch.device,
                             chunk_len: int = b.TEMPORAL_WINDOW,
                             beta: float = 2.0, max_weight: float = 20.0,
                             refresh_forecasts: bool = False, solve_worth: bool = False) -> dict:
        """Compute unbiased V_ref(t), normalized A_t, and global partition Z across all curriculum shards.

        When refresh_forecasts=True, runs a fast one-pass forecast refresh over the recorded
        archive inputs and replaces each shard's student globals[14:20] with shifted predicted
        forecasts & surprises (preserving globals_orig for any frozen teacher) so offline training
        aligns with the student's forecast scale.
        solve_worth=True first sets the last step of the forecast exactly (see there).
        """
        was_train = overmind.training
        overmind.eval()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        patience = torch.tensor(1.0 - b.THOUGHT_EVERY / np.array(b.HORIZONS, dtype=np.float64), dtype=torch.float32)
        all_adv = []
        all_adv_open = []
        all_adv_late = []
        all_kit_adv = []
        per_shard = {}
        readings = [self._read_through(overmind, d, device, chunk_len, refresh_forecasts) for d in self.shards]
        forecast_test = self.solve_worth(overmind, device, readings) if solve_worth else None
        for i, d in enumerate(self.shards):
            regions, thoughts, fc_pred = readings[i]
            readings[i] = None
            t_len, n_w = d["biomass"].shape
            n_reg = d["n_reg"]
            usable = max(1, t_len - self.tail_guard)
            if solve_worth and self.worth_turns is not None:  # no game is graded by a forecast that knows how it ended
                weight, bias = (torch.stack(part)[d["turn"]].float() for part in zip(*self.worth_turns))
                v_pred = regions + ((thoughts.to(device).float() * weight).sum(-1) + bias).cpu()
            else:
                v_pred = regions + F.linear(thoughts.to(device).float(), overmind.worth.weight.float(), overmind.worth.bias.float())[..., 0].cpu()
            if "valid_ep" in d:  # nothing was thought after the last living moment
                v_pred[(d["valid_ep"].flip(0).cumsum(0) == 0).flip(0)] = 0.0
            if refresh_forecasts and fc_pred is not None and "acquired" in d and d["globals"].shape[-1] >= _FC_ALL_SLICE.stop:
                fc_clean = fc_pred.clamp(-2.0, 80.0)
                new_fc = torch.zeros_like(fc_clean)
                if t_len > 1:
                    new_fc[1:] = fc_clean[:-1]
                acq = d["acquired"].float().unsqueeze(-1)
                err = (1.0 - patience) * acq + patience * fc_clean - new_fc
                new_surp = torch.zeros_like(fc_clean)
                if t_len > 2:
                    new_surp[2:] = (b.SURPRISE * err[1:-1]).clamp(-2.0, 2.0)
                g_new = d["globals"].clone()
                g_new[..., _FC_SLICE] = new_fc.half()
                g_new[..., _SURP_SLICE] = new_surp.half()
                d["globals"] = g_new
            d["v_ref"] = v_pred
            raw_adv = d["returns"] - v_pred
            d["adv"] = raw_adv
            # Exact AlphaZero-style 1-window (512-tick) 5-year-valued grade for every Starter-Kit event.
            if d["kit_by_world"] is not None:
                k_t0 = d["kit_th"].long()
                k_t1 = d["kit_end_th"].long().clamp(0, t_len)
                k_wi = d["kit_world"].long()
                # Acquisition at every thought boundary [0..T], so the final thought's intake is credited too.
                acq = (d["acquired"] if "acquired" in d else d["biomass"]).float()
                end_acq = d["end_acquired"].float() if "acquired" in d and "end_acquired" in d else acq[-1]
                acq_full = torch.cat((acq, end_acq[None]), dim=0)
                acq_gain = acq_full[k_t1, k_wi] - acq_full[k_t0, k_wi]
                # Nothing lies ahead only when the episode is over or its world was lost during thought k_t1 - 1.
                # A review at thought T - 1 of a surviving world still bootstraps from v_pred[T - 1].
                k_next = k_t1.clamp_max(t_len - 1)
                ended = k_t1 >= t_len
                if "valid_ep" in d:
                    ended = ended | ~d["valid_ep"][k_next, k_wi]
                v_end = torch.where(ended, torch.zeros_like(acq_gain), v_pred[k_next, k_wi])
                raw_k_adv = (acq_gain + v_end) - v_pred[k_t0, k_wi].float()
                d["kit_adv"] = raw_k_adv
                all_kit_adv.append(raw_k_adv)
            v_mask = d["valid_ep"][:usable] if "valid_ep" in d else torch.ones((usable, n_w), dtype=torch.bool)
            if not bool(v_mask.any()):
                v_mask = torch.ones((usable, n_w), dtype=torch.bool)
            adv_u = raw_adv[:usable][v_mask]
            all_adv.append(adv_u)
            if "cer" in d:
                cer_u = d["cer"][:usable]
                m_open = v_mask & (cer_u == 0)
                m_late = v_mask & (cer_u > 0)
                if bool(m_open.any()):
                    all_adv_open.append(raw_adv[:usable][m_open])
                if bool(m_late.any()):
                    all_adv_late.append(raw_adv[:usable][m_late])
            ret_u = d["returns"][:usable][v_mask]
            vp_u = v_pred[:usable][v_mask]
            if ret_u.numel() > 1 and float(ret_u.std(correction=0).item()) > 1e-6 and float(vp_u.std(correction=0).item()) > 1e-6:
                corr = float(torch.corrcoef(torch.stack((ret_u, vp_u)))[0, 1].item())
                if not math.isfinite(corr):
                    corr = 0.0
            else:
                corr = 0.0
            per_shard[d["name"]] = {
                "map_size": n_reg * b.REGION,
                "valid_frac": round(float(v_mask.float().mean().item()), 3),
                "mean_G": round(float(ret_u.mean().item() * 100.0), 1),
                "mean_V": round(float(vp_u.mean().item() * 100.0), 1),
                "mean_adv": round(float(adv_u.mean().item() * 100.0), 2),
                "corr_GV": round(corr, 3),
            }
        cat_adv = torch.cat(all_adv)
        mean_a = float(cat_adv.mean().item())
        std_a = float(cat_adv.std(correction=0).item()) if cat_adv.numel() > 1 else 0.0
        if not math.isfinite(std_a) or std_a < 1e-4:
            std_a = 1e-4
        use_phase_norm = False
        if all_adv_open and all_adv_late:
            cat_o = torch.cat(all_adv_open)
            cat_l = torch.cat(all_adv_late)
            if cat_o.numel() >= 2 and cat_l.numel() >= 2:
                mean_o, std_o = float(cat_o.mean().item()), float(cat_o.std(correction=0).item())
                mean_l, std_l = float(cat_l.mean().item()), float(cat_l.std(correction=0).item())
                if (math.isfinite(mean_o) and math.isfinite(mean_l)
                        and math.isfinite(std_o) and math.isfinite(std_l)
                        and std_o >= 1e-4 and std_l >= 1e-4):
                    use_phase_norm = True
        all_w = []
        for d in self.shards:
            if use_phase_norm and "cer" in d:
                is_late = d["cer"] > 0
                d["adv"] = torch.where(is_late, (d["adv"] - mean_l) / std_l, (d["adv"] - mean_o) / std_o)
            else:
                d["adv"] = (d["adv"] - mean_a) / std_a
            if not bool(torch.isfinite(d["adv"]).all()):
                raise RuntimeError(f"Non-finite advantages detected in shard {d['name']}")
            usable = max(1, d["biomass"].shape[0] - self.tail_guard)
            v_mask = d["valid_ep"][:usable] if "valid_ep" in d else torch.ones((usable, d["biomass"].shape[1]), dtype=torch.bool)
            if not bool(v_mask.any()):
                v_mask = torch.ones((usable, d["biomass"].shape[1]), dtype=torch.bool)
            adv_n = d["adv"][:usable][v_mask]
            w_u = torch.exp((beta * adv_n).clamp(-6.0, 6.0)).clamp(0.02, max_weight)
            all_w.append(w_u)
            per_shard[d["name"]]["norm_adv"] = round(float(adv_n.mean().item()), 3)
            per_shard[d["name"]]["pos_frac"] = round(float((adv_n > 0).float().mean().item()), 3)
            per_shard[d["name"]]["raw_w"] = float(w_u.mean().item())
        w_mean = float(torch.cat(all_w).mean().item())
        if not math.isfinite(w_mean) or w_mean <= 0.0:
            raise RuntimeError(f"Non-finite global_w_mean in calibrate_advantages: {w_mean}")
        self.global_w_mean = max(w_mean, 1e-4)
        for d in self.shards:
            per_shard[d["name"]]["mean_w"] = round(per_shard[d["name"]].pop("raw_w") / self.global_w_mean, 3)
        if all_kit_adv:
            cat_k = torch.cat(all_kit_adv)
            k_mean = float(cat_k.mean().item())
            k_std = float(cat_k.std(correction=0).item()) if cat_k.numel() > 1 else 0.0
            if not math.isfinite(k_std) or k_std < 1e-4:
                k_std = 1e-4
            all_kw = []
            for d in self.shards:
                if d["kit_adv"] is not None:
                    d["kit_adv"] = (d["kit_adv"] - k_mean) / k_std
                    kw = torch.exp((beta * d["kit_adv"]).clamp(-6.0, 6.0)).clamp(0.02, max_weight)
                    all_kw.append(kw)
                    per_shard[d["name"]]["kit_events"] = int(len(d["kit_adv"]))
                    per_shard[d["name"]]["kit_pos"] = round(float((d["kit_adv"] > 0).float().mean().item()), 3)
            self.kit_w_mean = max(float(torch.cat(all_kw).mean().item()), 1e-4)
        else:
            self.kit_w_mean = 1.0
        if was_train:
            overmind.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"adv_mean": mean_a, "adv_std": std_a, "global_w_mean": self.global_w_mean, "shards": per_shard,
                "forecast_test": forecast_test}


class _Softer(torch.autograd.Function):
    """Passes thoughts on as they are, but their lesson back with less force."""

    @staticmethod
    def forward(ctx, x, force):
        ctx.force = force
        return x.view_as(x)

    @staticmethod
    def backward(ctx, lesson):
        return lesson * ctx.force, None


def _calm_worth(overmind: b.Overmind, laying) -> torch.Tensor:
    """The 5-year forecast, which may not shout down everything else that the Overmind learns.

    solve_worth gives its last step weights over a hundred times larger than training did. They pull as much harder on the
    thoughts that all decisions come from: 3 times as hard as those decisions became 300 times within two generations.
    """
    force = min(1.0, WORTH_PULL / max(1e-9, float(overmind.worth.weight.detach().norm())))
    return overmind.worth(_Softer.apply(laying[12], force))[:, 0].float() + laying[8].float().sum(dim=(1, 2))


def awr_loss(
    overmind: b.Overmind,
    batch: dict[str, torch.Tensor],
    *,
    beta: float = 2.0,
    max_weight: float = 20.0,
    global_w_mean: float = 1.0,
    kit_w_mean: float = 1.0,
    use_awr: bool = True,
    policy_scale: float = 1.0,
    value_weight: float = 4.0,
    reg_value_weight: float = 2.0,
    forecast_weight: float = 1.0,
    voice_weight: float = 0.0,
    kit_weight: float = 1.0,
    kit_l2: float = 0.0005,
    teacher_overmind: b.Overmind | None = None,
    kl_weight: float = 0.0,
    fc_input_dropout: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified v21 AWR loss (+ optional frozen teacher KL distillation) across all Overmind heads."""
    views_clean = reconstruct_views(batch["near"], batch.get("globals_teacher", batch["globals"]))
    t_len, b_sz = views_clean.shape[:2]
    n_reg = views_clean.shape[-1]
    n_tok = 1 + n_reg * n_reg
    device = views_clean.device

    # Break autoregressive forecast_head -> globals[14:20] shortcut during offline training
    # so closed-loop live rollouts cannot suffer positive-feedback forecast explosions.
    if overmind.training and fc_input_dropout > 0.0 and batch["globals"].shape[-1] >= _FC_ALL_SLICE.stop:
        glob_s = batch["globals"].clone()
        drop = torch.rand((1, b_sz, 1), device=device) < fc_input_dropout
        scale = 0.7 + 0.6 * torch.rand((t_len, b_sz, len(b.HORIZONS)), device=device)
        jitter = 0.2 * torch.randn((t_len, b_sz, len(b.HORIZONS)), device=device)
        glob_s[..., _FC_SLICE] = glob_s[..., _FC_SLICE] * scale + jitter
        glob_s[..., _FC_ALL_SLICE] = glob_s[..., _FC_ALL_SLICE].masked_fill(drop, 0.0)
        views = reconstruct_views(batch["near"], glob_s)
    else:
        views = reconstruct_views(batch["near"], batch["globals"])

    recall0 = torch.zeros((b_sz, n_tok, overmind.recall.hidden_size), device=device)

    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        raw, laying, _ = overmind(views, recall0)

    t_raw = None
    t_laying = None
    if teacher_overmind is not None and kl_weight > 0.0:
        t_rec0 = torch.zeros((b_sz, n_tok, teacher_overmind.recall.hidden_size), device=device)
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            t_raw, t_laying, _ = teacher_overmind(views_clean, t_rec0)
        t_raw = t_raw.float()

    raw = raw.float()
    worth = _calm_worth(overmind, laying)
    reg_worth = laying[8].float()
    fc_pred = laying[9].float()
    valid = batch["valid"].flatten()
    n_valid = valid.sum().clamp_min(1)

    # 1. Critics + absorbed Seer head:
    #    In pure Teacher-KL distillation (policy_scale == 0), match the frozen teacher's
    #    worth / reg_worth / forecast directly so closed-loop forecast feedback stays exact.
    #    Otherwise train on exact 5-year ground truth with wide Huber betas (conditional mean).
    if t_laying is not None and policy_scale == 0.0 and kl_weight > 0.0:
        target_g = t_laying[2].float().detach()
        val_loss = (F.smooth_l1_loss(worth, target_g, reduction="none", beta=0.5) * valid).sum() / n_valid
        target_r = t_laying[8].float().detach()
        reg_err = F.smooth_l1_loss(reg_worth, target_r, reduction="none", beta=0.25).mean(dim=(1, 2))
        reg_loss = (reg_err * valid).sum() / n_valid
        target_fc = t_laying[9].float().detach()
        fc_err = F.smooth_l1_loss(fc_pred, target_fc, reduction="none", beta=0.5).mean(dim=1)
        fc_loss = (fc_err * valid).sum() / n_valid
    else:
        target_g = batch["returns"].flatten()
        val_loss = (F.smooth_l1_loss(worth, target_g, reduction="none", beta=15.0) * valid).sum() / n_valid

        target_r = batch["reg_returns"].flatten(0, 1)
        reg_err = F.smooth_l1_loss(reg_worth, target_r, reduction="none", beta=2.0).mean(dim=(1, 2))
        reg_loss = (reg_err * valid).sum() / n_valid

        target_fc = batch["horizon_targets"].flatten(0, 1)
        fc_err = F.smooth_l1_loss(fc_pred, target_fc, reduction="none", beta=15.0).mean(dim=1)
        fc_loss = (fc_err * valid).sum() / n_valid

    # 2. Global advantage weights for policy heads.
    if use_awr:
        adv = batch["adv"].flatten()
        w_raw = torch.exp((beta * adv).clamp(-6.0, 6.0)).clamp(0.02, max_weight)
        w_norm = (w_raw / max(global_w_mean, 1e-4)) * valid
    else:
        w_norm = valid.float()

    # 3. Voice / micro / Cerebrate migration field.
    #    When voice_elite mask is provided in AWR mode, imitate ONLY top-K% 5-year winners
    #    so zero-mean noise from losing/average episodes cannot average voice back to zero.
    heard = "raw_voice" in batch
    if heard:
        voice_err = F.smooth_l1_loss(raw, batch["raw_voice"].flatten(0, 1), reduction="none", beta=0.5).mean(dim=(1, 2, 3))
    if not heard:
        voice_loss = torch.zeros((), device=device)
    elif use_awr and "voice_elite" in batch:
        v_mask = valid & batch["voice_elite"].flatten()
        if bool(v_mask.any()):
            voice_loss = (voice_err * w_norm * v_mask).sum() / v_mask.sum().clamp_min(1) + 0.1 * b.CALM * raw.square().mean()
        else:
            voice_loss = 0.1 * b.CALM * raw.square().mean()
    else:
        voice_loss = (voice_err * w_norm).sum() / n_valid + b.CALM * raw.square().mean()

    # 4. Laying + morph + trait heads (+ optional frozen teacher KL distillation).
    active = (batch["lay_active"].flatten() & valid).nonzero().flatten()
    lay_loss = torch.zeros((), device=device)
    kl_loss = torch.zeros((), device=device)
    # Voice KL lives outside the active egg-laying branch so all-inactive batches still distill voice.
    # During elite-filtered AWR (use_awr=True and policy_scale>0), skip quiet-teacher voice KL so
    # top-K% elite voice learning can wake up raw_voice freely without being dragged back to zero.
    if b.OVERMIND_DRONE_VOICE and t_raw is not None and kl_weight > 0.0 and (policy_scale == 0.0 or not use_awr):
        kl_v = (F.smooth_l1_loss(raw, t_raw, reduction="none", beta=0.5).mean(dim=(1, 2, 3)) * valid).sum() / n_valid
        kl_loss = kl_loss + 0.5 * kl_v
    if len(active):
        lay_act = (*[t.float()[active] for t in laying[:5]], laying[5].float(),
                   laying[6].float()[active], laying[7].float()[active])
        legal = batch["lay_legal"].flatten(0, 1)[active]
        may_wait = batch["lay_may_wait"].flatten()[active]
        what_lp, where_lp = b.laying_logp(lay_act, legal, may_wait)
        kind = batch["lay_kind"].flatten()[active]
        region = batch["lay_region"].flatten()[active]
        strain = batch["lay_strain"].flatten()[active]
        morph = batch["lay_morph"].flatten()[active]
        trait_z = batch["lay_trait_z"].flatten(0, 1)[active]
        wa = w_norm[active]

        rows = torch.arange(len(kind), device=device)
        n_act = float(len(kind))
        laid = (kind != b.WAIT).float()
        hatches = (kind < w.OUTPOST).float()
        founded = (kind == w.OUTPOST).float()
        is_f = kind == w.FIGHTER

        l_what = -(wa * what_lp[rows, kind]).sum() / n_act
        place = where_lp[rows, kind.clamp(max=w.N_BROODS - 1)]
        l_where = -(wa * laid * place[rows, region]).sum() / laid.sum().clamp_min(1.0)
        banner_lp = F.log_softmax(lay_act[3], 1)
        l_strain = -(wa * founded * banner_lp[rows, strain]).sum() / founded.sum().clamp_min(1.0)
        mw_lp = F.log_softmax(lay_act[6], 1)
        mf_lp = F.log_softmax(lay_act[7], 1)
        w_m = morph.clamp(max=b.WORKER_TEMPLATES - 1)
        f_m = morph.clamp(max=b.FIGHTER_TEMPLATES - 1)
        m_lp = torch.where(is_f, mf_lp[rows, f_m], mw_lp[rows, w_m])
        l_morph = -(wa * hatches * m_lp).sum() / hatches.sum().clamp_min(1.0)

        t_slot = torch.where(is_f, b.WORKER_TEMPLATES + f_m, w_m)
        mu = lay_act[4][rows, region, t_slot]
        std = lay_act[5][t_slot]
        t_nll = (0.5 * ((trait_z - mu) / std).square() + std.log()).sum(-1)
        l_trait = (wa * hatches * t_nll).sum() / hatches.sum().clamp_min(1.0)

        ent_what = -(what_lp.exp() * what_lp).sum(1).mean()
        ent_morph = (torch.where(is_f, -(mf_lp.exp() * mf_lp).sum(1), -(mw_lp.exp() * mw_lp).sum(1)) * hatches).sum() / hatches.sum().clamp_min(1.0)
        lay_loss = l_what + 0.5 * l_where + 0.25 * l_strain + 0.5 * l_morph + 0.25 * l_trait - 0.005 * ent_what - 0.005 * ent_morph

        if t_laying is not None and kl_weight > 0.0:
            t_act = (*[t.float()[active] for t in t_laying[:5]], t_laying[5].float(),
                     t_laying[6].float()[active], t_laying[7].float()[active])
            t_what_lp, t_where_lp = b.laying_logp(t_act, legal, may_wait)
            t_wp = t_what_lp.exp()
            kl_what = torch.where(t_wp > 1e-8, t_wp * (t_what_lp - what_lp), torch.zeros_like(t_wp)).sum(1).mean()
            t_place = t_where_lp[rows, kind.clamp(max=w.N_BROODS - 1)]
            # Mask -inf illegal cells safely when computing KL(t_place || place).
            t_pp = t_place.exp()
            kl_where_vec = torch.where(t_pp > 1e-8, t_pp * (t_place - place), torch.zeros_like(t_pp)).sum(1)
            kl_where = (kl_where_vec * laid).sum() / laid.sum().clamp_min(1.0)
            t_mw_lp = F.log_softmax(t_act[6], 1)
            t_mf_lp = F.log_softmax(t_act[7], 1)
            kl_mw = (t_mw_lp.exp() * (t_mw_lp - mw_lp)).sum(1)
            kl_mf = (t_mf_lp.exp() * (t_mf_lp - mf_lp)).sum(1)
            kl_morph = (torch.where(is_f, kl_mf, kl_mw) * hatches).sum() / hatches.sum().clamp_min(1.0)
            t_ban_lp = F.log_softmax(t_act[3], 1)
            kl_strain = ((t_ban_lp.exp() * (t_ban_lp - banner_lp)).sum(1) * founded).sum() / founded.sum().clamp_min(1.0)
            t_mu = t_act[4][rows, region, t_slot]
            kl_trait = (F.mse_loss(mu, t_mu, reduction="none").sum(-1) * hatches).sum() / hatches.sum().clamp_min(1.0)
            kl_tstd = F.mse_loss(lay_act[5], t_act[5])
            kl_loss = kl_loss + kl_what + 0.5 * kl_where + 0.25 * kl_strain + 0.25 * kl_morph + 0.25 * kl_trait + 0.25 * kl_tstd

    place_loss = wish_loss = torch.zeros((), device=device)
    # 5. Overmind Brood Starter-Kit head (512-tick AlphaZero-style 5-year-valued AWR + optional teacher KL).
    kit_loss = torch.zeros((), device=device)
    if "kit_z" in batch and len(batch["kit_z"]) > 0 and kit_weight > 0.0:
        whole_tb = laying[12].float().view(t_len, b_sz, -1)
        thought_tb = laying[13].float().view(t_len, b_sz, n_reg * n_reg, -1)
        kt, kb, kr = batch["kit_t"], batch["kit_b"], batch["kit_region"]
        w_tok = whole_tb[kt, kb]
        r_tok = thought_tb[kt, kb, kr]
        k_mu, k_std = overmind.generate_kit(w_tok, r_tok, batch["kit_node_feat"], batch["kit_grade_mem"], batch["kit_prev"])
        # Core kits have no rally field: their Cerebrate-only floats never acted, so they teach nothing.
        is_core = batch["kit_node"] == 0 if "kit_node" in batch else batch["kit_node_feat"][:, 0] > 0.5
        dim_mask = b.kit_dim_mask(is_core)
        n_dims = dim_mask.sum(dim=-1).clamp_min(1.0)

        def per_event(x):
            return (x * dim_mask).sum(dim=-1) / n_dims

        # Importance weights average 1 over the archive. They are deliberately not renormalized per batch, which
        # would hand a batch holding a single oversampled birth its full weight again.
        k_iw = batch["kit_iw"] if "kit_iw" in batch else torch.ones(len(k_mu), device=device)
        k_nll = per_event(0.5 * ((batch["kit_z"] - k_mu) / k_std).square() + k_std.log())
        kw = k_iw
        if use_awr:
            kw = kw * torch.exp((beta * batch["kit_adv"]).clamp(-6.0, 6.0)).clamp(0.02, max_weight) / max(kit_w_mean, 1e-4)
        kit_loss = (kw * k_nll).mean() + kit_l2 * per_event(k_mu.square()).mean()
        # Orders share the kit's grade: how the hive and its forecast did while the Cerebrate followed them.
        sent = (batch["kit_dest"] >= 0).nonzero()[:, 0] if "kit_dest" in batch else ()
        if len(sent):
            st, sb = kt[sent], kb[sent]
            place_lp = overmind.place_logp(whole_tb[st, sb], thought_tb[st, sb], batch["kit_node_feat"][sent],
                                           batch["kit_grade_mem"][sent], kr[sent], batch["kit_places"][sent])
            chosen = place_lp.gather(1, batch["kit_dest"][sent][:, None])[:, 0]
            place_loss = -(kw[sent] * chosen.clamp_min(-20.0)).sum() / len(kw)
        told = batch["kit_wish"].isfinite().all(1).nonzero()[:, 0] if "kit_wish" in batch else ()
        if len(told):
            meant = overmind.wishes(w_tok[told], r_tok[told], batch["kit_node_feat"][told], batch["kit_grade_mem"][told])
            off = (0.5 * ((batch["kit_wish"][told] - meant) / b.WISH_NOISE).square()).mean(1)
            wish_loss = (kw[told] * off).sum() / len(kw) + kit_l2 * meant.square().mean()
        if t_laying is not None and kl_weight > 0.0:
            t_whole_tb = t_laying[12].float().view(t_len, b_sz, -1)
            t_thought_tb = t_laying[13].float().view(t_len, b_sz, n_reg * n_reg, -1)
            with torch.no_grad():
                t_kmu, t_kstd = teacher_overmind.generate_kit(
                    t_whole_tb[kt, kb], t_thought_tb[kt, kb, kr],
                    batch["kit_node_feat"], batch["kit_grade_mem"], batch["kit_prev"],
                )
            # Exact KL(teacher || student) between diagonal Gaussians.
            k_kl = per_event((k_std / t_kstd).log() + (t_kstd.square() + (t_kmu - k_mu).square()) / (2.0 * k_std.square()) - 0.5)
            kl_loss = kl_loss + 0.5 * (k_iw * k_kl).mean()

    critic_total = value_weight * val_loss + reg_value_weight * reg_loss + forecast_weight * fc_loss
    total = critic_total + policy_scale * (voice_weight * voice_loss + lay_loss + kit_weight * (kit_loss + PLACE_SHARE * place_loss + WISH_SHARE * wish_loss)) + kl_weight * kl_loss
    values = torch.stack((total.detach(), val_loss.detach(), reg_loss.detach(), fc_loss.detach(),
                          voice_loss.detach(), lay_loss.detach(), kit_loss.detach(), kl_loss.detach(),
                          w_norm.sum() / n_valid, w_norm.max(), place_loss.detach(), wish_loss.detach()))
    metrics = dict(zip(("total", "val", "reg_val", "fc", "voice", "lay", "kit", "kl", "w_mean", "w_max", "place", "wish"), values.tolist()))
    return total, metrics


def train_xxl_awr(
    shard_paths: list[Path],
    donor_ckpt: Path | None,
    out_path: Path,
    *,
    size: str = "xxl",
    resume_from: Path | None = None,
    teacher_ckpt: Path | None = None,
    kl_weight: float = 0.0,
    policy_scale: float = 1.0,
    refresh_forecasts: bool = False,
    fc_input_dropout: float = 0.5,
    voice_top_frac: float = 0.15,
    phase1_steps: int = 240,
    phase2_steps: int = 960,
    grad_accum: int = 2,
    batch_size: int | None = None,
    lr: float = 2.5e-4,
    beta: float = 2.0,
    max_weight: float = 20.0,
    chunk_len: int = b.TEMPORAL_WINDOW,
    tail_guard: int = 0,
    return_gamma: float | None = None,
    tail_window: int = 0,
    mmap: bool | None = None,
    recalibrate_mid: bool = True,
    kit_weight: float = 1.0,
    kit_weight_end: float | None = None,
    kit_lr_mult: float = 1.0,
    kit_l2: float = 0.0005,
    freeze_kit_std: bool = False,
    seed: int = 777,
    device: str | None = None,
    log_every: int = 40,
    final_calibration: bool = True,
    state_path: Path | None = None,
    save_every: int = 100,
) -> dict:
    """Train a fresh (or warm-started) Overmind purely on GPU via 2-phase global 5-year AWR.

    freeze_kit_std keeps the Starter-Kit exploration noise fixed. It turns itself on for archives recorded with
    sample_kit=False, whose noiseless kits would otherwise collapse kit_logstd.
    final_calibration only fills in the report's final_cal. Turning it off saves a full pass over the archive and
    doesn't change the trained weights.
    state_path saves the whole run every save_every steps and after each calibration. Calling again with the same
    settings continues from there exactly. The file is removed once out_path is written.
    Unless refresh_forecasts is on, the Overmind learns to do without its own earlier forecasts and won't hear them in play.
    The last step of the 5-year forecast is computed exactly before each grading and at the end (ReplayArchive.solve_worth).
    """
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in locals().items()
                if key not in ("shard_paths", "donor_ckpt", "resume_from", "teacher_ckpt", "out_path", "device", "mmap",
                               "log_every", "final_calibration", "state_path", "save_every")}
    settings["sources"] = ["/".join(Path(p).parts[-2:]) if p is not None else None
                           for p in (donor_ckpt, resume_from, teacher_ckpt)]
    if state_path is not None and refresh_forecasts:
        raise ValueError("state_path can't be combined with refresh_forecasts, which rewrites the archive")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    print(f"Loading archive ({len(shard_paths)} shards, gamma={return_gamma or 'shard-default'}, tail_guard={tail_guard})...", flush=True)
    archive = ReplayArchive(shard_paths, tail_guard=tail_guard, chunk_len=chunk_len,
                            return_gamma=return_gamma, tail_window=tail_window, mmap=mmap,
                            voice_top_frac=voice_top_frac)
    if not refresh_forecasts:
        archive.silence_echo()
    print(f"Archive ready: {len(archive.windows)} world-trajectories, "
          f"{archive.total_usable_thoughts:,} usable thoughts ({archive.total_usable_thoughts * b.THOUGHT_EVERY:,} world-ticks).",
          flush=True)

    brain = b.Brain(size).to(dev)
    rounds_base = 0
    crawls = speaks = False
    if resume_from is not None:
        res_data = b.read_checkpoint(resume_from, "cpu")
        brain.load_state_dict(res_data["brain"])
        rounds_base = int(res_data.get("rounds", 0))
        crawls, speaks = res_data["crawl"], res_data["voice"]
        print(f"Warm-started full {size.upper()} brain from {resume_from}.", flush=True)
    elif donor_ckpt is not None:
        donor = b.read_checkpoint(donor_ckpt, "cpu")
        rounds_base = int(donor.get("rounds", 0))
        crawls, speaks = donor["crawl"], donor["voice"]
        own_sd = brain.state_dict()
        copied = 0
        for k, v in donor["brain"].items():
            if not k.startswith("overmind.") and k in own_sd and own_sd[k].shape == v.shape:
                own_sd[k] = v.to(dev)
                copied += 1
        brain.load_state_dict(own_sd)
        print(f"Initialized {size.upper()} Overmind + copied {copied} Drone/Cerebrate tensors from {donor_ckpt.name}.",
              flush=True)
    else:
        warnings.warn(
            "train_xxl_awr called without resume_from or donor_ckpt: Drone and Cerebrate weights remain randomly initialized!",
            RuntimeWarning,
        )
        print(f"Initialized completely fresh {size.upper()} Brain from scratch.", flush=True)

    om = brain.overmind
    n_params = sum(p.numel() for p in om.parameters())
    print(f"Target {size.upper()} Overmind: {n_params:,} parameters.", flush=True)

    trains_kits = archive.has_kit_events and kit_weight > 0.0 and (
        policy_scale > 0.0 or (teacher_ckpt is not None and kl_weight > 0.0))
    if trains_kits and archive.has_deterministic_kits and not freeze_kit_std:
        freeze_kit_std = True
        print("Archive holds Starter-Kits recorded without exploration noise: keeping kit_logstd frozen.", flush=True)
    if freeze_kit_std:
        om.kit_logstd.requires_grad_(False)

    teacher_om = None
    if teacher_ckpt is not None and kl_weight > 0.0:
        t_size = b.save_size(teacher_ckpt)
        t_brain = b.Brain(t_size).to(dev)
        t_brain.load_state_dict(b.read_checkpoint(teacher_ckpt, "cpu")["brain"])
        teacher_om = t_brain.overmind.eval()
        for p in teacher_om.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen {t_size.upper()} teacher Overmind from {teacher_ckpt} (kl_weight={kl_weight}).", flush=True)

    recall_w = [p for n, p in om.named_parameters() if n.startswith("recall.weight")]
    think_w = [p for n, p in om.named_parameters()
               if n.startswith(("think.block.", "temporal.layers.")) and p.ndim >= 2]
    kit_p = [p for n, p in om.named_parameters() if n.startswith(("kit_", "place_", "wish_"))]
    special_ids = {id(p) for p in recall_w} | {id(p) for p in think_w} | {id(p) for p in kit_p}
    other = [p for p in om.parameters() if id(p) not in special_ids]
    opt = torch.optim.AdamW([
        {"params": other, "weight_decay": 0.0, "lr": lr},
        {"params": kit_p, "weight_decay": 0.0, "lr": lr * float(kit_lr_mult)},
        {"params": recall_w, "weight_decay": b.RECALL_WEIGHT_DECAY, "lr": lr},
        {"params": think_w, "weight_decay": b.THINK_WEIGHT_DECAY, "lr": lr},
    ], lr=lr, eps=1e-8, fused=(dev.type == "cuda"))

    total_steps = phase1_steps + phase2_steps
    warmup = max(10, total_steps // 20)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    @torch.no_grad()
    def stabilize_gru():
        whh = om.recall.weight_hh_l0
        h = whh.shape[1]
        for idx, cap in ((0, b.RECALL_GATE_CAP), (1, b.RECALL_GATE_CAP), (2, b.RECALL_N_CAP)):
            block = whh[idx * h:(idx + 1) * h]
            s1 = float(torch.linalg.matrix_norm(block.float(), 2))
            if s1 > cap:
                block.mul_(cap / s1)

    history = []
    settings["shards"] = [[d["name"], *d["biomass"].shape] for d in archive.shards]
    done = {1: 0, 2: 0}  # finished steps of each phase
    calibrated = False
    acc_saved = None

    def save_state():
        if state_path is None:
            return
        state_path.parent.mkdir(parents=True, exist_ok=True)
        part = state_path.with_suffix(".partial")
        torch.save({
            "settings": settings, "done": done, "calibrated": calibrated, "acc": acc, "history": history,
            "elapsed_s": time.perf_counter() - t_start, "brain": brain.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "advantages": archive.advantages(), "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
        }, part)
        part.replace(state_path)

    if state_path is not None and state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        changed = {key: (saved["settings"].get(key), value) for key, value in settings.items()
                   if saved["settings"].get(key) != value}
        if changed:
            raise ValueError(f"{state_path} belongs to a run with other settings (saved, wanted): {changed}")
        brain.load_state_dict(saved["brain"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        archive.restore_advantages(saved["advantages"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if dev.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], dev)
        done, calibrated, acc_saved, history = saved["done"], saved["calibrated"], saved["acc"], saved["history"]
        t_start -= saved["elapsed_s"]
        print(f"Continuing from {state_path}: {done[1]} + {done[2]} of {phase1_steps} + {phase2_steps} steps done.", flush=True)

    if done[1] < phase1_steps:
        print(f"\n=== Phase 1: Critic Calibration + Warmup ({phase1_steps} steps x {grad_accum}x{chunk_len} thoughts) ===", flush=True)
        om.train()
        acc = {"total": 0.0, "val": 0.0, "reg_val": 0.0, "fc": 0.0, "voice": 0.0, "lay": 0.0, "kit": 0.0, "place": 0.0, "wish": 0.0}
        if done[1]:
            acc = acc_saved
        for step in range(done[1] + 1, phase1_steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                batch = archive.sample_batch(batch_size, rng, dev)
                loss, m = awr_loss(om, batch, use_awr=False, policy_scale=0.35 * policy_scale,
                                   kit_w_mean=archive.kit_w_mean, kit_weight=kit_weight, kit_l2=kit_l2,
                                   teacher_overmind=teacher_om, kl_weight=kl_weight,
                                   fc_input_dropout=fc_input_dropout)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Non-finite loss in Phase 1 step {step}: {m}")
                (loss / grad_accum).backward()
                for k in acc:
                    acc[k] += m[k] / grad_accum
            nn.utils.clip_grad_norm_(om.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 16 == 0:
                stabilize_gru()
            if step % log_every == 0 or step == phase1_steps:
                denom = log_every if step % log_every == 0 else (step % log_every)
                dt = time.perf_counter() - t_start
                vram = torch.cuda.max_memory_reserved() / 1e9 if dev.type == "cuda" else 0.0
                row = {k: round(acc[k] / denom, 4) for k in acc}
                row.update({"phase": 1, "step": step, "lr": round(sched.get_last_lr()[0], 6), "elapsed_s": round(dt, 1)})
                history.append(row)
                print(f"  [P1 {step:4d}/{phase1_steps}] total={row['total']:.4f} val={row['val']:.4f} "
                      f"reg={row['reg_val']:.4f} fc={row['fc']:.4f} lay={row['lay']:.4f} kit={row['kit']:.4f} place={row['place']:.4f} wish={row['wish']:.4f} "
                      f"lr={row['lr']:.2e} | {dt:.0f}s vram={vram:.2f}GB", flush=True)
                acc = {k: 0.0 for k in acc}
            done[1] = step
            if step % save_every == 0:
                save_state()

    if policy_scale == 0.0 and teacher_om is not None and refresh_forecasts:
        print("\n=== Refreshing Archive Forecasts to Frozen Teacher Closed-Loop Scale ===", flush=True)
        archive.calibrate_advantages(teacher_om, dev, chunk_len=min(chunk_len, b.TEMPORAL_WINDOW),
                                     beta=beta, max_weight=max_weight, refresh_forecasts=True)
        for d in archive.shards:
            d["globals_orig"] = d["globals"].clone()

    if policy_scale > 0.0 and not calibrated:
        print("\n=== Computing Unbiased 5-Year Episodic Advantages A_t = (G_5yr - V_ref) / std ===", flush=True)
        cal = archive.calibrate_advantages(om, dev, chunk_len=chunk_len, beta=beta, max_weight=max_weight,
                                           refresh_forecasts=refresh_forecasts, solve_worth=True)
        history.append({"phase": 1, "step": phase1_steps, "forecast_test": cal["forecast_test"]})
        print(f"  Global adv_mean={cal['adv_mean'] * 100:+.2f}, adv_std={cal['adv_std'] * 100:.2f}, Z={cal['global_w_mean']:.3f}", flush=True)
        for sname, sinfo in cal["shards"].items():
            print(f"    {sname:32s} ({sinfo['map_size']:3d}): G={sinfo['mean_G']:5.1f} V={sinfo['mean_V']:5.1f} "
                  f"corr={sinfo['corr_GV']:.3f} norm_adv={sinfo['norm_adv']:+.3f} "
                  f"pos={sinfo['pos_frac']*100:4.1f}% mean_w={sinfo['mean_w']:5.2f}x", flush=True)

    kw_end = kit_weight if kit_weight_end is None else float(kit_weight_end)
    print(f"\n=== Phase 2: Pure-GPU {'Teacher-KL Distillation' if policy_scale == 0.0 else 'Global AWR'} Training "
          f"({phase2_steps} steps x {grad_accum}x{chunk_len}, beta={beta}, max_w={max_weight}, kl={kl_weight}, "
          f"kit_w={kit_weight:.1f}->{kw_end:.1f}, kit_lr_mult={kit_lr_mult:.1f}x) ===", flush=True)
    om.train()
    acc = {"total": 0.0, "val": 0.0, "reg_val": 0.0, "fc": 0.0, "voice": 0.0, "lay": 0.0, "kit": 0.0, "kl": 0.0, "w_mean": 0.0, "w_max": 0.0, "place": 0.0, "wish": 0.0}
    if done[2]:
        acc = acc_saved
    elif policy_scale > 0.0 and not calibrated:
        calibrated = True
        save_state()
    for step in range(done[2] + 1, phase2_steps + 1):
        p2_prog = (step - 1) / max(1, phase2_steps - 1)
        cur_kit_w = kw_end + (kit_weight - kw_end) * 0.5 * (1.0 + math.cos(math.pi * p2_prog))
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            batch = archive.sample_batch(batch_size, rng, dev)
            loss, m = awr_loss(om, batch, beta=beta, max_weight=max_weight,
                               global_w_mean=archive.global_w_mean, kit_w_mean=archive.kit_w_mean,
                               kit_weight=cur_kit_w, kit_l2=kit_l2, use_awr=(policy_scale > 0.0),
                               policy_scale=policy_scale, teacher_overmind=teacher_om, kl_weight=kl_weight,
                               fc_input_dropout=fc_input_dropout)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss in Phase 2 step {step}: {m}")
            (loss / grad_accum).backward()
            for k in acc:
                acc[k] += m[k] / grad_accum
        nn.utils.clip_grad_norm_(om.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 16 == 0:
            stabilize_gru()
        recalibrate = policy_scale > 0.0 and recalibrate_mid and phase2_steps >= 200 and step == phase2_steps // 2
        if recalibrate:
            print("  [Mid-Phase-2 Advantage Recalibration]", flush=True)
            cal = archive.calibrate_advantages(om, dev, chunk_len=chunk_len, beta=beta, max_weight=max_weight,
                                               refresh_forecasts=refresh_forecasts, solve_worth=True)
            history.append({"phase": 2, "step": step, "forecast_test": cal["forecast_test"]})
            om.train()
        if step % log_every == 0 or step == phase2_steps:
            denom = log_every if step % log_every == 0 else (step % log_every)
            dt = time.perf_counter() - t_start
            vram = torch.cuda.max_memory_reserved() / 1e9 if dev.type == "cuda" else 0.0
            row = {k: round(acc[k] / denom, 4) for k in acc}
            row.update({"phase": 2, "step": step, "lr": round(sched.get_last_lr()[0], 6), "elapsed_s": round(dt, 1)})
            history.append(row)
            print(f"  [P2 {step:4d}/{phase2_steps}] total={row['total']:.4f} val={row['val']:.4f} "
                  f"reg={row['reg_val']:.4f} fc={row['fc']:.4f} lay={row['lay']:.4f} kit={row['kit']:.4f} place={row['place']:.4f} wish={row['wish']:.4f} "
                  f"kl={row['kl']:.4f} w_avg={row['w_mean']:.2f} lr={row['lr']:.2e} | {dt:.0f}s vram={vram:.2f}GB",
                  flush=True)
            acc = {k: 0.0 for k in acc}
        done[2] = step
        if recalibrate or step % save_every == 0:
            save_state()

    for pname, p in om.named_parameters():
        if not bool(torch.isfinite(p).all()):
            raise RuntimeError(f"Non-finite parameter before saving checkpoint: {pname}")
    forecast_test = None
    if policy_scale > 0.0:
        om.eval()
        forecast_test = archive.solve_worth(om, dev, every=2 if len(archive.shards) >= 8 else 1)
        history.append({"phase": 2, "step": phase2_steps, "forecast_test": forecast_test})
    final_cal = archive.calibrate_advantages(om, dev, chunk_len=chunk_len, beta=beta, max_weight=max_weight) if final_calibration and policy_scale > 0.0 else {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(".partial")
    torch.save({
        "version": b.SAVE_VERSION,
        "drone_policy": "kit" if trains_kits else "legacy",
        "crawl": bool(crawls or (trains_kits and archive.has_orders)),
        "voice": bool(speaks),
        "echo": bool(refresh_forecasts),
        "map_size": max(d["n_reg"] * b.REGION for d in archive.shards),
        "brain": brain.state_dict(),
        "rounds": rounds_base,
        "awr_meta": {
            "size": size,
            "resume_from": str(resume_from) if resume_from is not None else None,
            "donor": str(donor_ckpt) if donor_ckpt is not None else None,
            "teacher_ckpt": str(teacher_ckpt) if teacher_ckpt is not None else None,
            "kl_weight": float(kl_weight),
            "policy_scale": float(policy_scale),
            "refresh_forecasts": bool(refresh_forecasts),
            "fc_input_dropout": float(fc_input_dropout),
            "voice_top_frac": float(voice_top_frac),
            "kit_weight": float(kit_weight),
            "kit_weight_end": float(kw_end),
            "kit_lr_mult": float(kit_lr_mult),
            "kit_l2": float(kit_l2),
            "freeze_kit_std": bool(freeze_kit_std),
            "chunk_len": int(chunk_len),
            "batch_size": batch_size,
            "lr": float(lr),
            "seed": int(seed),
            "shards": [str(p) for p in shard_paths],
            "phase1_steps": phase1_steps,
            "phase2_steps": phase2_steps,
            "grad_accum": grad_accum,
            "beta": beta,
            "max_weight": max_weight,
            "final_cal": final_cal,
            "forecast_test": forecast_test,
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        },
    }, partial)
    partial.replace(out_path)
    hist_path = out_path.with_suffix(".history.json")
    hist_path.write_text(json.dumps({"history": history, "final_cal": final_cal}, indent=2))
    if state_path is not None:
        state_path.unlink(missing_ok=True)
    print(f"\nSaved {size.upper()} AWR checkpoint -> {out_path} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    return {"out_path": str(out_path), "final_cal": final_cal, "forecast_test": forecast_test, "elapsed_s": round(time.perf_counter() - t_start, 1)}
