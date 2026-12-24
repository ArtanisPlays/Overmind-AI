"""The one brain every unit shares, and the learner that rewrites it while it lives.

There are no episodes. The hive acts, remembers the last ROLLOUT ticks, and those
memories are turned into weight updates that are spread over the following ticks, so
the world never pauses to think.

Two parts learn together, from the same rewards:
  * the drones: one small network, run once per unit on what that unit can see
  * the Overmind: a transformer over the hive's shared memory of the map. It gives each
    region a mood (FiLM) and a learned bias for the drones' action probabilities.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import world as w

ROLLOUT = 64  # ticks of experience per learning round
EPOCHS = 2
MINIBATCH = 4096
LEARNING_RATE = 3e-4
GAMMA = 0.99
LAMBDA = 0.95
CLIP = 0.2
VALUE_WEIGHT = 0.5
ENTROPY_WEIGHT = 0.01  # keeps the hive a little restless
TARGET_KL = 0.03  # abandon a round once the brain has moved this far
SHRINK_EVERY = 25  # learning rounds between shrink-and-perturb nudges
SHRINK = 0.002  # how far each nudge moves the weights toward a newborn brain

THOUGHT_EVERY = 8  # ticks between Overmind thoughts; must divide ROLLOUT
REGION = 8  # tiles per side of one Overmind region
REGIONS = w.SIZE // REGION
MOODS = 3
MESSAGES = MOODS + w.N_ACTIONS
STRATEGY_WIDTH = 128
STRATEGY_DEPTH = 4
HIDDEN = 128
BASE_CHANNELS = w.N_CHANNELS + 1 + 3  # remembered map, freshness, season x2, population
OVERMIND_CHANNELS = BASE_CHANNELS + 2  # rain and storm reported within drone vision
CALM = 0.003  # penalty on loud moods, so they never saturate
FORGETTING = 0.97  # how fast remembered places go stale, per thought


class Overmind(nn.Module):
    """Retain the trained map encoder, then reason across regions at higher width."""

    def __init__(self, width=64):
        super().__init__()
        self.embed = nn.Linear(BASE_CHANNELS, width)
        self.place = nn.Parameter(torch.randn(REGIONS * REGIONS, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, width * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.think = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.speak = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, MOODS))

        # Give the wider stack the raw observations too. The old encoder
        # wasn't trained to preserve every detail that matters for migration.
        axis = torch.linspace(-1, 1, REGIONS)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
        self.register_buffer("coords", coords.view(1, -1, 2), persistent=False)
        self.project = nn.Linear(width + OVERMIND_CHANNELS + 2, STRATEGY_WIDTH)
        self.strategy = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(STRATEGY_WIDTH, 8, STRATEGY_WIDTH * 2, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True),
            STRATEGY_DEPTH, norm=nn.LayerNorm(STRATEGY_WIDTH), enable_nested_tensor=False,
        )
        self.direct = nn.Linear(STRATEGY_WIDTH, w.N_ACTIONS, bias=False)
        # Each region can attract or repel drones elsewhere. Give the policy
        # the geometry of movement, but no rules about what is worth visiting.
        self.appeal = nn.Linear(STRATEGY_WIDTH, 1, bias=False)
        offset = coords.view(1, -1, 2) - coords.view(-1, 1, 2)
        distance = offset.norm(dim=-1, keepdim=True)
        kernel = offset / distance.clamp_min(1e-6) * torch.exp(-distance / 0.38)
        kernel = kernel / kernel.abs().sum(dim=1, keepdim=True)
        self.register_buffer("bearing", kernel.transpose(1, 2).reshape(-1, REGIONS**2),
                             persistent=False)
        # Old saves and new colonies start without a preference from this head.
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.appeal.weight)

    def forward(self, views):
        observations = views.flatten(2).transpose(1, 2)
        tokens = self.think(self.embed(observations[..., :BASE_CHANNELS]) + self.place)
        features = torch.cat((F.layer_norm(tokens, (tokens.size(-1),)), observations,
                              self.coords.expand(len(views), -1, -1)), -1)
        projected = self.project(features)
        strategy = self.strategy(projected) + projected
        direction = self.direct(strategy)
        score = self.appeal(strategy).squeeze(-1)
        pull = F.linear(score - score.mean(1, keepdim=True), self.bearing)
        dy, dx = pull.view(len(views), -1, 2).unbind(-1)
        movement = torch.stack((-dy, dy, -dx, dx), -1)
        # A uniform preference is just a bias the drones can learn themselves.
        # Subtract it before applying the pull so the whole hive can migrate.
        mood = self.speak(tokens)
        direction = direction - direction.mean(1, keepdim=True)
        direction = direction + F.pad(movement, (w.UP, w.N_ACTIONS - w.RIGHT - 1))
        raw = torch.cat((mood - mood.mean(1, keepdim=True), direction), -1)
        return raw.transpose(1, 2).unflatten(2, (REGIONS, REGIONS))


class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        side = 2 * w.VIEW + 1
        self.eyes = nn.Sequential(
            nn.Conv2d(w.N_CHANNELS, 32, 3, padding=1), nn.GroupNorm(1, 32), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(1, 48), nn.ReLU(),
            nn.Flatten(),
        )
        self.body = nn.Sequential(nn.Linear(w.N_STATS, 32), nn.LayerNorm(32), nn.ReLU())
        self.mind = nn.ModuleList([
            nn.Sequential(nn.Linear(48 * ((side + 1) // 2) ** 2 + 32, HIDDEN), nn.LayerNorm(HIDDEN)),
            nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.LayerNorm(HIDDEN)),
        ])
        self.act = nn.Linear(HIDDEN, w.N_ACTIONS)
        self.signal = nn.Linear(HIDDEN, w.N_SIGNALS)
        self.value = nn.Linear(HIDDEN, 1)

        # FiLM: mood -> scale and shift for both hidden layers. It starts at zero, which
        # leaves the drones untouched, so the Overmind has to earn its influence.
        self.overmind = Overmind()
        self.film = nn.Linear(MOODS, 4 * HIDDEN, bias=False)
        nn.init.zeros_(self.film.weight)
        for head, gain in ((self.act, 0.01), (self.signal, 0.01), (self.value, 1.0)):
            nn.init.orthogonal_(head.weight, gain)
            nn.init.zeros_(head.bias)

        # Bytes to numbers; the two motion channels are centred on zero.
        scale, shift = torch.full((w.N_CHANNELS,), 1 / 255), torch.zeros(w.N_CHANNELS)
        scale[7:9], shift[7:9] = 1 / 100, -1.28
        self.register_buffer("scale", scale.view(1, -1, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, -1, 1, 1), persistent=False)

    def forward(self, windows, stats, mood):
        seen = self.eyes(windows.float() * self.scale + self.shift)
        h = torch.cat([seen, self.body(stats)], 1)
        for layer, film in zip(self.mind, self.film(mood[:, :MOODS]).chunk(2, 1)):
            scale, shift = film.chunk(2, 1)
            h = F.relu((1 + scale) * layer(h) + shift)
        logits = self.act(h) + mood[:, MOODS:]
        return F.log_softmax(logits, 1), F.log_softmax(self.signal(h), 1), self.value(h)[:, 0]


def mood_at(moods, thought, pos):
    """Blend the moods of the nearest regions, so there are no hard borders."""
    p = ((pos.float() + 0.5) / REGION - 0.5).clamp(0, REGIONS - 1)
    lo = p.long().clamp(max=REGIONS - 2)
    fy, fx = (p - lo).unbind(1)
    y, x = lo.unbind(1)
    fy, fx = fy[:, None], fx[:, None]
    m = moods.permute(0, 2, 3, 1)
    top = m[thought, y, x] * (1 - fx) + m[thought, y, x + 1] * fx
    bottom = m[thought, y + 1, x] * (1 - fx) + m[thought, y + 1, x + 1] * fx
    return top * (1 - fy) + bottom * fy


class Memory:
    """One rollout. Whole-world maps are stored once per tick; windows are cut out later."""

    def __init__(self, device):
        n = w.MAX_UNITS

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros((ROLLOUT, *shape), dtype=dtype, device=device)

        self.maps = zeros(w.N_CHANNELS, w.PADDED, w.PADDED, dtype=torch.uint8)
        self.views = torch.zeros((ROLLOUT // THOUGHT_EVERY, OVERMIND_CHANNELS, REGIONS, REGIONS), device=device)
        self.logp = zeros(n)
        self.value = zeros(n)
        # These live on the CPU side of the world and are uploaded once per rollout.
        self.stats = np.zeros((ROLLOUT, n, w.N_STATS), np.float32)
        self.pos = np.zeros((ROLLOUT, n, 2), np.int64)
        self.choice = np.zeros((ROLLOUT, n, 2), np.int64)  # action, signal
        self.reward = np.zeros((ROLLOUT, n), np.float32)
        self.done = np.zeros((ROLLOUT, n), np.bool_)
        self.valid = np.zeros((ROLLOUT, n), np.bool_)


class Hive:
    """World + brain + learner, advanced one tick at a time."""

    def __init__(self, seed=0, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.world = w.new_world(seed)
        self.brain = Brain().to(self.device)
        self.optimizer = torch.optim.Adam(self.brain.parameters(), LEARNING_RATE, eps=1e-5)
        self.learning = True
        self.rounds = 0
        self.overmind_on = True
        self.info = {"influence": 0.0, "reward": 0.0, "act_entropy": 1.0, "signal_entropy": 1.0, "kl": 0.0, "value_loss": 0.0}

        self.recording, self.studying = Memory(self.device), Memory(self.device)
        self.t = 0
        self.lessons = []  # minibatches still waiting to be learned
        self.lessons_per_tick = 0.0
        self.lesson_credit = 0.0

        n = w.MAX_UNITS
        self.maps = np.zeros((w.N_CHANNELS, w.PADDED, w.PADDED), np.uint8)
        self.stats = np.zeros((n, w.N_STATS), np.float32)
        self.actions = np.zeros(n, np.int64)
        self.signals = np.zeros(n, np.int64)
        self.reward = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.bool_)
        # The hive's shared memory of the map: each tile as it looked when last seen.
        self.known = torch.zeros(w.N_CHANNELS + 1, w.SIZE, w.SIZE, device=self.device)
        self.view = torch.zeros(1, OVERMIND_CHANNELS, REGIONS, REGIONS, device=self.device)
        self.moods = torch.zeros(1, MESSAGES, REGIONS, REGIONS, device=self.device)
        self.since_thought = THOUGHT_EVERY
        r = torch.arange(-w.VIEW, w.VIEW + 1, device=self.device)
        self.window_y, self.window_x = r.view(1, -1, 1), r.view(1, 1, -1)

    # --- living ------------------------------------------------------------

    def _windows(self, maps, pos, tick=None):
        """Cut each unit's 11x11 view out of the world maps."""
        y = pos[:, 0].view(-1, 1, 1) + w.VIEW + self.window_y
        x = pos[:, 1].view(-1, 1, 1) + w.VIEW + self.window_x
        cut = maps[:, y, x].transpose(0, 1) if tick is None else maps[tick.view(-1, 1, 1), :, y, x].permute(0, 3, 1, 2)
        return cut

    def _remember(self, maps):
        """Refresh the shared memory wherever a drone is looking right now."""
        v = w.VIEW
        seen = F.max_pool2d((maps[3:4] > 0).float(), 2 * v + 1, stride=1)  # also trims the padding
        now = maps[:, v:-v, v:-v].float() * self.brain.scale[0] + self.brain.shift[0]
        self.known[:-1] = torch.where(seen > 0, now, self.known[:-1])
        self.known[-1] = torch.maximum(self.known[-1] * FORGETTING, seen[0])
        return seen

    def _think(self, maps, stats):
        seen = self._remember(maps)
        self.view[0, :BASE_CHANNELS-3] = F.avg_pool2d(self.known, REGION)
        self.view[0, BASE_CHANNELS-3:BASE_CHANNELS] = stats[0, 2:5].view(3, 1, 1)
        weather = torch.from_numpy(self.world.weather).to(self.device)
        self.view[0, BASE_CHANNELS:] = F.avg_pool2d(weather * seen, REGION)
        self.moods = self._voice(self.brain.overmind(self.view))
        film = self.brain.film.weight
        self.info["influence"] = (self.moods[0, :MOODS].flatten(1).T @ film.T).abs().mean()

    def _voice(self, raw):
        return raw.tanh() if self.overmind_on else raw * 0

    @torch.no_grad()
    def tick(self):
        s = self.world
        alive = np.flatnonzero(s.u_alive)
        if not len(alive):
            # No policy decisions to record. Keep the ecosystem and spore bank
            # running even when a wipeout lands exactly on a thought boundary.
            w.step(s, self.actions, self.signals, self.reward, self.done)
            self.known[-1].mul_(FORGETTING ** (1 / THOUGHT_EVERY))
            return
        w.observe(s, self.maps, self.stats)
        maps = torch.from_numpy(self.maps).to(self.device)
        idx = torch.from_numpy(alive).to(self.device)
        here = np.stack([s.u_y[alive], s.u_x[alive]], 1)
        pos = torch.from_numpy(here).to(self.device)
        stats = torch.from_numpy(self.stats[alive]).to(self.device)

        starting = self.learning and self.t % THOUGHT_EVERY == 0
        if starting or self.since_thought >= THOUGHT_EVERY:
            self._think(maps, stats)
            self.since_thought = 0
        self.since_thought += 1

        act_logp, sig_logp, value = self.brain(self._windows(maps, pos), stats, mood_at(self.moods, 0, pos))
        action = self._sample(act_logp)
        signal = self._sample(sig_logp)

        if self.learning:
            if self.t == ROLLOUT:
                next_value = torch.zeros(w.MAX_UNITS, device=self.device)
                next_value[idx] = value
                self._finish_rollout(next_value)
            m, t = self.recording, self.t
            m.maps[t] = maps
            if starting:
                m.views[t // THOUGHT_EVERY] = self.view[0]
            m.stats[t, alive] = self.stats[alive]
            m.pos[t, alive] = here
            m.logp[t, idx] = act_logp.gather(1, action[:, None])[:, 0] + sig_logp.gather(1, signal[:, None])[:, 0]
            m.value[t, idx] = value
            m.valid[t] = s.u_alive

        chosen = torch.stack([action, signal]).cpu().numpy()
        self.actions[alive], self.signals[alive] = chosen[0], chosen[1]
        if self.learning:
            self.recording.choice[self.t, alive] = chosen.T
        w.step(s, self.actions, self.signals, self.reward, self.done)

        if self.learning:
            self.recording.reward[self.t] = self.reward
            self.recording.done[self.t] = self.done
            self.t += 1
            self.lesson_credit += self.lessons_per_tick
            while self.lesson_credit >= 1:
                self.lesson_credit -= 1
                self._learn_one()

    @staticmethod
    def _sample(logp):
        return (logp - torch.empty_like(logp).exponential_().log()).argmax(1)

    # --- learning ----------------------------------------------------------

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

        ticks, units = np.nonzero(m.valid)
        self.info["reward"] = float(m.reward[m.valid].mean())
        self.sample_t = torch.from_numpy(ticks).to(self.device)
        self.sample_u = torch.from_numpy(units).to(self.device)
        keep = m.valid
        self.sample = [
            torch.from_numpy(a[keep]).to(self.device) for a in (m.stats, m.pos, m.choice)
        ] + [a[self.sample_t, self.sample_u] for a in (m.logp, advantage, advantage + m.value)]
        n = len(ticks)
        pieces = max(1, round(n / MINIBATCH))
        self.lessons = [
            part for _ in range(EPOCHS) for part in torch.randperm(n, device=self.device).chunk(pieces)
        ]
        self.lessons_per_tick = len(self.lessons) / (ROLLOUT - 4)
        self.lesson_credit = 0.0

        self.rounds += 1
        if self.rounds % SHRINK_EVERY == 0:
            self._stay_young()

    @torch.enable_grad()
    def _learn_one(self):
        if not self.lessons:
            return
        pick = self.lessons.pop()
        t = self.sample_t[pick]
        stats, pos, choice, old_logp, advantage, target = (a[pick] for a in self.sample)
        raw_moods = self.brain.overmind(self.studying.views)
        mood = mood_at(self._voice(raw_moods), t // THOUGHT_EVERY, pos)
        act_logp, sig_logp, value = self.brain(self._windows(self.studying.maps, pos, t), stats, mood)
        logp = act_logp.gather(1, choice[:, :1])[:, 0] + sig_logp.gather(1, choice[:, 1:])[:, 0]
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
        change = logp - old_logp
        ratio = change.exp()
        policy_loss = -torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()
        value_loss = F.smooth_l1_loss(value, target)
        act_entropy = -(act_logp.exp() * act_logp).sum(1).mean()
        sig_entropy = -(sig_logp.exp() * sig_logp).sum(1).mean()
        loss = policy_loss + VALUE_WEIGHT * value_loss - ENTROPY_WEIGHT * (act_entropy + sig_entropy)
        loss = loss + CALM * raw_moods.square().mean()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.brain.parameters(), 0.5)
        self.optimizer.step()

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
        newborn = Brain().to(self.device)
        for old, new in zip(self.brain.parameters(), newborn.parameters()):
            old.lerp_(new, SHRINK)

    # --- divine intervention -------------------------------------------------

    def smite(self, y, x, radius):
        """Units struck between ticks: end their story without blaming the brain for it."""
        before = self.world.u_alive.copy()
        w.smite(self.world, y, x, radius, np.zeros_like(self.reward), np.zeros_like(self.done))
        if self.t > 0:
            self.recording.done[self.t - 1] |= before & ~self.world.u_alive

    def set_learning(self, on):
        self.learning = on
        self.t = 0
        self.lessons.clear()

    def set_overmind(self, on):
        """Silence the Overmind, or let it speak again."""
        self.overmind_on = on
        if not on:
            self.moods.zero_()
            self.info["influence"] = 0.0
        else:
            with torch.no_grad():
                self.moods = self._voice(self.brain.overmind(self.view))
        self.since_thought = THOUGHT_EVERY
        self.set_learning(self.learning)  # don't mix experience from both regimes

    @torch.no_grad()
    def compare_actions(self):
        """Compare the active thought with silence, holding eyes and weights fixed."""
        s = self.world
        alive = np.flatnonzero(s.u_alive)
        if not len(alive):
            empty = np.empty((0, w.N_ACTIONS), np.float32)
            return alive, empty, empty
        w.observe(s, self.maps, self.stats)
        pos = torch.as_tensor(np.stack((s.u_y[alive], s.u_x[alive]), 1), device=self.device)
        eyes = self._windows(torch.as_tensor(self.maps, device=self.device), pos)
        stats = torch.as_tensor(self.stats[alive], device=self.device)
        active = mood_at(self.moods, 0, pos)
        messages = torch.cat((active, torch.zeros_like(active)))
        logp, _, _ = self.brain(eyes.repeat(2, 1, 1, 1), stats.repeat(2, 1), messages)
        live, quiet = logp.exp().cpu().numpy().reshape(2, len(alive), w.N_ACTIONS)
        return alive, live, quiet

    @torch.no_grad()
    def explain(self, i):
        """What unit i currently wants to do: (action probabilities, signal probabilities, value)."""
        s = self.world
        w.observe(s, self.maps, self.stats)
        pos = torch.tensor([[s.u_y[i], s.u_x[i]]], device=self.device)
        maps = torch.from_numpy(self.maps).to(self.device)
        a, g, v = self.brain(self._windows(maps, pos), torch.from_numpy(self.stats[i:i + 1]).to(self.device),
                             mood_at(self.moods, 0, pos))
        return a.exp()[0].tolist(), g.exp()[0].tolist(), float(v[0])

    # --- saving --------------------------------------------------------------

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        torch.save(
            {
                "brain": self.brain.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "world": {k: torch.from_numpy(v) for k, v in self.world._asdict().items() if k != "events"},
                "known": self.known,
                "rounds": self.rounds,
            },
            partial,
        )
        partial.replace(path)

    def save_brain(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"brain": self.brain.state_dict(), "rounds": self.rounds}, path)

    def load(self, path):
        """Load a full save, or just a brain snapshot dropped into the current world."""
        data = torch.load(path, map_location=self.device, weights_only=True)
        weights = data["brain"]
        legacy = "overmind.direct.weight" not in weights
        if legacy:
            # Fill only the new layers. Strict loading still catches missing or
            # incompatible old tensors, including damaged drone checkpoints.
            fresh = Brain().state_dict()
            added = ("overmind.project.", "overmind.strategy.", "overmind.direct.", "overmind.appeal.")
            weights = {**{k: v for k, v in fresh.items() if k.startswith(added)}, **weights}
        self.brain.load_state_dict(weights)
        self.rounds = data["rounds"]
        self.optimizer = torch.optim.Adam(self.brain.parameters(), LEARNING_RATE, eps=1e-5)
        if "world" in data:
            opt = data["optimizer"]
            if legacy:
                # Adam uses numeric parameter indices. Match by name so that
                # inserting the new stack before FiLM retains its old moments.
                ids = {name: i for i, (name, _) in enumerate(self.brain.named_parameters())}
                old_ids = opt["param_groups"][0]["params"]
                remap = dict(zip(old_ids, (ids[k] for k in data["brain"]), strict=True))
                opt["state"] = {remap[i]: v for i, v in opt["state"].items()}
                opt["param_groups"][0]["params"] = list(ids.values())
            self.optimizer.load_state_dict(opt)
            self.known.copy_(data["known"])
            for k, v in data["world"].items():
                getattr(self.world, k)[...] = v.cpu().numpy()
            w.update_weather(self.world)
        self.moods.zero_()
        self.since_thought = THOUGHT_EVERY
        self.set_learning(self.learning)
        return legacy
