"""How the Overmind finds out what to want from its Cerebrates.

Recordings vary the wishes at random. What a single wish changes is small next to the luck of a game, so copying what
went a little better than usual, as the rest of the Overmind learns, hardly moves it. Instead it learns to predict
what each of brain.REWARDS is worth wanting in a situation: how much better its own grade gets, which is the biomass
gained until the next kit plus what it expects after that. Predictions have to come true on islands that they weren't
made from, and count only as far as they do. The more a wish is worth, the more it is wanted.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import brain as b
from . import offline

FOLDS = 5  # groups of islands, each predicted from the others
STRENGTH = 25.0  # a wish that improves the grade by 0.04 deviations is wanted with 1.0 before tanh
FACTS = b.NODE_KIT_FEAT_DIM + b.GRADE_MEM_DIM  # plain facts about a Cerebrate and how it has fared
PATTERNS = 16  # main directions in which the Overmind's thoughts differ. All 768 numbers would drown what matters in noise
# Two ways to be careful about what wishes depend on. Whichever predicts unseen islands best is used.
CAUTION = [("pick", x) for x in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 99.0)]  # only what is this clear, in standard errors
CAUTION += [("shrink", 10.0 ** x) for x in (3, 3.5, 4, 4.5, 5, 5.5)]  # a little of everything


@torch.no_grad()
def situations(archive, overmind, device):
    """Every kit with a wish that a Cerebrate could act on: what the wish head sees, the wish, its grade and its island."""
    overmind.eval()
    out = []
    for si, d in enumerate(archive.shards):
        if d["kit_by_world"] is None or "kit_wish" not in d:
            continue
        told = d["kit_wish"].float().isfinite().all(1) & (d["kit_node"] > 0)
        n_reg, chunk = d["n_reg"], archive.chunk_len
        for worlds in torch.arange(d["biomass"].shape[1]).split(32 if n_reg <= 4 else 8):
            recall, kv = torch.zeros((len(worlds), 1 + n_reg ** 2, overmind.recall.hidden_size), device=device), None
            for t0 in range(0, len(d["biomass"]), chunk):
                if "valid_ep" in d and not d["valid_ep"][t0:t0 + chunk][:, worlds].any():
                    break
                near, glob = (d[k][t0:t0 + chunk][:, worlds].to(device).float() for k in ("near", "globals"))
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    _, lay, recall, kv = overmind(offline.reconstruct_views(near, glob), recall, kv_cache=kv, return_kv=True)
                recall, kv = recall.float(), kv.float() if kv is not None else None
                th, wi = d["kit_th"].long(), d["kit_world"].long()
                ev = (told & (th >= t0) & (th < t0 + len(near)) & (wi >= worlds[0]) & (wi <= worlds[-1])).nonzero()[:, 0]
                if len(ev):
                    t, k = (th[ev] - t0).to(device), (wi[ev] - worlds[0]).to(device)
                    whole = lay[12].float().view(len(near), len(worlds), -1)[t, k]
                    region = lay[13].float().view(len(near), len(worlds), n_reg ** 2, -1)[t, k, d["kit_region"][ev].long().to(device)]
                    sees = torch.cat((whole, region, d["kit_node_feat"][ev].float().to(device), d["kit_grade_mem"][ev].float().to(device)), 1)
                    usual = d["kit_wish_usual"][ev].float() if "kit_wish_usual" in d else torch.zeros((len(ev), len(b.REWARDS)))
                    out.append((sees, d["kit_wish"][ev].float().to(device), usual.to(device), d["kit_adv"][ev].to(device), si * 10000 + wi[ev].to(device)))
    return [torch.cat(part) for part in zip(*out)] if out else None


def _surprise(wish, usual):
    """How much more than usual something was wanted, after tanh."""
    points = torch.linspace(-2.5, 2.5, 21, device=wish.device)
    weight = torch.exp(-points ** 2 / 2)
    mean = (torch.tanh(usual[..., None] + b.WISH_NOISE * points) * weight).sum(-1) / weight.sum()
    return wish.tanh() - mean


def _solve(terms, grade, caution, count=len(b.REWARDS)):
    """What each of `count` wishes is worth: a base value, and how it changes with facts and patterns."""
    def fit(keep, shy):
        x = terms[:, keep]
        shrink = torch.where(keep < count, 1.0, shy)
        inverse = torch.linalg.inv(x.T @ x + torch.diag(shrink.to(x.dtype)))
        found = inverse @ (x.T @ grade)
        return found, found / (inverse.diagonal() * (grade - x @ found).square().mean()).sqrt()
    way, much = caution
    keep = torch.arange(terms.shape[1], device=terms.device)
    if way == "shrink":
        return fit(keep, much)[0]
    clear = fit(keep, 1.0)[1].abs() >= much
    clear[:count] = True
    out = torch.zeros(terms.shape[1], dtype=terms.dtype, device=terms.device)
    out[clear] = fit(keep[clear], 1.0)[0]
    return out


@torch.no_grad()
def learn(shards, checkpoint, out, strength=STRENGTH, device=None):
    """Give the Overmind of a checkpoint wishes that proved worthwhile in these recordings, wherever they did."""
    start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = b.read_checkpoint(checkpoint, "cpu")
    brain = b.Brain(b.save_size(checkpoint)).to(device)
    brain.load_state_dict(data["brain"])
    length = min(len(offline.load_shard(Path(p), mmap=True, names=("biomass",))["biomass"]) for p in shards)
    archive = offline.ReplayArchive([Path(p) for p in shards], chunk_len=min(64, length))
    if not data["echo"]:
        archive.silence_echo()
    archive.calibrate_advantages(brain.overmind, device, chunk_len=archive.chunk_len, solve_worth=True)
    found = situations(archive, brain.overmind, device)
    if found is None:
        raise ValueError("These recordings hold no wishes that a taught Cerebrate could act on")
    sees, wish, usual, grade, island = found
    more, grade = _surprise(wish, usual), grade.clamp(-4, 4)
    grade = grade - grade.mean()
    center, width = sees.mean(0), sees.std(0).clamp_min(1e-3)
    clean = ((sees - center) / width).clamp(-5, 5)
    thoughts = clean[:, :-FACTS]
    ways = torch.linalg.eigh(thoughts.T @ thoughts / len(thoughts))[1][:, -PATTERNS:]
    size = (thoughts @ ways).std(0).clamp_min(1e-3)
    look = torch.zeros((sees.shape[1], PATTERNS + FACTS), device=device)  # from what the wish head sees to patterns and facts
    look[:-FACTS, :PATTERNS] = ways / size
    look[-FACTS:, PATTERNS:] = torch.eye(FACTS, device=device)
    view = torch.cat((torch.ones((len(sees), 1), device=device), clean @ look), 1)
    terms = (view[:, :, None] * more[:, None]).flatten(1).double()  # base values of all wishes first
    grade = grade.double()

    # Predict every island from the others, with more and less caution.
    islands = island.unique()
    fold = torch.empty(len(islands), dtype=torch.long, device=device)
    fold[torch.randperm(len(islands), generator=torch.Generator().manual_seed(0)).to(device)] = torch.arange(len(islands), device=device) % FOLDS
    fold = fold[torch.searchsorted(islands, island)]

    def unseen(caution):
        out = torch.zeros((len(sees), len(b.REWARDS)), dtype=torch.double, device=device)
        for f in range(FOLDS):
            found = _solve(terms[fold != f], grade[fold != f], caution).view(-1, len(b.REWARDS))
            out[fold == f] = view[fold == f].double() @ found
        return out
    tries = [unseen(c) * more for c in CAUTION]
    error = torch.stack([(grade - guess.sum(1)).square().mean() for guess in tries])
    best = int(error.argmin())
    guess = tries[best]
    # How far predictions came true, wish by wish: 1 means exactly, 0 not at all.
    trust = ((guess * grade[:, None]).mean(0) / guess.square().mean(0).clamp_min(1e-12)).clamp(0, 1)
    product = guess * grade[:, None]
    skill = product.mean(0) / (product.std(0) / len(product) ** 0.5).clamp_min(1e-12)
    trust = torch.where(skill > 2, trust, 0.0).float()
    worth = _solve(terms, grade, CAUTION[best]).view(-1, len(b.REWARDS)).float() * strength * trust
    with torch.no_grad():
        # The wish head is a small net. silu(x) - silu(-x) = x, so pairs of its neurons can carry patterns and facts as they are.
        own, n = brain.overmind.wish_head, PATTERNS + FACTS
        for layer in (own[0], own[2]):
            layer.weight.zero_()
            layer.bias.zero_()
        way = (look / width[:, None]).T
        own[0].weight[:n], own[0].weight[n:2 * n] = way, -way
        own[0].bias[:n], own[0].bias[n:2 * n] = -way @ center, way @ center
        own[2].weight[:, :n], own[2].weight[:, n:2 * n], own[2].bias[:] = worth[1:].T, -worth[1:].T, worth[0]
        wants = own(sees).tanh()
    data.update(version=b.SAVE_VERSION, brain={k: v.cpu() for k, v in brain.state_dict().items()})
    data.pop("worlds", None)
    partial = Path(out).with_suffix(".partial")
    torch.save(data, partial)
    partial.replace(out)
    result = {"kits": len(sees), "caution": CAUTION[best], "error_saved": float(1 - error[best] / grade.square().mean()), "skill": skill.tolist(),
              "trust": trust.tolist(), "wants": wants.mean(0).tolist(), "differs": wants.std(0).tolist(), "depends_on": int((worth[1:] != 0).sum()), "seconds": time.time() - start}
    print(f"  the Overmind learned what to want from {len(sees):,} kits in {result['seconds']:.0f}s: "
          + ", ".join(f"{name} {x:+.2f} +- {d:.2f} (skill {s:+.1f}, trust {t:.2f})" for name, x, d, s, t in
                      zip(b.REWARDS, result["wants"], result["differs"], result["skill"], result["trust"])), flush=True)
    return result
