# Overmind

A hive mind that lives, learns and starves in a 2D sandbox. One brain, many bodies, no
episodes: it starts with random weights and rewrites them while the world keeps running.

The drones are about a thousand parameters of reflexes. They don't know the season, the size
of the hive or the way home. The Overmind knows more, but it can't move anything itself. It can
only call to the drones and decide which eggs to lay. Everything the hive manages to do has to
come out of those two learning to work together, while stalkers, winters and human siege tanks
try to stop them.

This is a for-fun experiment, and it changes quickly. Some hives thrive and some starve.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Windows or Linux. An NVIDIA GPU is strongly
recommended. Without one, it runs on the CPU, slowly.

```
uv run main.py                     continue the saved world, or begin a new one
uv run main.py --new --seed 7      begin a new world (the old save is kept as a backup)
uv run main.py --watch             watch without learning, which runs faster
uv run main.py --size xl           start or continue the biggest Overmind
uv run main.py --brain FILE        put a saved brain into the current world
uv run main.py --headless 20000    live 20,000 ticks without a window, then save
```

On Windows you can double-click `run.bat` instead. After that first run, `run_xl.bat` and
`watch_xl.bat` open the XL hive.

The first start compiles the rules of the world, which can take several minutes. The world saves
every 5 minutes and when you close the window, and a brain snapshot is kept every 50,000 ticks.
Everything lands in `saves/`. No trained brains are included, so your hive starts from nothing.

| `--size` | Overmind parameters | Live save |
|---|---:|---|
| `standard` (default) | 1.4 million | `saves/latest.pt` |
| `large` | 3.0 million | `saves/large/latest.pt` |
| `xl` | 5.1 million | `saves/xl/latest.pt` |

## Things to try

1. Choose **Look**, click a drone and switch to **Slow**. Compare its last action with the
   probabilities for its next one. Press Esc to see the whole world again.
2. Press **Tab** until you reach **Calls**. The arrows show where the Overmind is pulling its
   drones. Press **K** to see each brood's calls.
3. Press **I** to see which drones would act differently if the Overmind went silent. Gold rings
   mark a changed first choice. Mint rings mark a smaller shift.
4. Press **O** to mute the Overmind and see how the hive copes without it.
5. Open a **Highlight** to replay the moments leading up to an event.
6. Place a few **Spores**, which are grown workers, and drop a stalker or a human camp nearby.

| Control | |
|---|---|
| Space, `,` `.`, N | pause, slower / faster, step one tick and pause |
| 1-9 | look, food, wall, water, erase, grazer, stalker, smite, spore |
| Sidebar | paint red, green or blue trails, place a human camp, mute only the Cerebrates |
| `[` `]` | shrink or grow the current brush |
| Tab | terrain, trails, calls, memory, impact, brood |
| C, I, K | cycle challenges, show the Overmind's impact, show the next brood's calls |
| D, L, O | toggle drought, learning, the Overmind |
| Wheel, right-drag | zoom, pan |
| Esc, F5 | leave a replay or return to the full map, save the world |
| Hover | what a drone wants to do right now, or a creature's traits |

| Challenge | What changes |
|---|---|
| Classic | Seasons only. No rain, so no guardians either |
| Migration (default) | Rain clouds appear at random, drift and fade. Food blooms beneath them and withers on dry land |
| Tempest | A storm also sweeps the map. It damages crops and drains the drones caught in it |

## The world

A 256x256 continent with seasons, day and night, ridges and valleys. High ground sees farther
and hits harder. The rules live in `overmind/world.py`, which runs on the CPU with numba.

**The nest.** Workers eat plants to stay alive and carry food home. That food pays for eggs. If
the hive falls below 16 drones and eggs, a few free emergency eggs keep it from dying out.

| Egg | Base cost | Hatches in | What it does |
|---|---:|---:|---|
| Worker | 0.70 | 150 ticks | Eats plants, hauls food and meat, bites weakly |
| Fighter | 0.95 | 200 ticks | Hunts for meat, or eats from the store |
| Cerebrate | 1.30 | 300 ticks | A second nest that crawls, leads its own brood and sharpens the Overmind's calls nearby |

The Overmind designs every worker and fighter clutch by choosing how much **Bite**, **Shell**,
**Haul** and **Sight** it gets. More of anything costs more food. So does laying far from a nest.
Drones die of old age after about a year (4,000 ticks), so a hive has to keep replacing itself.

**Cerebrates** go where the Overmind calls them. Once rooted, they spread creep, which slowly
draws food from the ground around them. If one is killed, its brood turns feral and stops
hearing the hive.

**Everything else** follows hand-written rules:

- **Grazers** eat the hive's plants and flee.
- **Stalkers** pick off loners and unguarded eggs, mostly at night, and back away from groups.
  Like grazers, their speed, sight and boldness mutate at birth.
- **Behemoths** roam in herds. Bringing one down takes a pack and feeds the hive well, but a
  herd only grows back if at least two are spared.
- **Guardians** settle on the richest blooms once the hive has killed 10 stalkers.
- **Humans** arrive once the hive is doing well. They build camps and gather food. Sacking a
  camp unlocks crusades against the Core and siege tanks. Each camp has five genes, and the
  ones that last and spread pass them on.

Losing the Core ends a strict training or evaluation episode. In an open-ended world the hive
loses its stored food and every egg and has to rebuild.

### Testing Core defense

Run the same checkpoint and islands with and without optional frontier raids.

```
uv run evaluate.py saves/v23_xl_gen2/awr.pt --map-size 64 --islands 9000 9004 9012
uv run evaluate.py saves/v23_xl_gen2/awr.pt --map-size 64 --islands 9000 9004 9012 --frontier-raids
```

After the first year, one existing camp per world can send its infantry against the Core
every 4,000 ticks. The camp needs a soldier, four food, no alarm and no raid or cooldown.
The first camp loss hands control back to normal escalation. Compare `frontier_raids_launched`,
`core_destroyed` and per-squad `hits`, `kills` and `soldier_kills` in the evaluation JSON.

For offline training, pass `frontier_raids=True` to `overmind.offline.record_shard` for the
worlds you want under pressure. This leaves the biomass objective unchanged. Both evaluation
and recording default to the original rules.

## The minds

All of them live in `overmind/brain.py`.

**Drones** (1,122 parameters, shared by every drone). A drone feels its own body and traits, the
tiles it touches, pheromone trails, nearby packmates and a nest within 12 tiles. Workers and
fighters share reflexes but have separate instincts. While the hive learns, a separate
**teacher** that knows more judges how each drone is doing. What it knows never reaches the drone.

**The Overmind** thinks every 8 ticks. It sees a 16x16 grid of regions, built only from what
drones and nests have seen, and old sightings fade.

- Each region has a recurrent memory (a GRU), so the Overmind can notice change.
- A looped transformer lets the regions compare notes: two layers, applied six times over. Each
  pass starts from a learned mix of the input and all earlier passes
  ([Attention Residuals](https://arxiv.org/abs/2603.15031)).
- Regions know each other by where they lie from one another, never by a fixed address. This is a
  small take on Leela Chess Zero's
  [smolgen](https://lczero.org/blog/2024/02/transformer-progress/). It's meant to help what the
  hive learns around one home carry over to another.

With the result, it does two things. It **speaks**: each region gets a mood that bends the drones'
reflexes ([FiLM](https://arxiv.org/abs/1709.07871)), and calls that pull each brood's workers
and fighters, and the Cerebrates, toward places it finds attractive. And it **lays**: it chooses
whether to save up or lay, what kind of egg, where, and with which traits.

**Cerebrates** share one small network that sees the land around them in finer detail and adjusts
the Overmind's calls for their own brood.

**The Seer** only forecasts how many drones will be alive over the next season and year. Its
forecasts, and how wrong they turned out to be, feed into the Overmind's next thought. The
**Dread** meter shows how much worse it expects things to get.

## How they learn

Continuous PPO turns every 64 ticks of experience into a few gradient steps, spread over the next
64 ticks, so the world never stops to train. One colony is too little experience, so the same brain
also lives in seven hidden worlds. Three of them are sparring grounds with extra fighters.

**Drones** are rewarded for eating, bringing food home, and hurting or killing wild things. Dying
costs them, unless it's from old age. Part of each reward is shared with the drones nearby.

**The Overmind** has one goal when it lays: more living drones over roughly the next 800 ticks.
Earlier versions used a hand-tuned score for each clutch. For its calls, it tries small random
variations and says more of whatever helped the drones who heard it, with some weight on how the
whole hive did.

## How it got here

| Version | What changed | What came of it |
|---|---|---|
| [`v1-splitting-hive`](../../tree/v1-splitting-hive) | Drones split in two when well fed | A working hive |
| [`smart-drones`](../../tree/smart-drones) | Eggs, a nest, big drones that see far | Healthy hives reached 175-195 drones however the Overmind was built. The drones didn't need it |
| [`dumb-drones`](../../tree/dumb-drones) | Drones cut down to about a thousand parameters | Now the Overmind mattered. With its voice on, two hives brought in 2.4 times the food and killed 4 times the behemoths, for 9% more drones |
| `gemini-spin` (this branch) | A bigger continent, designed eggs, Cerebrates, humans, one simple goal | Still finding out |

The `dumb-drones` numbers come from hives with learning switched off, on islands they had never
seen. The rules have changed too much since then to compare them with this branch.

## Test it yourself

```
uv run evaluate.py saves/latest.pt saves/xl/latest.pt
```

This runs each save for a year on the same ten new islands with learning off, and prints one line
of JSON per save. It doesn't change your saves. Use `--ticks 1000 --islands 101 102` for a
shorter run. Hives vary a lot from seed to seed, so train several before trusting a difference.

Add `--workers 4` to share the islands between four processes. One process keeps little more than one
CPU core busy, so this is about three times faster. `overmind.parallel.record_shards` does the same for
offline training data, and `evaluate.evaluate_many` for a whole list of evaluations. Scripts that call
them need an `if __name__ == "__main__":` guard.

Run the tests with `uv run pytest`. They take several minutes the first time. Most of the
numbers worth tuning are at the top of `world.py` and `brain.py`.

## Known limits

- Populations still boom and crash, even in long runs.
- There is no solid comparison yet between the current Overmind and a muted one.
- Drones have no memory of their own, only pheromones and the Overmind's calls.
- Nothing protects the hive from forgetting old skills.
- Saves from before version 13 can't be continued here. The launcher keeps them and tells you
  which commit to check out.

---

A free, non-commercial fan project made for fun. Not affiliated with or endorsed by Blizzard
Entertainment. StarCraft and related names belong to their owners.
