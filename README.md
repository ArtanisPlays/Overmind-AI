# Overmind

A hive mind that lives, learns and starves in a 2D sandbox. One brain, many bodies, no
episodes: it starts with random weights and rewrites them while the world keeps running.

Workers carry food home. The Overmind turns it into eggs, and decides when to lay, what
hatches and where. Stalkers raid the nest, guardians hold the richest food, and outposts
let the hive reach further.

## Run it

Double-click `run.bat`, or:

```
uv run main.py                     continue the saved world, or begin a new one
uv run main.py --new --seed 7      begin a new world (the old save is kept as a backup)
uv run main.py --brain FILE        drop an old brain snapshot into the current world
uv run main.py --size xl           start or continue the biggest Overmind
uv run main.py --headless 20000    live 20,000 ticks without a window, then save
```

The first start after changing `world.py` recompiles the rules, which can take several minutes.
The world saves every 5 minutes and when you close the window. A brain snapshot is kept
every 50,000 ticks. Everything lands in `saves/`.
Version 14 loads v13 worlds and brain snapshots. The launcher keeps the first v13
live save as `before_v14.pt`. New inputs start with zero weights on transfer, so
continue with learning on to let the hive learn to use them.
A save from the older hive, whose drones split in two instead of hatching, can't be
continued. The launcher keeps it as `splitting_hive_*.pt` and starts a new world. To
revisit it, run `git checkout v1-splitting-hive` and rename that file to `latest.pt`.

## Try a bigger Overmind

Each size has its own live save, backups and snapshots. The drones, rules, attention
heads and number of thinking passes stay the same. New XL hives use a smaller
Overmind learning rate of `0.00015`. Standard and large use `0.0003`. The drone
learning rate stays at `0.001` for all three sizes.

| `--size` | Transformer width | Regional memory | Live save |
|---|---:|---:|---|
| `standard` (default) | 256 | 128 | `saves/latest.pt` |
| `large` | 384 | 192 | `saves/large/latest.pt` |
| `xl` | 512 | 256 | `saves/xl/latest.pt` |

Use `uv run main.py --size xl --new --seed 501 --headless 30000` to train a fresh XL
hive for 30,000 ticks. Run `uv run main.py --size xl` afterward to watch it continue.
The launcher infers the size of a file given to `--brain`. A full checkpoint restores
its saved worlds and optimizer settings, including the original learning rate.
A brain-only snapshot keeps the current worlds and starts fresh optimizers at
the rates above.

### Compare checkpoints

```
uv run evaluate.py saves/latest.pt saves/xl/latest.pt
```

Each checkpoint plays one year on the same ten new migration islands, with learning
and sparring disabled. Normal emergency eggs remain available. The evaluator loads
learned weights, including the Seer when available, and starts with fresh memory.
It prints one JSON record per checkpoint without changing any saves. Use
`--ticks 1000 --islands 101 102 --seed 7` for a shorter run. The seed controls
action sampling. Island numbers control the maps and world simulation.

Compare population alongside emergency eggs (`spores`), purchased eggs, deaths
and kills. The `gathered` and `meat` amounts count cargo picked up, including loads
lost on the way home. `deliveries` counts drop-offs and `delivered` measures the
food accepted by the pantry. Each entry in `squads` records drone-ticks alive,
how many came from purchased eggs, and deaths by cause. Compare hunted or starved
per 1,000 drone-ticks to account for squad size. `egg_trait_std` measures variation
among purchased eggs independently of emergency births. Mean traits are weighted by
eggs actually laid and follow Bite, Shell, Haul, Sight order. `egg_spend` counts
food withdrawn when laying, excluding later upkeep. `below_worker_cost` is the
fraction of thoughts when stores were too low to offer even a worker egg at
home under the initial affordability check. Try multiple training seeds before
attributing a difference to size.

To test how strongly a policy depends on previously explored terrain, run the
same evaluation again with `--reveal-at-start`. This control gives the hive a
single map preview before its first thought. Visibility then works as usual.
Use the ordinary run to judge performance on unfamiliar islands.

`regional_saturation_96` and `regional_saturation_final` measure the fraction of
regional memory values with absolute value above 0.95 after 96 ticks and at the
end of the run. They include unseen regions and exclude the whole-hive token.
`candidate_spectral_radius` is the largest absolute eigenvalue of the GRU's
candidate recurrent matrix. The gates also affect how memory evolves, so
interpret this number alongside saturation and behavior.

## Give the Overmind a challenge

Press **C** or use the sidebar to switch environments in the same world. Your
choice is saved with the world. Weather ramps up from tick 600 to tick 1,600.
Mature saves start with the full effect.

| Mode | What changes |
|---|---|
| Classic | Seasons only. No rain, so no guardians either. |
| Migration (default) | Six teal rain clouds appear at random, drift and fade. Food blooms beneath them and withers on dry land. No clock predicts where. |
| Tempest | An amber storm also sweeps the map every 800 ticks. It damages crops and costs a drone up to twice its normal upkeep in extra energy each tick. |

Changing modes affects future growth and energy costs. Earlier losses remain.
The drought switch still works in every mode.

Press **I** to see how the Overmind affects actions. The viewer evaluates each
drone twice with identical local observations and weights, once with the current
regional message and once with a zero message. It never rolls a second action.
Gold rings mark a change in the highest-probability action. Mint rings mark
shifts that kept the same top action. A pointer appears when a movement action gained
the most probability. Follow a drone to see the numbers. The mean shift is the
average total variation distance between the two action distributions. This
measures influence on the next decision. A survival benefit needs separate testing.

## Try it with a living hive

1. Choose **Look**, click a drone and switch to **Slow**. The square shows its
   11×11 field of view. Compare its last action with the probabilities for the next
   one. Click the minimap to move elsewhere, or press Esc to see the whole world.
2. Open a **Highlight** to see up to 18 ticks leading into an event. The gold line
   traces the subject. The live world and training wait until the replay finishes.
   Click or press Esc to return early. The four highlights live in memory only.
3. Pause and place several **Spores** on open ground. These are grown workers that
   share the current brain. Give them food, introduce a stalker, then press N to
   watch the encounter one tick at a time.
4. Open the **Brood** overlay. It shows where the Overmind would lay right now: purple
   for workers, pink for fighters, mint for outposts. The sidebar shows its last clutch
   and the average payback of each kind of egg.
5. Draw a red, green or blue trail near some drones. These are the same
   signals the drones can leave. Each channel has whatever meaning the hive has
   learned so far. A trail may have no effect.

Lines mark hits. Rings mark hatchings, new outposts and other interactions. Crosses mark deaths. Creature numbers are reusable population slots.
The camera stops following a creature when it dies.

| Control | |
|---|---|
| Space, `,` `.`, N | pause, slower / faster, step one tick and pause |
| 1-9 | look, food, wall, water, erase, grazer, stalker, smite, spore |
| `[` `]` | shrink or grow the current brush |
| Trail R, G, B | paint pheromones with the sidebar buttons |
| Tab | terrain, pheromone trails, the Overmind's calls, remembered terrain and food, impact, brood |
| C, I, K | cycle challenges, toggle the action comparison, show the next strain's calls |
| D, L, O | toggle drought, learning, the Overmind |
| Wheel, right-drag | zoom over the map, scroll over the sidebar, pan with right-drag |
| Esc, F5 | exit replay or return to the full map, save the live world |
| Hover | what a drone wants to do right now, or a critter's evolved traits |

The **Memory** overlay dims older observations. Creature sprites still show live
positions. Brain entropy measures the spread of action or signal probabilities.
It cannot tell you whether the drones use pheromones to communicate.

## How it works

**World** (`overmind/world.py`, CPU, numba). A 256x256 map with regrowing food, seasons,
wandering rain and three pheromone channels. The Overmind settles anywhere fertile with room
around it, so no two hives can use the same directions home.

**The nest.** Workers eat plants to stay alive and gather food as cargo. It drops off by
itself within 2 tiles of the Overmind or an outpost. Ordinary snacks leave 1.5 food
for eggs. Choosing WAIT protects up to 4 until the next thought. Drones below 20%
energy can eat down to 0.5 to survive. These limits apply to snacks only.

| Egg | Cost | Hatches in | What it does |
|---|---|---|---|
| Worker | 0.70 plus traits | 150 ticks | Eats plants, hauls food and meat, weak bite |
| Fighter | 0.95 plus traits | 200 ticks | Hunts for meat or eats from the store |
| Outpost | 2.0, then 6.0 as it grows | 300 ticks | A second drop-off that also sees. Costs food to maintain, and withers unpaid |

An egg 55 tiles from the nearest nest costs double. Eggs crowded together hatch slower.
Outposts unlock when the hive reaches 75 drones. If the hive
falls below 64 drones and eggs, the spore bank adds free emergency eggs near the Overmind.

**Lifespans.** Each worker or fighter gets a natural lifespan of 3,200–4,800 ticks
at birth, centered on one year. Migration gives each v13 survivor a grace period
of 300–1,000 ticks if its new limit would be sooner. Inspect a drone for age, limit and remaining ticks. The brood
panel counts drones in their final 300 ticks. The Overmind and Seer see upcoming
losses, deaths by cause since the last thought, and incubating replacements by caste and squad.
Cerebrates see local age,
remaining life and squad warnings inside their aura. The maps also carry visible
egg progress, nest health and recent deposits. No rule forces replacements.

**Critters** follow hand-written rules, but the speed, sight and boldness of grazers and
stalkers mutate at birth.

- **Grazers** eat the hive's plants and flee.
- **Behemoths** live in three herds that move on every season. They ignore drones until hurt,
  then kick hard: a lone drone usually dies, while two fighters or four workers bring one down.
  One is worth 18 food, and workers have to haul it home. Calves are easy prey for a single
  worker, worth little, and the herd's only future. A herd only grows back if at least
  two are spared. Wiped out, it takes most of a year to return.
- **Stalkers** arrive once the hive can feed itself. They pick off loners, eggs and
  outposts, and back away from groups. A fighter counts as two.
- **Guardians** settle on the two richest blooms once the hive has killed 10 stalkers. One
  beats a lone fighter and loses to a pack.

Drones see size, speed and motion, never a label saying "enemy".

**Drones** (`overmind/brain.py`). About a thousand parameters of reflexes, shared by every
unit, with separate instincts for workers and fighters. A drone feels its own body, the tile
it stands on, the four around it, how pheromone trails rise and fall, and a nest within 12
tiles. It doesn't know the season, the size of the hive, what is stored or, far from a nest,
the way home. It is only offered actions that could do something: no attacking thin air, no
eating bare ground.

While the hive learns, a separate **teacher** judges how each drone's life is going. It knows
all those things, but they never reach the drone.

The version with big, well-informed drones is kept under the git tag `v2-smart-drones`.

**Overmind** (same file). Every 8 ticks it looks at a 16x16 grid of regions. It only knows
what drones and nests have seen, and old sightings go stale. Each region carries its own
recurrent memory (a GRU) from one thought to the next, so the Overmind can notice change
and remember what it was thinking. A looped transformer then lets the regions compare notes:
two layers, applied four times over, so it thinks longer without more weights to train. Each
pass starts from an attention-weighted mix of the input and all earlier passes
([Attention Residuals](https://arxiv.org/abs/2603.15031)), which keeps the loop steady.
Regions know each other only by where they lie from one another, never by a fixed address:
each thought picks its own mix of 32 learned ways to look around, a small take on Leela Chess
Zero's [smolgen](https://lczero.org/blog/2024/02/transformer-progress/). So what it learns
around one home holds for any other.

Season, stores and forecasts belong to one extra "whole hive" token. Anything all regions
have in common moves there too, so it can't drown out what makes each region different.

It does two things with the result:

- **It speaks.** Each region gets a three-number mood that bends the drones' reflexes (FiLM)
  and five calls, one for loaded workers, one for the empty workers and one for the
  fighters of each strain. A call is a pull toward regions the Overmind finds attractive for
  those drones. The calls start silent. The **Calls** overlay draws them as arrows. Press K to
  see one strain at a time.
- **It lays.** It picks wait, worker, fighter or outpost and a region it can see and afford.
  Drone clutches also get one of two squads per caste and four continuous traits.
  Squads share reflexes and hear separate calls while empty or fighting,
  so drones standing side by side can be sent different ways. What a strain is for is up to the
  Overmind. With a well-filled store it can go a season without laying, no longer. Press O to mute the Overmind: eggs are then laid by instinct, workers at home.

**The Seer** (same file, CPU). A tiny network that only forecasts the average number of
drones over the next season and the next year, and keeps restudying the last three years of
every world. Its forecasts, and how wrong they turned out, are part of the Overmind's next
thought. The **dread** meter shows how far below today it expects the season to be, and
the dim line in the graph is its season forecast.

**Dream worlds.** One colony is too little experience to learn all this from. The same brain
also lives in 7 hidden worlds on other maps, and learns from all 8 at once. Three of them
are sparring grounds with early predators and free fighters. You only ever see the real one. Set `DREAMS` in `brain.py` to change it.

**Learning.** Continuous PPO turns 64 ticks of experience into a few gradient steps, spread
over the next 64 ticks. Drones learn from what they feel:

- Energy eaten, food picked up (0.3 per unit) and food delivered (1.5 per unit)
- Each step homeward with cargo. A step away costs the same, so pacing earns nothing
- A young hive gets extra praise for both of those. It fades between ticks 10,000 and 30,000
- Damage to anything wild
- A small nudge for a fighter when a hungry stalker is turned away only because of it
- Starvation and combat deaths cost 1. Old age and manual smites end a life without that penalty
- 40% of each reward is the average of nearby drones

The Overmind learns with an optimizer of its own. To find its voice, it varies every message a
little at random. If the drones who heard a variation did better than they expected, it says
more of that.

Drone eggs are judged separately. After 800 ticks, or as soon as nothing of it is left alive,
every clutch is compared with what it cost: food its drones delivered, damage they did to
predators, stalkers they turned away, and how long they lived. Eaten eggs and starved
drones cost a little extra, so laying into a famine is a bad deal. An outpost gets
up to 1,200 active ticks to earn a quarter of accepted deposits plus the distance
discount on nearby drone eggs, capped at the price paid per egg. Its costs include
incubation and upkeep. Death or 2,000 ticks from laying closes the evaluation early.

A wait is worth what its savings later earned: the payback of the next clutch, minus 20% for
every season of delay. So saving up is right exactly when laying later beats laying now.

A clutch can pay for itself and still strip the map for everyone. So when and what to lay is
also graded, with a quarter of the weight, by whether the hive then fared better or worse than
forecast. Each of these lessons relives the 32 thoughts that led up to the choice, which
teaches the Overmind's memory what is worth keeping.

## Known limits

- Drones have no memory of their own, only pheromones and the Overmind's calls.
- There is no protection against forgetting old skills yet.

## Ideas for later

- A blight that spreads through crowds
- Stalkers that follow pheromone trails
- An apex beast that marches on the Overmind

Tunable numbers sit at the top of `world.py` and `brain.py`. Tests: `uv run pytest`.
