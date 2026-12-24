# Overmind

A hive mind that lives, learns and starves in a 2D sandbox. One brain, many bodies, no
episodes: it starts with random weights and rewrites them while the world keeps running.

## Run it

Double-click `run.bat`, or:

```
uv run main.py                     continue the saved world, or begin a new one
uv run main.py --new --seed 7      begin a new world (the old save is kept as a backup)
uv run main.py --brain FILE        drop an old brain snapshot into the current world
uv run main.py --headless 20000    live 20,000 ticks without a window, then save
```

The first start after changing `world.py` recompiles the rules, which takes up to a minute.
The world saves every 5 minutes and when you close the window. A brain snapshot is kept
every 50,000 ticks. Everything lands in `saves/`.
On the first launch with an original two-layer save, the launcher keeps a copy
as `before_migration_*.pt`. It transfers the trained weights, remembered map
and Adam optimizer history. The new outputs start at zero.

## Give the Overmind a challenge

Press **C** or use the sidebar to switch environments in the same world. Your
choice is saved with the world. Weather ramps up from tick 600 to tick 1,600.
Mature saves start with the full effect.

| Mode | What changes |
|---|---|
| Classic | Original seasons, food growth and predators. |
| Migration (default) | A teal rain belt moves east and west. Food grows faster beneath it and withers on dry land. |
| Tempest | An amber storm crosses the rain belt every 800 ticks. It damages crops and costs a drone up to twice its normal upkeep in extra energy each tick. |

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
3. Pause, find an island and place several **Spores** on open ground. These drones
   share the current brain. Give them food, introduce a stalker, then press N to
   watch the encounter one tick at a time.
4. Draw a red, green or blue trail near the island colony. These are the same
   signals the drones can leave. Each channel has whatever meaning the hive has
   learned so far. A trail may have no effect.

Lines mark hits and energy transfers. Rings mark births, hatches and other
interactions. Crosses mark deaths. Creature numbers are reusable population slots.
The camera stops following a creature when it dies.

| Control | |
|---|---|
| Space, `,` `.`, N | pause, slower / faster, step one tick and pause |
| 1-9 | look, food, wall, water, erase, grazer, stalker, smite, spore |
| `[` `]` | shrink or grow the current brush |
| Trail R, G, B | paint pheromones with the sidebar buttons |
| Tab | terrain, pheromone trails, Overmind mood, remembered terrain and food, impact |
| C, I | cycle challenges, toggle the action comparison |
| D, L, O | toggle drought, learning, the Overmind |
| Wheel, right-drag | zoom over the map, scroll over the sidebar, pan with right-drag |
| Esc, F5 | exit replay or return to the full map, save the live world |
| Hover | what a drone wants to do right now, or a critter's evolved traits |

The **Memory** overlay dims older observations. Creature sprites still show live
positions. Brain entropy measures the spread of action or signal probabilities.
It cannot tell you whether the drones use pheromones to communicate.

## How it works

**World** (`overmind/world.py`, CPU, numba). A 128x128 map with regrowing food, seasons and
three pheromone channels. Drones can eat, move, attack, or share energy, and may leave a
pheromone. They split in two when well fed. A spore bank keeps the hive from going extinct.

**Critters** follow hand-written rules, but speed, sight and boldness mutate at birth.
Grazers eat the hive's plants and flee. Stalkers arrive once the hive has held 150 drones for
1,500 ticks; they hunt loners and back away from groups. Drones see size, speed and motion,
never a label saying "enemy".

**Drones** (`overmind/brain.py`, GPU). One small network shared by every unit. It sees an
11x11 window plus its own energy, health, the season, the hive's size and the way home.

**Overmind** (same file). Every 8 ticks it processes 256 regions of the shared
map. The original two 64-wide transformer layers supply a three-number mood
that scales and shifts each drone's hidden activations (FiLM). Four additional
128-wide layers with eight attention heads each receive the original features,
coordinates, remembered map and weather within current drone vision.
They learn regional preferences for all seven actions and how strongly each
region should attract or repel drones elsewhere. Distant regions have less pull.
Messages blend between neighboring regions. Press O to mute both mechanisms.

**Learning.** Continuous PPO collects 64 ticks of experience and spreads the
updates over the next 64 ticks. It reinforces choices that turned out better
than the value network expected, including their later consequences. Both the
drone policy and the Overmind learn from the same outcomes.

- Eating earns the actual energy gained. A full plant bite earns 0.06 and a
  full meat bite earns 0.12.
- A parent earns 0.5 when it splits. Starvation or predation costs 1. A manual
  smite ends the drone's experience without the death penalty.
- If other drones that acted are in the surrounding 11×11 square, the final
  reward is 60% personal and 40% their average. Alone, it is entirely personal.
- There is no direct reward for following the rain, hunting, sharing or sending
  signals. Movement, attacks and signals consume energy. An entropy bonus
  encourages exploration, and every 25 rounds the weights drift 0.2% toward
  a fresh random network.

## Known limits

- Drones have no memory of their own, only pheromones and the Overmind.
- There is no protection against forgetting old skills yet.

## Ideas for later

- Den beasts guarding rich food, and a blight that spreads through crowds
- Stalkers that follow pheromone trails
- Curiosity, once the hive gets too comfortable

Tunable numbers sit at the top of `world.py` and `brain.py`. Tests: `uv run pytest`.
