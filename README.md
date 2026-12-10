# spout_pro

A reinforcement-learning agent for **Spout**, a tiny cave-flying game. It learns
from the same screen a human sees, and after about a billion steps of practice it
blasts through barrier after barrier.

<p align="center"><img src="assets/barrier_break.gif" width="480" alt="The agent flips over, sprays the barrier with exhaust, and flies through the gap"></p>

## The game

You fly a little ship up an endless cave. Left and right rotate it; thrust pushes
it and sprays exhaust grains out the back. The grains bounce around and chip away
at the rock, so the exhaust doubles as a weapon. Every 128 pixels of height a solid
barrier spans the whole cave, and the only way through is to blast a hole in it.
Since the exhaust goes out the back, that means turning the nozzle *up*, which
pushes you *down*: flip, spray while falling, flip back, and fly through before
gravity wins.

You start with 60 seconds. Each barrier adds 60 more (up to 99) and a bonus of 10
points per second left. Higher up, the open pockets shrink and the cave turns into
near-solid rock you have to dig through.

## Results

One run of about 1 billion steps, trained on **NERSC Perlmutter** and an H100:
the first 436M steps on a single Perlmutter A100 (~1.5 A100-hours), then the
remaining 564M on an H100 (~1.2 H100-hours). Scores are from games with fresh
random caves the agent never trained on.

Evaluation mode matters here: **sampled** means actions are drawn from the
policy, **greedy** means argmax. Unless stated otherwise, the 1B-step results
below are sampled; the fine-tune and long-run tables are greedy.

| | |
|---|---|
| Average score, 64 games (10-minute cap) | **4,900** (median 4,332) |
| Barriers broken per game | **6.2** on average, up to 15 |
| Best game with no time cap | **14,451 points, 21 barriers, height 2,751, 15 minutes** |

The time limit is no longer what ends its games: every one of the uncapped games
ended in a crash, never with the clock running out.

<p align="center"><img src="assets/dense_cave.gif" width="480" alt="At height 2,570 the agent tunnels up through nearly solid rock"></p>
<p align="center"><sub>Height 2,570, score 13,851: tunneling through the dense upper cave</sub></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/learning_curve_dark.png">
  <img src="assets/learning_curve_light.png" alt="Average test score and barriers per game rise steadily over 1 billion training steps, from about 270 and 0.4 to about 5,500 and 7">
</picture>

### Fine-tuning

The 970M-step checkpoint is a strong starting point. Continuing it for another
200M steps changes the tail a lot, even though the per-minute score is already
close to the cave's limit. All four continued at `lr 1e-4` with 90,000-frame
training episodes and the rock-hit shaping off. These are 32-game, 10-minute-cap
**sampled** evaluations recorded during training (compiled policy); absolute
numbers shift with device and compilation, but the ranking is stable.

| Run | Change from the 970M checkpoint | Mean | Median | Barriers |
|---|---|---:|---:|---:|
| base, 970M | — | 6,438 | 6,478 | 8.19 |
| `ft_control` | same rewards, 200M more steps | 4,375 | 3,626 | 5.34 |
| `ft_bonus3` | time bonus ×3 | 5,730 | 5,222 | 7.25 |
| **`ft_careful`** | **γ 0.998, death −15** | **7,459** | **9,640** | **10.22** |
| `ft_both` | γ 0.998, death −15, bonus ×3 | 6,982 | 7,942 | 9.34 |

The plain control fine-tune actually regressed. The winning change was a longer
horizon and a larger death penalty (`ft_careful`), which made the agent much
more reliable; at a fixed 10-minute cap it scores more because it survives
longer, not because it digs faster. The time-bonus change alone did not help.

### Greedy evaluation and long games

The default evaluation samples actions from the policy. Greedy evaluation
(argmax) is safer in this game because a single sampled mistake can end a run.
On the same RTX 4060, checkpoint and 32 seeds, with the same 10-minute cap:

| Evaluation | Mean | Median | Max | Barriers | Hit 10-min cap |
|---|---:|---:|---:|---:|---:|
| sampled | 6,536 | 7,810 | 10,906 | 8.91 | 12/32 |
| greedy | 7,904 | 10,809 | 12,005 | 10.66 | 20/32 |

Greedy raises the number of games that survive the full 10 minutes from 12/32
to 20/32. That advantage compounds over longer caps: on the same local setup
with a 150-minute cap, 12/32 games pass 100k (mean 56,272, median 45,132, max
119,088). With a 10-hour cap on Perlmutter A100s, the tail gets much longer:

| Cap | Mean | Median | 90th pct | Max | Still alive at cap |
|---|---:|---:|---:|---:|---:|
| 5 hours | 65,332 | 19,866 | 217,872 | 234,550 | 3/32 |
| 10 hours | 78,212 | 19,866 | 217,872 | **460,828** | 1/32 |

The median and 90th percentile are unchanged between 5 and 10 hours: they are
set by games that crash early. The longer cap only extends the tail.

The best game so far: **460,828 points, 731 barriers, height 93,648, 10 hours**,
and it was still alive when the cap stopped it. The full replay is attached to
the [v0.2.0 release](https://github.com/Magnetesim/spout_pro/releases/tag/v0.2.0)
as `best_10h.json`.

<p align="center"><img src="assets/ultradeep_cave.gif" width="480" alt="At height 93,648 the agent tunnels through nearly solid rock after ten hours"></p>
<p align="center"><sub>Height 93,648 (the HUD shows the last four digits), score 460,828: ten hours in, still digging</sub></p>

### What the long game looks like

After about five minutes the cave reaches its asymptotic density: around 63% of
the play area is solid rock, up from 24% at ten seconds, and it stays there for
the rest of the run. Barriers arrive roughly every 51 seconds; each one adds 60
seconds, so the clock stays pinned near 99 seconds. Score grows almost linearly
at about 770 points/minute. The clock never ends these games; a collision does.
The 10-hour game broke 731 barriers.

### Reproducibility

A replay is exactly reproducible from its seed and action list. Policy rollouts
are not bit-identical across GPU, batch size or compilation: the 10-hour A100
run and the local fast+compiled run both reached ~460k, but by different
trajectories. Quote the evaluation mode (sampled or greedy), cap, device and
batch size when comparing scores.

## Quick start

Needs Linux, a C compiler with OpenMP (gcc), and [uv](https://docs.astral.sh/uv/).
An NVIDIA GPU is strongly recommended for training; watching the trained agent
works on any machine.

```bash
git clone --recurse-submodules https://github.com/Magnetesim/spout_pro.git
cd spout_pro
uv sync

# Play it yourself (arrows rotate, space thrusts, q quits)
uv run python -m spout_rl.play human

# Download the fine-tuned agent and watch it play. The original 1B-step
# checkpoint is still available in the v0.1.0 release.
mkdir -p models
curl -L -o models/spout-agent-ft.pt \
  https://github.com/Magnetesim/spout_pro/releases/download/v0.2.0/spout-agent-ft.pt
uv run python -m spout_rl.play watch models/spout-agent-ft.pt

# Score it on 64 fresh games. Greedy eval is much stronger than the default
# sampled eval; --fast gives the same results about 2x faster.
uv run python -m spout_rl.evaluate models/spout-agent-ft.pt --episodes 64 \
  --greedy --fast --save-best best.json
uv run python -m spout_rl.play replay best.json --video best.mp4

# Long game: 1,800,000 frames = 10 hours. --fast is exact; add --compile-policy
# for ~3.4x speed, at the cost of different trajectories.
uv run python -m spout_rl.evaluate models/spout-agent-ft.pt --episodes 32 \
  --greedy --fast --max-frames 1800000
```

`--fast` leaves the results unchanged and is about 2x faster. Add
`--compile-policy` for about 3.4x, at the cost of different trajectories.
`--max-frames 0` removes the episode cap entirely.

The C engine builds itself the first time it's imported.

## Training

```bash
# Laptop-sized defaults: 256 games in parallel
uv run python -m spout_rl.train --run-name mine

# Big GPU (A100/H100): 1024 games, as used for the results above
uv run python -m spout_rl.train --run-name big --num-envs 1024 --minibatches 32 \
  --env-threads 16 --total-steps 1000000000

uv run tensorboard --logdir runs
```

Each run writes to `runs/<name>/`: `latest.pt` (every few minutes), `best.pt`
(best average test score), TensorBoard logs, and a replay of the best game from
each round of test games, which `play replay` can show or turn into a video.

- **Resume** an interrupted run with `--resume runs/<name>/latest.pt`. A
  SIGTERM (Ctrl-C, or a cluster time limit) finishes the current update, saves
  and exits cleanly. Checkpoints are written atomically.
- **Fine-tune** with different settings using `--init-from <checkpoint>`, which
  loads only the network weights and starts a fresh learning-rate schedule. The
  winning long-game run continued the 970M checkpoint for 200M steps with
  `--gamma 0.998 --env-r-death -15 --env-r-hit-above 0 --lr 1e-4 --env-max-frames 90000`.
- **Every reward and practice setting is a flag** (`--env-r-death`,
  `--env-p-drill`, ...). See `--help`.

Rough training speed (agent steps per second):

| GPU | Games | Steps/s |
|---|---|---|
| RTX 4060 laptop | 256 | ~12,500 |
| A100 (NERSC Perlmutter) | 1024 | ~84,000 |
| H100 | 1024 | ~130,000 |

## How it works

**A faithful, fast copy of the game.** `csrc/` is a line-by-line port of the
original `spout.c` game loop with no graphics: all game state lives in a struct,
each game has its own seeded random-number generator, and many games step in
parallel with OpenMP. `tests/fidelity/` compiles the *original* `spout.c` against a
fake SDL, feeds both versions the same random numbers and button presses, and
checks that the screen, the world buffer and the ship state are identical on every
frame. They are, across hundreds of games and every height. So the agent is
playing the real game, and every replay is exactly reproducible from a seed and a
list of moves.

```bash
make -C tests/fidelity          # no SDL needed
```

**What the agent sees.** Only what a player sees: the last four screens of the
128×78 play area exactly as the game draws them (white, gray and black; rock looks
the same whether it's fresh or one hit from breaking), plus the numbers a player
can read off the screen:
time left, height, and the ship's position, heading and speed. It gets no
peeking at cave above the screen and no access to the game's internals.

**What it can do.** Six actions: {no turn, left, right} × {coast, thrust}, each
held for 4 frames (12.5 decisions per second).

**Rewards.**

| Event | Reward |
|---|---|
| Each pixel climbed | +0.1 |
| Breaking through a barrier | +5 |
| The game's time bonus | +0.01 per point |
| Crashing or running out of time | −5 |
| Chipping rock just above the ship | small, fades to zero over the first half of training |

**Practice runs.** Breaking barriers is the hard skill, so not every game starts
at the bottom: 30% start with a barrier already on screen, and 20% start at a
random height anywhere up to 1,500, which includes the dense upper cave. The
cave in those starts is generated by the game's own code, so it looks exactly
like the real thing.

**Learning.** PPO with an Atari-style CNN. 1024 games × 128 steps per update,
minibatches of 4096, 3 epochs, discount 0.995. The games are split into two
halves so the CPU steps one half while the GPU picks moves for the other, and the
update runs in bfloat16 with `torch.compile`.

## What we'd try next

- **Reduce crashes further.** The clock is no longer the limit; a single missed
  pixel is. A finer action rate (`--env-frameskip 2`), a short lookahead safety
  filter, or a small clearance reward are the obvious next steps.
- **Raise the practice ceiling.** `--env-random-height-max` is still 1,500, but
  the agent now reaches height ~93,000. Starting practice games higher in the
  dense cave may improve the long-run tail.
- **Score faster.** Weighting the time bonus more could make the agent prefer
  open paths over digging, increasing the ~770 points/minute rate.

## Layout

```
csrc/            headless C engine + batched environment (builds libspout.so)
spout_rl/        Python: env wrapper, model, PPO trainer, evaluation, viewer
tests/fidelity/  original-vs-port frame comparison
spout/           the original game (git submodule)
```

## Credits

Spout was written by **Kuni** for the P/ECE handheld, ported to Windows/SDL, and
later cleaned up for Unix by **Nick White**. The `spout/` submodule is
[my fork](https://github.com/Magnetesim/spout) of Nick White's version, with 64-bit
fixes and tunable constants.

## License

MIT, see [LICENSE](LICENSE). The game engine in `csrc/` is a port of the original
MIT-licensed Spout code, and keeps its copyright lines.
