"""Play full games from the normal start with a trained policy and save replays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import NUM_SCALARS, PLAY_H, W, SpoutVec, START_NORMAL
from .model import Agent, FrameStack


@torch.no_grad()
def run_episodes(agent: Agent, seeds: list[int], device, frameskip: int = 4,
                 max_frames: int = 50 * 60 * 10, greedy: bool = False, sample_seed: int = 0):
    """Play one normal-start game per seed. Returns a list of dicts with the
    score, height and the action list (enough to replay the game exactly)."""
    n = len(seeds)
    env = SpoutVec(n, frameskip=frameskip, max_frames=max_frames, p_drill=0.0, p_random=0.0)
    for i, s in enumerate(seeds):
        env.start(i, s, START_NORMAL)
    stack = FrameStack(n, agent.stack, device)
    obs = stack.reset(torch.from_numpy(env.obs).to(device))
    sc = torch.from_numpy(env.scalars).to(device)
    gen = torch.Generator(device=device).manual_seed(sample_seed)

    alive = np.ones(n, bool)
    actions = [[] for _ in range(n)]
    results = [None] * n
    while alive.any():
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = agent(obs, sc)
        if greedy:
            a = logits.argmax(-1)
        else:
            a = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1)
        a_np = a.cpu().numpy().astype(np.int32)
        for i in np.nonzero(alive)[0]:
            actions[i].append(int(a_np[i]))
        _, _, _, dones, info = env.step(a_np)
        for i in np.nonzero(alive & (dones == 1))[0]:
            alive[i] = False
            results[i] = dict(seed=int(seeds[i]), mode=START_NORMAL, frameskip=frameskip,
                              score=int(info[i, 2]), height=int(info[i, 1]),
                              barriers=int(info[i, 6]), frames=int(info[i, 3]),
                              timed_out=bool(info[i, 7] == 1),
                              actions="".join(map(str, actions[i])))
        d = torch.from_numpy(dones.astype(bool)).to(device)
        obs = stack.push(torch.from_numpy(env.obs).to(device), d)
        sc = torch.from_numpy(env.scalars).to(device)
    env.close()
    return results


@torch.no_grad()
def run_episodes_fast(agent: Agent, seeds: list[int], device, frameskip: int = 4,
                       max_frames: int = 50 * 60 * 10, greedy: bool = False,
                       sample_seed: int = 0, threads: int = 4,
                       compile_policy: bool = False):
    """Same results as run_episodes, but with pinned host buffers, static GPU
    buffers and an in-place frame stack. About 2x faster on a laptop GPU.

    Dead games are left in the batch; their stack contents are irrelevant.
    Because batch rows are independent, this does not change the alive games."""
    if device.type != "cuda":
        return run_episodes(agent, seeds, device, frameskip=frameskip,
                            max_frames=max_frames, greedy=greedy,
                            sample_seed=sample_seed)

    n = len(seeds)
    stack_n = agent.stack
    if stack_n < 1:
        raise ValueError("agent.stack must be at least 1")

    # Pinned host buffers: the C engine writes directly into these.
    obs_pin = torch.empty((n, PLAY_H, W), dtype=torch.uint8, pin_memory=True)
    sc_pin = torch.empty((n, NUM_SCALARS), dtype=torch.float32, pin_memory=True)
    rew_pin = torch.empty(n, dtype=torch.float32, pin_memory=True)
    done_pin = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    act_pin = torch.empty(n, dtype=torch.int32, pin_memory=True)
    env = SpoutVec(n, frameskip=frameskip, max_frames=max_frames, p_drill=0.0,
                   p_random=0.0, threads=threads,
                   buffers=dict(obs=obs_pin.numpy(), scalars=sc_pin.numpy(),
                                rewards=rew_pin.numpy(), dones=done_pin.numpy()))
    for i, s in enumerate(seeds):
        env.start(i, s, START_NORMAL)

    obs_pin_t = torch.from_numpy(env.obs)
    sc_pin_t = torch.from_numpy(env.scalars)

    # Static GPU buffers.
    obs_gpu = torch.empty((n, stack_n, PLAY_H, W), dtype=torch.uint8, device=device)
    obs_new = torch.empty((n, PLAY_H, W), dtype=torch.uint8, device=device)
    shift = (torch.empty((n, stack_n - 1, PLAY_H, W), dtype=torch.uint8, device=device)
             if stack_n > 1 else None)
    sc_gpu = torch.empty((n, NUM_SCALARS), dtype=torch.float32, device=device)
    act_event = torch.cuda.Event()

    obs_new.copy_(obs_pin_t, non_blocking=True)
    obs_gpu.copy_(obs_new.unsqueeze(1).expand(-1, stack_n, -1, -1), non_blocking=True)
    sc_gpu.copy_(sc_pin_t, non_blocking=True)

    policy = torch.compile(agent, mode="reduce-overhead") if compile_policy else agent
    gen = torch.Generator(device=device).manual_seed(sample_seed)
    alive = np.ones(n, bool)
    actions = [[] for _ in range(n)]
    results = [None] * n

    while alive.any():
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=True):
            logits, _ = policy(obs_gpu, sc_gpu)
        if greedy:
            a = logits.argmax(-1)
        else:
            a = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1)
        act_pin.copy_(a, non_blocking=True)
        act_event.record()
        act_event.synchronize()
        a_np = act_pin.numpy()

        for i in np.nonzero(alive)[0]:
            actions[i].append(int(a_np[i]))
        _, _, _, dones, info = env.step(a_np)
        for i in np.nonzero(dones == 1)[0]:
            if not alive[i]:
                continue
            alive[i] = False
            results[i] = dict(seed=int(seeds[i]), mode=START_NORMAL, frameskip=frameskip,
                              score=int(info[i, 2]), height=int(info[i, 1]),
                              barriers=int(info[i, 6]), frames=int(info[i, 3]),
                              timed_out=bool(info[i, 7] == 1),
                              actions="".join(map(str, actions[i])))
        if not alive.any():
            break

        # Advance the frame stack in place. Dead rows do not need resetting.
        obs_new.copy_(obs_pin_t, non_blocking=True)
        if shift is not None:
            shift.copy_(obs_gpu[:, 1:], non_blocking=True)
            obs_gpu[:, :-1].copy_(shift, non_blocking=True)
        obs_gpu[:, -1].copy_(obs_new, non_blocking=True)
        sc_gpu.copy_(sc_pin_t, non_blocking=True)

    env.close()
    return results


def load_agent(path: str | Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    agent = Agent(stack=ck["args"]["stack"]).to(device)
    agent.load_state_dict(ck["model"])
    agent.eval()
    return agent, ck


def save_replay(result: dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--save-best", default=None, help="write the best game's replay here")
    p.add_argument("--fast", action="store_true",
                   help="use pinned buffers and a static frame stack; same results, ~2x faster")
    p.add_argument("--compile-policy", action="store_true",
                   help="torch.compile the policy on the fast path; faster but changes trajectories")
    p.add_argument("--max-frames", type=int, default=50 * 60 * 10,
                   help="episode frame cap; 0 means uncapped")
    p.add_argument("--threads", type=int, default=4, help="env stepping threads on the fast path")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent, ck = load_agent(args.checkpoint, device)
    seeds = list(range(args.seed, args.seed + args.episodes))
    if args.fast:
        res = run_episodes_fast(agent, seeds, device,
                                frameskip=ck["env_cfg"]["frameskip"], greedy=args.greedy,
                                max_frames=args.max_frames, threads=args.threads,
                                compile_policy=args.compile_policy)
    else:
        res = run_episodes(agent, seeds, device,
                           frameskip=ck["env_cfg"]["frameskip"], greedy=args.greedy,
                           max_frames=args.max_frames)
    scores = np.array([r["score"] for r in res])
    heights = np.array([r["height"] for r in res])
    print(f"{len(res)} games: score mean {scores.mean():.0f} median {np.median(scores):.0f} "
          f"max {scores.max()} | height mean {heights.mean():.0f} max {heights.max()} | "
          f"barriers mean {np.mean([r['barriers'] for r in res]):.2f}")
    if args.save_best:
        best = max(res, key=lambda r: r["score"])
        save_replay(best, args.save_best)
        print(f"best game (score {best['score']}) saved to {args.save_best}")


if __name__ == "__main__":
    main()
