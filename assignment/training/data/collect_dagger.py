"""Teacher labels on the states the visuomotor policy reaches by itself (DAgger, Ross et al. 2011).

The released diffusion-forcing policy was trained only on the teacher's own episodes. When it makes a
mistake it reaches states the teacher never visited (for example the hand hovering above a three-box
tower) and has nothing to imitate there. Here the policy drives the simulator itself, exactly as in
evaluation (camera frame -> frozen encoder -> latent -> policy sample -> 5 control steps), and at
every block boundary the privileged-state teacher (bc/step-050000.pt) is asked what it would do in
that state. The pairs (camera latent, teacher block) are what the policy is finetuned on afterwards
(cluster/dagger_merge.py builds the training set, train_policy.py --init finetunes).

Who drives is decided per segment of --segment blocks: the teacher with probability --teacher-prob,
otherwise the policy (start noise --temperature, --execute blocks per plan; a policy with several context
frames gets its own frame history, as in evaluation). Every state is labelled by the teacher, whoever drives. --teacher-prob 1 reproduces the teacher (a check of this script),
--teacher-prob 0 is plain on-policy data.

Only training-split scenes are used (the 300 validation scenes are never seen). Output: shards
<out>/r<rank>-<n>.npz with, per recorded block,
  z         (N, 192) float16  encoder latent of the frame, not normalized (as in derived/latents-*)
  label     (N, 125) float32  the teacher's next block for that state, raw actions in [-1, 1]
  executed  (N, 125) float32  the block that was executed
  teacher   (N,) bool         the teacher was driving
  placed    (N,) int8         boxes stacked before the block
  priv      (N, 190) float32  the simulator state features the teacher saw (for diagnostics, e.g. how much of
                              the state can be read from the latent; never an input of the policy)
and per episode  start, length, scene_seed, max_placed, final_placed, driven (fraction driven by the teacher).

  python -m assignment.training.data.collect_dagger --policy checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt --teacher checkpoints/bc/step-050000.pt \
    --out dataset/dagger/round1 --episodes 1000 --workers 24 --temperature 0.75 --execute 2 --teacher-prob 0.3
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback


def worker(rank, conn, args, device, episodes):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1)
        from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
        from assignment.training.data.signals import scene_split
        from assignment.training.data.task import StackTaskEnv, TaskConfig
        from assignment.training.data.teacher import load_bc
        from assignment.training.training.jepa import amp_dtype, load_model
        from assignment.training.training.policy import load_policy
        from assignment.training.training.residual_ppo import SelectConfig, propose
        policy, info = load_policy(args.policy, device)
        encoder = load_model(args.world_model, device)[0]
        teacher = load_bc(args.teacher)[0]
        if teacher.chunk < STRIDE:
            raise ValueError('the teacher must give at least one block of actions per query')
        z_mean, z_std = (torch.tensor(info[k], device=device) for k in ('z_mean', 'z_std'))
        a_mean, a_std = (torch.tensor(info[k], dtype=torch.float32, device=device)
                         for k in ('action_mean', 'action_std'))
        cfg = SelectConfig(candidates=1, temperature=args.temperature, execute=args.execute)
        context = policy.cfg.context

        def sample_chunk(ctx, n_steps=10):
            """(1, C, latent) z-scored context -> (execute, block) z-scored: the sampler of planners/temp.py."""
            x = args.temperature*torch.randn(1, args.execute, policy.cfg.action_dim, device=device, generator=gen)
            for s in range(n_steps):
                t_now, t_next = 1-s/n_steps, 1-(s+1)/n_steps
                x = x+(t_next-t_now)*policy(ctx, x, torch.full((1, args.execute), t_now, device=device)).float()
            return x[0]
        gen = torch.Generator(device).manual_seed(args.seed*100003+rank*7919+1)
        rng = np.random.default_rng([args.seed, rank])
        task = TaskConfig(target_count=4, horizon=args.horizon, terminate_on_ground=False)
        env = StackTaskEnv(task, rank)
        keys = ('z', 'label', 'executed', 'teacher', 'placed', 'priv')
        rows, eps, shard = {k: [] for k in keys}, [], 0

        def flush():
            nonlocal rows, eps, shard
            if not eps:
                return
            start = np.cumsum([0]+[e['length'] for e in eps[:-1]])
            np.savez(args.out/f'r{rank:03d}-{shard:04d}.npz',
                     z=np.asarray(rows['z'], np.float16), label=np.asarray(rows['label'], np.float32),
                     executed=np.asarray(rows['executed'], np.float32), teacher=np.asarray(rows['teacher'], bool),
                     placed=np.asarray(rows['placed'], np.int8), priv=np.asarray(rows['priv'], np.float32),
                     start=start.astype(np.int64),
                     **{k: np.asarray([e[k] for e in eps]) for k in eps[0]})
            rows, eps, shard = {k: [] for k in keys}, [], shard+1

        for _ in range(episodes):
            while True:
                seed = int(rng.integers(args.scene_low, args.scene_high))
                if scene_split(seed) == 'train':
                    break
            priv = env.reset(('init', seed))
            env.env.resolution = args.resolution
            frame = np.concatenate(list(env.env.render()), axis=1)
            placed, final, length, driven, queue, by_teacher, crashed, hist = 0, 0, 0, 0, [], False, False, []
            while True:
                with torch.no_grad():
                    x = torch.from_numpy(np.ascontiguousarray(frame)).to(device)[None, None]
                    if device == 'cuda':
                        with torch.autocast('cuda', amp_dtype()):
                            z = encoder.encode(x)[:, 0].float()
                    else:
                        z = encoder.encode(x)[:, 0].float()
                    hist = (hist+[(z[0]-z_mean)/z_std])[-context:]   # the policy's frame history, as planners/base.py
                    chunk = teacher(torch.from_numpy(np.asarray(priv, np.float32))[None])[0].numpy()
                    label = np.clip(chunk[:STRIDE], -1, 1).astype(np.float32)
                    if length % args.segment == 0:   # who drives the next segment
                        by_teacher, queue = rng.random() < args.teacher_prob, []
                    if by_teacher:
                        block = label
                    else:
                        if not queue:
                            if context == 1:
                                plan = propose(policy, (z-z_mean)/z_std, cfg, gen)[0].view(args.execute, -1)
                            else:   # the first frame is repeated while the episode is younger than the context
                                plan = sample_chunk(torch.stack([hist[0]]*(context-len(hist))+hist)[None])
                            plan = (plan*a_std+a_mean).clamp(-1, 1).view(args.execute, STRIDE, RAW_ACTION_DIM)
                            queue = list(plan.cpu().numpy())
                        block = queue.pop(0)
                for k, v in zip(keys, (z[0].cpu().numpy(), label.reshape(-1), block.reshape(-1), by_teacher, placed,
                                       np.asarray(priv, np.float32))):
                    rows[k].append(v)
                length, driven, done = length+1, driven+by_teacher, False
                for action in block:
                    try:
                        priv, _, terminated, truncated, step_info = env.step(action)
                    except RuntimeError:   # unstable physics: end the episode here
                        done = crashed = True
                        break
                    placed = max(placed, int(step_info['placed']))
                    final = int(step_info['placed'])
                    if terminated or truncated:
                        done = True
                        break
                if done:
                    break
                frame = np.concatenate(list(env.env.render()), axis=1)
            eps.append(dict(length=length, scene_seed=seed, max_placed=placed, final_placed=final,
                            driven=driven/length, crashed=crashed))
            conn.send(dict(max_placed=placed, final_placed=final, length=length, driven=driven/length))
            if len(eps) >= args.shard:
                flush()
        flush()
        env.close()
        conn.send(None)
    except Exception:
        conn.send(dict(error=traceback.format_exc()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', type=Path, required=True, help='The visuomotor policy that drives (diffusion forcing)')
    p.add_argument('--world-model', type=Path, required=True, help='Its frozen encoder (jepa/smwm-c3/model.pt)')
    p.add_argument('--teacher', type=Path, required=True, help='Privileged-state teacher (bc/step-050000.pt)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=1000)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--temperature', type=float, default=.75, help='Start-noise scale of the policy samples')
    p.add_argument('--execute', type=int, default=2, help='Blocks executed per policy plan')
    p.add_argument('--teacher-prob', type=float, default=0., help='Probability that the teacher drives a segment')
    p.add_argument('--segment', type=int, default=20, help='Blocks per segment (a block is 5 control steps)')
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--scene-low', type=int, default=1_000_000)
    p.add_argument('--scene-high', type=int, default=2_000_000)
    p.add_argument('--shard', type=int, default=10, help='Episodes per output file')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default=None)
    args = p.parse_args()

    import numpy as np
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob('r*.npz')):
        raise SystemExit(f'{args.out} already holds shards: use a new folder (or another --seed and folder)')
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    (args.out/'run.json').write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                                indent=1))
    ctx, pipes = mp.get_context('spawn'), []
    share = [args.episodes//args.workers+(r < args.episodes % args.workers) for r in range(args.workers)]
    for rank in range(args.workers):
        parent, child = ctx.Pipe()
        ctx.Process(target=worker, args=(rank, child, args, device, share[rank]), daemon=True).start()
        pipes.append(parent)
    done, live, t0, shown = [], set(range(args.workers)), time.time(), 0
    while live:
        for r in list(live):
            while r in live and pipes[r].poll(.05):
                item = pipes[r].recv()
                if item is None:
                    live.discard(r)
                elif 'error' in item:
                    raise SystemExit('simulator worker failed:\n'+item['error'])
                else:
                    done.append(item)
        if len(done) >= shown+max(1, args.episodes//10) or not live:
            shown = len(done)
            placed = np.array([d['max_placed'] for d in done] or [0])
            print(json.dumps(dict(episodes=len(done), hours=round((time.time()-t0)/3600, 3),
                                  blocks=int(sum(d['length'] for d in done)),
                                  mean_boxes=round(float(placed.mean()), 3),
                                  final_boxes=round(float(np.mean([d['final_placed'] for d in done] or [0])), 3),
                                  **{f'ge{k}': round(float((placed >= k).mean()), 3) for k in (1, 2, 3, 4)},
                                  teacher_drove=round(float(np.mean([d['driven'] for d in done] or [0])), 3))), flush=True)
    print(json.dumps(dict(stage='done', episodes=len(done))), flush=True)


if __name__ == '__main__':
    main()
