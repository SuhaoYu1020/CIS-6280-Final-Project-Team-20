"""Evaluate one planner on many (scene, policy seed) episodes with parallel worker processes.

Run from the repository root (the folder that contains `assignment/` and `planners/`):

  python eval_planner.py --planner planners.cem:Planner --kwargs '{"mode": "prior"}' \
      --goals goals.npz --policy policy.pt --world-model model.pt --scenes 30 --seeds 0 --out results/cem

Each finished episode appends one JSON line to <out>/results.jsonl. Episodes already in that file
are skipped, so after a Colab disconnect you just run the same command again. The episode loop,
seeding (scene_seed + 1e6 * sample_seed) and metrics match assignment/training/planning/evaluate.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

_worker = {}


def init_worker():
    if sys.platform.startswith('linux'):
        os.environ.setdefault('MUJOCO_GL', 'egl')   # a preset value (e.g. osmesa on CPU nodes) wins
    import torch
    torch.set_num_threads(1)


def default_device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def get_agent(job):
    key = (job['planner'], json.dumps(job['kwargs'], sort_keys=True))
    if _worker.get('key') != key:
        module, name = job['planner'].split(':')
        cls = getattr(importlib.import_module(module), name)
        kwargs = dict(dict(candidates=16, generate=16, execute=1, tau=0.25), **job['kwargs'])
        _worker.update(key=key, agent=cls(job['policy'], job['device'], world_model=job['world_model'], **kwargs))
    return _worker['agent']


def get_goals(path, scene):
    if _worker.get('goals_path') != path:
        with np.load(path) as f:
            _worker.update(goals_path=path, goals={k: f[k] for k in ('seeds', 'sub_count', 'sub_frames', 'init_frames')})
            _worker['row'] = {s: i for i, s in enumerate(_worker['goals']['seeds'].tolist())}
    g, i = _worker['goals'], _worker['row'][scene]
    return g['sub_frames'][i, :g['sub_count'][i]], g['init_frames'][i]


def run_episode(job):
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    scene, sample_seed = job['scene'], job['sample_seed']
    agent = get_agent(job)
    goal_frames, init_frame = get_goals(job['goals'], scene)
    agent.reset(goal_frames, init_frame, scene+1_000_000*sample_seed)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=job['horizon'], terminate_on_ground=False), scene)
    env.reset(('init', scene))
    env.env.resolution = 128
    if hasattr(agent, 'attach_env'):  # diagnostic planners only
        agent.attach_env(env)
    max_placed, first_placement, touched, info, success = 0, None, 0, {}, False
    stage_steps, frames, trace, start, agent_s = [], [], [], time.time(), 0.
    ground_falls, drop_step = 0, None   # diagnostics: boxes that fell to the ground, first step the stack shrank
    for step in range(job['horizon']):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            t0 = time.time()
            block = agent.step(frame)
            agent_s += time.time()-t0
            trace.append(int(agent.index))
            if job['video']:
                frames.append(np.concatenate([frame, goal_frames[min(agent.index, len(goal_frames)-1)]], axis=0))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step+1)
        touched += bool((row_hand_parts(env.env.history[-1])[0] >= 2).any())
        if info['placed'] > max_placed and first_placement is None:
            first_placement = step+1
        max_placed = max(max_placed, int(info['placed']))
        ground_falls += int(info['ground'])
        if drop_step is None and info['placed'] < max_placed:
            drop_step = step+1
        if terminated or truncated:
            success = bool(info['success'])
            break
    env.close()
    if job['video']:
        from assignment.training.data.recording import write_video
        Path(job['video']).parent.mkdir(parents=True, exist_ok=True)
        write_video(Path(job['video']), [f[None] for f in frames], STRIDE)
    return dict(scene=scene, sample_seed=sample_seed, max_placed=max_placed, success=success, steps=step+1,
                goal_index=int(agent.index), goals=len(goal_frames), first_placement_step=first_placement,
                stage_steps=stage_steps, grasped=touched > 0, index_trace=trace[::4],
                agent_s=round(agent_s, 1), seconds=round(time.time()-start, 1),
                final_placed=int(info.get('placed', 0)), ground_falls=ground_falls, drop_step=drop_step,
                **(agent.episode_stats() if hasattr(agent, 'episode_stats') else {}))


def summarize(rows):
    placed = np.array([r['max_placed'] for r in rows])
    if not len(placed):
        return 'no episodes'
    return (f'{len(placed)} episodes  mean boxes {placed.mean():.3f}  ' +
            '  '.join(f'>={k} {np.mean(placed >= k):.1%}' for k in range(1, 5)) +
            f"  grasp {np.mean([r['grasped'] for r in rows]):.1%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--planner', required=True, help='module:Class, e.g. planners.cem:Planner')
    p.add_argument('--kwargs', default='{}', help='JSON planner kwargs (defaults: candidates 16, generate 16, '
                                                  'execute 1, tau 0.25)')
    p.add_argument('--policy', required=True)
    p.add_argument('--world-model', required=True)
    p.add_argument('--goals', required=True, help='goals.npz with dense subgoals (scripted-val*-every80)')
    p.add_argument('--start', type=int, default=0, help='index of the first scene in goals.npz')
    p.add_argument('--scenes', type=int, default=30)
    p.add_argument('--seeds', type=int, nargs='+', default=[0], help='policy sample seeds (official: 0 2 3)')
    p.add_argument('--shard', default='0/1', help='i/k: run every k-th episode starting at i (split work)')
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--videos', type=int, default=0, help='record videos for the first N scenes (first seed only)')
    p.add_argument('--device', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--force', action='store_true', help='allow appending although the planner code/config changed')
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    module = args.planner.split(':')[0]
    source = ''.join(Path(m.replace('.', '/')+'.py').read_text() for m in ('planners.base', module)
                     if Path(m.replace('.', '/')+'.py').exists())
    config = dict(planner=args.planner, kwargs=json.loads(args.kwargs), goals=Path(args.goals).name,
                  horizon=args.horizon, code=hashlib.sha1(source.encode()).hexdigest()[:10])
    cfg_path = out/'config.json'
    if cfg_path.exists() and not args.force:
        old = json.loads(cfg_path.read_text())
        if old != config:
            sys.exit(f'{out} holds results of a different planner/config:\n  old {old}\n  new {config}\n'
                     'Use a new --out (e.g. a new TAG), or pass --force to mix them anyway.')
    cfg_path.write_text(json.dumps(config, indent=1))
    (out/'planner_source.py').write_text(source)

    with np.load(args.goals) as g:
        scenes = g['seeds'].tolist()[args.start:args.start+args.scenes]
    i, k = map(int, args.shard.split('/'))
    jobs = [(scene, s) for s in args.seeds for scene in scenes][i::k]
    path = out/'results.jsonl'
    done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    finished = {(r['scene'], r['sample_seed']) for r in done}
    todo = [j for j in jobs if j not in finished]
    print(f'{len(jobs)} episodes in this shard, {len(jobs)-len(todo)} already done, {len(todo)} to run '
          f'with {args.workers} workers', flush=True)
    device = args.device or default_device()
    video_scenes = set(scenes[:args.videos])
    common = dict(planner=args.planner, kwargs=config['kwargs'], policy=args.policy, world_model=args.world_model,
                  goals=args.goals, horizon=args.horizon, device=device)
    started, rows = time.time(), [r for r in done if (r['scene'], r['sample_seed']) in set(jobs)]
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker) as pool, path.open('a') as f:
        futures = [pool.submit(run_episode, dict(common, scene=scene, sample_seed=s,
                                                 video=str(out/'videos'/f'scene{scene}.mp4')
                                                 if scene in video_scenes and s == args.seeds[0] else None))
                   for scene, s in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            f.write(json.dumps(r)+'\n')
            f.flush()
            rows.append(r)
            eta = (time.time()-started)/n*(len(todo)-n)/60
            print(f"[{n}/{len(todo)}] scene {r['scene']} seed {r['sample_seed']}  placed {r['max_placed']}  "
                  f"goal {r['goal_index']}/{r['goals']}  {r['seconds']:.0f}s  |  running mean "
                  f"{np.mean([x['max_placed'] for x in rows]):.2f}  eta {eta:.0f} min", flush=True)
    print(summarize(rows), flush=True)


if __name__ == '__main__':
    main()
