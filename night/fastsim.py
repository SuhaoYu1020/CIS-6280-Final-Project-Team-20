"""Batched closed-loop rollouts of a diffusion-forcing policy: fast evaluation and on-policy collection.

colab/eval_planner.py and collect_dagger.py give every simulator process its own copy of the encoder and the
policy and run them with batch size 1. On a node with one GPU and 14 cores that is 2-3 times slower than the
simulator itself: 26 processes share the GPU. Here the simulator processes only step physics and render;
one process holds the models and serves all of them in one batch per block (5 control steps).

The episode loop is the one of eval_planner.py (same task, horizon, termination and metrics) and the sampler
is the one of planners/temp.py (start noise, blocks per plan, velocity mixing, temporal
ensembling). Batched inference changes the floating-point rounding, so single episodes differ from
eval_planner.py; the statistics do not. Final numbers should still come from eval_planner.py.

  evaluation (the 300 validation scenes of goals.npz; resumable, one JSON line per episode):
    python night/fastsim.py --policy P --out runs/fast/<tag> --val 300 --noise 0 --execute 2
  collection for self-imitation (random training-split scenes; shards in the format of collect_dagger.py,
  readable by cluster/dagger_merge.py --labels executed):
    python night/fastsim.py --policy P --out dataset/self/<name> --episodes 2000 --noise 0.5 --execute 2 --record
"""
import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"night")]


def worker(rank, conn, horizon, resolution):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    try:
        import numpy as np
        from assignment.training.data.signals import hand_point, row_hand_parts, tower
        from assignment.training.data.task import StackTaskEnv, TaskConfig
        from placement_stats import PlacementLogger
        from grip import group as grip_group
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), rank)
        ep = tower_prev = plog = None

        def snap():
            """Simulator state of the frame rendered now, for diagnostics and for choosing training episodes
            (never a policy input): object xyz (12), hand point (3), held mask (4), tower-member mask (4), goal xy (2)."""
            row = env.env.history[-1]
            return np.concatenate([row['object_pose'][:, :3].ravel(), hand_point(env.env),
                                   row_hand_parts(row)[0] >= 2, tower(row, env.goal, env.half)[0], env.goal]).astype(np.float32)
        while True:
            msg = conn.recv()
            if msg is None:
                break
            if msg[0] == 'reset':
                env.reset(('init', msg[1]))
                env.env.resolution = resolution
                ep = dict(max_placed=0, final_placed=0, steps=0, stage_steps=[], ground_falls=0, drop_step=None,
                          success=False, crashed=False, offsets={})
                tower_prev = np.zeros(4, bool)
                plog = PlacementLogger(env.goal, env.half)
                groups = [5 if o.material == 'purple' and o.size[0] > .0575 else grip_group(o.material, int(round(1e3*o.size[0])))
                          for o in env.env.config.objects]      # 5: purple 60 mm (group 2 of night/grip.py)
                talls = [bool(o.size[2] > .07) for o in env.env.config.objects]
                conn.send((np.concatenate(list(env.env.render()), axis=1), dict(placed=0, state=snap(), groups=groups, talls=talls)))
                continue
            done, block_reward = False, 0.
            for action in msg[1]:
                try:
                    _, reward, terminated, truncated, info = env.step(action)
                except RuntimeError:   # unstable physics: end the episode here (as collect_dagger.py)
                    ep['crashed'] = done = True
                    break
                block_reward += reward+info['ground']   # the task reward without its penalty for boxes on the floor
                ep['steps'] += 1
                plog.step(env.env.history[-1], int(info['placed']), ep['steps'])
                while len(ep['stage_steps']) < info['placed']:
                    ep['stage_steps'].append(ep['steps'])
                if info['placed'] > ep['max_placed']:   # a box joined the tower: how far off the box below is it?
                    row = env.env.history[-1]
                    members = tower(row, env.goal, env.half)[0]
                    new, below = np.flatnonzero(members & ~tower_prev), np.flatnonzero(members & tower_prev)
                    if len(new) == 1 and len(below):
                        top = below[np.argmax(row['object_bounds'][below, 1, 2])]
                        ep['offsets'][str(int(info['placed']))] = round(float(1e3*np.linalg.norm(
                            row['object_pose'][new[0], :2]-row['object_pose'][top, :2])), 2)
                    tower_prev = members
                ep['max_placed'] = max(ep['max_placed'], int(info['placed']))
                ep['final_placed'] = int(info['placed'])
                ep['ground_falls'] += int(info['ground'])
                if ep['drop_step'] is None and info['placed'] < ep['max_placed']:
                    ep['drop_step'] = ep['steps']
                if terminated or truncated:
                    ep['success'], done = bool(info['success']), True
                    break
            if done:
                ep['placements'], ep['drops'], ep['reward'] = plog.placements, plog.drops, block_reward
                conn.send((None, ep))
            else:
                conn.send((np.concatenate(list(env.env.render()), axis=1),
                           dict(placed=ep['max_placed'], state=snap(), reward=block_reward)))
    except Exception:
        conn.send(('error', traceback.format_exc()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--world-model', type=Path, default=os.environ.get('WORLD_MODEL'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--val', type=int, default=0, help='Evaluate on the first N validation scenes of --goals')
    p.add_argument('--goals', type=Path, default=os.environ.get('GOALS'))
    p.add_argument('--scene-list', type=Path, default=None, help='Text file of scene seeds to evaluate instead')
    p.add_argument('--episodes', type=int, default=0, help='Collect on this many random training-split scenes')
    p.add_argument('--record', action='store_true', help='Write latents and executed blocks (self-imitation data)')
    p.add_argument('--workers', type=int, default=26)
    p.add_argument('--noise', type=float, default=0., help='Start-noise scale of the sampler (planners/temp.py)')
    p.add_argument('--execute', type=int, default=2, help='Blocks executed per plan')
    p.add_argument('--generate', type=int, default=None, help='Blocks generated per plan (default: as executed)')
    p.add_argument('--n-steps', type=int, default=10)
    p.add_argument('--mix', default='[]', help='JSON [[policy path, weight], ...] (planners/mix.py)')
    p.add_argument('--w-main', type=float, default=1.)
    p.add_argument('--value', type=Path, default=None,
                   help='Value-guided planning as planners/value.py: --candidates chunks per plan (start noise '
                        '--noise, candidate 0 from zero noise), imagined 16 blocks ahead by the world model, the one '
                        'with the highest value is executed')
    p.add_argument('--candidates', type=int, default=8)
    p.add_argument('--margin', type=float, default=.05)
    p.add_argument('--tail', type=int, default=1)
    p.add_argument('--align', type=Path, default=None,
                   help='AlignNet checkpoint (night/align.py): its five alignment features of the current frame are '
                        'appended to the latent, for a policy trained on extended latents (night/align_merge.py)')
    p.add_argument('--scene', type=Path, default=None,
                   help='SceneNet checkpoint (night/scene.py): eleven scene features per frame, used like --align')
    p.add_argument('--servo-gain', type=float, default=0.,
                   help='During the approach to a placement (feature "valid"), add -gain * offset / 75 to the wrist x/y '
                        'actions of the block: a proportional correction of the alignment from the camera features')
    p.add_argument('--reach', type=Path, default=None, help='ReachNet checkpoint (night/reach.py) for --reach-gain')
    p.add_argument('--reach-gain', type=float, default=0.,
                   help='While the hand comes down on a box (more than 30 mm above its centre), add '
                        '-gain * (offset - usual offset) / 75 to the wrist x/y actions: grasp alignment from the frame')
    p.add_argument('--reach-min-count', type=int, default=0,
                   help='Apply the grasp correction only when SceneNet counts at least this many boxes in the tower '
                        '(it helps for the second and third box and hurts for the first)')
    p.add_argument('--reach-usual', choices=('stage', 'group'), default='stage',
                   help='The position the hand is steered to: stage = one per number of stacked boxes; group = the '
                        'demonstrations\' position for the width of this box (--grip-table; they differ by up to 9 mm)')
    p.add_argument('--reach-frames', action='store_true',
                   help='With stored frames: also store every frame of a reach (hand free near a resting box). '
                        'Switched on when runs/rsi2/frames.reach exists.')
    p.add_argument('--carry-scale', type=float, default=1.,
                   help='With --scene: while the hand carries a box and is not yet in the approach to the placement, '
                        'multiply the wrist x/y actions by this (a slower carry). Boxes move 17 mm in the hand during '
                        'a carry (median), and those lost in mid-air are lost during the fast horizontal part.')
    p.add_argument('--grip-table', type=Path, default=None,
                   help='night/grip.py table: after the hand has closed on a box, move the finger targets to the '
                        'configuration that the demonstrations use for this box (width and material)')
    p.add_argument('--grip-gain', type=float, default=.5, help='Share of the remaining difference per block')
    p.add_argument('--grip-blocks', type=int, default=8, help='Blocks after the hand closed in which it is applied')
    p.add_argument('--grip-undo-delay', type=int, default=6,
                   help='Blocks after the hand let go before the correction is taken out again (at the release itself '
                        'that would close the hand on the box that was just placed)')
    p.add_argument('--grip-undo-gain', type=float, default=.3)
    p.add_argument('--grip-source', choices=('oracle', 'net'), default='oracle',
                   help='Which box is in the hand and what it is: oracle = from the simulator (a diagnostic), '
                        'net = --props network on the first frame and the start slot that SceneNet sees emptied')
    p.add_argument('--props', type=Path, default=None, help='night/props.py network (box group per start slot)')
    p.add_argument('--finger-retarget', action='store_true',
                   help='With --grip-table, instead of the correction after the hand closed: while the box group is '
                        'known (the hand comes down on a box or holds it), the finger targets follow the '
                        'demonstrations\' path for that box, open shape -> closed shape, and only how far along it '
                        'they are (0..1) is taken from the policy\'s finger actions. Before the tower is reached '
                        'with a box the hand does not open.')
    p.add_argument('--release-hold', type=int, default=0,
                   help='With --finger-retarget: after a box is let go at the tower the wrist stays where it is for '
                        'this many blocks while the fingers open all the way along the group\'s path (the '
                        'demonstrations keep the wrist still for 30 control steps of release; the policy starts to '
                        'rise at once, and tall 55 and 60 mm boxes are then moved in 18-27% of the placements).')
    p.add_argument('--release-reference', action='store_true',
                   help='With --finger-retarget: when a box is let go at the tower, the fingers open to the fully open '
                        'reference pose instead of the open shape of the box\'s group (the pre-grasp shape of the 55 mm '
                        'calibration is narrower: 27% of the tall 55 mm boxes are moved by more than 3 mm in the 8 '
                        'blocks after the release, 14% by more than 10 mm, against 1-6% of the boxes released to the '
                        'reference pose).')
    p.add_argument('--grasp-primitive', action='store_true',
                   help='With --finger-retarget and --reach: the last 25 mm of the descent on a box and the closing of '
                        'the hand follow the demonstrations (hand point to their position for this box in x, y and '
                        'z, then closing in three blocks and holding for two with the wrist at rest); the policy '
                        'takes over again for the lift.')
    p.add_argument('--servo-max', type=float, default=0.,
                   help='>0: the placement correction moves the wrist at most this many mm per block. Without a limit '
                        'the first correction, when the box comes within 8 cm of the tower axis, is 30 mm on top of '
                        'the policy\'s own motion and the box swings past the axis.')
    p.add_argument('--servo-freeze', type=float, default=-1.,
                   help='>=0 (with --props): no placement correction once the carried box is within this many mm of '
                        'resting on the top box (heights from PropsNet). Otherwise the correction drags the top box: it '
                        'is moved by more than 5 mm in 40% of the placements of the fourth box.')
    p.add_argument('--order', action='store_true',
                   help='Keep the demonstrations\' order, short boxes first (needs --props, --reach, --grip-table): when '
                        'the free hand comes down on a tall box while a short one still stands in its start slot, the '
                        'wrist is taken to that short box at constant height (the start slots are 170 and 300 mm '
                        'apart) and the policy goes on from there. In the rollouts with grasps by width 13.5% of the '
                        'episodes take a tall box early and 72% of them end with four boxes, against 98% of the others.')
    p.add_argument('--learner-prob', type=float, default=0.,
                   help='DAgger for the grasp corrections: in this share of the episodes the corrections of the hand '
                        'position and of the fingers are computed but not executed (the policy drives, placement '
                        'correction on); every shard also stores `label`, the corrected block, and per episode '
                        '`learner`. The states are then the learner\'s, the labels say what the corrections would do.')
    p.add_argument('--grip-map', default='',
                   help='Grasp boxes of one group the way the demonstrations grasp another: "2:1,5:4" takes the 55 mm '
                        'grasp for 60 mm boxes (5 = purple 60 mm). In the policy\'s own rollouts 60 mm boxes that '
                        'happened to be grasped the 55 mm way joined in 94%, the 50 mm way in 80%.')
    p.add_argument('--grip-groups', default=None,
                   help='Comma-separated box groups for which the grasp corrections are applied (default: all). '
                        'With the true box identity they bring 55 mm boxes to 97-98% and break 60 mm ones.')
    p.add_argument('--squeeze', type=float, default=0.,
                   help='With --scene: for --squeeze-blocks blocks after the hand closed on a box, add this much per control '
                        'step to the finger actions against the release pattern (a firmer grip; closing on a box sums to '
                        'about 10 along that pattern). 72%% of the boxes lost in mid-air slip without a release command.')
    p.add_argument('--squeeze-blocks', type=int, default=4)
    p.add_argument('--tens', type=int, default=0)
    p.add_argument('--tens-m', type=float, default=0.)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--scene-low', type=int, default=1_000_000)
    p.add_argument('--scene-high', type=int, default=2_000_000)
    p.add_argument('--shard', type=int, default=50, help='Episodes per output file when recording')
    p.add_argument('--frame-share', type=float, default=.05,
                   help='With stored frames: share of the frames outside an approach that are stored as well')
    p.add_argument('--approach-frames', action='store_true',
                   help='Also store the camera frames of the approach to a placement (a held box above the tower, '
                        'within 8 cm of its axis) with the true offset, for a pixel-level probe (night/pixel_probe.py). '
                        'Switched on for one batch when runs/rsi/frames.want exists.')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    import numpy as np
    import torch
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.signals import scene_split
    from assignment.training.training.jepa import amp_dtype, load_model
    from assignment.training.training.policy import load_policy
    device = 'cuda'
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out/'results.jsonl'
    done_rows = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
    rng = np.random.default_rng([args.seed, 77])
    if args.episodes:
        if args.record and any(args.out.glob('r*.npz')):
            raise SystemExit(f'{args.out} already holds shards: use a new folder')
        jobs = []
        while len(jobs) < args.episodes:
            seed = int(rng.integers(args.scene_low, args.scene_high))
            if scene_split(seed) == 'train':
                jobs.append(seed)
        done_rows = []
    else:
        if args.scene_list:
            scenes = [int(s) for s in args.scene_list.read_text().split()]
        else:
            with np.load(args.goals) as g:
                scenes = g['seeds'].tolist()[:args.val]
        finished = {r['scene'] for r in done_rows}
        jobs = [s for s in scenes if s not in finished]
    (args.out/'run.json').write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                 for k, v in vars(args).items()}, indent=1))

    policy, info = load_policy(args.policy, device)
    extra = []
    for path, weight in json.loads(args.mix):
        path = Path(path) if Path(path).is_absolute() else ROOT/path
        extra.append((load_policy(path, device)[0], float(weight)))
    encoder = load_model(args.world_model, device)[0]
    z_mean, z_std = (torch.tensor(info[k], device=device) for k in ('z_mean', 'z_std'))
    a_mean, a_std = (torch.tensor(info[k], dtype=torch.float32, device=device) for k in ('action_mean', 'action_std'))
    context, adim = policy.cfg.context, policy.cfg.action_dim
    generate = args.generate or max(args.execute, args.tens or 1)
    value_fn = None
    if args.value:
        sys.path.insert(0, str(ROOT/'night'))
        from train_value import load_value
        value_fn, vinfo = load_value(args.value if args.value.is_absolute() else ROOT/args.value, device)
        generate = policy.cfg.horizon   # the world model imagines the whole chunk
    if args.tens and args.execute != 1:
        raise SystemExit('temporal ensembling needs --execute 1')
    gen = torch.Generator(device).manual_seed(args.seed*100003+1)
    dtype = amp_dtype()

    align = None   # the network that reads features from the frame: AlignNet (5 numbers) or SceneNet (11)
    if args.scene:
        from scene import load_scene
        align = load_scene(args.scene if args.scene.is_absolute() else ROOT/args.scene, device)
    elif args.align:
        from align import load_align
        align = load_align(args.align if args.align.is_absolute() else ROOT/args.align, device)

    pattern = np.load(ROOT/'checkpoints/scene/release_pattern.npy') if args.squeeze or args.finger_retarget else None
    from grip import GROUP_FEATURES, REACH_FEATURES, current_box, group_onehot
    grip_table = props_net = None
    if args.grip_table:
        from grip import FingerTracker, servo_step
        grip_table = dict(np.load(args.grip_table if args.grip_table.is_absolute() else ROOT/args.grip_table, allow_pickle=True))
    if args.grip_source == 'net' and args.props:
        from props import load_props
        props_net = load_props(args.props if args.props.is_absolute() else ROOT/args.props, device)
    SLOT_XY = np.array([[-170., -150.], [-170., 150.], [-340., -150.], [-340., 150.]])   # start slots, object order, mm
    allowed = None if args.grip_groups is None else {int(v) for v in args.grip_groups.split(',')}
    remap = {5: 2, **{int(a): int(b) for a, b in (pair.split(':') for pair in args.grip_map.split(',') if pair)}}
    if args.finger_retarget:
        # action units of closing (along the release pattern) from the open to the closed shape; the shortest path
        # of all groups, so that the policy's closing always completes it
        retarget_len = float(min(-(grip_table['table'][k]-grip_table['open'][k]) @ pattern for k in range(len(grip_table['table'])))/.15)
        print(json.dumps(dict(retarget_closing_units=round(retarget_len, 2))), flush=True)
    reach_net = None
    if args.reach:
        from reach import USUAL, USUAL_BY_COUNT, load_reach, reach_box
        reach_net = load_reach(args.reach if args.reach.is_absolute() else ROOT/args.reach, device)

    @torch.no_grad()
    def encode(frames):
        """frames -> (latents for recording and the world model, latents as the policy sees them)."""
        x = torch.from_numpy(np.ascontiguousarray(np.stack(frames))).to(device)
        with torch.autocast('cuda', dtype):
            z = encoder.encode(x[:, None])[:, 0].float()
        feats = align.features(x) if align is not None else None
        extended = feats is not None and policy.cfg.latent_dim in (
            z.size(1)+feats.size(1), z.size(1)+feats.size(1)+GROUP_FEATURES, z.size(1)+feats.size(1)+GROUP_FEATURES+REACH_FEATURES)
        return z, (torch.cat([z, feats], 1) if extended else z), feats, (reach_net.offsets(x).cpu().numpy() if reach_net is not None else None)

    @torch.no_grad()
    def plan(ctx):
        """(B, C, latent) z-scored -> (B, generate, action) z-scored chunks."""
        n = len(ctx)
        x = args.noise*torch.randn(n, generate, adim, device=device, generator=gen)
        for s in range(args.n_steps):
            t_now, t_next = 1-s/args.n_steps, 1-(s+1)/args.n_steps
            t = torch.full((n, generate), t_now, device=device)
            v = args.w_main*policy(ctx, x, t).float()
            for model, weight in extra:
                v = v+weight*model(ctx, x, t).float()
            x = x+(t_next-t_now)*v
        return x

    @torch.no_grad()
    def plan_value(group):
        """group: slot indices with the same number of world-model context frames -> one chosen chunk each."""
        b, k = len(group), args.candidates
        ctx = torch.stack([torch.stack([slots[i]['hist'][0]]*(context-len(slots[i]['hist']))+slots[i]['hist'])
                           for i in group])
        ctx = ctx[:, None].expand(-1, k, -1, -1).reshape(b*k, context, -1)
        x = args.noise*torch.randn(b*k, generate, adim, device=device, generator=gen)
        x.view(b, k, generate, adim)[:, 0] = 0   # candidate 0: the deterministic chunk
        for s in range(args.n_steps):
            t_now, t_next = 1-s/args.n_steps, 1-(s+1)/args.n_steps
            x = x+(t_next-t_now)*policy(ctx, x, torch.full((b*k, generate), t_now, device=device)).float()
        frames = torch.stack([torch.stack(slots[i]['frames']) for i in group])          # (b, c, D) raw latents
        c = frames.size(1)
        acts = x
        if c > 1:   # the blocks executed after the earlier context frames (planners/base.py rollout_cost)
            past = torch.stack([torch.stack(slots[i]['done_blocks'][-(c-1):]) for i in group])
            acts = torch.cat([past[:, None].expand(-1, k, -1, -1).reshape(b*k, c-1, adim), x], 1)
        with torch.autocast('cuda', dtype):
            pred = encoder.rollout(frames[:, None].expand(-1, k, -1, -1).reshape(b*k, c, -1),
                                   encoder.action_encoder(acts), generate).float()
        idx = torch.arange(generate-args.tail, generate, device=device)
        elapsed = torch.tensor([slots[i]['blocks'] for i in group], device=device)
        t = ((elapsed[:, None]+idx[None]+1)*STRIDE/vinfo['horizon']).clamp(max=1.).float()   # (b, tail)
        d = pred.size(-1)      # the value function reads the world-model latent, without the feature columns
        v = value_fn.value((pred[:, idx]-z_mean[:d])/z_std[:d], t[:, None].expand(-1, k, -1).reshape(b*k, -1))[0].mean(1).view(b, k)
        v[:, 0] += args.margin
        best = v.argmax(1)
        for i, j in zip(group, best.tolist()):
            slots[i]['left_mode'] += j != 0
            slots[i]['plans'] += 1
        return x.view(b, k, generate, adim)[torch.arange(b, device=device), best]

    ctx_mp = mp.get_context('spawn')
    n_workers = min(args.workers, max(1, len(jobs)))
    pipes = []
    for rank in range(n_workers):
        parent, child = ctx_mp.Pipe()
        ctx_mp.Process(target=worker, args=(rank, child, args.horizon, args.resolution), daemon=True).start()
        pipes.append(parent)

    save_frames = args.approach_frames or (args.record and (ROOT/'runs/rsi/frames.always').exists())
    save_reach = args.reach_frames or (args.record and (ROOT/'runs/rsi2/frames.reach').exists())
    if save_reach:
        import reach as reach_module
        reach_module.NEAR, reach_module.HIGH = 120., 400.   # store a wider neighbourhood than the network is trained on
        reach_label = reach_module.reach
        save_frames = True
    frame_rng = np.random.default_rng(args.seed+5)
    learn_rng = np.random.default_rng(args.seed+11)
    if args.record and not save_frames and (ROOT/'runs/rsi/frames.want').exists():
        try:   # one batch takes the request
            (ROOT/'runs/rsi/frames.claim').mkdir()
            save_frames = True
        except FileExistsError:
            pass
    approach, approach_n = dict(frames=[], offset=[], dz=[], level=[], scene=[], valid=[], state=[]), 0

    def flush_frames(force=False):
        nonlocal approach, approach_n
        if approach['frames'] and (force or len(approach['frames']) >= 4000):
            np.savez_compressed(args.out/f'f000-{approach_n:04d}.npz', frames=np.stack(approach['frames']),
                                offset=np.asarray(approach['offset'], np.float32), dz=np.asarray(approach['dz'], np.float32),
                                level=np.asarray(approach['level'], np.int8), scene=np.asarray(approach['scene'], np.int64),
                                valid=np.asarray(approach['valid'], bool), state=np.asarray(approach['state'], np.float32))
            approach, approach_n = dict(frames=[], offset=[], dz=[], level=[], scene=[], valid=[], state=[]), approach_n+1

    slots = [None]*n_workers   # per worker: the running episode
    queue, rows, t0, shard_rows, shard_eps, shard_n = list(jobs), list(done_rows), time.time(), [], [], 0
    out_file = results.open('a')
    finished_now = 0

    def start(i):
        if queue:
            scene = queue.pop(0)
            pipes[i].send(('reset', scene))
            slots[i] = dict(scene=scene, hist=[], plan=[], past=[], z=[], executed=[], placed=[], placed_now=0, state=[],
                            label=[], learner=bool(learn_rng.random() < args.learner_prob),
                            frames=[], done_blocks=[], blocks=0, left_mode=0, plans=0)
        else:
            slots[i] = None

    def flush():
        nonlocal shard_rows, shard_eps, shard_n
        if not shard_eps:
            return
        lengths = [e['length'] for e in shard_eps]
        np.savez(args.out/f'r000-{shard_n:04d}.npz',
                 z=np.concatenate([r[0] for r in shard_rows]).astype(np.float16),
                 executed=np.concatenate([r[1] for r in shard_rows]).astype(np.float32),
                 label=np.concatenate([r[4] for r in shard_rows]).astype(np.float32),
                 placed=np.concatenate([r[2] for r in shard_rows]).astype(np.int8),
                 state=np.concatenate([r[3] for r in shard_rows]).astype(np.float32),
                 teacher=np.zeros(sum(lengths), bool), start=np.cumsum([0]+lengths[:-1]).astype(np.int64),
                 **{k: np.asarray([e[k] for e in shard_eps]) for k in shard_eps[0]})
        shard_rows, shard_eps, shard_n = [], [], shard_n+1

    for i in range(n_workers):
        start(i)
    clock = dict(sim=0., encode=0., plan=0., ticks=0)   # where the wall time goes
    while any(s is not None for s in slots):
        live, frames, t_tick = [], [], time.time()
        for i, s in enumerate(slots):
            if s is None:
                continue
            frame, ep = pipes[i].recv()
            if isinstance(frame, str):
                raise SystemExit('simulator worker failed:\n'+ep)
            if frame is None:   # episode over
                row = dict(scene=s['scene'], sample_seed=0, max_placed=ep['max_placed'], success=ep['success'],
                           steps=ep['steps'], final_placed=ep['final_placed'], stage_steps=ep['stage_steps'],
                           ground_falls=ep['ground_falls'], drop_step=ep['drop_step'], crashed=ep['crashed'],
                           grasped=True, left_mode=round(s['left_mode']/max(1, s['plans']), 3), learner=s['learner'],
                           steers=s.get('steers', 0),
                           offsets=ep['offsets'], placements=ep['placements'], drops=ep['drops'])
                rows.append(row)
                finished_now += 1
                out_file.write(json.dumps(row)+'\n')
                out_file.flush()
                if args.record and s['z']:
                    shard_rows.append((np.stack(s['z']), np.stack(s['executed']), np.asarray(s['placed']),
                                       np.stack(s['state']), np.stack(s['label'])))
                    off = [ep['offsets'].get(str(k), float('nan')) for k in (2, 3, 4)]   # mm, boxes 2-4 on the box below
                    shard_eps.append(dict(length=len(s['z']), scene_seed=s['scene'], max_placed=ep['max_placed'], learner=s['learner'],
                                          final_placed=ep['final_placed'], driven=0., crashed=ep['crashed'],
                                          off2=off[0], off3=off[1], off4=off[2],
                                          offset_max=float(np.nanmax(off)) if np.isfinite(off).any() else float('nan')))
                    if len(shard_eps) >= args.shard:
                        flush()
                if finished_now % max(1, len(jobs)//20) == 0 or not queue:
                    placed = np.array([r['max_placed'] for r in rows])
                    print(json.dumps(dict(episodes=len(rows), minutes=round((time.time()-t0)/60, 1),
                                          mean_boxes=round(float(placed.mean()), 3),
                                          final_boxes=round(float(np.mean([r['final_placed'] for r in rows])), 3),
                                          **{f'ge{k}': round(float((placed >= k).mean()), 3) for k in (1, 2, 3, 4)})),
                          flush=True)
                start(i)   # its first frame arrives at the next round
                continue
            s['placed_now'], s['state_now'] = ep['placed'], ep['state']
            if 'groups' in ep:      # first frame of the episode
                s['groups'], s['talls'] = ep['groups'], ep['talls']
            if save_frames:
                st = ep['state']
                xyz, held, member = st[:12].reshape(4, 3), st[15:19] > .5, st[19:23] > .5
                h, m = np.flatnonzero(held & ~member), np.flatnonzero(member)
                sample = None
                if len(h) == 1 and len(m):
                    top = m[np.argmax(xyz[m, 2])]
                    off = 1e3*(xyz[h[0], :2]-xyz[top, :2])
                    if np.linalg.norm(off) < 80 and xyz[h[0], 2] > xyz[top, 2]:
                        sample = (frame, off, 1e3*(xyz[h[0], 2]-xyz[top, 2]), len(m), s['scene'], True, st)
                if sample is None and save_reach and reach_label(st)[0]:
                    sample = (frame, np.zeros(2), 0., int(member.sum()), s['scene'], False, st)
                if sample is None and frame_rng.random() < args.frame_share:   # other frames (stage features, "no approach")
                    sample = (frame, np.zeros(2), 0., int(member.sum()), s['scene'], False, st)
                if sample is not None:
                    for key, value in zip(approach, sample):
                        approach[key].append(value)
                    flush_frames()
            live.append(i)
            frames.append(frame)
        if not live:
            continue
        clock['sim'] += time.time()-t_tick
        clock['ticks'] += 1
        t_enc = time.time()
        z, z_policy, feats, reach_off = encode(frames)
        cur = [None]*len(live)      # box group per live episode
        for j, i in enumerate(live):
            s = slots[i]
            if props_net is not None and 'slot_group' not in s:     # first frame of the episode
                both = props_net.props(torch.from_numpy(np.ascontiguousarray(frames[j][None])).to(device))
                s['slot_group'], s['slot_tall'] = both[0][0], both[1][0]
            if args.grip_source == 'oracle':
                obj = int(current_box(s['state_now'][None])[0])
                cur[j] = int(s['groups'][obj]) if obj >= 0 else None
                s['tall_now'] = bool(s['talls'][obj]) if obj >= 0 else None
            elif s.get('slot_group') is not None and feats is not None and reach_off is not None:
                if feats[j, 5] > .5:                                  # holding: the box the hand came down on
                    if s.get('cur_group') is not None:
                        s['cur_block'] = s['blocks']
                elif reach_off[j, 0] > .5 and reach_off[j, 4] >= 0:   # coming down on a box in a start slot
                    k = int(reach_off[j, 4])
                    s['cur_group'], s['cur_tall'], s['cur_block'] = int(s['slot_group'][k]), bool(s['slot_tall'][k]), s['blocks']
                if s['blocks']-s.get('cur_block', -99) > 6:
                    s['cur_group'] = None
                cur[j] = s.get('cur_group')
                s['tall_now'] = s.get('cur_tall') if cur[j] is not None else None
            if cur[j] is not None:
                cur[j] = remap.get(cur[j], cur[j])
            s['group_now'] = cur[j]
        if feats is not None and policy.cfg.latent_dim >= z.size(1)+feats.size(1)+GROUP_FEATURES:
            z_policy = torch.cat([z_policy, torch.from_numpy(np.stack([group_onehot(g) for g in cur])).to(device)], 1)
            if policy.cfg.latent_dim == z_policy.size(1)+REACH_FEATURES:     # what ReachNet reads, as a policy input
                r = torch.from_numpy(reach_off[:, :4].astype(np.float32)).to(device)
                z_policy = torch.cat([z_policy, r[:, :1], r[:, 1:]/50.], 1)
        if z_policy.size(1) != policy.cfg.latent_dim:
            raise SystemExit(f'the policy expects {policy.cfg.latent_dim} input numbers per frame, got {z_policy.size(1)}: '
                             'a policy trained with alignment features needs --align, any other must not get it')
        zn = (z_policy-z_mean)/z_std
        torch.cuda.synchronize()
        clock['encode'] += time.time()-t_enc
        need = []
        for j, i in enumerate(live):
            s = slots[i]
            s['hist'] = (s['hist']+[zn[j]])[-context:]
            s['frames'] = (s['frames']+[z[j]])[-encoder.cfg.context:]
            s['z_now'] = z[j]
            if not s['plan']:
                need.append(i)
        if need:
            ctx = torch.stack([torch.stack([slots[i]['hist'][0]]*(context-len(slots[i]['hist']))+slots[i]['hist'])
                               for i in need])
            t_plan = time.time()
            if value_fn is not None:
                chunks = [None]*len(need)
                for c in sorted({len(slots[i]['frames']) for i in need}):
                    group = [i for i in need if len(slots[i]['frames']) == c]
                    for i, chunk in zip(group, plan_value(group)):
                        chunks[need.index(i)] = chunk
            else:
                chunks = plan(ctx)
            torch.cuda.synchronize()
            clock['plan'] += time.time()-t_plan
            for chunk, i in zip(chunks, need):
                s = slots[i]
                if args.tens:   # average what the last plans predicted for this block
                    s['past'] = [(c, a+1) for c, a in s['past'] if a+1 < min(args.tens, len(c))]+[(chunk, 0)]
                    w = torch.tensor([math.exp(-args.tens_m*a) for _, a in s['past']], device=device)
                    chunk = torch.cat([sum(wi*c[a] for wi, (c, a) in zip(w/w.sum(), s['past']))[None], chunk[1:]])
                raw = (chunk[:args.execute]*a_std+a_mean).clamp(-1, 1).view(args.execute, STRIDE, RAW_ACTION_DIM)
                s['plan'] = list(raw.cpu().numpy())
        for j, i in enumerate(live):
            s = slots[i]
            block = s['plan'].pop(0)
            if feats is not None and feats.size(1) > 6:      # which box is on top of the tower: the one placed last
                count_now = int(round(float(feats[j, 6])*4))
                if feats[j, 5] > .5 and s.get('tall_now') is not None:
                    s['held_tall'] = bool(s['tall_now'])
                if count_now > s.get('count_seen', 0):
                    s['top_tall'], s['count_seen'] = s.get('held_tall'), count_now
            if args.servo_gain and feats is not None and feats[j, 1] > .5:
                corr = args.servo_gain*feats[j, 2:4].cpu().numpy()*50.          # mm in this block
                if args.servo_max and float(np.linalg.norm(corr)) > args.servo_max:
                    corr = corr*args.servo_max/float(np.linalg.norm(corr))
                if args.servo_freeze >= 0 and s.get('top_tall') is not None and s.get('held_tall') is not None:
                    contact = (85. if s['held_tall'] else 55.)/2+(85. if s['top_tall'] else 55.)/2
                    if float(feats[j, 4])*50. < contact+args.servo_freeze:      # resting on the tower: hands off
                        corr = corr*0.
                block = block.copy()
                block[:, :2] = np.clip(block[:, :2]-corr/75., -1, 1)
            steering = False
            if args.order and props_net is not None and reach_off is not None and feats is not None and s.get('slot_tall') is not None:
                st_ = s.get('steer')
                held_o = bool(feats[j, 5] > .5)
                occupied = (feats[j, 7:11] > .5).cpu().numpy()[[2, 3, 0, 1]]         # SceneNet's slot order -> objects
                a_slot = int(reach_off[j, 4]) if reach_off[j, 0] > .5 else -1
                if st_ is None and not held_o and a_slot >= 0 and s['slot_tall'][a_slot] and reach_off[j, 3] > 70 \
                        and s.get('steers', 0) < 3:
                    shorts = [k for k in range(4) if occupied[k] and not s['slot_tall'][k] and k != a_slot]
                    if shorts:                                                       # a tall box, and a short one is left
                        b_slot = min(shorts, key=lambda k: float(np.linalg.norm(SLOT_XY[k]-SLOT_XY[a_slot])))
                        gb = remap.get(int(s['slot_group'][b_slot]), int(s['slot_group'][b_slot]))
                        rem = SLOT_XY[b_slot]-SLOT_XY[a_slot]-(reach_off[j, 1:3]-grip_table['reach'][gb])
                        st_ = s['steer'] = dict(slot=b_slot, rem=rem.astype(np.float64), k=0)
                        s['steers'] = s.get('steers', 0)+1
                if st_ is not None:
                    arrived = a_slot == st_['slot'] or float(np.linalg.norm(st_['rem'])) < 8 or st_['k'] >= 14 or held_o
                    if arrived:
                        s['steer'] = None
                    else:
                        act = st_['rem']/75.
                        act = act*min(1., .6/max(1e-6, float(np.abs(act).max())))     # at most 45 mm per block
                        block = block.copy()
                        block[:, :2], block[:, 2] = act[None], 0.
                        st_['rem'] = st_['rem']-75.*act
                        st_['k'] += 1
                        steering = True
            own = block      # what the policy alone executes (with the placement correction)
            if args.reach_gain and not steering and reach_off is not None and reach_off[j, 0] > .5 and reach_off[j, 3] > 30 and (
                    not args.reach_min_count or (feats is not None and feats.size(1) > 6
                                                 and round(float(feats[j, 6])*4) >= args.reach_min_count)):
                usual = USUAL if feats is None or feats.size(1) < 7 else USUAL_BY_COUNT[min(3, int(round(float(feats[j, 6])*4)))]
                if args.reach_usual == 'group':
                    grp = s['group_now']
                    usual = None if grp is None or (allowed is not None and grp not in allowed) else grip_table['reach'][grp]
                if usual is not None:
                    block = block.copy()
                    block[:, :2] = np.clip(block[:, :2]-args.reach_gain*(reach_off[j, 1:3]-np.array(usual))/75., -1, 1)
            if args.carry_scale != 1. and feats is not None and feats.size(1) > 5 and feats[j, 5] > .5 and feats[j, 1] < .5:
                block = block.copy()
                block[:, :2] *= args.carry_scale
            if grip_table is not None and args.finger_retarget:
                if 'fingers' not in s:
                    s['fingers'], s['lam'], s['approached'], s['gp'], s['gp_wait'] = FingerTracker(grip_table), 0., False, None, False
                grp, held_now = s['group_now'], bool(feats[j, 5] > .5)
                s['approached'] = held_now and (s['approached'] or bool(feats[j, 1] > .5))
                s['placing'] = (s.get('placing', False) or s['approached']) and not (reach_off is not None and reach_off[j, 0] > .5 and not held_now)
                if args.release_hold and not held_now and s.get('was_held', False) and s['placing']:
                    s['hold_left'] = args.release_hold           # the box has just been let go at the tower
                if held_now:
                    s['hold_left'] = 0
                s['was_held'] = held_now
                known = grp is not None and (allowed is None or grp in allowed)
                reaching = known and not held_now and reach_off is not None and reach_off[j, 0] > .5
                gp = s['gp']
                if args.grasp_primitive and known:
                    # hand point minus box centre (mm): x, y as on the way down, z where the demonstrations stop and close
                    target = np.r_[grip_table['reach'][grp], grip_table['reach3'][grp][int(bool(s['tall_now']))][2]]
                    if gp is None and reaching and not s['gp_wait'] and reach_off[j, 3] <= target[2]+25:
                        gp = s['gp'] = dict(phase='descend', k=0, grp=grp)
                    if s['gp_wait'] and (not reaching or reach_off[j, 3] > target[2]+60):
                        s['gp_wait'] = False       # the hand has left: the next descent may be taken over again
                if gp is not None:                 # the demonstrations' grasp for this box
                    grp = gp['grp']
                    block = block.copy()
                    if gp['phase'] == 'descend':
                        if reaching and gp['k'] < 8 and abs(reach_off[j, 3]-target[2]) > 2:
                            err = reach_off[j, 1:4]-target
                            block[:, :2] = np.clip(-.7*err[:2]/75., -1, 1)
                            block[:, 2] = np.clip(-np.clip(err[2], -20, 20)/75., -1, 1)
                            s['lam'] = 0.
                        else:
                            gp['phase'], gp['k'] = 'close', -1
                    if gp['phase'] == 'close':
                        block[:, :3] = 0
                        s['lam'] = min(1., (gp['k']+1)/3.)
                        if gp['k'] >= 4:           # closed for two blocks: back to the policy
                            s['gp'], s['gp_wait'] = None, True
                    gp['k'] += 1
                    goal = grip_table['open'][grp]+s['lam']*(grip_table['table'][grp]-grip_table['open'][grp])
                    block[:, 3:] = np.clip((goal-s['fingers'].targets)/.15/len(block), -1, 1)[None]
                elif not known:
                    # box unknown: the policy's own finger actions; right after a retargeted grasp the hand first
                    # goes back to the reference pose (where the policy's own release ends), so that the offset
                    # between the shapes does not carry over into the next grasp
                    s['lam'], s['unknown_run'] = 0., s.get('unknown_run', 99)+1
                    if s['unknown_run'] <= 4 and not held_now:
                        block = block.copy()
                        block[:, 3:] = np.clip((grip_table['reference']-s['fingers'].targets)/.15/len(block), -1, 1)[None]
                else:
                    s['unknown_run'] = 0
                    lam = s['lam']-float((np.clip(block[:, 3:], -1, 1) @ pattern).sum())/retarget_len
                    if held_now and not s['approached'] and feats[j, 6] > .1:
                        lam = max(lam, s['lam'])       # no opening on the way to a tower (the first box has none)
                    if args.grasp_primitive and reaching:
                        lam = 0.                       # the hand closes in the primitive only
                    holding = s.get('hold_left', 0) > 0
                    if holding:                        # wrist at rest, fingers open the rest of the way
                        s['hold_left'] -= 1
                        lam = min(lam, s['lam']-1./max(1, args.release_hold-1))
                    s['lam'] = float(np.clip(lam, 0., 1.))
                    # letting go at the tower: all the way open, not back to the pre-grasp shape of the group
                    base = grip_table['reference'] if args.release_reference and s['placing'] else grip_table['open'][grp]
                    goal = base+s['lam']*(grip_table['table'][grp]-base)
                    block = block.copy()
                    block[:, 3:] = np.clip((goal-s['fingers'].targets)/.15/len(block), -1, 1)[None]
                    if holding:
                        block[:, :3] = 0
                s['fingers'].update(own if s['learner'] else block)
            elif grip_table is not None:
                if 'fingers' not in s:     # first block of the episode
                    s['fingers'], s['own'], s['grip'], s['free_run'] = FingerTracker(grip_table), FingerTracker(grip_table), None, 99
                    s['free_slots'] = None
                held_now, st = bool(feats[j, 5] > .5), s['state_now']
                slots_now = (feats[j, 7:11] > .5).cpu().numpy()
                s['free_run'] = 0 if held_now else s['free_run']+1
                if held_now and s['grip'] is None:      # the hand has just closed on a box
                    s['grip'] = dict(left=args.grip_blocks, group=None, approached=False)
                elif s['free_run'] >= 2:                # two frames without a box: the grasp is over
                    s['grip'] = None
                g = s['grip']
                if g is None:
                    s['free_slots'] = slots_now
                elif held_now and g['group'] is None:   # which box is it?
                    if s['group_now'] is not None:
                        g['group'] = s['group_now']
                    elif args.grip_source == 'net' and s['free_slots'] is not None and s.get('slot_group') is not None:
                        emptied = np.flatnonzero(s['free_slots'][[2, 3, 0, 1]] & ~slots_now[[2, 3, 0, 1]])   # SceneNet's slot order -> objects
                        if len(emptied) == 1:
                            k = int(s['slot_group'][emptied[0]])
                            g['group'] = remap.get(k, k)
                s['own'].update(block)     # where the policy's own finger actions alone would have the targets
                if g is not None and held_now:
                    g['approached'] = g['approached'] or bool(feats[j, 1] > .5)
                    if g['group'] is not None and g['left'] > 0 and not g['approached'] and (allowed is None or g['group'] in allowed):
                        g['left'] -= 1
                        block = servo_step(s['fingers'].targets, grip_table['table'][g['group']], args.grip_gain, block)
                elif g is None and s['free_run'] >= args.grip_undo_delay:
                    # well after the release: take the correction out again, back to the policy's own configuration
                    block = servo_step(s['fingers'].targets, s['own'].targets, args.grip_undo_gain, block)
                s['fingers'].update(block)
            if args.squeeze and feats is not None and feats.size(1) > 5:
                held_now = bool(feats[j, 5] > .5)
                if held_now and not s.get('held_before', False):
                    s['squeeze_left'] = args.squeeze_blocks
                s['held_before'] = held_now
                if s.get('squeeze_left', 0) > 0 and held_now:
                    s['squeeze_left'] -= 1
                    block = block.copy()
                    block[:, 3:] = np.clip(block[:, 3:]-args.squeeze*pattern[None], -1, 1)
            label = block
            if s['learner']:
                block = own
            s['done_blocks'] = (s['done_blocks']+[(torch.from_numpy(block.reshape(-1)).to(device)-a_mean)/a_std])[-4:]
            s['blocks'] += 1
            if args.record:
                s['z'].append(s['z_now'].cpu().numpy())
                s['executed'].append(block.reshape(-1))
                s['label'].append(label.reshape(-1))
                s['placed'].append(s['placed_now'])
                s['state'].append(s['state_now'])
            pipes[i].send(('step', block))
    flush()
    flush_frames(force=True)
    for pipe in pipes:
        pipe.send(None)
    placed = np.array([r['max_placed'] for r in rows])
    summary = (f'{len(placed)} episodes  mean boxes {placed.mean():.3f}  ' +
               '  '.join(f'>={k} {np.mean(placed >= k):.1%}' for k in range(1, 5)) +
               f'  ({(time.time()-t0)/60:.1f} min, {n_workers} workers)')
    print(summary, flush=True)
    print('ms per tick: '+'  '.join(f"{k} {1e3*clock[k]/max(1, clock['ticks']):.0f}" for k in ('sim', 'encode', 'plan'))
          + f"  ({clock['ticks']} ticks)", flush=True)


if __name__ == '__main__':
    main()
