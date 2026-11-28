"""Select R2R-CE routes, replay GT actions, and prepare NaVILA reset samples."""
import argparse
import gzip
import json
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent
DATA = Path('/root/data1/Project2/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed')
SUPPORT = Path('/root/data1/ew-backtrack-diagnostic')
SEED = 20261125
COOLDOWN_STEPS = 3
ACTIONS = ('stop', 'move_forward', 'turn_left', 'turn_right')


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def episodes(split):
    return {str(ep['episode_id']): ep for ep in read(DATA / split / f'{split}.json.gz')['episodes']}


def truth():
    return {row['episode_id']: row['chunks'] for row in (
        json.loads(line) for line in (ROOT / 'train_truth/truth.jsonl').read_text().splitlines()
    )}


def sample(train, val, chunks):
    train_scenes = {row['scene_id'] for row in train.values()}
    val_scenes = {row['scene_id'] for row in val.values()}
    assert not train_scenes & val_scenes
    rng = random.Random(SEED)
    cohorts = dict(seed=SEED, scene_counts={'train': len(train_scenes), 'val_unseen': len(val_scenes)})
    for split, dataset, count in [('train', train, 600), ('val_unseen', val, 150)]:
        ids = list(dataset)
        rng.shuffle(ids)
        selected = {}
        for eid in ids:
            row = dataset[eid]
            if split == 'train' and len(chunks.get(eid, ())) < 2:
                continue
            key = (row['scene_id'], row['trajectory_id'])
            selected.setdefault(key, eid)
            if len(selected) == count:
                break
        assert len(selected) == count
        cohorts[split] = list(selected.values())
    first = cohorts['train'][0]
    second = next(eid for eid in cohorts['train'] if train[eid]['scene_id'] != train[first]['scene_id'])
    cohorts['pilot'] = [first, second]
    manifest = ROOT / 'cohorts.json'
    if manifest.exists():
        if read(manifest) != cohorts:
            raise ValueError('sample differs from the frozen cohort')
    else:
        write(manifest, cohorts)
    return cohorts


def align(reference, positions):
    """Minimum-distance monotone alignment from sparse waypoints to action timesteps."""
    import numpy as np

    distances = np.linalg.norm(np.asarray(reference)[:, None] - np.asarray(positions)[None, :], axis=-1)
    costs = distances[0].copy()
    costs[1:] = np.inf
    parents = []
    for row in distances[1:]:
        best = 0
        indices = []
        for t in range(len(costs)):
            if costs[t] < costs[best]:
                best = t
            indices.append(best)
        costs = costs[indices] + row
        parents.append(indices)
    # The expert can stop shortly before the last sparse waypoint.
    indices = [len(positions) - 1]
    for parent in reversed(parents):
        indices.append(parent[indices[-1]])
    indices.reverse()
    return indices, [float(distances[i, t]) for i, t in enumerate(indices)]


def render(mode, folder, episodes_by_id, cohorts, chunks):
    import numpy as np
    from PIL import Image

    sys.path.insert(0, str(SUPPORT))
    from navigation.habitat.config import make_env
    from navigation.habitat.sim import HabitatSimulator

    split = 'val_unseen' if mode == 'val_unseen' else 'train'
    folder.mkdir(parents=True, exist_ok=True)
    gt = read(DATA / split / f'{split}_gt.json.gz')
    sensor = 'habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor'
    env, cfg = make_env(str(SUPPORT / 'configs/habitat_four_views_033.yaml'), split,
                        [f'{sensor}.width=512', f'{sensor}.height=512',
                         f'habitat.task.measurements.ndtw.SPLIT={split}'])
    try:
        assert cfg['forward_step_m'] == 0.25 and cfg['turn_deg'] == 15 and cfg['split'] == split
        sim = HabitatSimulator(env)
        active = {str(ep.episode_id): ep for ep in env.episodes}
        for eid in sorted(cohorts[mode], key=lambda eid: episodes_by_id[eid]['scene_id']):
            target = folder / eid
            if (target / 'route.json').exists():
                continue
            target.mkdir(exist_ok=True)
            episode = episodes_by_id[eid]
            action_ids = gt[eid]['actions']
            assert action_ids[-1] == 0 and 0 not in action_ids[:-1]
            sim.reset_to(active[eid])
            positions, yaw, forward = [], [], 0
            expert_drift = []
            for t, action in enumerate(action_ids):
                xyz, heading = sim.agent_state()
                positions.append(xyz)
                yaw.append(heading)
                expert_drift.append(float(np.linalg.norm(np.asarray(xyz) - gt[eid]['locations'][forward])))
                rgb = np.asarray(sim.last_observation()['rgb'], dtype=np.uint8)[..., :3]
                Image.fromarray(rgb).save(target / f'frame_{t:04d}.jpg', quality=90)
                sim.step(ACTIONS[action])
                forward += action == 1
            metric = sim.evaluation_metrics()
            aligned, errors = align(episode['reference_path'], positions)
            instruction = episode['instruction']['instruction_text'].strip()
            agenda = chunks.get(eid, ())
            if split == 'val_unseen':
                # This split has no local FG-R2R annotations. Align sentence boundaries by progress.
                sentences = re.split(r'(?<=[.!?])\s+', instruction)
                last = len(aligned)-1
                agenda = [dict(index=i, text=sentence, end=round((i+1)*last/len(sentences)))
                          for i, sentence in enumerate(sentences)]
            cuts = []
            for chunk in agenda[:-1]:
                index = chunk['end']
                t = aligned[index]
                if 0 < t < len(action_ids)-1 and errors[index] <= 0.75 and (not cuts or t > cuts[-1]['t']):
                    cuts.append(dict(t=t, chunk_index=chunk['index'], waypoint=index,
                                     distance=errors[index], position=positions[t], yaw=yaw[t]))
            write(target / 'route.json', dict(
                episode=eid, trajectory=episode['trajectory_id'], scene=episode['scene_id'],
                instruction=instruction, chunks=[c['text'] for c in agenda],
                cuts=cuts, actions=[ACTIONS[a] for a in action_ids], aligned=aligned, errors=errors,
                positions=positions, yaw=yaw, gt_max_replay_drift=max(expert_drift),
                gt_success=bool(metric['success']), gt_ne=float(metric['distance_to_goal'])))
            print(eid, len(action_ids), len(cuts), round(max(expert_drift), 3), metric['success'], flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['sample', 'pilot', 'review', 'train', 'val_unseen'])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    chunks = truth()
    train, val = episodes('train'), episodes('val_unseen')
    cohorts = sample(train, val, chunks)
    if args.mode == 'review':
        # Limit the pilot to 24 trajectories and at most 48 annotated boundaries.
        ids = cohorts['pilot'].copy()
        budget = 48 - sum(len(chunks[eid])-1 for eid in ids)
        for eid in cohorts['train']:
            if eid in ids:
                continue
            cost = len(chunks[eid])-1
            if cost > budget - (23-len(ids)):
                continue
            ids.append(eid)
            budget -= cost
            if len(ids) == 24:
                break
        assert len(ids) == 24
        manifest = ROOT / 'review_cohort.json'
        selection = dict(seed=SEED, episodes=ids, scene_count=len({train[eid]['scene_id'] for eid in ids}),
                         annotated_boundaries=48-budget, source='train')
        if manifest.exists():
            assert read(manifest) == selection
        else:
            write(manifest, selection)
        cohorts['review'] = ids
    if args.mode != 'sample':
        os.chdir('/root/data1/Project2/VLN-CE')
        render(args.mode, args.out or ROOT / args.mode,
               val if args.mode == 'val_unseen' else train, cohorts,
               {} if args.mode == 'val_unseen' else chunks)


if __name__ == '__main__':
    main()
