"""Convert reset segments into the native LazyVLNCEDataset JSON format."""
import argparse
from collections import Counter
from pathlib import Path
import random

from prepare import COOLDOWN_STEPS, SEED, read, write
from route_audit import preserved_cuts

ANSWERS = {'move_forward': ('move forward', 25, 'cm'),
           'turn_left': ('turn left', 15, 'degree'),
           'turn_right': ('turn right', 15, 'degree')}
STOP = 'I think I should stop because I have finished the instruction.'
ACTION_BY_ANSWER = {STOP: ('stop', 1)}
for action, (phrase, stride, unit) in ANSWERS.items():
    for repetitions in range(1, 4):
        ACTION_BY_ANSWER[f'The next action is {phrase} {stride * repetitions} {unit}.'] = (action, repetitions)


def validate_action_replay(route, rows):
    expanded = []
    for t, size, row in rows:
        action, repetitions = ACTION_BY_ANSWER[row['a']]
        if t != len(expanded) or repetitions != size:
            raise ValueError(f'discontinuous action export for episode {route["episode"]} at {t}')
        expanded.extend([action] * repetitions)
    if expanded != route['actions'] or not expanded or expanded[-1] != 'stop' or 'stop' in expanded[:-1]:
        raise ValueError(f'action export changed the GT trajectory or terminal stop for {route["episode"]}')


def samples(route, cuts, folder, decisions=None):
    actions = route['actions']
    boundaries = [(0, route['instruction']), *[(cut['t'], cut['text']) for cut in cuts]]
    boundaries.append((len(actions), None))
    rows = []
    for (start, instruction), (end, _) in zip(boundaries, boundaries[1:]):
        t = start
        while t < end:
            action = actions[t]
            size = 1
            if decisions is not None:
                size = decisions[t]
            elif action != 'stop':
                while size < 3 and t + size < end and actions[t + size] == action:
                    size += 1
            if action == 'stop':
                answer = STOP
            else:
                phrase, stride, unit = ANSWERS[action]
                answer = f'The next action is {phrase} {stride * size} {unit}.'
            # Write only a prefix visible to this decision. Native sampling pads to eight frames.
            frames = [str(folder / f'frame_{k:04d}.jpg') for k in range(max(0, start-2), t+1)]
            rows.append((t, size, dict(video_id=f"{route['episode']}_{start}", frames=frames, q=instruction, a=answer)))
            t += size
    return rows


def export(folder, out, pilot=False, require_route_audit=False):
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    baseline, mixture = [], []
    coverage = Counter()
    checks_file = folder / 'spot_checks.json'
    excluded = read(checks_file) if checks_file.exists() else {}


    routes, drift_exclusions = [], []
    for path in sorted(folder.glob('*/route.json')):
        route = read(path)
        if not route['gt_success']:
            coverage['failed_gt_routes'] += 1
        elif route['gt_max_replay_drift'] > 0.25:
            drift_exclusions.append(route['episode'])
        else:
            routes.append(route)

    accepted = []
    eligible_by_episode = {}
    for route in routes:
        target = folder / route['episode']
        if not (target / 'rewrites.json').exists():
            raise ValueError(f'missing rewrites for {target}')
        candidates = preserved_cuts(target, excluded, require=require_route_audit)
        cuts = []
        for cut in candidates:
            previous = cuts[-1]['t'] if cuts else 0
            if cut['t'] - previous >= COOLDOWN_STEPS:
                cuts.append(cut)
            else:
                coverage['reset_points_merged_for_cooldown'] += 1
        eligible_by_episode[route['episode']] = cuts
        if cuts:
            accepted.append(route['episode'])
        coverage['qualifying_cuts'] += len(cuts)
    # Retaining full episodes preserves original transitions and terminal-stop supervision.
    rng.shuffle(accepted)
    reset_count = len(accepted) if pilot else round(0.7 * len(routes))
    reset_ids = set(accepted[:reset_count])
    coverage['target_reset_routes'] = reset_count
    coverage['routes_with_eligible_resets'] = len(accepted)
    for route in routes:
        target = folder / route['episode']
        cuts = eligible_by_episode[route['episode']]
        sliced = samples(route, cuts if route['episode'] in reset_ids else [], target)
        original = samples(route, [], target, {t: n for t, n, _ in sliced})
        validate_action_replay(route, sliced)
        validate_action_replay(route, original)
        coverage['gt_action_replay_exact_routes'] += 1
        assert [(t, n, r['a']) for t, n, r in sliced] == [(t, n, r['a']) for t, n, r in original]
        baseline.extend(row for _, _, row in original)
        mixture.extend(row for _, _, row in sliced)
        coverage['reset_routes' if route['episode'] in reset_ids else 'full_routes'] += 1
        coverage['rewritten_rows'] += sum(row['q'] != route['instruction'] for _, _, row in sliced)
    order = list(range(len(baseline)))
    rng.shuffle(order)
    write(out / 'original.json', [baseline[i] for i in order])
    write(out / 'mixed.json', [mixture[i] for i in order])
    report = dict(coverage, rows=len(order), route_audit_required=require_route_audit,
                  cooldown_primitive_steps=COOLDOWN_STEPS,
                  replay_drift_excluded_episodes=drift_exclusions)
    write(out / 'coverage.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--require-route-audit', action='store_true')
    args = parser.parse_args()
    export(args.folder.resolve(), args.out, args.pilot, args.require_route_audit)
