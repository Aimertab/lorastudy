"""Compute paired comparisons on the complete, frozen Val-Unseen cohort."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import random
import statistics

from prepare import ROOT, SEED, read, write
from evaluate import summarize_rows

UNASSISTED = ['base', 'original', 'mixed', 'joint']
ARMS = UNASSISTED + ['original_oracle', 'mixed_oracle']
PAIRS = [('joint', 'mixed'), ('joint', 'base'), ('joint', 'original'), ('original', 'base'), ('mixed_oracle', 'base'), ('mixed', 'original'),
         ('mixed_oracle', 'mixed'), ('mixed_oracle', 'original'),
         ('mixed_oracle', 'original_oracle'), ('original_oracle', 'original')]


def paired(rows, left, right):
    deltas = defaultdict(list)
    gained = lost = retained = 0
    if len(rows[left]) != len(rows[right]):
        raise ValueError(f"unpaired results: {left} vs {right}")
    for a, b in zip(rows[left], rows[right]):
        assert a['episode'] == b['episode'] and a['scene'] == b['scene']
        gained += bool(a['success'] and not b['success'])
        lost += bool(b['success'] and not a['success'])
        retained += bool(b['success'] and a['success'])
        deltas[a['scene']].append([float(a[m])-float(b[m]) for m in ('success', 'spl', 'ne')])
    rng = random.Random(SEED)
    clouds = [statistics.mean(delta[i] for scene in deltas.values() for delta in scene) for i in range(3)]
    boot = [[], [], []]
    groups = list(deltas.values())
    for _ in range(5000):
        sample = [delta for group in rng.choices(groups, k=len(groups)) for delta in group]
        for i in range(3):
            boot[i].append(statistics.mean(delta[i] for delta in sample))
    metrics = {}
    for i, metric in enumerate(('sr', 'spl', 'ne')):
        ordered = sorted(boot[i])
        metrics[metric] = dict(delta=clouds[i], scene_bootstrap_95ci=[ordered[125], ordered[4874]])
    flips = gained + lost
    p = min(1.0, 2 * sum(math.comb(flips, k) for k in range(min(gained, lost)+1)) / 2**flips)
    previously_successful = retained + lost
    return dict(gained=gained, lost=lost, retained_successes=retained,
                previous_successes=previously_successful,
                retention_rate=retained / previously_successful if previously_successful else None,
                mcnemar_exact_p=p, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eval_dir', type=Path)
    parser.add_argument('--first', type=int)
    parser.add_argument('--qwen', action='store_true')
    args = parser.parse_args()
    ids = read(ROOT / 'cohorts.json')['val_unseen']
    if args.first is not None:
        if not 1 <= args.first < len(ids):
            parser.error('--first must be smaller than the full evaluation cohort')
        ids = ids[:args.first]
        rows = {arm: [read(args.eval_dir / arm / eid / 'result.json') for eid in ids] for arm in UNASSISTED}
        write(args.eval_dir / 'preliminary.json', dict(
            episodes=len(ids), cohort=ids, exploratory=True,
            summaries={arm: summarize_rows(rows[arm], len(ids)) for arm in UNASSISTED},
            joint_vs_mixed=dict(
                sr_delta=statistics.mean(a['success']-b['success'] for a, b in zip(rows['joint'], rows['mixed'])),
                spl_delta=statistics.mean(a['spl']-b['spl'] for a, b in zip(rows['joint'], rows['mixed'])),
                ne_delta=statistics.mean(a['ne']-b['ne'] for a, b in zip(rows['joint'], rows['mixed'])))))
        return
    arms = UNASSISTED if args.qwen else ARMS
    rows = {arm: [read(args.eval_dir / arm / eid / 'result.json') for eid in ids] for arm in arms}
    comparisons = {f'{a}_vs_{b}': paired(rows, a, b) for a, b in PAIRS if a in rows and b in rows}
    primary = 'mixed_vs_original' if args.qwen else 'mixed_oracle_vs_original_oracle'
    result = comparisons[primary]
    sr = result['metrics']['sr']
    output = dict(episodes=len(ids), summaries={arm: read(args.eval_dir / arm / 'summary.json') for arm in arms},
                  paired=comparisons, joint_unassisted_comparison='joint_vs_mixed', primary=dict(comparison=primary, metric='sr', alpha=0.05,
                      positive_scene_bootstrap_95ci=sr['scene_bootstrap_95ci'][0] > 0,
                      significant_positive_sr_gain=sr['scene_bootstrap_95ci'][0] > 0
                      and result['mcnemar_exact_p'] < 0.05))
    write(args.eval_dir / 'comparison.json', output)


if __name__ == '__main__':
    main()
