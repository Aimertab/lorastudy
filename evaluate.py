"""Paired closed-loop Val-Unseen evaluation for NaVILA and LLM-only adapters."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from joint import CompletionBlocked
from prepare import ROOT, SUPPORT, read, write
from train import CHECKPOINT, UPSTREAM
from route_audit import preserved_cuts


def angular_error(a, b):
    return abs((a-b+180) % 360 - 180)


def rollout(sim, episode, policy, candidates, folder, joint=False):
    from PIL import Image
    from run_navila_baseline import decode_action

    sim.reset_to(episode)
    instruction = episode.instruction.instruction_text
    if joint:
        policy.start_episode(instruction)
    frames = []
    queue = 0
    actions = 0
    triggers = []
    auto_attempts = []
    blocked_completions = 0
    eligible_resets = len(candidates)
    decisions = 0
    decoded_decisions = 0
    status = 'step_limit'
    start = time.monotonic()
    with (folder / 'trace.jsonl').open('w', buffering=1) as trace:
        while not sim.episode_over:
            if candidates:
                position, yaw = sim.agent_state()
                for i, cut in enumerate(candidates):
                    if math.dist(position, cut['position']) <= 0.40 and angular_error(yaw, cut['yaw']) <= 15:
                        instruction = cut['text']
                        frames = frames[-2:]
                        queue = 0
                        triggers.append(dict(step=actions, gt_step=cut['t'], instruction=instruction,
                                             position=list(position), position_error_m=math.dist(position, cut['position'])))
                        print(json.dumps(dict(event='reset', **triggers[-1])), file=trace)
                        candidates = candidates[i+1:]
                        break
            current = Image.fromarray(sim.last_observation()['rgb'][..., :3])
            if queue == 0:
                mode = policy.mode if joint else 'action'
                start_decision = time.monotonic()
                output = policy.action(frames, current, instruction)
                decisions += 1
                print(json.dumps(dict(event='decision', mode=mode, t=actions, raw=output,
                                      elapsed_s=time.monotonic()-start_decision)), file=trace)
                try:
                    try:
                        step = policy.decode(output) if joint else decode_action(output)
                    except CompletionBlocked:
                        blocked_completions += 1
                        print(json.dumps(dict(event='blocked_completion', t=actions, subgoal_id=policy.active,
                                              elapsed_steps=policy.steps_since_reset)), file=trace)
                        started = time.monotonic()
                        output = policy.request(frames, current, 'act', retry=True)
                        decisions += 1
                        print(json.dumps(dict(event='decision', mode='act_retry', t=actions, raw=output,
                                              elapsed_s=time.monotonic()-started)), file=trace)
                        step = policy.decode(output, 'act')
                except ValueError as error:
                    print(json.dumps(dict(event='invalid_reply', mode=mode, t=actions,
                                          reason=str(error))), file=trace)
                    status = 'unrecognized_action'
                    break
                decoded_decisions += 1
                if joint and mode == 'plan':
                    print(json.dumps(dict(event='plan', t=actions, subgoals=policy.plan)), file=trace)
                if joint and step is None:
                    before = policy.active
                    position, yaw = sim.agent_state()
                    policy.advance()
                    attempted = dict(step=actions, completed_subgoal_id=before, position=list(position),
                                     yaw=yaw, applied=False)
                    auto_attempts.append(attempted)
                    frames = frames[-2:]
                    started = time.monotonic()
                    rewrite = policy.request(frames, current, 'rewrite')
                    decisions += 1
                    print(json.dumps(dict(event='decision', mode='rewrite', t=actions, raw=rewrite,
                                          completed_subgoal_id=before,
                                          elapsed_s=time.monotonic()-started)), file=trace)
                    try:
                        step = policy.decode(rewrite, 'rewrite')
                    except ValueError as error:
                        print(json.dumps(dict(event='invalid_reply', mode='rewrite', t=actions,
                                              reason=str(error))), file=trace)
                        status = 'invalid_rewrite'
                        break
                    decoded_decisions += 1
                    attempted['applied'] = True
                    reset = dict(step=actions, subgoal_id=policy.active, instruction=policy.instruction,
                                 history_frames=len(frames), position=list(position))
                    triggers.append(reset)
                    print(json.dumps(dict(event='autonomous_reset', **reset)), file=trace)
                assert step is not None
                action, queue = step
            frames.append(current)
            sim.step(action)
            if joint:
                policy.record_step(action)
            actions += 1
            queue -= 1
            if action == 'stop':
                status = 'model_stop'
                break
    metrics = sim.evaluation_metrics()
    return dict(episode=str(episode.episode_id), scene=episode.scene_id, success=bool(metrics['success']),
                spl=float(metrics['spl']), ne=float(metrics['distance_to_goal']),
                oracle_success=bool(metrics['oracle_success']), episode_s=time.monotonic()-start,
                actions=actions, decisions=decisions, decoded_decisions=decoded_decisions,
                eligible_resets=len(policy.plan)-1 if joint and policy.plan else eligible_resets,
                resets=triggers, auto_attempts=auto_attempts, blocked_completions=blocked_completions, status=status,
                plan=policy.plan if joint else None, advances=policy.advances if joint else 0)


def add_ground_truth_diagnostics(result, route):
    """Pair triggers by order using GT coordinates only after the policy rollout."""
    predicted = result['auto_attempts']
    truth = route['cuts']
    pairs = [dict(predicted_step=a['step'], gt_step=b['t'],
                  position_error_m=math.dist(a['position'], b['position']),
                  yaw_error_deg=angular_error(a['yaw'], b['yaw']),
                  rewrite_applied=a['applied']) for a, b in zip(predicted, truth)]
    result['trigger_diagnostics'] = dict(
        reference='Val-Unseen sentence boundaries aligned to the GT replay',
        pairing='ordinal',
        truth_intermediate_nodes=len(truth), truth_subgoals=len(truth)+1,
        automatic_triggers=len(predicted), matched=pairs,
        unmatched_automatic=max(len(predicted)-len(truth), 0),
        unmatched_truth=max(len(truth)-len(predicted), 0))



def summarize_rows(rows, target):
    from collections import Counter

    if not rows:
        return
    decisions = sum(r['decisions'] for r in rows)
    result = dict(episodes=len(rows), target=target,
                  sr=statistics.mean(r['success'] for r in rows),
                  spl=statistics.mean(r['spl'] for r in rows),
                  ne=statistics.mean(r['ne'] for r in rows),
                  oracle_sr=statistics.mean(r['oracle_success'] for r in rows),
                  mean_episode_s=statistics.mean(r['episode_s'] for r in rows),
                  episodes_eligible_for_reset=sum(bool(r['eligible_resets']) for r in rows),
                  episodes_with_reset=sum(bool(r['resets']) for r in rows),
                  total_resets=sum(len(r['resets']) for r in rows),
                  decoded_decision_rate=sum(r['decoded_decisions'] for r in rows) / max(1, decisions),
                  episodes_with_decodable_plan=sum(bool(r['plan']) for r in rows),
                  predicted_subgoal_advances=sum(r['advances'] for r in rows),
                  blocked_completion_events=sum(r['blocked_completions'] for r in rows),
                  outcomes=Counter(r['status'] for r in rows))
    diagnostics = [r['trigger_diagnostics'] for r in rows if 'trigger_diagnostics' in r]
    if diagnostics:
        errors = [p['position_error_m'] for r in diagnostics for p in r['matched']]
        result['trigger_diagnostics'] = dict(
            reference=diagnostics[0]['reference'], pairing=diagnostics[0]['pairing'],
            mean_automatic_triggers=statistics.mean(r['automatic_triggers'] for r in diagnostics),
            mean_gt_intermediate_nodes=statistics.mean(r['truth_intermediate_nodes'] for r in diagnostics),
            mean_gt_subgoals=statistics.mean(r['truth_subgoals'] for r in diagnostics),
            mean_position_error_m=statistics.mean(errors) if errors else None,
            median_position_error_m=statistics.median(errors) if errors else None,
            matched_triggers=len(errors),
            unmatched_auto=sum(r['unmatched_automatic'] for r in diagnostics),
            unmatched_gt=sum(r['unmatched_truth'] for r in diagnostics))
    return result


def summaries(out, ids):
    rows = [read(p) for eid in ids if (p := out / eid / 'result.json').exists()]
    result = summarize_rows(rows, len(ids))
    if result:
        write(out / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--rewrites', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--first', type=int)
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--qwen-policy', action='store_true')
    args = parser.parse_args()
    if args.joint and (not args.adapter or args.rewrites):
        parser.error('joint evaluation requires its adapter and uses unassisted subgoal inference')
    if args.first is not None and args.first < 1:
        parser.error('--first must be positive')
    sys.path[:0] = [str(SUPPORT / 'scripts'), str(SUPPORT), str(UPSTREAM)]
    os.chdir('/root/data1/Project2/VLN-CE')

    from navigation.habitat.config import make_env
    from navigation.habitat.sim import HabitatSimulator
    from run_navila_baseline import CONFIG, RGB_OPTS, Policy

    cohort = read(ROOT / 'cohorts.json')['val_unseen'][:args.limit]
    base = CHECKPOINT
    if args.qwen_policy:
        from qwen_common import QWEN
        base = QWEN
    options = RGB_OPTS + ['habitat.task.measurements.ndtw.SPLIT=val_unseen']
    env, cfg = make_env(str(CONFIG), 'val_unseen', options)
    try:
        sim = HabitatSimulator(env)
        active = {str(ep.episode_id): ep for ep in env.episodes}
        args.out.mkdir(parents=True, exist_ok=True)
        spec = dict(cohort=cohort, base=str(base), adapter=str(args.adapter) if args.adapter else None,
                    rewrites=str(args.rewrites) if args.rewrites else None, joint=args.joint, settings=cfg)
        spec_path = args.out / 'run.json'
        if spec_path.exists() and read(spec_path) != spec:
            raise ValueError(f'incompatible run in {args.out}')
        write(spec_path, spec)
        todo = [eid for eid in cohort[:args.first] if not (args.out / eid / 'result.json').exists()]
        if todo:
            if args.qwen_policy:
                from qwen_policy import QwenPolicy
                policy = QwenPolicy(args.joint)
            else:
                policy = Policy(CHECKPOINT)
                if args.adapter:
                    from peft import PeftModel
                    adapter = PeftModel.from_pretrained(policy.model.llm, args.adapter).eval()
                    assert adapter.get_base_model() is policy.model.llm
                if args.joint:
                    from joint_policy import JointPolicy
                    policy = JointPolicy(policy)
            for eid in sorted(todo, key=lambda eid: active[eid].scene_id):
                folder = args.out / eid
                folder.mkdir(exist_ok=True)
                cuts = []
                if args.rewrites:
                    cuts = preserved_cuts(args.rewrites / eid, {}, require=True)
                result = rollout(sim, active[eid], policy, cuts, folder, args.joint)
                if args.joint:
                    reference = read(ROOT / 'val_unseen' / eid / 'route.json')
                    add_ground_truth_diagnostics(result, reference)
                write(folder / 'result.json', result)
                summaries(args.out, cohort)
                print(json.dumps(result), flush=True)
    finally:
        env.close()
    print(summaries(args.out, cohort), flush=True)


if __name__ == '__main__':
    main()
