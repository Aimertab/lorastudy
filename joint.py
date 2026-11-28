"""Matched targets for model-driven subgoal completion and instruction rewriting."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re

from export import ACTION_BY_ANSWER, STOP
from prepare import COOLDOWN_STEPS, SEED, read, write
from rewrite import OPENING, check

COMPLETE = 'subgoal_complete'
COMPLETION_REPEAT = 2


class CompletionBlocked(ValueError):
    pass
ACTION_FORMAT = (
    f'Use the native action format, for example "The next action is turn left 15 degree." '
    f'The terminal action is "{STOP}".'
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def prompt(instruction, mode, remaining=None, active=0, frames=8, *, can_complete=False, retry=False):
    history = '<image>\n' * (frames-1)
    question = (
        f'Imagine you are a robot programmed for navigation tasks. You have been given a video '
        f'of historical observations {history}, and current observation <image>\n. '
        f'Your assigned task is: "{instruction}"\n[MODE: {mode.upper()}]\n'
    )
    if mode == 'plan':
        return question + (
            'Split the route into ordered, executable subgoals, preserving all required rooms, landmarks and '
            'the final stop. Return one JSON object with event "plan", subgoals (a list of strings), '
            'subgoal_id 0, and action (the immediate action as a string). ' + ACTION_FORMAT
        )
    question += f'Current subgoal_id: {active}. Ordered subgoals still to execute: {compact(remaining)}. '
    if mode == 'rewrite':
        return question + (
            'A previous subgoal was completed. The task above is the original route and the listed subgoals '
            'are the remaining route. Write a new self-contained English instruction anchored to a visible '
            'landmark and the current camera direction. Its first movement must match the immediate action. '
            'Preserve the required rooms, landmarks, and final stopping location. Leave out references to '
            'completed steps, continuation words, and numeric distances or angles. Return one JSON object '
            'with event "rewrite", subgoal_id, instruction, and action in that order. Generate the instruction before deciding the action. ' + ACTION_FORMAT
        )
    if mode != 'act':
        raise ValueError(f'invalid prompt mode {mode}')
    question += 'Execute the first listed subgoal from this view. '
    if can_complete:
        question += ('Completion is enabled. If the current subgoal is reached and another remains, '
                     'return event "subgoal_complete" and subgoal_id only. Otherwise give an action. ')
    else:
        question += 'Completion is disabled. Keep executing and output an action. '
    if retry:
        question += 'The last response requested a disabled completion. Output an action now. '
    return question + (
        'For an action return JSON with event "act", subgoal_id and action. '
        'Only use the terminal action when the final stopping condition is met. ' + ACTION_FORMAT
    )


def plan_for(route, starts):
    """Use the kept reset points as executable boundaries, merging the intervening FG clauses."""
    points = {cut['t']: cut['chunk_index']+1 for cut in route['cuts']}
    chunks = route['chunks']
    selected = [0] + [points[t] for t in starts[1:]] + [len(chunks)]
    if not chunks:
        return [route['instruction']]
    if any(a >= b for a, b in zip(selected, selected[1:])):
        raise ValueError(f'invalid subgoal boundaries in {route["episode"]}')
    plan = [clause(chunks[a:b]) for a, b in zip(selected, selected[1:])]
    assert all(plan)
    return plan


def clause(parts):
    text = ' '.join(p.strip().rstrip(' ,.;') for p in parts if p.strip())
    text = re.sub(r'^(?:and|then|next|after that)\s+', '', text, flags=re.I).strip()
    return text[0].upper() + text[1:] + '.' if text else ''


def decode(raw, mode, active, plan, *, can_complete=True):
    data = json.loads(raw)
    if not isinstance(data, dict) or type(data.get('subgoal_id')) is not int or data['subgoal_id'] != active:
        raise ValueError('wrong or missing current subgoal index')
    event = data.get('event')
    fields = {'event', 'subgoal_id'}
    if mode == 'act' and event == COMPLETE:
        if not can_complete or active >= len(plan)-1:
            raise CompletionBlocked('completion blocked by cooldown or final subgoal')
        if data.keys() != fields:
            raise ValueError('unexpected intermediate completion fields')
        return data, None
    expected_event = {'plan': 'plan', 'act': 'act', 'rewrite': 'rewrite'}[mode]
    fields.add('action')
    if mode == 'plan':
        fields.add('subgoals')
    if mode == 'rewrite':
        fields.add('instruction')
    if event != expected_event or data.keys() != fields:
        raise ValueError('unexpected navigation reply fields')
    if mode == 'plan':
        plan = data['subgoals']
        if not isinstance(plan, list) or not 1 <= len(plan) <= 32 or not all(
                isinstance(part, str) and part.strip() for part in plan):
            raise ValueError('invalid subgoal list')
    action = data['action']
    if not isinstance(action, str) or action not in ACTION_BY_ANSWER:
        raise ValueError('unrecognized native action label')
    primitive, repetitions = ACTION_BY_ANSWER[action]
    if primitive == 'stop' and (mode == 'rewrite' or active != len(plan)-1):
        raise ValueError('stop before the last subgoal')
    if mode == 'rewrite':
        if list(data).index('instruction') > list(data).index('action'):
            raise ValueError('the rewritten instruction must be generated before the action')
        text = data['instruction']
        if not isinstance(text, str) or check(text, OPENING[primitive]):
            raise ValueError('rewritten instruction format or first action does not match')
    return data, (primitive, repetitions)


def index_for_joint(path, action_indices, smoke=False):
    rows = read(path)
    count = len(read(path.with_name('mixed.json')))
    transition = list(range(count, len(rows)))
    if not transition:
        raise ValueError('missing explicit subgoal-completion supervision')
    if smoke:
        targets = [json.loads(row['a']) for row in rows[:count]]
        return [next(i for i, t in enumerate(targets) if t['event'] == 'plan'),
                transition[0],
                next(i for i, t in enumerate(targets) if t['event'] == 'rewrite'),
                next(i for i, t in enumerate(targets) if t['action'] == STOP)]
    # Retain both the number and order of matched action examples.
    transition *= COMPLETION_REPEAT
    rng = random.Random(SEED)
    rng.shuffle(transition)
    flags = [False]*len(action_indices) + [True]*len(transition)
    rng.shuffle(flags)
    acts, events = iter(action_indices), iter(transition)
    return [next(events if flag else acts) for flag in flags]


def make_targets(source, routes, output):
    routes = routes.resolve()
    standard = read(source)
    groups = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(standard):
        episode, start = row['video_id'].split('_')
        t = int(Path(row['frames'][-1]).stem.split('_')[1])
        groups[episode][int(start)].append((t, index, row))
    base_rows = [None] * len(standard)
    completion_rows = []
    for episode, clips in groups.items():
        route_folder = routes / episode
        route = read(route_folder / 'route.json')
        starts = sorted(clips)
        assert starts[0] == 0
        assert all(b-a >= COOLDOWN_STEPS for a,b in zip(starts, starts[1:]))
        plan = plan_for(route, starts)
        assert len(plan) == len(starts)
        previous_instruction = None
        for active, start in enumerate(starts):
            rows = sorted(clips[start])
            assert rows[0][0] == start
            instruction = rows[0][2]['q']
            if active:
                prev_start = starts[active-1]
                event = dict(event=COMPLETE, subgoal_id=active-1)
                raw_event = compact(event)
                assert decode(raw_event, 'act', active-1, plan)[1] is None
                completion_rows.append(dict(
                    video_id=f'{episode}_{prev_start}',
                    frames=[str(route_folder / f'frame_{t:04d}.jpg') for t in range(max(0, prev_start-2), start+1)],
                    q=prompt(previous_instruction, 'act', plan[active-1:], active-1, can_complete=True), a=raw_event))
            for t, index, row in rows:
                mode = 'act' if t != start else 'rewrite' if active else 'plan'
                target = dict(event=mode, subgoal_id=active)
                context = row['q']
                if mode == 'plan':
                    target['subgoals'] = plan
                if mode == 'rewrite':
                    context = route['instruction']
                    target['instruction'] = instruction
                target['action'] = row['a']
                answer = compact(target)
                assert decode(answer, mode, active, plan)[1] == ACTION_BY_ANSWER[row['a']]
                allowed = active < len(plan)-1 and t-start >= COOLDOWN_STEPS
                base_rows[index] = dict(row, q=prompt(context, mode, plan[active:], active,
                                                      can_complete=allowed), a=answer)
            previous_instruction = instruction
    assert all(base_rows)
    write(output, base_rows+completion_rows)
    print(dict(action_rows=len(base_rows), completion_rows=len(completion_rows),
               trajectories=len(groups)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('routes', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    make_targets(args.source, args.routes, args.output)
