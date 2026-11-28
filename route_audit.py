"""Check that re-anchored instructions retain the original route and destination."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from prepare import read, write
from rewrite import completion

VERSION = 1


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def rule_failure(text, remaining):
    rest = text.split('.', 1)[-1].strip().lower()
    heading = re.match(r'^Turn (left|right)\b', text)
    repeated = re.match(r'^(?:turn (?:(?:to |toward )(?:the )?)?|slight(?:ly)? |veer |bear |take a )(left|right)\b',
                        rest)
    if heading and repeated and heading[1] == repeated[1]:
        return 'the opening turn is immediately repeated'
    expected = ' '.join(remaining).lower()
    # A bare Stop is sufficient only when the original remainder also has no location.
    if rest == 'stop.' and not re.fullmatch(r'[\s,.]*(?:(?:and|stop|wait|halt)\b[\s,.]*)+', expected):
        return 'the route was reduced to Stop, losing an unfinished condition'
    return ''


def vote(prompt, keep):
    other = 'B' if keep == 'A' else 'A'
    message = (f'{prompt}\nChoose one letter.\n'
               + '\n'.join(f'{label}: {meaning}' for label, meaning in sorted([
                   (keep, 'All original unfinished constraints and the destination and stop are preserved.'),
                   (other, 'A requirement is missing or changed, the stop shifted, or preservation is unclear.'),
               ])))
    response = completion([{'type': 'text', 'text': message}], 1, logprobs=True, score_labels=['A', 'B'])
    scores = {item['token']: item['logprob']
              for item in response['logprobs']['content'][0]['top_logprobs']}
    return dict(kept=response['message']['content'] == keep, keep_label=keep,
                log_odds=round(scores[keep]-scores[other], 4))


def assess(route, cut):
    text, t = cut['text'], cut['t']
    candidate = dict(t=t, sha256=digest(text), passed=False)
    reason = rule_failure(text, cut['remaining'])
    if reason:
        return dict(candidate, reason=reason)
    first_motion = route['actions'][t]
    future = route['actions'][t:t+12]
    context = f"""You are checking equivalence of two navigation directions starting at a reset.
Original full direction: {route['instruction']}
Original clauses already complete: {json.dumps(cut['completed'])}
Original clauses still required: {json.dumps(cut['remaining'])}
Immediate verified movement: {first_motion}
Upcoming verified action types: {json.dumps(future)}
Candidate rewrite: {text}

Ignore the new first-sentence visual anchor as a route destination. That clause sets the robot's immediate movement and identifies the view. Use the full original direction to interpret fragments and pronouns in the unfinished clauses. Require the same remaining destination, room transitions, navigation landmarks, qualitative directions, side or order conditions, and exact terminal condition. “Stop” may use the named destination of the directly preceding instruction, but must not leave out the exact required location. A hardware adjustment required by the listed GT movements can be stated without changing the goal. Any unsupported detour, repeated maneuver, or altered endpoint is a rejection."""
    endpoint = vote(context + '\nCheck destination identity and where and when to stop first, then all route constraints.', 'B')
    if not endpoint['kept']:
        return dict(candidate, reason='destination, stop, or route constraint did not pass',
                    endpoint=endpoint)
    constraints = vote(context + '\nCompare each unfinished route constraint against the rewrite individually.', 'A')
    return dict(candidate, passed=constraints['kept'],
                reason='' if constraints['kept'] else 'remaining route constraints did not pass',
                endpoint=endpoint, constraints=constraints)


def preserved_cuts(target, spot_issues, require=False):
    rewrites = [c for c in read(target / 'rewrites.json')
                if c['text'] and f"{target.name}/{c['t']}" not in spot_issues]
    source = target / 'route_audit.json'
    if not source.exists():
        if require:
            raise ValueError(f'missing route equivalence audit for {target}')
        return rewrites
    result = read(source)
    assert result['version'] == VERSION
    records = {c['t']: c for c in result['cuts']}
    assert len(records) == len(rewrites), f'route audit does not match the set of drafts for {target}'
    kept = []
    for cut in rewrites:
        evidence = records[cut['t']]
        if evidence['sha256'] != digest(cut['text']):
            raise ValueError(f'route draft changed after audit: {target}/{cut["t"]}')
        if evidence['passed']:
            kept.append(cut)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    notes = args.folder / 'spot_checks.json'
    spot_issues = read(notes) if notes.exists() else {}
    for path in sorted(args.folder.glob('*/route.json')):
        target = path.parent
        out = target / 'route_audit.json'
        if out.exists() and not args.probe:
            preserved_cuts(target, spot_issues, require=True)
            continue
        route = read(path)
        records = []
        for cut in read(target / 'rewrites.json'):
            known = f"{target.name}/{cut['t']}" in spot_issues
            if not cut['text'] or (known and not args.probe):
                continue
            result = assess(route, cut)
            records.append(result)
            if args.probe:
                print(target.name, cut['t'], 'known_issue' if known else 'retained', result, flush=True)
        if not args.probe:
            write(out, dict(version=VERSION, cuts=records))
            print(target.name, len(records), sum(c['passed'] for c in records), flush=True)


if __name__ == '__main__':
    main()
