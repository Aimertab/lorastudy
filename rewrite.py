"""Generate and validate grounded English instructions for rendered reset points."""
import argparse
import base64
import json
from pathlib import Path
import math
import re
import urllib.request

from prepare import read, write

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OPENING = {'move_forward': 'Walk straight ahead', 'turn_left': 'Turn left', 'turn_right': 'Turn right'}
FORBIDDEN = re.compile(r'\b(?:then|next|after that|continue|it|there|them|this|that|these|those|here|previously|earlier|as before|again)\b|\d|\b(?:degrees?|centimet[er]+s?)\b', re.I)


def image_part(path):
    encoded = base64.b64encode(path.read_bytes()).decode()
    return {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{encoded}'}}


def completion(parts, budget, **options):
    payload = dict(messages=[{'role': 'user', 'content': parts}], temperature=0,
                   max_tokens=budget, chat_template_kwargs={'enable_thinking': False}, **options)
    request = urllib.request.Request('http://127.0.0.1:8001/v1/chat/completions',
                                    data=json.dumps(payload).encode(),
                                    headers={'Content-Type': 'application/json'})
    with OPENER.open(request, timeout=180) as response:
        return json.load(response)['choices'][0]


def generate(parts):
    return completion(parts, 180)['message']['content'].strip()


AUDIT_LABELS = {
    'A': 'passes visual and route checks',
    'B': 'opening landmark or its direction is unsupported by the first image',
    'C': 'remainder omits a route requirement, adds unsupported guidance, or changes the stop',
    'D': 'both visual anchoring and remaining route need repair',
}


def audit_rewrite(image, text, original, finished, remaining):
    prompt = f"""Check this English instruction for a robot standing in the image.
Candidate: {text}
Original route: {original}
Completed parts: {json.dumps(finished)}
Unfinished parts: {json.dumps(remaining)}
The opening landmark has to be identifiable in the photograph and on the stated side of the current view. The rest must preserve all unfinished rooms, landmarks, movement constraints and the final stopping location. A landmark named in the original remainder can be out of view. Extra unsupported route details or contradictory directions fail.
A: The image anchor and remaining route are both supported.
B: The image anchor or its stated side is unsupported, while the remaining route is supported.
C: The image anchor is supported, while the remaining route has a missing, incorrect or unsupported detail.
D: Both checks fail.
Answer with one letter."""
    response = completion([image, {'type': 'text', 'text': prompt}], 1,
                          logprobs=True, score_labels=list(AUDIT_LABELS))
    entry = response['logprobs']['content'][0]
    scores = {item['token']: item['logprob'] for item in entry['top_logprobs']}
    best = max(scores.values())
    denominator = sum(math.exp(value-best) for value in scores.values())
    result = response['message']['content']
    return dict(label=result, description=AUDIT_LABELS[result],
                choice_probability=round(math.exp(scores[result]-best)/denominator, 4))


def check(text, opening):
    if not text.startswith(opening + ' '):
        return 'missing exact action opening'
    first = re.split(r'[.!?]', text, maxsplit=1)[0][len(opening):].strip()
    if not first or not re.search(r'\b(?:the|a|an)\b', first, re.I):
        return 'missing landmark phrase in opening'
    if not re.search(r'\b(?:ahead|left|right|in front of you)\b', first, re.I):
        return 'missing egocentric landmark position'
    if re.search(r'\b(?:turn|walk|move|go|head|veer|stop)\b', first, re.I):
        return 'multiple movement directives in opening'
    if len(text.split()) < 8 or '\n' in text or text[-1] != '.':
        return 'invalid instruction format'
    banned = FORBIDDEN.search(text)
    if banned:
        return f'forbidden phrase: {banned.group()}'
    followup = text.split('.', 1)[1].strip().lower()
    if opening.startswith('Turn ') and followup.startswith(opening.lower()):
        return 'the initial movement is repeated'
    if not re.search(r'\bStop\b[^.]*\.$', text):
        return 'missing final explicit stop'
    return ''


def clean_route(text, action):
    """Repair grammar and prohibited connectors while preserving the supplied route."""
    text = re.sub(r'\bnext to\b', 'beside', text.strip(), flags=re.I)
    text = re.sub(r'\s*(?:,|\band)\s+(?:stop|wait)\b',
                  lambda match: '. Stop' if match[0].lower().endswith('stop') else '. Stop and wait',
                  text, flags=re.I)
    sentences = []
    for fragment in re.split(r'(?<=[.!?])\s+', text):
        fragment = re.sub(r'^(?:(?:and|then|next|after that)[, ]+)+', '', fragment.strip(), flags=re.I)
        if fragment:
            sentences.append(fragment[:1].upper() + fragment[1:].rstrip('.!?') + '.')
    if len(sentences) > 1 and sentences[-1] == 'Stop.' and re.match(r'^(?:Stop|Wait)\b', sentences[-2]):
        sentences.pop()
    if len(sentences) > 1 and sentences[-2] == 'Stop.' and sentences[-1].startswith('Stop and wait '):
        del sentences[-2]
    if sentences and sentences[-1].startswith('Wait '):
        sentences[-1] = 'Stop and wait ' + sentences[-1][5:]
    if action == 'move_forward' and sentences and sentences[0].lower() in {
            'walk straight ahead.', 'walk straight.', 'move forward.'}:
        sentences.pop(0)
    return ' '.join(sentences)


def remove_identical_sentences(text):
    result = []
    for sentence in re.split(r'(?<=[.!?])\s+', text):
        if not result or result[-1].casefold() != sentence.casefold():
            result.append(sentence)
    return ' '.join(result)


def ask(folder, route, cut):
    t = cut['t']
    action = route['actions'][t]
    opening = OPENING[action]
    index = cut['chunk_index'] + 1
    finished, remaining = route['chunks'][:index], route['chunks'][index:]
    upcoming = []
    for move in route['actions'][t:t+8]:
        if not upcoming or move != upcoming[-1]:
            upcoming.append(move)
    prompt = f"""Write the remaining English route for a robot starting at the CURRENT camera viewpoint.
The FIRST image is current. The SECOND image is the immediately preceding view for orientation.
Original instruction: {route['instruction']}
Finished parts: {json.dumps(finished)}
Unfinished parts in order: {json.dumps(remaining)}
Next ground truth action types, grouped by direction: {', '.join(upcoming)}.

Return only a JSON object with the keys "landmark", "side", and "route".
The landmark is a short noun phrase including an article. Pick a fixed, clearly identifiable object in the FIRST image and omit words describing its side. The side must be one of "left", "right", or "ahead", based on the position of the object in the FIRST image. The first movement is already fixed as "{opening}" and will be combined with the landmark and side by the caller.

Write "route" as the remainder AFTER the initial movement. Keep every unfinished room, landmark, directional constraint and the original exact final stopping condition. Resolve broken chunks against the complete instruction. Use the action types for immediate disambiguation. Give natural movement instructions in relation to the rooms and landmarks. Do not list micro-actions or repeat the fixed opening movement. The last sentence starts with "Stop". Leave out pronouns with unclear referents, continuation words such as then, next, after that, and continue, and all numeric angles or distances.
If the first image has no clear orientation landmark, return UNGROUNDED."""
    parts = [image_part(folder / f'frame_{t:04d}.jpg'),
             image_part(folder / f'frame_{t-1:04d}.jpg')]
    attempts = []
    for _ in range(3):
        repair = ''
        if attempts:
            last = attempts[-1]
            repair = f"\nPrevious proposal: {last['text']}\nRepair this defect: {last['error']}."
        raw = generate(parts + [{'type': 'text', 'text': prompt + repair}])
        text = ''
        if raw == 'UNGROUNDED':
            reason = 'no visual landmark'
        else:
            try:
                result = json.loads(raw.strip().removeprefix('json').strip().strip('`')
                                    .removeprefix('json').strip())
                landmark = result['landmark'].strip().rstrip('.')
                if not landmark:
                    raise ValueError('empty landmark')
                landmark = re.sub(r'^(The|An|A) ', lambda match: match[0].lower(), landmark)
                if not re.match(r'^(?:the|a|an) ', landmark):
                    landmark = 'the ' + landmark
                side = dict(left='to your left', right='to your right', ahead='in front of you')[result['side'].strip().lower()]
                if re.search(r'[.!?]|\b(?:left|right|ahead)\b', landmark, re.I):
                    raise ValueError('landmark contains a direction or sentence break')
                route_text = clean_route(result['route'], action)
                text = remove_identical_sentences(f'{opening} with {landmark} {side}. {route_text}')
                reason = check(text, opening)
            except (ValueError, KeyError, TypeError, AttributeError):
                reason = 'expected JSON with a landmark noun phrase, side (left/right/ahead), and route'
        audit = None
        if not reason:
            audit = audit_rewrite(parts[0], text, route['instruction'], finished, remaining)
            if audit['label'] != 'A':
                reason = f"visual/semantic audit: {audit['description']}"
        attempts.append(dict(text=text or raw, error=reason, raw=raw, audit=audit))
        if not reason or raw == 'UNGROUNDED':
            break
    return dict(**cut, gt_action=action, completed=finished, remaining=remaining,
                text=text if not reason else None, gt_actions=route['actions'][t:t+8], attempts=attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--retry-rejected', action='store_true')
    parser.add_argument('--retry-all', action='store_true')
    args = parser.parse_args()
    for source in sorted(args.folder.glob('*/route.json')):
        dest = source.with_name('rewrites.json')
        previous = {}
        if dest.exists():
            if not (args.retry_rejected or args.retry_all):
                continue
            previous = {candidate['t']: candidate for candidate in read(dest)}
        route = read(source)
        candidates = []
        for cut in route['cuts']:
            old = previous.get(cut['t'], {})
            if old.get('text') and not args.retry_all:
                candidates.append(old)
                continue
            candidate = ask(source.parent, route, cut)
            candidate['attempts'] = old.get('attempts', []) + candidate['attempts']
            candidates.append(candidate)
        write(dest, candidates)
        for row in candidates:
            print(route['episode'], row['t'], row['gt_action'], row['text'], flush=True)


if __name__ == '__main__':
    main()
