"""Produce and verify a frozen pre-training review of 20 paired reset samples."""
import argparse
import base64
from datetime import datetime
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import random

from joint import ACTION_BY_ANSWER, COMPLETE, COMPLETION_REPEAT, plan_for
from prepare import COOLDOWN_STEPS, ROOT, SEED, read, write

DATA = ROOT / 'native'
JOINT = DATA / 'mixed_joint.json'
PREVIEW = ROOT / 'joint_pair_review.json'
HTML = ROOT / 'joint_pair_review.html'
STATUS = ROOT / 'joint_review_status.json'
APPROVAL = ROOT / 'joint_training_approved.json'
SIZE = 20


def fingerprint():
    paths = [DATA / f'{arm}.json' for arm in ('original', 'mixed', 'mixed_joint')]
    paths.extend(ROOT / name for name in ('joint.py', 'joint_policy.py', 'export.py', 'prepare.py', 'evaluate.py', 'qwen_common.py'))
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}


def event_key(row):
    t = int(Path(row['frames'][-1]).stem.split('_')[1])
    return row['video_id'].split('_')[0], t


def build():
    rows = read(JOINT)
    n_actions = len(read(DATA / 'mixed.json'))
    groups = {}
    rewrite_by_point = {}
    for i, row in enumerate(rows[:n_actions]):
        active = json.loads(row['a'])
        if active['event'] == 'rewrite':
            rewrite_by_point[event_key(row)] = i
        if active['event'] in ('plan', 'rewrite'):
            eid, t = event_key(row)
            groups.setdefault(eid, []).append(t)
    pairs = []
    for i, event in enumerate(rows[n_actions:], start=n_actions):
        selected = json.loads(event['a'])
        assert selected['event'] == COMPLETE
        eid, t = event_key(event)
        target = rewrite_by_point[eid, t]
        rewrite = rows[target]
        answer = json.loads(rewrite['a'])
        folder = ROOT / 'train' / eid
        route = read(folder / 'route.json')
        by_step = {r['t']: r for r in read(folder / 'rewrites.json')}
        verified = {r['t']: r for r in read(folder / 'route_audit.json')['cuts']}
        source = by_step[t]
        assert verified[t]['passed'] and verified[t]['sha256'] == sha256(source['text'].encode()).hexdigest()
        assert answer['instruction'] == source['text']
        primitive, amount = ACTION_BY_ANSWER[answer['action']]
        assert route['actions'][t:t+amount] == [primitive]*amount
        assert answer['subgoal_id'] == selected['subgoal_id']+1
        assert len(rewrite['frames']) == 3 and event['frames'][-1] == rewrite['frames'][-1]
        assert '[MODE: ACT]' in event['q'] and '[MODE: REWRITE]' in rewrite['q']
        assert t-int(event['video_id'].split('_')[1]) >= COOLDOWN_STEPS
        plan = plan_for(route, sorted(groups[eid]))
        pairs.append(dict(episode=eid, scene=route['scene'], t=t,
                          original=route['instruction'], subgoals=plan,
                          remaining=plan[answer['subgoal_id']:], primitive=primitive,
                          completion_index=i, rewrite_index=target, gt_actions=route['actions'][t:t+8],
                          before=event, after=rewrite, teacher=source,
                          route_audit=verified[t]))
    if len(pairs) < SIZE:
        raise RuntimeError(f'only {len(pairs)} audited completion-rewrite pairs available')
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    selected = []
    # Include each observed first action before filling from the seeded order.
    for action in ('move_forward', 'turn_left', 'turn_right'):
        candidate = next((pair for pair in pairs if pair['primitive'] == action), None)
        if candidate:
            selected.append(candidate)
    ids = {(r['episode'], r['t']) for r in selected}
    for pair in pairs:
        if len(selected) == SIZE:
            break
        key = pair['episode'], pair['t']
        if key not in ids:
            selected.append(pair)
            ids.add(key)
    assert len(selected) == SIZE
    write(PREVIEW, dict(fingerprint=fingerprint(), cooldown_primitive_steps=COOLDOWN_STEPS,
                        completion_sampling_multiplier=COMPLETION_REPEAT,
                        eligible_pairs=len(pairs), pairs=selected))
    print(f'Selected {SIZE} matched pairs from {len(pairs)} audited boundaries.', flush=True)


def validate(backend):
    preview = read(PREVIEW)
    rows = read(JOINT)
    indices = [pair[key] for pair in preview['pairs'] for key in ('completion_index', 'rewrite_index')]
    if backend == 'navila':
        import sys
        sys.path.insert(0, '/root/data1/NaVILA')
        from transformers import AutoImageProcessor, AutoTokenizer
        from llava import conversation
        from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
        from llava.train.args import DataArguments
        from joint_dataset import JointNavigationDataset
        from train import CHECKPOINT

        args = DataArguments(num_video_frames=8, image_aspect_ratio='resize', is_multimodal=True)
        tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT/'llm'), local_files_only=True)
        args.image_processor = AutoImageProcessor.from_pretrained(str(CHECKPOINT/'vision_tower'), local_files_only=True)
        conversation.default_conversation = conversation.conv_templates['llama_3']
        dataset = JointNavigationDataset(str(JOINT),'',tokenizer,args,None)
        for i in indices:
            entry = dataset[i]
            assert (entry['input_ids']==IMAGE_TOKEN_INDEX).sum() == 8
            assert tuple(entry['image'].shape) == (8,3,384,384)
            labels = entry['labels'][entry['labels'] != IGNORE_INDEX]
            assert tokenizer.decode(labels,skip_special_tokens=True).strip() == rows[i]['a']
    else:
        from transformers import AutoProcessor
        from qwen_common import QWEN
        from qwen_train import NavigationRows

        proc = AutoProcessor.from_pretrained(str(QWEN), local_files_only=True)
        dataset = NavigationRows(JOINT, indices, proc, True)
        for j, i in enumerate(indices):
            encoded, answer = dataset[j]
            assert encoded['image_grid_thw'].shape[0] == 8
            assert encoded['attention_mask'].shape == encoded['input_ids'].shape
            assert answer == rows[i]['a']
    proof = dict(backend=backend, paired_examples=len(indices)//2,
                 rows=len(indices), preview_sha256=sha256(PREVIEW.read_bytes()).hexdigest())
    write(ROOT / f'joint_pair_review_{backend}_validation.json', proof)
    print(proof, flush=True)


def escape_json(value):
    return escape(json.dumps(value, ensure_ascii=False, indent=2))


def render_pair(pair):
    event, rewrite = pair['before'], pair['after']
    frames = []
    for path in rewrite['frames']:
        jpg = base64.b64encode(Path(path).read_bytes()).decode()
        frames.append(f'<figure><img loading="lazy" src="data:image/jpeg;base64,{jpg}" alt="{Path(path).stem}">'
                      f'<figcaption>{Path(path).stem}</figcaption></figure>')
    return f"""
<article><h2>轨迹 {pair['episode']} · 步 {pair['t']} · {escape(pair['primitive'])}</h2>
<p>完成判断读入 {len(event['frames'])} 张候选历史帧，NaVILA 均匀采样到八帧。重写仅读入下列三张真实帧，其他帧位填充。</p>
<div class="images">{''.join(frames)}</div>
<dl>
<dt>原任务</dt><dd>{escape(pair['original'])}</dd>
<dt>弹掉一项后的剩余子目标</dt><dd><ol>{''.join(f'<li>{escape(t)}</li>' for t in pair['remaining'])}</ol></dd>
<dt>完成判断标签</dt><dd><pre>{escape_json(json.loads(event['a']))}</pre></dd>
<dt>重写与首步 GT 标签</dt><dd><pre>{escape_json(json.loads(rewrite['a']))}</pre></dd>
</dl>
<p>英文指令来自 Qwen3.5-9B 的当前视角重写，并通过独立路线复核。动作标签已与同一步的原 GT 对齐。</p>
<details><summary>查看实际提示词和大模型生成记录</summary>
<h3>完成判断 Prompt</h3><pre>{escape(event['q'])}</pre>
<h3>重写 Prompt</h3><pre>{escape(rewrite['q'])}</pre>
<h3>视角重写审计</h3><pre>{escape_json(pair['route_audit'])}</pre>
<h3>大模型生成记录</h3><pre>{escape_json(pair['teacher']['attempts'])}</pre>
</details></article>
"""


def validated_preview():
    preview = read(PREVIEW)
    if preview['fingerprint'] != fingerprint():
        raise RuntimeError('reviewed training inputs changed')
    expected = sha256(PREVIEW.read_bytes()).hexdigest()
    evidence = read(ROOT / 'joint_pair_review_navila_validation.json')
    assert evidence['preview_sha256'] == expected and evidence['paired_examples'] == SIZE
    return preview, expected


def publish():
    preview, expected = validated_preview()
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>完成判断与指令重写抽检</title>
<style>
body {{font:16px/1.55 system-ui,sans-serif;background:#eef4f3;color:#162f2d;margin:0}}
main {{max-width:1050px;margin:auto;padding:24px 16px}}article {{padding:18px 22px;margin:16px 0;border:1px solid #cedcda;border-radius:9px;background:white}}
.images {{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure {{margin:0}}img {{width:100%;aspect-ratio:1}}
dt {{font-weight:bold;margin-top:10px}}dd {{margin:3px 0}}pre {{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7f6;padding:8px}}
</style><body><main><h1>完成判断与指令重写抽检</h1>
<p>从 {preview['eligible_pairs']} 个通过复核的重置节点中固定抽取 20 对。NaVILA 校验了 40 条模型输入和监督目标。</p>
<p>完成事件双倍采样。冷却为 {COOLDOWN_STEPS} 个仿真原子动作，最后一项目标禁用完成触发。</p>
{''.join(render_pair(p) for p in preview['pairs'])}</main></body></html>"""
    temp = HTML.with_suffix('.tmp')
    temp.write_text(page,encoding='utf-8')
    temp.replace(HTML)
    write(STATUS, dict(status='awaiting_confirmation', ready_at=datetime.now().astimezone().isoformat(timespec='seconds'),
                       report=str(HTML), preview_sha256=expected, pairs=SIZE))
    print('20 pairs validated and published. Awaiting user confirmation.', flush=True)


def verify_approval():
    preview = read(PREVIEW)
    approval = read(APPROVAL)
    expected = sha256(PREVIEW.read_bytes()).hexdigest()
    if approval.get('approved') is not True or approval.get('preview_sha256') != expected:
        raise RuntimeError('explicit approval does not match the frozen review')
    if preview['fingerprint'] != fingerprint():
        raise RuntimeError('reviewed data or protocol changed after approval')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--build', action='store_true')
    modes.add_argument('--validate', choices=['navila','qwen'])
    modes.add_argument('--publish', action='store_true')
    modes.add_argument('--verify-approval', action='store_true')
    modes.add_argument('--verify-preview', action='store_true')
    args = parser.parse_args()
    if args.build: build()
    elif args.validate: validate(args.validate)
    elif args.publish: publish()
    elif args.verify_preview:
        validated_preview()
        assert HTML.is_file() and (ROOT / 'navila_memory_probe/memory.json').is_file()
    else: verify_approval()


if __name__ == '__main__':
    main()
