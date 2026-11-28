"""Package the pilot rewrites and their RGB evidence for spot checks."""
import base64
from collections import Counter
from html import escape
import json
from pathlib import Path

from prepare import ROOT, read, truth, write

ACTIONS = {'move_forward': '前进', 'turn_left': '左转', 'turn_right': '右转', 'stop': '停止'}


def figure(path, caption):
    jpg = base64.b64encode(path.read_bytes()).decode()
    return (f'<figure><img loading="lazy" src="data:image/jpeg;base64,{jpg}" alt="{escape(caption)}">'
            f'<figcaption>{escape(caption)}</figcaption></figure>')


def section(row):
    frames = ROOT / 'review_render' / row['episode']
    t = row['t']
    picked = row['text']
    candidates = row['attempts']
    status = '暂保留' if picked else '待修订'
    best = picked or row['auto_text'] or next((a['text'] for a in reversed(candidates) if a['text']), '模型未返回可读草稿')
    badge = 'pass' if picked else 'fail'
    action = ACTIONS[row['gt_action']]
    evidence = (figure(frames / f'frame_{t:04d}.jpg', f'当前帧 · {t}') +
                figure(frames / f'frame_{t-1:04d}.jpg', f'上一帧 · {t-1}'))
    remaining = ''.join(f'<li>{escape(text)}</li>' for text in row['remaining'])
    completed = ''.join(f'<li>{escape(text)}</li>' for text in row['completed'])
    attempts = ''.join(f'<li><p>{escape(a["text"])}</p><p>{escape(a["error"] or "自动检查通过")}</p></li>'
                       for a in candidates)
    native = row['native']
    native_html = ''
    if native:
        frame_names = '、'.join(Path(p).stem for p in native['frames'])
        native_html = (f'<p><b>首条 NaVILA 标签</b> {escape(native["action_answer"])}</p>'
                       f'<p><b>重置时可见的真实帧</b> {escape(frame_names)}</p>')
    spot = f'<p class="fail">{escape(row["spot_check_issue"])}</p>' if row['spot_check_issue'] else ''
    if row.get('format_edit'):
        spot += f'<p>{escape(row["format_edit"])}</p>'
    return f"""
<article data-status="{badge}">
<h2>轨迹 {escape(row['episode'])} · 步 {t} · {action}</h2>
<p class="{badge}">{status} · 稀疏标注点与回放位置相差 {row['distance']:.3f} m</p>
<div class="views">{evidence}</div>
{spot}
<dl>
<dt>自动改写或候选草稿</dt><dd lang="en">{escape(best)}</dd>
<dt>原始英文指令</dt><dd lang="en">{escape(row['original'])}</dd>
<dt>已完成子目标</dt><dd><ol lang="en">{completed}</ol></dd>
<dt>剩余子目标</dt><dd><ol lang="en">{remaining}</ol></dd>
<dt>从当前帧出发的 GT 动作</dt><dd>{'、'.join(ACTIONS[a] for a in row['gt_actions'])}</dd>
</dl>
{native_html}
<details><summary>生成尝试与自动检查</summary><ol>{attempts}</ol></details>
</article>
"""


def main():
    source = ROOT / 'review_render'
    cohort = read(ROOT / 'review_cohort.json')
    native = read(ROOT / 'review_native_validation.json')
    spot_checks = read(source / 'spot_checks.json')
    by_cut = {(row['episode'], row['reset']): row for row in native['reset_rows']}
    annotations = truth()
    rows, routes, excluded = [], [], []
    for eid in cohort['episodes']:
        route = read(source / eid / 'route.json')
        routes.append(route)
        rewrites = read(source / eid / 'rewrites.json')
        assert len(rewrites) == len(route['cuts'])
        kept = {item['chunk_index'] for item in route['cuts']}
        for chunk in annotations[eid][:-1]:
            if chunk['index'] in kept:
                continue
            waypoint = chunk['end']
            t = route['aligned'][waypoint]
            distance = route['errors'][waypoint]
            if t == 0 or t == len(route['actions'])-1:
                reason = '落在起点或末尾'
            elif distance > 0.75:
                reason = '对齐距离超过 0.75 m'
            else:
                reason = '与已保留边界对齐到同一步'
            excluded.append(dict(episode=eid, waypoint=waypoint, t=t, distance=distance,
                                 reason=reason, text=chunk['text']))
        for rewrite in rewrites:
            t = rewrite['t']
            issue = spot_checks.get(f'{eid}/{t}')
            auto_text = rewrite['text']
            candidate = dict(rewrite, text=auto_text if issue is None else None)
            rows.append(dict(**candidate, auto_text=auto_text, spot_check_issue=issue,
                             episode=eid, scene=route['scene'], original=route['instruction'],
                             current_rgb=f'review_render/{eid}/frame_{t:04d}.jpg',
                             previous_rgb=f'review_render/{eid}/frame_{t-1:04d}.jpg',
                             native=by_cut.get((eid, t))))
    assert len(rows) + len(excluded) == cohort['annotated_boundaries']
    accepted = [row for row in rows if row['text']]
    failures = Counter(row['attempts'][-1]['error'] for row in rows if not row['auto_text'])
    auto_count = sum(bool(row['auto_text']) for row in rows)
    spot_removed = auto_count-len(accepted)
    assert len(accepted) == len(by_cut)
    stats = dict(trajectories=len(routes), scene_count=cohort['scene_count'],
                 annotated_boundaries=cohort['annotated_boundaries'], rendered_boundaries=len(rows),
                 auto_accepted=auto_count, auto_rejected=len(rows)-auto_count,
                 spot_check_excluded=spot_removed, retained_for_review=len(accepted),
                 routes_with_accepted_rewrites=len({r['episode'] for r in accepted}),
                 gt_successful=sum(r['gt_success'] for r in routes),
                 gt_max_replay_drift_m=max(r['gt_max_replay_drift'] for r in routes),
                 gt_start_action_counts=Counter(row['gt_action'] for row in rows),
                 excluded_boundary_reasons=Counter(row['reason'] for row in excluded),
                 last_rejection_reasons=failures, native_coverage=native['coverage'],
                 identical_sentence_deduplication=sum(bool(row.get('format_edit')) for row in rows),
                 native_loader_rows=native['loader_rows'])
    write(ROOT / 'review_summary.json', stats)
    write(ROOT / 'review_samples.json', dict(samples=rows, excluded_boundaries=excluded))
    rendered_sections = ''.join(section(row) for row in rows)
    failed_count = len(rows)-len(accepted)
    exclusions = ''.join(f'<li>轨迹 {row["episode"]} · 步 {row["t"]} · {row["distance"]:.3f} m '
                         f'· {row["reason"]} · {escape(row["text"])}</li>' for row in excluded)
    template = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NaVILA 重写抽检</title>
<style>
body {{ font: 16px/1.55 system-ui,sans-serif; color: #17292d; background: #f0f4f3; margin: 0; }}
main {{ max-width: 990px; margin: auto; padding: 24px 16px; }}
article {{ padding: 18px 22px; border: 1px solid #d1dcda; border-radius: 10px; background: white; margin: 18px 0; }}
h1, h2 {{ line-height: 1.2; }}
h2 {{ margin: 0; font-size: 21px; }}
.views {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
figure {{ margin: 0; }}
img {{ width: 100%; max-width: 512px; aspect-ratio: 1; }}
figcaption {{ font-size: 14px; color: #45555a; }}
dt {{ font-weight: 700; margin-top: 10px; }}
dd {{ margin: 3px 0 0; }}
ol {{ margin: 3px 0; }}
.pass {{ color: #146137; }}
.fail {{ color: #983317; }}
label {{ display: inline-flex; align-items: center; gap: 10px; }}
select {{ font: inherit; }}
summary {{ cursor: pointer; }}
@media (max-width: 590px) {{ article {{ padding: 14px; }} }}
</style></head>
<body><main>
<h1>NaVILA 重写抽检</h1>
<p>{len(routes)} 条训练轨迹 · {len(rows)} 个重置点 · {len(accepted)} 个暂保留 · {failed_count} 个待修订</p>
<p>保留状态来自格式规则、Qwen 的图像与路线复核，以及针对已发现误判的抽查。审核时可对照当前帧和剩余子目标，检查地标、方向与停靠条件。被排除的草稿也保留在报告中。</p>
<details><summary>{len(excluded)} 个未生成改写的标注边界</summary><ul>{exclusions}</ul></details>
<p><label>筛选结果 <select id="filter"><option value="all">全部</option><option value="pass">暂保留</option><option value="fail">待修订</option></select></label></p>
{rendered_sections}
</main><script>
document.getElementById('filter').addEventListener('change', event => {{
  for (const article of document.querySelectorAll('article')) {{
    article.hidden = event.target.value !== 'all' && event.target.value !== article.dataset.status;
  }}
}});
</script></body></html>"""
    tmp = ROOT / 'review_report.tmp'
    tmp.write_text(template, encoding='utf-8')
    tmp.replace(ROOT / 'review_report.html')
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
