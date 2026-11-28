"""Verify pilot slices using NaVILA's native dataset loader on CPU."""
import argparse
from pathlib import Path
import sys

from prepare import ROOT, read, write
from rewrite import OPENING, check
from train import CHECKPOINT, UPSTREAM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', type=Path, default=ROOT / 'pilot')
    parser.add_argument('--native', type=Path, default=ROOT / 'pilot_native')
    parser.add_argument('--output', type=Path, default=ROOT / 'pilot_validation.json')
    parser.add_argument('--boundaries-and-endpoints', action='store_true')
    options = parser.parse_args()

    sys.path.insert(0, str(UPSTREAM))
    from transformers import AutoImageProcessor, AutoTokenizer
    from llava import conversation
    from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
    from llava.data.dataset import LazyVLNCEDataset
    from llava.train.args import DataArguments

    tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT / 'llm'), local_files_only=True)
    processor = AutoImageProcessor.from_pretrained(str(CHECKPOINT / 'vision_tower'), local_files_only=True)
    conversation.default_conversation = conversation.conv_templates['llama_3']
    args = DataArguments(num_video_frames=8, image_aspect_ratio='resize', is_multimodal=True)
    args.image_processor = processor
    routes = {p.parent.name: read(p) for p in options.render.glob('*/route.json')}
    stats = dict(cohorts=sorted(routes), coverage=read(options.native / 'coverage.json'),
                 loader_rows={})
    checks = []
    originals = read(options.native / 'original.json')
    modified = read(options.native / 'mixed.json')
    assert len(originals) == len(modified) == stats['coverage']['rows']
    assert [(r['frames'][-1], r['a']) for r in originals] == [(r['frames'][-1], r['a']) for r in modified]
    for arm, rows in [('original', originals), ('mixed', modified)]:
        path = options.native / f'{arm}.json'
        dataset = LazyVLNCEDataset(str(path), '', tokenizer, args, None)
        loaded = 0
        for index, row in enumerate(rows):
            assert all(Path(frame).is_file() for frame in row['frames'])
            eid, segment = row['video_id'].split('_')
            cut = int(segment)
            first_frame = max(0, cut-2)
            last_frame = int(Path(row['frames'][-1]).stem.split('_')[1])
            assert [Path(frame).stem for frame in row['frames']] == [
                f'frame_{t:04d}' for t in range(first_frame, last_frame+1)]
            boundary = last_frame == cut
            stop = last_frame == len(routes[eid]['actions'])-1
            if cut:
                gt = routes[eid]['actions'][cut]
                assert check(row['q'], OPENING[gt]) == ''
                if boundary:
                    checks.append(dict(episode=eid, reset=cut, gt=gt, instruction=row['q'],
                                       action_answer=row['a'], frames=row['frames']))
            if options.boundaries_and_endpoints and not (boundary or stop):
                continue
            entry = dataset[index]
            assert (entry['input_ids'] == IMAGE_TOKEN_INDEX).sum() == 8
            assert tuple(entry['image'].shape) == (8, 3, 384, 384)
            assert entry['image'].device.type == 'cpu'
            answer = tokenizer.decode(entry['labels'][entry['labels'] != IGNORE_INDEX],
                                      skip_special_tokens=True).strip()
            assert answer == row['a'], (index, answer, row['a'])
            loaded += 1
        stats['loader_rows'][arm] = loaded
    stats['reset_rows'] = sorted(checks, key=lambda row: (row['episode'], row['reset']))
    write(options.output, stats)
    print(stats['coverage'], stats['loader_rows'], flush=True)


if __name__ == '__main__':
    main()
