"""Single-GPU NaVILA LoRA training with its native R2R loader and supervision."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import resource
import sys

from prepare import SEED, read, write

UPSTREAM = Path('/root/data1/NaVILA')
CHECKPOINT = Path('/root/data1/models/NaVILA-Llama3-8B-8f')
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj']


def training_indices(path, limit):
    paired = read(path.with_name('mixed.json'))
    groups = {}
    for index, row in enumerate(paired):
        eid, start = row['video_id'].rsplit('_', 1)
        groups.setdefault((eid, start), []).append(index)
    rng = random.Random(SEED)
    special = {min(group, key=lambda i: len(paired[i]['frames'])) for group in groups.values()}
    special.update(i for i, row in enumerate(paired) if 'should stop' in row['a'])
    available = [i for i in range(len(paired)) if i not in special]
    if limit < len(special):
        raise ValueError(f'example budget {limit} is too small to retain {len(special)} first/stop samples')
    rng.shuffle(available)
    indices = sorted(special) + available[:limit-len(special)]
    rng.shuffle(indices)
    return indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--examples', type=int, default=4800)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--memory-probe', action='store_true')
    args = parser.parse_args()
    if args.memory_probe and (not args.joint or args.smoke):
        parser.error('--memory-probe requires joint data and is separate from the smoke preset')
    if args.accumulation < 1 or args.examples < 1:
        parser.error('example and accumulation counts must be positive')
    sys.path.insert(0, str(UPSTREAM))

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import DataLoader, Subset
    from transformers import set_seed
    from llava import conversation
    from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
    from llava.data.dataset import LazyVLNCEDataset
    from llava.model.builder import load_pretrained_model
    from llava.train.args import DataArguments

    set_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    states = sorted(args.out.glob('checkpoint-[0-9]*'))
    latest = states[-1] if states and not (args.smoke or args.memory_probe) else None
    tokenizer, model, processor, _ = load_pretrained_model(str(CHECKPOINT), CHECKPOINT.name)
    model = model.cuda().requires_grad_(False)
    # Keep frozen inference numerics fixed. Trainable weights, gradients and AdamW states use FP32.
    # PEFT injects the adapter layers in place. Retain the native LLM reference
    # used by NaVILA's multimodal packing to access the token embeddings.
    if latest is None:
        adapter = get_peft_model(model.llm, LoraConfig(r=8, lora_alpha=16, target_modules=TARGETS,
                                                      bias='none', task_type='CAUSAL_LM'))
    else:
        adapter = PeftModel.from_pretrained(model.llm, latest / 'adapter', is_trainable=True)
    assert adapter.get_base_model() is model.llm
    trained = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert name.startswith('llm.') and '.lora_' in name, name
            param.data = param.data.float()
            trained.append(param)
    assert trained
    assert not any(param.requires_grad for param in model.get_vision_tower().parameters())
    assert not any(param.requires_grad for param in model.get_mm_projector().parameters())
    model.get_llm().gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    model.get_vision_tower().eval()
    model.get_mm_projector().eval()
    conversation.default_conversation = conversation.conv_templates['llama_3']

    fmt = DataArguments(num_video_frames=8, image_aspect_ratio='resize', is_multimodal=True)
    fmt.image_processor = processor
    dataset_type = LazyVLNCEDataset
    if args.joint:
        from joint_dataset import JointNavigationDataset
        dataset_type = JointNavigationDataset
    dataset = dataset_type(str(args.data), '', tokenizer, fmt, None)
    indices = training_indices(args.data, args.examples)
    if args.joint:
        from joint import index_for_joint
        indices = index_for_joint(args.data, indices, args.smoke)
    elif args.smoke:
        mixed = read(args.data.with_name('mixed.json'))
        indices = [next(i for i in indices if not mixed[i]['video_id'].endswith('_0')),
                   next(i for i in indices if 'should stop' in mixed[i]['a'])]
    prompt_lengths = []
    if args.memory_probe:
        scored = []
        for i in set(indices):
            row = dataset.list_data_dict[i]
            length = len(tokenizer.encode(row['q'] + '\n' + row['a']))
            scored.append((length, i))
        longest = sorted(scored, reverse=True)[:args.accumulation]
        indices = [i for _, i in longest]
        prompt_lengths = [n for n, _ in longest]
        print(f'Memory probe on {len(indices)} longest joint targets, token counts {prompt_lengths}', flush=True)
    optimizer = torch.optim.AdamW(trained, lr=2e-5)
    spec = dict(base=str(CHECKPOINT), native_data=str(args.data),
                data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                sample_indices_sha256=hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
                seed=SEED, rows=len(indices), parameter_count=sum(p.numel() for p in trained),
                targets=TARGETS, learning_rate=2e-5, accumulation=args.accumulation, joint=args.joint)
    spec_path = args.out / 'run.json'
    start = 0
    loss_path = args.out / 'loss.jsonl'
    if latest is not None:
        if read(spec_path) != spec:
            raise ValueError('training input or configuration differs from the saved checkpoint')
        start = int(latest.name.split('-')[-1])
        optimizer.load_state_dict(torch.load(latest / 'optimizer.pt', map_location='cpu', weights_only=True))
        recorded = [line for line in loss_path.read_text().splitlines() if json.loads(line)['example'] <= start]
        loss_path.write_text('\n'.join(recorded) + '\n')
        print(f'Resuming after {start} of {len(indices)} examples', flush=True)
    write(spec_path, spec)
    loader = DataLoader(Subset(dataset, indices[start:]), batch_size=1, num_workers=2)
    optimizer.zero_grad(set_to_none=True)
    with loss_path.open('a' if start else 'w', buffering=1) as log:
        for index, item in enumerate(loader, start=start):
            tokens, labels = item['input_ids'].cuda(), item['labels'].cuda()
            assert (tokens == IMAGE_TOKEN_INDEX).sum() == 8
            assert (labels != IGNORE_INDEX).any()
            images = item['image'].cuda().half()
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                # NaVILA's wrapper always all-reduces loss weights. Use its native
                # multimodal packing and single-device LLM loss directly.
                _, positions, mask, _, embeds, targets = model.prepare_inputs_labels_for_multimodal(
                    tokens, None, torch.ones_like(tokens, dtype=torch.bool), None, labels, images)
                result = model.llm(inputs_embeds=embeds, attention_mask=mask,
                                   position_ids=positions, labels=targets, use_cache=False)
                count = min(args.accumulation, len(indices) - index // args.accumulation * args.accumulation)
                loss = result.loss / count
            if not torch.isfinite(loss):
                raise RuntimeError(f'nonfinite loss at sample {index}')
            loss.backward()
            stepping = (index+1) % args.accumulation == 0 or index+1 == len(indices)
            if stepping:
                norm = torch.nn.utils.clip_grad_norm_(trained, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            record = dict(example=index+1, loss=float(result.loss.detach()))
            if stepping:
                record['gradient_norm'] = float(norm)
            print(json.dumps(record), file=log)
            if index < 2 or (index+1) % 100 == 0:
                print(record, flush=True)
            if not (args.smoke or args.memory_probe) and stepping and (index+1) % (100 * args.accumulation) == 0:
                target = args.out / f'checkpoint-{index+1:08d}'
                temporary = args.out / f'.{target.name}.tmp'
                temporary.mkdir(exist_ok=True)
                adapter.save_pretrained(temporary / 'adapter')
                torch.save(optimizer.state_dict(), temporary / 'optimizer.pt')
                temporary.rename(target)
    if args.memory_probe:
        cuda = torch.cuda
        cuda.synchronize()
        limit = cuda.get_device_properties(0).total_memory
        reserved = cuda.max_memory_reserved()
        gib = 1024**3
        stats = dict(gpu=cuda.get_device_name(0), total_gib=limit/gib,
                     peak_allocated_gib=cuda.max_memory_allocated()/gib,
                     peak_reserved_gib=reserved/gib, estimated_headroom_gib=(limit-reserved)/gib,
                     process_peak_host_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                     examples=len(indices), effective_optimizer_steps=1,
                     microbatch=1, accumulation=args.accumulation,
                     trainable_parameters=sum(p.numel() for p in trained),
                     image_frames=8, image_size=384, gradient_checkpointing=True,
                     prompt_and_label_tokens=prompt_lengths)
        write(args.out / 'memory.json', stats)
        print(stats, flush=True)
        return
    temporary = args.out / '.adapter.tmp'
    adapter.save_pretrained(temporary)
    temporary.rename(args.out / 'adapter')
    print('Adapter saved', args.out / 'adapter', flush=True)


if __name__ == '__main__':
    main()
