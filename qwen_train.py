"""Train a text-only LoRA adapter on Qwen3.5-4B with matched VLN supervision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from prepare import SEED, read, write
from qwen_common import QWEN, action_question, convert_joint_prompt, encode_qwen, prepare_image, qwen_messages, sample_history
from train import training_indices

PROJECTIONS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'out_proj'}


class NavigationRows:
    def __init__(self, path, indices, processor, joint):
        self.rows = read(path)
        self.indices = indices
        self.processor = processor
        self.joint = joint

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        from PIL import Image

        row = self.rows[self.indices[idx]]
        images = []
        for frame in sample_history(row['frames'][:-1]) + row['frames'][-1:]:
            if frame is None:
                images.append(prepare_image(None))
            else:
                with Image.open(frame) as image:
                    images.append(prepare_image(image))
        text = convert_joint_prompt(row['q']) if self.joint else action_question(row['q'])
        return encode_qwen(self.processor, qwen_messages(images, text)), row['a']


def forward_example(model, processor, batch, answer):
    import torch
    from torch.nn import functional as F

    inputs = batch.to(model.device)
    answer_ids = processor.tokenizer(
        answer + '<|im_end|>', add_special_tokens=False, return_tensors='pt')['input_ids'].to(model.device)
    prompt_size = inputs['input_ids'].shape[-1]
    inputs['input_ids'] = torch.cat((inputs['input_ids'], answer_ids), dim=-1)
    for name, value in [('attention_mask', 1), ('mm_token_type_ids', 0)]:
        if name in inputs:
            tail = inputs[name].new_full(answer_ids.shape, value)
            inputs[name] = torch.cat((inputs[name], tail), dim=-1)
    # The only supervised positions predict the answer and end-of-message token.
    indices = torch.arange(prompt_size-1, prompt_size+answer_ids.shape[-1]-1, device=model.device)
    logits = model(**inputs, logits_to_keep=indices, use_cache=False).logits
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), answer_ids.flatten())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--examples', type=int, default=4800)
    parser.add_argument('--accumulation', type=int, default=4)
    args = parser.parse_args()
    if args.examples < 1 or args.accumulation < 1:
        parser.error('examples and accumulation must be positive')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    set_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    states = sorted(args.out.glob('checkpoint-[0-9]*'))
    latest = states[-1] if states and not args.smoke else None
    processor = AutoProcessor.from_pretrained(str(QWEN), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(str(QWEN), dtype=torch.bfloat16,
                                                        device_map='cuda', local_files_only=True)
    model.requires_grad_(False)
    targets = [name for name, layer in model.named_modules()
               if name.startswith('model.language_model.') and isinstance(layer, torch.nn.Linear)
               and name.rsplit('.', 1)[-1] in PROJECTIONS]
    if not targets:
        raise RuntimeError('no Qwen language-model projections match the LoRA targets')
    if latest:
        model = PeftModel.from_pretrained(model, latest / 'adapter', is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=targets,
                                                bias='none', task_type='CAUSAL_LM'))
    source = model.get_base_model()
    trained = []
    for name, parameter in source.named_parameters():
        if parameter.requires_grad:
            assert name.startswith('model.language_model.') and '.lora_' in name, name
            parameter.data = parameter.data.float()
            trained.append(parameter)
    assert trained
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    source.model.visual.eval()

    indices = training_indices(args.data, args.examples)
    if args.joint:
        from joint import index_for_joint
        indices = index_for_joint(args.data, indices, args.smoke)
    elif args.smoke:
        primary = read(args.data.with_name('mixed.json'))
        indices = [next(i for i in indices if not primary[i]['video_id'].endswith('_0')),
                   next(i for i in indices if 'should stop' in primary[i]['a'])]
    spec = dict(model=str(QWEN), data=str(args.data), sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                joint=args.joint, seed=SEED, rows=len(indices), accumulation=args.accumulation, lr=2e-5,
                target_modules=targets, trainable_parameters=sum(p.numel() for p in trained))
    optimizer = torch.optim.AdamW(trained, lr=spec['lr'])
    metadata = args.out / 'run.json'
    loss_path = args.out / 'loss.jsonl'
    start = 0
    if latest:
        if read(metadata) != spec:
            raise ValueError('Qwen training configuration changed since checkpoint')
        start = int(latest.name.split('-')[-1])
        optimizer.load_state_dict(torch.load(latest / 'optimizer.pt', map_location='cpu', weights_only=True))
        recorded = [line for line in loss_path.read_text().splitlines() if json.loads(line)['example'] <= start]
        loss_path.write_text('\n'.join(recorded) + '\n')
    write(metadata, spec)
    data = NavigationRows(args.data, indices[start:], processor, args.joint)
    loader = torch.utils.data.DataLoader(data, batch_size=None, num_workers=2)
    optimizer.zero_grad(set_to_none=True)
    since = time.monotonic()
    with loss_path.open('a' if start else 'w', buffering=1) as log:
        for i, (batch, answer) in enumerate(loader, start=start):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss = forward_example(model, processor, batch, answer)
            if not torch.isfinite(loss):
                raise RuntimeError(f'nonfinite Qwen loss at example {i}')
            group_size = min(args.accumulation, len(indices)-i//args.accumulation*args.accumulation)
            (loss/group_size).backward()
            end = (i+1) % args.accumulation == 0 or i+1 == len(indices)
            record = dict(example=i+1, loss=float(loss.detach()), elapsed_s=time.monotonic()-since)
            if end:
                record['gradient_norm'] = float(torch.nn.utils.clip_grad_norm_(
                    trained, 1.0, error_if_nonfinite=True))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            print(json.dumps(record), file=log)
            if i < 2 or (i+1) % 100 == 0:
                print(record, flush=True)
            if not args.smoke and end and (i+1) % (100*args.accumulation) == 0:
                checkpoint = args.out / f'checkpoint-{i+1:08d}'
                temp = args.out / f'.{checkpoint.name}.tmp'
                temp.mkdir(exist_ok=True)
                model.save_pretrained(temp / 'adapter')
                torch.save(optimizer.state_dict(), temp / 'optimizer.pt')
                temp.rename(checkpoint)
    if args.smoke:
        model.eval()
        prompt, _ = NavigationRows(args.data, indices[:1], processor, args.joint)[0]
        prompt = prompt.to(model.device)
        length = prompt['input_ids'].shape[-1]
        with torch.inference_mode():
            decoded = model.generate(**prompt, do_sample=False, max_new_tokens=8)
        if decoded.shape[-1] <= length:
            raise RuntimeError('Qwen adapted model did not generate tokens')
        print('Qwen adapter inference smoke', processor.tokenizer.decode(
            decoded[0, length:], skip_special_tokens=True), flush=True)
    temp = args.out / '.adapter.tmp'
    model.save_pretrained(temp)
    temp.rename(args.out / 'adapter')
    print('Qwen adapter saved', args.out / 'adapter', flush=True)


if __name__ == '__main__':
    main()
