"""Single-model planning, execution, and online instruction rewriting."""
from joint import decode, prompt
from prepare import COOLDOWN_STEPS


class JointPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.start_episode('')

    def start_episode(self, instruction):
        self.original = self.instruction = instruction
        self.plan = None
        self.pending = []
        self.active = 0
        self.advances = 0
        self.steps_since_reset = 0

    @property
    def mode(self):
        return 'plan' if self.plan is None else 'act'

    @property
    def can_complete(self):
        return len(self.pending) > 1 and self.steps_since_reset >= COOLDOWN_STEPS

    def record_step(self, action):
        if action != 'stop':
            self.steps_since_reset += 1

    def question(self, mode, frames=8, *, retry=False):
        instruction = self.original if mode in ('plan', 'rewrite') else self.instruction
        remaining = self.pending if self.plan is not None else None
        return prompt(instruction, mode, remaining, self.active, frames, can_complete=self.can_complete, retry=retry)

    def action(self, history, current, instruction):
        return self.request(history, current, self.mode)

    def advance(self):
        if not self.can_complete:
            raise ValueError('subgoal pop blocked by cooldown or final subgoal')
        self.pending.pop(0)
        self.active += 1
        self.advances += 1
        self.steps_since_reset = 0

    def request(self, history, current, mode, *, retry=False):
        import numpy as np
        from PIL import Image
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import KeywordsStoppingCriteria, process_images, tokenizer_image_token

        policy = self.policy
        n = policy.num_frames
        padding = [Image.new('RGB', (512, 512))] * max(0, n-len(history)-1)
        buffer = padding + history + [current]
        selected = np.linspace(0, len(buffer)-1, n-1, endpoint=False, dtype=int)
        images = [buffer[i] for i in selected] + [current]
        conv = conv_templates['llama_3'].copy()
        conv.append_message(conv.roles[0], self.question(mode, n, retry=retry))
        conv.append_message(conv.roles[1], None)
        stop = conv.sep2 if conv.sep_style == SeparatorStyle.TWO else conv.sep
        with policy.torch.inference_mode():
            frames = process_images(images, policy.processor, policy.model.config).to(
                device=policy.model.device, dtype=policy.torch.float16)
            tokens = tokenizer_image_token(conv.get_prompt(), policy.tokenizer, IMAGE_TOKEN_INDEX,
                                           return_tensors='pt').unsqueeze(0).to(policy.model.device)
            output = policy.model.generate(tokens, images=frames, do_sample=False,
                                           max_new_tokens=64 if mode == 'act' else 256,
                                           use_cache=True, pad_token_id=policy.tokenizer.eos_token_id,
                                           stopping_criteria=[KeywordsStoppingCriteria([stop], policy.tokenizer, tokens)])
        return policy.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip().removesuffix(stop).strip()

    def decode(self, reply, mode=None):
        mode = mode or self.mode
        result, action = decode(reply, mode, self.active, self.plan, can_complete=self.can_complete)
        if mode == 'plan':
            self.plan = result['subgoals']
            self.pending = list(self.plan)
        if mode == 'rewrite':
            self.instruction = result['instruction']
        return action
