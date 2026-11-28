"""Shared Qwen3.5-4B navigation prompts, frame sampling, and model location."""
from pathlib import Path

QWEN = Path('/root/data1/models/Qwen3.5-4B')
SUPPORT = Path('/root/data1/ew-backtrack-diagnostic')
FRAME_COUNT = 8
IMAGE_SIZE = 384
MARKER = 'Your assigned task is:'
CONTEXT = 'The first seven images are historical observations. The last image is the current observation. '


def sample_history(history):
    import numpy as np
    padding = [None] * max(0, FRAME_COUNT-1-len(history))
    history = padding + list(history)
    indices = np.linspace(0, len(history), FRAME_COUNT-1, endpoint=False, dtype=int)
    return [history[i] for i in indices]


def prepare_image(image):
    from PIL import Image
    if image is None:
        return Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE))
    return image.convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


def action_question(instruction):
    return CONTEXT + (
        f'{MARKER} "{instruction}" '
        'Output a single next action in NaVILA language, for example "The next action is move forward 25 cm." '
        'You can move forward by 25, 50 or 75 cm, turn left or right by 15, 30 or 45 degree, '
        'or emit "I think I should stop because I have finished the instruction." when the task is complete.'
    )


def convert_joint_prompt(question):
    return CONTEXT + MARKER + question.split(MARKER, 1)[1]


def qwen_messages(images, question):
    return [{'role': 'user', 'content': [{'type': 'image', 'image': image} for image in images]
             + [{'type': 'text', 'text': question}]}]


def encode_qwen(processor, messages):
    return processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                         tokenize=True, return_dict=True, return_tensors='pt')
