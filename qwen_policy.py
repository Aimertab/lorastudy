"""Dispatch sampled navigation images to the local Qwen policy process."""
import base64
from io import BytesIO
import json
import urllib.request

from joint_policy import JointPolicy
from qwen_common import action_question, convert_joint_prompt, prepare_image, sample_history
from qwen_policy_server import PORT

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class QwenPolicy(JointPolicy):
    def __init__(self, joint=False):
        self.joint = joint
        self.start_episode('')

    def action(self, history, current, instruction):
        if self.joint:
            return super().action(history, current, instruction)
        return self.request(history, current, 'plain', instruction)

    def request(self, history, current, mode, instruction=None, *, retry=False):
        parts = []
        for observation in sample_history(history) + [current]:
            stream = BytesIO()
            prepare_image(observation).save(stream, format='PNG')
            url = 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()
            parts.append({'type': 'image_url', 'image_url': {'url': url}})
        if mode == 'plain':
            question = action_question(instruction)
            budget = 32
        else:
            question = convert_joint_prompt(self.question(mode, retry=retry))
            budget = 64 if mode == 'act' else 256
        parts.append({'type': 'text', 'text': question})
        payload = dict(messages=[{'role': 'user', 'content': parts}], temperature=0,
                       max_tokens=budget, chat_template_kwargs={'enable_thinking': False})
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',
                                     data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with OPENER.open(req, timeout=180) as response:
            return json.load(response)['choices'][0]['message']['content'].strip()
