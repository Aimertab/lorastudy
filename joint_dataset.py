"""Read joint subgoal and action targets with NaVILA's vision preprocessing."""
import os

import torch

from llava.constants import IGNORE_INDEX
from llava.data.dataset import LazyVLNCEDataset, preprocess
from llava.mm_utils import process_image


class JointNavigationDataset(LazyVLNCEDataset):
    def __getitem__(self, i):
        row = self.list_data_dict[i]
        video_paths = [os.path.join(self.image_folder, p) for p in row['frames']]
        images, ok = self._load_video(video_paths, self.data_args.num_video_frames, self.data_args)
        conversation = [
            {'from': 'human', 'value': row['q']},
            {'from': 'gpt', 'value': row['a'] if ok else 'Empty video.'},
        ]
        batch = preprocess([conversation], self.tokenizer, has_image=True)
        labels = batch['labels'][0]
        if not ok:
            labels[:] = IGNORE_INDEX
        return dict(input_ids=batch['input_ids'][0], labels=labels,
                    image=torch.stack([process_image(image, self.data_args, None) for image in images]))
