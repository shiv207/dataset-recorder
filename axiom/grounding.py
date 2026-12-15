"""Warm up language-conditioned visual attention on paired reset images."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .data import encode, image_path, paired_layouts
from .workspace import goal_training_label


def warmup(module, episodes, vocabulary, device):
    images, instructions, labels = [], [], []
    for first, second in paired_layouts(episodes).values():
        if first.split != "train":
            continue
        with Image.open(image_path(first, first.rows[0])) as image:
            rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        patches = []
        for ep in (first, second):
            u, v, _ = goal_training_label(ep.metadata["scene"])
            x, y = round((1 + u)*rgb.shape[2]/2), round((1 + v)*rgb.shape[1]/2)
            patches.append(F.avg_pool2d(rgb[:, y-4:y+4, x-4:x+4], 4))
        for index, ep in enumerate((first, second)):
            images.append(torch.cat(patches, dim=2))
            instructions.append(encode(ep.rows[0]["instruction"], vocabulary))
            labels.append([1-index, index])
    if not images:
        raise ValueError("Grounding requires paired training scenes")
    pixels = torch.stack(images).to(device)
    text = torch.tensor(np.stack(instructions), device=device)
    target = torch.tensor(labels, device=device).float().repeat_interleave(2, dim=1)
    target = target[:, None, None, :].expand(-1, 1, 2, -1)
    optimizer = torch.optim.AdamW(module.parameters(), lr=.015)
    for _ in range(200):
        logits = module(pixels, text)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    print(f"Grounding warmup on {len(images)//2} training layouts, loss {loss.item():.5f}", flush=True)
