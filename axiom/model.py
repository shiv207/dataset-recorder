"""AXIOM-0 and a matching convolutional imitation baseline."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .workspace import DESTINATIONS


def linear_wave(field, kernels):
    """Grouped same-size linear convolution, with exact zero boundaries.

    field is B×C×H×W and kernels is G×(2R+1)×(2R+1), one kernel per channel group.
    """
    batch, channels, height, width = field.shape
    groups, kh, kw = kernels.shape
    if channels % groups or kh % 2 != 1 or kw % 2 != 1:
        raise ValueError("Wave groups must divide channels and the kernel must be odd-sized")
    shape = (height + kh - 1, width + kw - 1)
    with torch.autocast(device_type=field.device.type, enabled=False):
        spectrum = torch.fft.rfft2(field.float().reshape(batch, groups, channels // groups, height, width), s=shape)
        filters = torch.fft.rfft2(kernels.float(), s=shape)
        output = torch.fft.irfft2(spectrum * filters[None, :, None], s=shape)
        cy, cx = kh // 2, kw // 2
        output = output[..., cy:cy + height, cx:cx + width].reshape_as(field)
    return output.to(field.dtype)


class WaveMixer(nn.Module):
    def __init__(self, groups, radius):
        super().__init__()
        offset = torch.arange(-radius, radius + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(offset, offset, indexing="ij")
        self.register_buffer("offsets", torch.stack((xx, yy), dim=-1), persistent=False)
        self.register_buffer("distance", torch.hypot(xx, yy), persistent=False)
        self.frequency = nn.Parameter(torch.empty(groups, 2).uniform_(-1, 1))
        self.damping = nn.Parameter(torch.full((groups,), -1.2))
        self.phase = nn.Parameter(torch.linspace(-.6, .6, groups))

    def kernel(self):
        with torch.autocast(device_type=self.frequency.device.type, enabled=False):
            direction = (self.frequency[:, None, None, :] * self.offsets[None]).sum(-1)
            decay = (F.softplus(self.damping) + .01)[:, None, None] * self.distance
            kernel = torch.exp(-decay) * torch.cos(direction + self.phase[:, None, None])
            return kernel / kernel.abs().sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)

    def forward(self, field):
        return linear_wave(field, self.kernel())


class ResidualVision(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layer = nn.Sequential(nn.GroupNorm(8, channels), nn.Conv2d(channels, channels, 3, padding=1),
                                   nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, image):
        return image + self.layer(image)


class FieldBlock(nn.Module):
    def __init__(self, width, groups, radius, backbone):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.modulate = nn.Linear(width, width * 2)
        self.spatial = (WaveMixer(groups, radius) if backbone == "wave" else
                        nn.Conv2d(width, width, 5, padding=2, groups=width))
        self.expand = nn.Conv2d(width, 4 * width, 1)
        self.contract = nn.Conv2d(2 * width, width, 1)

    def forward(self, field, condition):
        scale, bias = self.modulate(condition).chunk(2, dim=-1)
        conditioned = self.norm(field) * (1 + scale[..., None, None]) + bias[..., None, None]
        update = self.spatial(conditioned) + conditioned
        left, right = self.expand(update).chunk(2, dim=1)
        return field + self.contract(F.silu(left) * right)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    resolution: int = 256
    width: int = 192
    field: int = 32
    depth: int = 6
    groups: int = 8
    radius: int = 8
    horizon: int = 8
    backbone: str = "wave"
    gradient_checkpointing: bool = False
    goal_head: bool = False
    destination_head: bool = False
    grounding: bool = False


class Grounding(nn.Module):
    """Match text tokens to local chromaticity using paired pickup supervision."""

    def __init__(self, vocab_size):
        super().__init__()
        self.query = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.key = nn.Sequential(nn.Conv2d(3, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 1))

    def forward(self, image, instruction):
        query = F.normalize(self.query(instruction).sum(1), dim=1)
        chroma = image - image.mean(1, keepdim=True)
        keys = F.normalize(self.key(chroma), dim=1)
        return 12 * (query[:, :, None, None] * keys).sum(1, keepdim=True)


class AXIOM(nn.Module):
    def __init__(self, config):
        super().__init__()
        if (config.width % 32 or config.width % config.groups or config.resolution % 8
                or config.field > config.resolution // 8 or config.field <= 0
                or config.backbone not in ("wave", "cnn")):
            raise ValueError("Invalid AXIOM width, group count, resolution, field or backbone")
        self.config = config
        if config.grounding:
            self.grounding = Grounding(config.vocab_size)
        w = config.width
        self.vision = nn.Sequential(nn.Conv2d(3, w//4, 5, stride=2, padding=2), ResidualVision(w//4),
                                    nn.Conv2d(w//4, w//2, 3, stride=2, padding=1), ResidualVision(w//2),
                                    nn.Conv2d(w//2, w, 3, stride=2, padding=1), ResidualVision(w),
                                    ResidualVision(w), nn.AdaptiveAvgPool2d(config.field))
        self.words = nn.Embedding(config.vocab_size, w, padding_idx=0)
        self.language = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.state = nn.Sequential(nn.Linear(16, w), nn.SiLU(), nn.Linear(w, w))
        self.tools = nn.Embedding(2, w // 4)
        self.fuse = nn.Sequential(nn.Linear(2*w + w//4, w), nn.SiLU(), nn.LayerNorm(w))
        coords = torch.linspace(-1, 1, config.field)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("coords", torch.stack((xx, yy, xx.square(), yy.square()))[None], persistent=False)
        self.position = nn.Conv2d(4, w, 1)
        self.blocks = nn.ModuleList(FieldBlock(w, config.groups, config.radius, config.backbone)
                                    for _ in range(config.depth))
        self.attend = nn.Conv2d(w, 4, 1)
        self.readout = nn.Sequential(nn.Linear(6*w + 16, 2*w), nn.LayerNorm(2*w), nn.SiLU(),
                                     nn.Linear(2*w, w), nn.SiLU())
        self.motion = nn.Linear(w, config.horizon * 4)
        self.suction = nn.Linear(w, config.horizon)
        self.steps = nn.Parameter(torch.zeros(config.horizon, w // 4))
        self.outcomes = nn.Sequential(nn.Linear(w + w//4 + 5, w), nn.SiLU(), nn.Linear(w, 2))
        if config.goal_head:
            self.goal_map = nn.Sequential(nn.GroupNorm(8, w), nn.Conv2d(w, w//2, 3, padding=1),
                                          nn.SiLU(), nn.Conv2d(w//2, 1, 1))
            self.goal_height = nn.Sequential(nn.Linear(2*w, w), nn.SiLU(), nn.Linear(w, 1))
        if config.destination_head:
            self.destination_logits = nn.Linear(w, len(DESTINATIONS))

    def forward(self, rgb, instruction, state, tool_id, candidates=None, return_goal=False):
        image = rgb.float() / 255.0
        if self.config.grounding:
            logits = self.grounding(F.avg_pool2d(image, 4), instruction)
            mask = F.interpolate(logits.sigmoid(), size=image.shape[-2:], mode="bilinear", align_corners=False)
            gray = image.mean(1, keepdim=True)
            image = gray + mask * (image - gray)
        field = self.vision(image)
        field = field + self.position(self.coords)
        sequence, _ = self.language(self.words(instruction).float())
        active = instruction.ne(0).unsqueeze(-1)
        language = (sequence * active).sum(1) / active.sum(1).clamp_min(1)
        condition = self.fuse(torch.cat((language, self.state(state), self.tools(tool_id)), dim=-1))
        for block in self.blocks:
            if self.config.gradient_checkpointing and self.training:
                field = checkpoint(block, field, condition, use_reentrant=False)
            else:
                field = block(field, condition)
        weights = self.attend(field).flatten(2).softmax(-1)
        values = torch.cat((field, self.coords.to(field.dtype).expand(field.shape[0], -1, -1, -1)), 1)
        spatial = torch.bmm(weights, values.flatten(2).transpose(1, 2)).flatten(1)
        scene = self.readout(torch.cat((spatial, field.mean((2, 3)), condition), dim=1))
        motion = self.motion(scene).reshape(-1, self.config.horizon, 4)
        tool = self.suction(scene)
        if candidates is None:
            candidates = torch.cat((motion, tool.sigmoid().unsqueeze(-1)), dim=-1)
        chunk = torch.cat((scene[:, None].expand(-1, self.config.horizon, -1),
                           self.steps[None].expand(scene.shape[0], -1, -1), candidates), dim=-1)
        feasibility, attachment = self.outcomes(chunk).unbind(-1)
        predictions = motion, tool, feasibility, attachment
        if return_goal and self.config.goal_head:
            heatmap = self.goal_map(field).squeeze(1)
            distribution = heatmap.flatten(1).float().softmax(-1).to(field.dtype)
            local = torch.bmm(field.flatten(2), distribution.unsqueeze(-1)).squeeze(-1)
            height = self.goal_height(torch.cat((local, condition), dim=-1)).squeeze(-1)
            predictions = (*predictions, heatmap, height)
        if return_goal and self.config.destination_head:
            predictions = (*predictions, self.destination_logits(condition))
        return predictions
