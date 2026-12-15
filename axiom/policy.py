"""Checkpoint inference from RGB, sampled robot state and language."""

import numpy as np
from PIL import Image
import torch

from .data import encode, state_vector
from .model import AXIOM, ModelConfig
from .workspace import DESTINATIONS


class Policy:
    def __init__(self, checkpoint, device):
        self.device = torch.device(device)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = ModelConfig(**saved["model_config"])
        self.model = AXIOM(self.config).to(self.device, memory_format=torch.channels_last)
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.stats = saved["stats"]
        self.adaptation = saved.get("adaptation")
        self.ascent_policy = saved.get("ascent_policy")
        self.full_lift = saved.get("full_lift", False)
        self.target_decoder = None
        if "target_decoder" in saved:
            from .target_chunks import decoder
            self.target_decoder = decoder(saved["target_decoder"]["0.weight"].shape[1]).to(device).eval()
            self.target_decoder.load_state_dict(saved["target_decoder"])
        self.seen_simulation_seeds = saved.get("seen_simulation_seeds", [])
        self.mean = np.asarray(self.stats["mean"], dtype=np.float32)
        self.std = np.asarray(self.stats["std"], dtype=np.float32)
        self.amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)

    @torch.inference_mode()
    def predict_chunks(self, rgb, target, initial, step, instruction, pose, joints, suction, previous=None,
                       tool_id=0, exploration_draw=None):
        from .target_chunks import features
        from .workspace import goal_from_image
        decision = None
        if target is None:
            dz = 0.
            if self.adaptation is not None:
                from .adaptation import choose
                rgb, dz, decision = choose(rgb, self.adaptation, exploration_draw)
            result = self.predict(rgb, instruction, pose, joints, suction, previous, tool_id)
            x, y, top = goal_from_image(*result["goal_image_xy"], result["goal_height_normalized"])
            target = (x, y, top + dz)
            if self.ascent_policy is not None:
                from .adaptation import ascent
                decision = ascent(rgb, target, pose, self.ascent_policy, exploration_draw)
                self.ascent_cap = decision["cap"]
        vector = features(target, pose, suction, previous if previous is not None else [0]*3, initial, step)
        vector = vector[:self.target_decoder[0].in_features]
        chunk = self.target_decoder(torch.from_numpy(vector).to(self.device)).reshape(-1, 5)
        if self.ascent_policy is not None and suction:
            from .kinematics import CUP_DROP
            if self.full_lift or pose[2]-CUP_DROP-target[2] < .024:
                limit = min(self.ascent_cap,.010) if self.full_lift else self.ascent_cap
                chunk[0,2].clamp_(max=limit*1000)
        return dict(remembered_target=target, adaptation=decision, motion=(chunk[:, :4]/1000).tolist(),
                    suction=chunk[:, 4].sigmoid().tolist())

    @torch.inference_mode()
    def predict(self, rgb, instruction, pose, joints, suction, previous=None, tool_id=0):
        size = self.config.resolution
        if rgb.shape != (size, size, 3):
            rgb = np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR))
        image = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        previous_action = np.zeros(5, dtype=np.float32)
        if previous is not None:
            previous_action[:4] = (np.asarray(previous[:4]) - self.mean) / self.std
            previous_action[4] = previous[4]
        state = torch.from_numpy(state_vector(pose, joints, suction, previous_action))[None].to(self.device)
        text = torch.from_numpy(encode(instruction, self.stats["vocabulary"]))[None].to(self.device)
        tool = torch.tensor([tool_id], device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            output = self.model(image, text, state, tool, return_goal=True)
        motion, logits, feasibility, attachment = output[:4]
        result = {"motion": (motion[0].float().cpu().numpy() * self.std + self.mean).tolist(),
                  "suction": logits[0].float().sigmoid().tolist(),
                  "feasibility": feasibility[0].float().sigmoid().tolist(),
                  "attachment": attachment[0].float().sigmoid().tolist()}
        if self.config.goal_head:
            raw = output[4][0].float().cpu().numpy()
            height = float(output[5][0].float().clamp(-1.2, 1.2))
            r, c = np.unravel_index(raw.argmax(), raw.shape)
            side = raw.shape[0]
            yy = np.arange(max(0, r-2), min(side, r+3))
            xx = np.arange(max(0, c-2), min(side, c+3))
            logits = raw[np.ix_(yy, xx)]
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
            center = float((weights * xx[None]).sum()), float((weights * yy[:, None]).sum())
            col, row = (2*i/(side-1) - 1 for i in center)
            result["goal_image_xy"] = (col, row)
            result["goal_height_normalized"] = height
        if self.config.destination_head:
            probabilities = output[-1][0].float().softmax(0)
            choice = int(probabilities.argmax().item())
            result["destination"] = DESTINATIONS[choice]
            result["destination_probability"] = probabilities[choice].item()
        return result
