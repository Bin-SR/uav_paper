"""Progress-based training for the lab. World geometry is used for rewards only."""
from collections import deque

import numpy as np
import torch


def language_basis(vlm):
    """Find CLIP tokens that vary across matched TRAIN phrases. No test phrases or route labels."""
    from envs.lab_episodes import PROMPTS
    texts = [t for route in PROMPTS for t in route['train']]
    ids = vlm.processor.tokenizer(texts, padding=True, return_tensors="pt").input_ids
    tokens = ids.unique()
    present = (ids[..., None] == tokens).any(1).float().view(3, -1, len(tokens))
    varying = (present.amax(0) != present.amin(0)).any(0)
    return tokens[varying].to(vlm.device), present.mean((0, 1))[varying].to(vlm.device)


def enrich_text(fused, ids, basis):
    # Only the actual caption is used at inference, never task indices or waypoint data.
    tokens, mean = basis
    present = (ids[..., None] == tokens).any(1).float()
    return torch.cat((fused[:, :-len(tokens)], (present - mean) * 2), dim=1)


def tracking_reward(pos, vel, ref, clearance, passed, ended, success, cruise):
    # Look ahead on the current path segment. Do not pull back toward a passed gate.
    entry, exit_point, goal = ref[:, 9], ref[:, 13], ref[:, -1]
    before = (pos[:, 0] < entry[:, 0])[:, None]
    after = (pos[:, 0] >= exit_point[:, 0])[:, None] & passed[:, None]
    a = torch.where(before, ref[:, 0], torch.where(after, exit_point, entry))
    b = torch.where(before, entry, torch.where(after, goal, exit_point))
    segment = b - a
    length = segment.norm(dim=1, keepdim=True).clamp_min(.01)
    along = ((pos - a) * segment).sum(1, keepdim=True) / length
    nearest = a + segment * (along / length).clamp(0, 1)
    # Near the end of a straight segment, preview the next one to turn smoothly.
    look = .55
    advance = (along + look).clamp_min(0)
    aim = a + segment * (advance / length).clamp(max=1)
    next_segment = torch.where(before, exit_point-entry, goal-exit_point)
    preview = torch.relu(advance - length) * (~after)
    aim = aim + preview.clamp(max=look) * torch.nn.functional.normalize(next_segment, dim=1)
    delta = aim - pos
    desired = cruise * delta / delta.norm(dim=1, keepdim=True).clamp_min(look)
    # Zero velocity earns no progress. Match a vector with magnitude, not just a heading.
    tracking = (2 * desired * vel - vel.square()).sum(1)
    cross_track = (pos-nearest).square().sum(1).clamp(max=2)
    distance = (goal-pos).norm(dim=1)
    braking = passed.float() * torch.exp(-4 * distance.square()) * vel.square().sum(1)
    penalty = .45 * cross_track + 1.5 * braking + 4 * torch.relu(.35-clearance).square()
    penalty += 2 * torch.relu(vel[:, :2].norm(dim=1)-cruise).square()
    return tracking - penalty - .025 + 55 * success.float() - 16 * (ended & ~success).float()


class ProgressStats:
    def __init__(self, count, device):
        self.history = [deque(maxlen=50) for _ in range(3)]
        self.best = None
        self.closest = torch.full((count,), float("inf"), device=device)

        self.skip = torch.zeros(count, device=device, dtype=torch.bool)

    def begin_full_range(self):
        for history in self.history:
            history.clear()
        self.skip.fill_(True)

    @torch.no_grad()
    def update(self, end, success, passed, lane, delta):
        self.closest = torch.minimum(self.closest, delta.norm(dim=1))
        rows = torch.stack([lane, passed.float(), success.float(), self.closest], 1)
        for y, gate, ok, distance in rows[end & ~self.skip].tolist():
            self.history[1 if abs(y)<.5 else (0 if y>0 else 2)].append((gate, ok, distance))
        self.closest[end] = float("inf")
        self.skip[end] = False

    def select(self, full):
        counts = [len(h) for h in self.history]
        if not min(counts):
            return False
        means = np.array([np.mean(h, axis=0) for h in self.history])
        print('Recent by lane [pass, success, closest_m], n=', counts, means.round(3).tolist())
        if min(counts) < 10:
            return False
        # Prefer full-distribution models over curriculum warmup. Each route counts equally.
        score = (full, means[:,1].mean(), means[:,0].mean(), -means[:,2].mean())
        if self.best is None or score > self.best:
            self.best = score
            return True
        return False
