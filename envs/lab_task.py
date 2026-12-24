"""Single-scene language tasks. Positions below use the lab frame in metres."""
import json
from pathlib import Path

import torch


class LabTask:
    def __init__(self, device, count, dt):
        root = Path(__file__).parent / "assets/gs_data/uav_scene_01/splatfacto/2026-12-24_085322"
        frame = json.loads((root / "lab_frame.json").read_text())
        self.start = torch.tensor(frame["start"], device=device, dtype=torch.float32)
        self.offset = self.start.clone()
        self.offset[2] = 0
        self.goal = torch.tensor(frame["goal"], device=device) - self.offset
        self.tasks = {}
        for i, (name, instruction) in enumerate([
            ("left", "Fly around the left side of both boxes"),
            ("middle", "Fly between the two boxes"),
            ("right", "Fly around the right side of both boxes"),
        ]):
            y = frame["lane_y"][name]
            gates = torch.tensor([[-.65, y, frame["start"][2]], [.65, y, frame["start"][2]]],
                                 device=device) - self.offset
            text = f"[Task {i}] {instruction}, then hover above the chair."
            self.tasks[text] = [torch.vstack((gates, self.goal))]
        self.hold_steps = round(1.0 / dt)
        self.passed = torch.zeros(count, device=device, dtype=torch.bool)
        self.entered = torch.zeros_like(self.passed)
        self.hold = torch.zeros(count, device=device, dtype=torch.long)
        self.completed = torch.zeros(3, device=device, dtype=torch.long)
        self.attempts = torch.zeros_like(self.completed)

    def reset(self, ids):
        self.entered[ids] = False
        self.passed[ids] = False
        self.hold[ids] = 0

    def evaluate(self, pos, velocity, lane, clearance, done):
        x, y, z = pos.unbind(1)
        goal_delta = pos - (self.goal + self.offset)
        distance = goal_delta.norm(dim=1)
        speed = velocity.norm(dim=1)
        with torch.no_grad():
            # Check the entire box section, including the entrance and exit.
            middle = lane.abs() < .5
            correct = torch.where(middle, y.abs() < .34,
                                  (y * lane.sign() > 1.35) & (y * lane.sign() < 2.45))
            inside = (x.abs() <= .36)
            invalid = inside & (~correct | (z > 1.18))
            self.entered |= inside & correct & (x <= 0)
            self.passed |= self.entered & (x > .36)
            failed = invalid | (clearance < .20) | (z < .25) | (z > 1.8)
            steady = self.passed & (distance < .18) & (speed < .15) & ~failed
            self.hold = torch.where(steady, self.hold + 1, 0)
            success = self.hold >= self.hold_steps
            ended = done | failed | success
            ids = torch.where(middle, 1, torch.where(lane > 0, 0, 2))
            self.completed.scatter_add_(0, ids, success.long())
            self.attempts.scatter_add_(0, ids, ended.long())
        # Dense guidance, then brake and hold. Keep velocity gradients near zero finite.
        near = torch.exp(-4 * distance.square())
        bonus = self.passed.float() * near * (8 + 6 * torch.exp(-4 * speed.square()))
        bonus = bonus - 2 * torch.relu(.35 - clearance) - 15 * failed.float()
        return bonus + 30 * success.float(), ended, success
