"""Run from repository root with the grad_nav environment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'envs'))
import torch
from lab_task import LabTask


def test_tasks():
    lab = LabTask("cpu", 3, .05)
    lane = torch.stack([task[0][0, 1] for task in lab.tasks.values()])
    start = lab.start.repeat(3, 1)
    ids = torch.arange(3)
    def step(pos, speed=0., clearance=.5):
        vel = torch.zeros_like(pos)
        vel[:, 0] = speed
        return lab.evaluate(pos, vel, lane, torch.full((3,), clearance), torch.zeros(3, dtype=torch.bool))

    assert torch.equal(start[0], torch.tensor([-3., 0., 1.]))
    chair = (lab.goal + lab.offset).repeat(3, 1)
    for _ in range(22):
        assert not step(chair)[2].any()
    entry = start.clone()
    entry[:, 0], entry[:, 1] = -.3, lane
    assert step(entry.roll(1, 0))[1].all()
    lab.reset(ids)
    assert step(entry, clearance=.1)[1].all()
    lab.reset(ids)
    above = entry.clone()
    above[:, 2] = 1.4
    assert step(above)[1].all()
    lab.reset(ids)
    for x in [-.3, 0., .3, .45]:
        entry[:, 0] = x
        assert not step(entry)[1].any()
    assert lab.passed.all()
    for _ in range(19):
        assert not step(chair)[2].any()
    assert not step(chair, speed=.4)[2].any()
    for _ in range(19):
        assert not step(chair)[2].any()
    assert step(chair)[2].all()
    assert lab.completed.tolist() == [1, 1, 1]
    lab.reset(ids)
    assert not lab.passed.any() and not lab.hold.any()
    print('PASS: 3 routes, no shortcut, wrong lane, overflight, collision, interrupted hold, success and reset')


if __name__ == '__main__':
    test_tasks()
