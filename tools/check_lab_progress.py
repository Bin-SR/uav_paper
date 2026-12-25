"""Unit tests for the progress objective. No simulator or weights needed."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'envs'))
from lab_progress import tracking_reward, ProgressStats


def test_progress():
    ref = torch.zeros(1,20,3)
    ref[0,[0,9,13,19]] = torch.tensor([[-3.,0,1],[-.65,1.93,1],[.65,1.93,1],[2.2,-.02,1.35]])
    def score(position, velocity, passed=False, done=False, success=False):
        v = torch.tensor([velocity],dtype=torch.float32,requires_grad=True)
        r = tracking_reward(torch.tensor([position]),v,ref,torch.tensor([.5]),
                            torch.tensor([passed]),torch.tensor([done]),torch.tensor([success]),.8)
        r.backward()
        assert torch.isfinite(v.grad).all()
        return r.item()
    for pos,move,passed in [([-3.,0,1],[.6,.5,0],False),([-.65,1.93,1],[.7,0,0],False),
                            ([.65,1.93,1],[.45,-.55,.1],True)]:
        forward = score(pos,move,passed)
        stop = score(pos,[0,0,0],passed)
        reverse = score(pos,[-x for x in move],passed)
        print(pos, 'forward/stopped/backwards', forward,stop,reverse)
        assert forward > 0 >= stop > reverse
    goal = ref[0,-1].tolist()
    assert score(goal,[0,0,0],True,True,True)>score(goal,[0,0,0],True)>score(goal,[.5,0,0],True)
    s = ProgressStats(3,'cpu')
    yes = torch.ones(3,dtype=torch.bool)
    def add(success):
        s.update(yes,success,yes,torch.tensor([1.93,.2,-1.9]),torch.zeros(3,3))
    for _ in range(10):
        add(~yes)
    assert s.select(False)
    add(yes)
    assert s.select(False)
    s.begin_full_range()
    add(yes)
    assert not any(s.history)
    for _ in range(10):
        add(~yes)
    assert s.select(True)
    print("PASS")


if __name__=='__main__':
    test_progress()
