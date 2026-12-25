"""Offline checks for bounded lab resets and disjoint CLIP prompt sets."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import open3d as o3d
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'envs'))
from lab_task import LabTask
from lab_episodes import LabEpisodes, PROMPTS
from lab_heading import lab_yaw


def test_episodes():
    cfg = yaml.safe_load((ROOT / 'examples/cfg/gradnav_vla_moe/drone_lab_random.yaml').read_text())
    settings = cfg['params']['env_hyper']['LAB_EPISODES']
    points = np.asarray(o3d.io.read_point_cloud(str(ROOT / 'envs/assets/point_cloud/uav_scene_01.ply')).points)
    n = 12
    env = SimpleNamespace(num_envs=n, lab=LabTask('cpu', n, .05), device='cpu',
                          traj_planner=SimpleNamespace(points=points), visualize=False,
                          start_pos=torch.zeros(n, 3), state_joint_q=torch.zeros(n, 7),
                          ref_traj_tensor=torch.zeros(n, 20, 3), reward_wp_tensor=torch.zeros(n, 3, 3),
                          task_list=[''] * n, obs_hist_buf=SimpleNamespace(buffer=torch.ones(n, 5, 73)))
    sampler = LabEpisodes(env, settings, 17)
    sampler.count = 6
    seen = set()
    train = {t for group in PROMPTS for t in group['train']}
    held = {t for group in PROMPTS for t in group['heldout']}
    assert len(train)==24 and len(held)==9 and train.isdisjoint(held)
    assert all('task' not in t.lower() and not any(c.isdigit() for c in t) for t in train | held)
    for _ in range(25):
        sampler.reset(env, torch.arange(n))
        assert np.all((sampler.starts >= sampler.low) & (sampler.starts <= sampler.high))
        assert torch.allclose(env.ref_traj_tensor[:,0], env.start_pos + env.lab.offset, atol=1e-6)
        assert torch.allclose(env.reward_wp_tensor[:,-1], env.lab.goal.expand(n,3))
        assert np.allclose(torch.rad2deg(lab_yaw(env.state_joint_q[:,3:])), sampler.starts[:,3], atol=1e-5)
        for i,text in enumerate(env.task_list):
            route = next(j for j,g in enumerate(PROMPTS) if text in g['train'])
            assert np.allclose(env.ref_traj_tensor[i,[9,13,19]],sampler.wps[route])
            seen.add(text)
    assert seen == train
    env.visualize = True
    other = env.state_joint_q[1:].clone()
    for route in range(3):
        env.eval_task_id=route
        sampler.reset(env, torch.tensor([0]))
        assert env.task_list[0] in PROMPTS[route]['heldout']
    assert torch.equal(other,env.state_joint_q[1:])
    settings['random_start']=False
    sampler.reset(env,torch.tensor([0]))
    assert np.allclose(sampler.starts[0],[-3,0,1,0])
    print('PASS: 300 starts, yaw, paths, 24 training and 9 held-out texts, partial reset and fixed start')


if __name__ == '__main__':
    test_episodes()
