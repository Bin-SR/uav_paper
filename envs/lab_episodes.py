"""New lab experiment only. Separate route indices, language and initial conditions."""
import numpy as np
import torch
from scipy.spatial import cKDTree


# Entries at the same index use matching sentence structure across all three routes.
def phrases(side):
    middle = side == "middle"
    route = "between the two boxes" if middle else f"to the {side} of both boxes"
    path = "gap between the boxes" if middle else f"{side} passage outside the boxes"
    action = "Go through the middle" if middle else f"Go around both crates on the {side}"
    return {
        "train": (
            f"Fly {route}, then hover above the chair.",
            f"Take the {path} and hold position over the chair.",
            f"{action} and come to a hover over the chair.",
            f"Approach the chair via the {path} and stay above it.",
            f"Pass {route} before hovering over the chair.",
            f"Use the {path}. Stop and hover above the chair.",
            f"To reach the chair, fly {route}. Hold steady above the seat.",
            f"{action}. Once past the boxes, hover over the seat of the chair.",
        ),
        "heldout": (
            f"Keep the chair as your destination. Travel {route} and hover directly over it.",
            f"Follow the {path} until you clear the crates, then remain airborne over the chair.",
            f"Hover above the chair after flying {route}.",
        ),
    }


PROMPTS = tuple(phrases(side) for side in ("left", "middle", "right"))


class LabEpisodes:
    def __init__(self, env, settings, seed):
        self.cfg = settings
        self.low = np.asarray(settings["low"], dtype=float)
        self.high = np.asarray(settings["high"], dtype=float)
        if self.low.shape != (4,) or self.high.shape != (4,) or not np.all(self.low <= self.high):
            raise ValueError("Invalid lab start ranges")
        self.radius = float(settings["clearance_m"])
        self.pose_rng, self.text_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
        self.tree = cKDTree(env.traj_planner.points)
        self.offset = env.lab.offset.cpu().numpy()
        self.nominal = np.r_[env.lab.start.cpu().numpy(), 0.]
        self.wps = np.stack([task[0].cpu().numpy() for task in env.lab.tasks.values()]) + self.offset
        self.starts = np.zeros((env.num_envs, 4))
        self.count = 0
        self.scale = 1.0
        # Each reference has 20 points including the actual start, both gates and the goal.
        self.tails = []
        for a, b, goal in self.wps:
            if not self.clear(a, b) or not self.clear(b, goal):
                raise ValueError("Lab waypoints violate the requested clearance")
            self.tails.append(np.vstack((np.linspace(a, b, 5)[1:], np.linspace(b, goal, 7)[1:])))

    def clear(self, a, b):
        # Distance to the cloud is 1-Lipschitz. Allow half a sample interval for interpolation.
        n = max(1, int(np.ceil(np.linalg.norm(b-a) / .015)))
        distances = self.tree.query(np.linspace(a, b, n+1))[0]
        return distances.min() >= self.radius + np.linalg.norm(b-a) / (2*n)

    def sample(self):
        for _ in range(100):
            start = self.pose_rng.uniform(self.low, self.high) if self.cfg["random_start"] else self.nominal
            if self.scale < 1.0:
                start = self.nominal + self.scale * (start - self.nominal)
            # Reject for all routes to avoid leaking the requested direction through the start.
            if all(self.clear(start[:3], gate) for gate in self.wps[:, 0]):
                return start
            if not self.cfg["random_start"]:
                break
        raise RuntimeError("No collision-free lab start for all routes within the configured bounds")

    def reset(self, env, ids):
        split = self.cfg["eval_split"] if env.visualize else "train"
        poses, paths = [], []
        for i in ids.tolist():
            route = env.eval_task_id if env.visualize else int(self.text_rng.integers(3))
            bank = PROMPTS[route][split]
            limit = max(1, int(np.ceil(len(bank) * self.scale)))
            prompt = bank[int(self.text_rng.integers(limit))]
            start = self.sample()
            self.starts[i] = start
            poses.append(start)
            entry = np.linspace(start[:3], self.wps[route, 0], 10)
            paths.append(np.vstack((entry, self.tails[route])))
            env.task_list[i] = prompt
            if self.count < 6:
                print(f"Lab {split} start={start.round(3).tolist()} prompt={prompt}", flush=True)
            self.count += 1
        pose = torch.as_tensor(np.array(poses), dtype=torch.float32, device=env.device)
        env.start_pos[ids] = pose[:, :3] - env.lab.offset
        env.state_joint_q[ids, :3] = env.start_pos[ids]
        # Positive lab yaw points left. The renderer reflects the Y axis.
        half = -.5 * torch.deg2rad(pose[:, 3])
        env.state_joint_q[ids, 3:5] = 0.
        env.state_joint_q[ids, 5] = half.sin()
        env.state_joint_q[ids, 6] = half.cos()
        ref = torch.as_tensor(np.array(paths), dtype=torch.float32, device=env.device)
        env.ref_traj_tensor[ids] = ref
        env.reward_wp_tensor[ids] = ref[:, [9, 13, 19]] - env.lab.offset
        env.obs_hist_buf.buffer[ids] = 0
