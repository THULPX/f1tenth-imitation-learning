"""Compare BC, DAgger and normalized-regression DAgger in F1TENTH."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import yaml
from numba import njit
from scipy.spatial import cKDTree

from prepare import ROOT, UPSTREAM, verify_source

REPEAT = 4
MAX_SPEED = 12.0
MAX_STEER = 0.4189
METHODS = ("bc", "dagger", "balanced_dagger", "route_dagger")
ROUTE_LOOKAHEAD = np.array([0.0, 0.35, 0.75, 1.05, 1.45, 2.1, 3.2, 5.0])
ROUTE_DIM = 30 + 2 * ROUTE_LOOKAHEAD.size + 1
ROUTED = {"route_dagger", "preview_dagger", "guarded_dagger"}
MAPS = {
    "train": "example_map/config_example_map.yaml",
    "transfer": "gene_eval_map/config_gene_map.yaml",
}


def save_rows(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load_source(source):
    verify_source(source)
    sys.path[:0] = [str(source / "gym"), str(source / "imitation_learning")]
    # The old gym plugin returns four values. Direct construction preserves this API.
    from f110_gym.envs import base_classes
    from f110_gym.envs.f110_env import F110Env
    from policies.agents.agent_mlp import AgentPolicyMLP
    from policies.experts.expert_waypoint_follower import ExpertWaypointFollower
    base_classes.check_ttc_jit = legacy_ttc
    return F110Env, AgentPolicyMLP, ExpertWaypointFollower


@njit(cache=True)
def legacy_ttc(scan, velocity, scan_angles, cosines, side_distances, threshold):
    """Return false on a clear scan, including when the car is moving."""
    if velocity == 0:
        return False
    for ray in range(scan.size):
        projected_speed = velocity * cosines[ray]
        if projected_speed:
            time_to_contact = (scan[ray] - side_distances[ray]) / projected_speed
            if 0 <= time_to_contact < threshold:
                return True
    return False


class Track:
    def __init__(self, source, split, simulator, expert_cls):
        folder = source / "imitation_learning"
        config = yaml.safe_load((folder / "map" / MAPS[split]).read_text(encoding="utf-8"))
        for key in ("map_path", "wpt_path"):
            config[key] = str((folder / config[key]).resolve())
        self.config = argparse.Namespace(**config)
        self.env = simulator(num_agents=1, map=self.config.map_path, map_ext=self.config.map_ext, seed=12345)
        self.expert = expert_cls(self.config)
        waypoints = self.expert.planner.waypoints
        self.center = waypoints[:, [self.config.wpt_xind, self.config.wpt_yind]]
        self.tree = cKDTree(self.center)
        self.chain = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.center, axis=0), axis=1))]
        self.length = self.chain[-1] + np.linalg.norm(self.center[0] - self.center[-1])

    def pose(self, fraction, offset, yaw_error):
        idx = int(fraction * len(self.center)) % len(self.center)
        point = self.center[idx]
        tangent = self.center[(idx + 1) % len(self.center)] - self.center[(idx - 1) % len(self.center)]
        heading = np.arctan2(tangent[1], tangent[0])
        left = np.array([-np.sin(heading), np.cos(heading)])
        return np.r_[point + offset * left, heading + yaw_error]

    def teacher(self, state):
        speed, steer = self.expert.plan(*state, 0.82461887897713965, 0.90338203837889)
        return np.array([steer, speed], dtype=np.float32)

    def nearest_arc(self, xy):
        dist, idx = self.tree.query(xy)
        return dist, self.chain[idx]

    def activate(self):
        # The upstream laser scanner is shared between simulator instances.
        self.env.sim.set_map(self.env.map_path, self.config.map_ext)

    def route_observation(self, scan, state, speed):
        """Express local map waypoints in the ego frame without using expert actions."""
        _, waypoint = self.tree.query(state[:2])
        arc = (self.chain[waypoint] + ROUTE_LOOKAHEAD) % self.length
        indices = np.searchsorted(self.chain, arc).clip(max=len(self.center) - 1)
        dx, dy = (self.center[indices] - state[:2]).T
        c, s = np.cos(state[2]), np.sin(state[2])
        local_route = np.column_stack((c * dx + s * dy, -s * dx + c * dy)) / 5.0
        return np.r_[np.clip(scan[::36], 0, 10) / 10, local_route.ravel(), speed / MAX_SPEED].astype(np.float32)


def state_from(obs):
    return np.array([obs["poses_x"][0], obs["poses_y"][0], obs["poses_theta"][0]])


def preview_features(observations):
    """Emphasize short-range lateral error without introducing new sensor data."""
    x = np.array(observations, dtype=np.float32, copy=True)
    x[..., :30] *= 0.1
    x[..., 31:46:2] *= 5.0 / np.maximum(ROUTE_LOOKAHEAD, 0.5)
    return x


def limit_speed(action, features):
    """Apply a soft cap only if lateral deviation or steering demand is elevated."""
    steer, speed = action
    offset = abs(features[31] * 5.)
    risk = max(offset/.12, abs(steer)/.115)
    cap = 7.5 - 2.8 * np.clip((risk-.6)/.55, 0., 1.)
    return np.array([steer, min(speed, cap)], dtype=np.float32)


class ScaledPolicy:
    """Train in normalized steering/speed units, then restore physical actions."""

    action_scale = np.array([MAX_STEER, MAX_SPEED], dtype=np.float32)

    def __init__(self, policy, prescaled=False, preview=False, guard=False):
        self.policy = policy
        self.prescaled = prescaled
        self.preview = preview
        self.guard = guard

    def scale_scan(self, scan):
        if self.preview:
            return preview_features(scan)
        return scan if self.prescaled else np.clip(scan, 0.0, 10.0) / 10.0

    def train(self, observations, actions):
        return self.policy.train(self.scale_scan(observations), actions / self.action_scale)

    def get_action(self, observation):
        action = self.policy.get_action(self.scale_scan(observation)) * self.action_scale
        return limit_speed(action, observation) if self.guard else action

    def state_dict(self):
        return self.policy.state_dict()


def side_clearance(scan):
    # Rays at roughly 30–95 degrees on both sides, excluding the forward arc.
    return float(min(np.quantile(scan[140:420], .10), np.quantile(scan[660:940], .10)))


def rollout(track, pose, agent, steps, keep_samples=False, use_route=False):
    obs, _, done, _ = track.env.reset(pose[None])
    state = state_from(obs)
    _, prev_arc = track.nearest_arc(state[:2])
    progress, distance = 0.0, 0.0
    errors, path, samples = [], [state[:2].tolist()], []
    completed, tick = False, 0
    with torch.no_grad():
        for _ in range(steps):
            if done:
                break
            tick += 1
            scan = np.asarray(obs["scans"][0], dtype=np.float32)
            features = track.route_observation(scan, state, obs["linear_vels_x"][0]) if use_route else scan
            action = track.teacher(state) if agent is None else agent.get_action(features)
            if keep_samples:
                samples.append((features, state, action.copy() if agent is None else None, side_clearance(scan)))
            safe_action = np.array([np.clip(action[0], -MAX_STEER, MAX_STEER),
                                    np.clip(action[1], 0, MAX_SPEED)])[None]
            for _physics_step in range(REPEAT):
                obs, _, done, _ = track.env.step(safe_action)
                if done:
                    break
            current = state_from(obs)
            distance += float(np.linalg.norm(current[:2] - state[:2]))
            state = current
            path.append(state[:2].tolist())
            error, arc = track.nearest_arc(state[:2])
            errors.append(float(error))
            delta = (arc - prev_arc + track.length / 2) % track.length - track.length / 2
            if abs(delta) < 3:
                progress += float(delta)
            prev_arc = arc
            # Require physical travel as well as progress to reject start-line shortcuts.
            if progress >= track.length - 0.40 and distance >= 0.90 * track.length:
                completed = not bool(obs["collisions"][0])
                break
    metrics = {
        "finished": int(completed), "collision": int(bool(obs["collisions"][0])),
        "progress_fraction": float(np.clip(progress / track.length, 0, 1)),
        "distance_m": distance, "rmse_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0,
        "lap_time_s": float(track.env.current_time) if completed else "",
        "control_steps": tick,
    }
    return metrics, samples, path


def collect(track, agent, count, rng, use_route=False):
    samples = []
    attempts = 0
    while len(samples) < count:
        attempts += 1
        if attempts > count:
            raise RuntimeError("No usable rollouts. Check map and reset poses.")
        pose = track.pose(*rng.uniform([0.0, -0.24, -0.09], [1.0, 0.24, 0.09]))
        _, episode, _ = rollout(track, pose, agent, min(500, count - len(samples)),
                                keep_samples=True, use_route=use_route)
        if episode:
            samples.extend(episode)
    return samples


def label_pool(track, pool, count, rng, prioritized):
    if prioritized:
        clearance = np.array([sample[3] for sample in pool])
        weights = 0.35 + 0.65 * np.exp(-clearance / 0.8)
        indices = rng.choice(len(pool), count, replace=False, p=weights / weights.sum())
    else:
        indices = rng.choice(len(pool), count, replace=False)
    chosen = [pool[index] for index in indices]
    return [(features, state, track.teacher(state), clearance) for features, state, _, clearance in chosen]


def fit(agent, dataset, updates, rng):
    observations = np.stack([sample[0] for sample in dataset])
    actions = np.stack([sample[2] for sample in dataset])
    losses = []
    for _ in range(updates):
        idx = rng.integers(len(actions), size=64)
        losses.append(agent.train(observations[idx], actions[idx]))
    return float(np.mean(losses[-min(40, len(losses)):]))


def evaluate(agent, tracks, method, seed, eval_seed, episodes, horizon, folder):
    rows, plots = [], []
    for name, track in tracks.items():
        track.activate()
        rng = np.random.default_rng(eval_seed if name == "train" else eval_seed + 1)
        fractions = np.linspace(0.035, 0.96, episodes)
        for i, station in enumerate(fractions):
            offset = float(rng.uniform(-0.28, 0.28))
            angle = float(rng.uniform(-0.12, 0.12))
            pose = track.pose(station, offset, angle)
            metrics, _, path = rollout(track, pose, agent, horizon, use_route=method in ROUTED)
            rows.append({
                "method": method, "train_seed": seed, "track": name, "episode": i,
                "start_fraction": station, "offset_m": offset, "yaw_error_rad": angle,
                **metrics,
            })
            if i < 3 or method in ROUTED:
                plots.append({"track": name, "episode": i, "path": path,
                              "centerline": track.center[::3].tolist()})
    save_rows(folder / "eval.csv", rows)
    (folder / "trajectories.json").write_text(json.dumps(plots), encoding="utf-8")
    print(f"{method}/{seed}: {sum(row['finished'] for row in rows)}/{len(rows)} laps", flush=True)


def run(args, tracks, agent_cls, method):
    folder = args.output / f"{method}-{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if method == "expert":
        evaluate(None, tracks, method, args.seed, args.eval_seed, args.episodes, args.horizon, folder)
        return
    train_track = tracks["train"]
    train_track.activate()
    torch.manual_seed(args.seed)
    use_route = method in ROUTED
    agent = agent_cls(ROUTE_DIM if use_route else 1080, 256, 2, 0.001, torch.device(args.device))
    if args.evaluate_only:
        state = torch.load(folder / "policy.pt", map_location=args.device, weights_only=True)
        agent.load_state_dict(state)
    if method == "balanced_dagger" or use_route:
        agent = ScaledPolicy(agent, prescaled=use_route, preview=method in {"preview_dagger","guarded_dagger"},
                             guard=method=="guarded_dagger")
    if args.evaluate_only:
        evaluate(agent, tracks, method, args.seed, args.eval_seed, args.episodes, args.horizon, folder)
        return
    rng = np.random.default_rng(args.seed)
    optim_rng = np.random.default_rng(args.seed + 7919)
    dataset, history = [], []
    started = perf_counter()
    for stage in range(args.rounds):
        if method == "bc" or stage == 0:
            new = collect(train_track, None, args.per_round, rng, use_route=use_route)
        else:
            pool = collect(train_track, agent, 2 * args.per_round, rng, use_route=use_route)
            new = label_pool(train_track, pool, args.per_round, rng, method == "clearance_dagger")
        dataset.extend(new)
        loss = fit(agent, dataset, args.updates, optim_rng)
        history.append({
            "method": method, "train_seed": args.seed, "round": stage + 1,
            "expert_labels": len(dataset), "optimizer_updates": (stage + 1) * args.updates,
            "mean_batch_mse": loss, "selected_clearance_m": np.mean([row[3] for row in new]),
            "mean_abs_label_steer_rad": np.mean([abs(row[2][0]) for row in new]),
        })
        print(f"{method}/{args.seed} round {stage + 1}: {len(dataset)} labels, batch MSE {loss:.4f}", flush=True)
    elapsed = perf_counter() - started
    save_rows(folder / "train.csv", history)
    torch.save(agent.state_dict(), folder / "policy.pt")
    metadata = {
        "method": method, "train_seed": args.seed, "device": args.device,
        "wall_seconds": elapsed, "expert_labels": len(dataset), "rounds": args.rounds,
        "optimizer_updates": args.rounds * args.updates, "repeat": REPEAT, "eval_seed": args.eval_seed,
    }
    (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    evaluate(agent, tracks, method, args.seed, args.eval_seed, args.episodes, args.horizon, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--method", choices=(*METHODS, "preview_dagger", "guarded_dagger", "clearance_dagger", "expert", "all"), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, default=7326)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--per-round", type=int, default=1200)
    parser.add_argument("--updates", type=int, default=650)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=1700)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--evaluate-only", action="store_true", help="evaluate the saved policy instead of training")
    args = parser.parse_args()
    if args.method == "guarded_dagger" and not args.evaluate_only:
        parser.error("guarded_dagger reuses the trained preview_dagger checkpoint with --evaluate-only")
    if min(args.per_round, args.rounds, args.updates, args.episodes, args.horizon) < 1:
        parser.error("budgets and episode settings must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("this PyTorch installation cannot use CUDA")
    torch.set_num_threads(1)
    source = args.upstream.resolve()
    simulator, agent_cls, expert_cls = load_source(source)
    tracks = {name: Track(source, name, simulator, expert_cls) for name in MAPS}
    methods = METHODS if args.method == "all" else (args.method,)
    for method in methods:
        run(args, tracks, agent_cls, method)


if __name__ == "__main__":
    main()
