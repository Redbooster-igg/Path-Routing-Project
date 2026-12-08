import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from grid import BUILDING, TUNNEL_COST, astar, reserve_path

MAX_GRID_SIZE=30
MAX_CARS=6
CHANNELS=6  # buildings, active area, time, size, paths, tunnels
CAR_FEATURES=5
OBSERVATION_SIZE=CHANNELS*MAX_GRID_SIZE*MAX_GRID_SIZE+CAR_FEATURES*MAX_CARS

MAX_MOVES_PER_CELL=2
SCALE=100.0
PENALTY=10_000
MODEL_PATH="layout_ppo"
CONFIG_PATH=Path(f"{MODEL_PATH}_config.json")
MOVES=[
    (-1, 0), 
    (1, 0), 
    (0, -1), 
    (0, 1)
]

DEFAULT_CONFIG={
    "min_size": 14,
    "max_size": MAX_GRID_SIZE,
    "max_cars": MAX_CARS,
    "min_density": 0.06,
    "max_density": 0.18,
}

def calculate_scenario_cost(blocked, cars, size):
    maze=np.zeros((size, size), dtype=np.uint8)
    for r,c in blocked:
        maze[r,c]=BUILDING

    road_map=np.zeros((size, size), dtype=np.uint8)
    paths=[]
    length=0
    tunnels=0
    for start, goal in cars:
        result=astar(maze, road_map, start, goal)
        if result is None:
            return PENALTY, None, None, []
        path, _=result
        tunnels += len(reserve_path(path, road_map))
        length += len(path)-1
        paths.append(path)
    return length + TUNNEL_COST * tunnels, length, tunnels, paths


class LayoutEnv(gym.Env):
    metadata={"render_modes": []}
    def __init__(
        self,
        min_size=DEFAULT_CONFIG["min_size"],
        max_size=DEFAULT_CONFIG["max_size"],
        max_cars=DEFAULT_CONFIG["max_cars"],
        min_density=DEFAULT_CONFIG["min_density"],
        max_density=DEFAULT_CONFIG["max_density"],
    ):
        super().__init__()
        if not 10 <= min_size <= max_size <= MAX_GRID_SIZE:
            raise ValueError(f"Grid sizes must be between 10 and {MAX_GRID_SIZE}")
        if not 1 <= max_cars <= MAX_CARS:
            raise ValueError(f"max_cars must be between 1 and {MAX_CARS}")
        if not 0.0 <= min_density <= max_density <= 0.25:
            raise ValueError("Building densities must satisfy 0 <= min <= max <= 0.25")

        self.min_size=min_size
        self.max_size=max_size
        self.max_cars=max_cars
        self.min_density=min_density
        self.max_density=max_density
        self.observation_space=spaces.Box(
            0.0, 1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )
        self.action_space=spaces.Discrete(MAX_GRID_SIZE * MAX_GRID_SIZE * 4)

    def _sample_cars(self, size, requested_count):
        perimeter=[]
        for r in range(size):
            for c in range(size):
                if r in (0, size - 1) or c in (0, size - 1):
                    perimeter.append((r,c))

        # Small boards cannot support as many independent routes reliably.
        count=min(requested_count, max(1, size // 5))
        while count:
            for _ in range(200):
                selected=self.np_random.choice(len(perimeter), 2 * count, replace=False)
                points=[perimeter[int(i)] for i in selected]
                cars=tuple((points[i], points[i + 1]) for i in range(0, len(points), 2))
                _, length, _, _=calculate_scenario_cost(set(), cars, size)
                if length is not None:
                    return cars
            count -= 1
        raise RuntimeError("Could not sample a routable set of start/goal pairs")

    def _obs(self):
        board=np.zeros((CHANNELS, MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=np.float32)
        board[1, :self.size, :self.size]=1.0
        board[2, :self.size, :self.size]=(self.max_moves - self.moves_used) / self.max_moves
        board[3, :self.size, :self.size]=self.size / MAX_GRID_SIZE

        for r,c in self.blocked:
            board[0, r,c]=1.0

        path_counts={}
        for path in self.paths:
            for cell in set(path):
                board[4, cell[0], cell[1]]=1.0
                path_counts[cell]=path_counts.get(cell, 0) + 1
        for (r,c), count in path_counts.items():
            if count > 1:
                board[5, r,c]=1.0

        car_features=np.zeros((MAX_CARS, CAR_FEATURES), dtype=np.float32)
        coordinate_scale=MAX_GRID_SIZE - 1
        for car_index, (start, goal) in enumerate(self.cars):
            car_features[car_index]=(
                1.0,
                start[0] / coordinate_scale,
                start[1] / coordinate_scale,
                goal[0] / coordinate_scale,
                goal[1] / coordinate_scale,
            )
        return np.concatenate((board.flatten(), car_features.flatten()))

    def action_masks(self):
        mask=np.zeros(self.action_space.n, dtype=bool)
        for r,c in self.blocked:
            for direction, (dr, dc) in enumerate(MOVES):
                nr, nc=r + dr,c + dc
                if (0 <= nr < self.size and 0 <= nc < self.size
                        and (nr, nc) not in self.blocked
                        and (nr, nc) not in self.endpoints):
                    mask[(r * MAX_GRID_SIZE + c) * 4 + direction]=True
        return mask

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.size=int(self.np_random.integers(self.min_size, self.max_size + 1))
        requested_cars=int(self.np_random.integers(1, self.max_cars + 1))
        self.cars=self._sample_cars(self.size, requested_cars)
        self.endpoints={point for pair in self.cars for point in pair}
        self.max_moves=max(40, self.size * MAX_MOVES_PER_CELL)

        cells=[(r,c) for r in range(self.size) for c in range(self.size)
                 if (r,c) not in self.endpoints]
        density=float(self.np_random.uniform(self.min_density, self.max_density))
        building_count=min(round(self.size * self.size * density), len(cells))

        self.blocked=set()
        for _ in range(300):
            indices=self.np_random.choice(len(cells), building_count, replace=False)
            candidate={cells[int(i)] for i in indices}
            result=calculate_scenario_cost(candidate, self.cars, self.size)
            if result[1] is not None:
                self.blocked=candidate
                break

        # Empty layouts are routable by construction, so this bounds reset time
        # for unusually crowded or unlucky scenarios.
        self.cost, self.length, self.tunnels, self.paths=calculate_scenario_cost(
            self.blocked, self.cars, self.size
        )
        self.moves_used=0
        self.initial_cost=self.cost
        return self._obs(), {
            "size": self.size,
            "n_cars": len(self.cars),
            "density": len(self.blocked) / (self.size * self.size),
            "cost": self.cost,
        }

    def step(self, action):
        self.moves_used += 1
        cell_index, direction=divmod(int(action), 4)
        r,c=divmod(cell_index, MAX_GRID_SIZE)
        dr, dc=MOVES[direction]
        nxt=(r + dr,c + dc)

        valid=(
            (r,c) in self.blocked
            and 0 <= nxt[0] < self.size
            and 0 <= nxt[1] < self.size
            and nxt not in self.blocked
            and nxt not in self.endpoints
        )
        reward=-1.0
        if valid:
            old_cost=self.cost
            self.blocked.remove((r,c))
            self.blocked.add(nxt)
            new_result=calculate_scenario_cost(self.blocked, self.cars, self.size)
            if new_result[1] is None:
                self.blocked.remove(nxt)
                self.blocked.add((r,c))
                valid=False
            else:
                self.cost, self.length, self.tunnels, self.paths=new_result
                reward=float(np.clip((old_cost - self.cost) / SCALE, -5.0, 5.0))

        truncated=self.moves_used >= self.max_moves
        info={
            "cost": self.cost,
            "tunnels": self.tunnels,
            "valid": valid,
            "size": self.size,
            "n_cars": len(self.cars),
        }
        return self._obs(), reward, False, truncated, info

def mask_fn(env):
    return env.unwrapped.action_masks()

def make_env(**kwargs):
    return ActionMasker(LayoutEnv(**kwargs), mask_fn)

def check():
    env=LayoutEnv()
    for seed in range(5):
        obs, info=env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        assert env.length is not None and len(env.paths) == len(env.cars)
        assert 10 <= info["size"] <= MAX_GRID_SIZE
        valid_actions=np.flatnonzero(env.action_masks())
        assert len(valid_actions) > 0
        _, _, terminated, truncated, _=env.step(int(valid_actions[0]))
        assert not terminated and isinstance(truncated, bool)
    print("dynamic environment check passed")


def train(total_timesteps=20_000, n_envs=10, config=None):
    config={**DEFAULT_CONFIG, **(config or {})}
    env=make_vec_env(
        make_env,
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=config,
    )
    model=MaskablePPO(
        "MlpPolicy", env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=512,
        gamma=0.99,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="logs/",
        device="cpu",
    )
    model.learn(total_timesteps=total_timesteps)
    model.save(MODEL_PATH)
    saved_config={
        **config,
        "max_grid_size": MAX_GRID_SIZE,
        "max_supported_cars": MAX_CARS,
    }
    CONFIG_PATH.write_text(json.dumps(saved_config, indent=2))
    env.close()
    print("saved", MODEL_PATH+".zip","and",CONFIG_PATH)

def load_config():
    if CONFIG_PATH.exists():
        saved=json.loads(CONFIG_PATH.read_text())
        if (saved.get("max_grid_size") != MAX_GRID_SIZE
                or saved.get("max_supported_cars") != MAX_CARS):
            raise ValueError("Model capacity constants differ from its saved training config")
        return {key: saved[key] for key in DEFAULT_CONFIG}
    return DEFAULT_CONFIG.copy()

def run_policy(model, env, seed):
    obs, reset_info=env.reset(seed=seed)
    start_cost=env.unwrapped.cost
    terminated=truncated=False
    info=reset_info
    while not (terminated or truncated):
        action, _=model.predict(
            obs,
            action_masks=env.unwrapped.action_masks(),
            deterministic=True,
        )
        obs, _, terminated, truncated, info=env.step(action)
    return start_cost, info["cost"], info["tunnels"], info["size"], info["n_cars"]


def evaluate(episodes=40, first_seed=0, config=None):
    model=MaskablePPO.load(MODEL_PATH)
    env=make_env(**(config or load_config()))
    results=[run_policy(model, env, seed) for seed in range(first_seed, first_seed + episodes)]
    starts=[result[0] for result in results]
    ends=[result[1] for result in results]
    print(f"mean start cost: {np.mean(starts):.1f}")
    print(f"mean final cost: {np.mean(ends):.1f}")
    print(f"improved in {sum(end < start for start, end in zip(starts, ends))}/{episodes} episodes")
    print("results by size and car count:")
    for size, n_cars in sorted({(r[3], r[4]) for r in results}):
        group=[r for r in results if r[3] == size and r[4] == n_cars]
        improved=sum(r[1] < r[0] for r in group)
        print(
            f"  {size}x{size}, {n_cars} cars: "
            f"{np.mean([r[0] for r in group]):.1f} -> "
            f"{np.mean([r[1] for r in group]):.1f}; improved {improved}/{len(group)}"
        )
    env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="?", const=20_000, type=int, metavar="TIMESTEPS")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--min-size", type=int)
    parser.add_argument("--max-size", type=int)
    parser.add_argument("--max-cars", type=int)
    parser.add_argument("--min-density", type=float)
    parser.add_argument("--max-density", type=float)
    args=parser.parse_args()

    overrides={
        "min_size": args.min_size,
        "max_size": args.max_size,
        "max_cars": args.max_cars,
        "min_density": args.min_density,
        "max_density": args.max_density,
    }
    overrides={key: value for key, value in overrides.items() if value is not None}
    if args.train is not None:
        train(args.train, config={**DEFAULT_CONFIG, **overrides})
    elif args.eval:
        evaluate(config={**load_config(), **overrides})
    else:
        check()

if __name__ == "__main__":
    main()