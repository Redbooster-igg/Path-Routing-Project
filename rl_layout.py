import argparse
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from grid import BUILDING, TUNNEL_COST, astar, reserve_path

MAX_GRID_SIZE=30
CHANNELS=8  # buildings, active area, time, size, paths, tunnels, endpoints, PRIORITY

MAX_CARS=6
CAR_FEATURES=5
OBSERVATION_SIZE= CHANNELS*MAX_GRID_SIZE**2+CAR_FEATURES*MAX_CARS
STOP_ACTION=MAX_GRID_SIZE * MAX_GRID_SIZE * 4

MAX_MOVES_PER_CELL=6
ACTION_MASK_RADIUS=3

SCALE=100.0
PENALTY=10_000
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
        if result is None: #unroutable
            return PENALTY, None, None, []
        
        path, _=result
        tunnels+=len(reserve_path(path, road_map))
        length+=len(path)-1
        paths.append(path)
    return length+TUNNEL_COST*tunnels, length, tunnels, paths

class LayoutEnv(gym.Env):
    metadata={
        "render_modes": [],
        "render_fps":60,
    }
    def __init__(
        self,
        min_size=DEFAULT_CONFIG["min_size"],
        max_size=DEFAULT_CONFIG["max_size"],
        max_cars=DEFAULT_CONFIG["max_cars"],
        min_density=DEFAULT_CONFIG["min_density"],
        max_density=DEFAULT_CONFIG["max_density"],
        priority_fraction=0.10,
    ):
        super().__init__()
        self.min_size=min_size
        self.max_size=max_size
        self.max_cars=max_cars
        self.min_density=min_density
        self.max_density=max_density
        self.priority_fraction=priority_fraction
        self.priority = set()
        
        self.observation_space=spaces.Box(
            0.0, 1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
        ) 
        # if 30x30 
        # 0-3599    3600 means STOP
        self.action_space=spaces.Discrete(STOP_ACTION+1)

    def _sample_cars(self, size, requested_count):
        perimeter=[]
        for r in range(size):
            for c in range(size):
                if r in (0, size-1) or c in (0, size-1):
                    perimeter.append((r,c))
        
        count=requested_count
        while count:
            for _ in range(200):
                selected=self.np_random.choice(
                    len(perimeter), 
                    2*count, 
                    replace=False
                )
                
                points=[perimeter[int(i)] for i in selected]
                cars=tuple((points[i], points[i + 1]) for i in range(0, len(points), 2))
                
                _, length, _, _=calculate_scenario_cost(set(), cars, size)
                if length is not None:
                    return cars
            count -= 1
        raise RuntimeError("Couldn't sample a routable set of start/goal pairs")

    def _obs(self):
        # 7,30,30   ===>   ____
        board=np.zeros((CHANNELS, MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=np.float32)
        board[1, :self.size, :self.size]=1.0                                             # Valid grid area top-left becomes 1.0
        board[2, :self.size, :self.size]=(self.max_moves-self.moves_used)/self.max_moves # Moves left
        board[3, :self.size, :self.size]=self.size / MAX_GRID_SIZE #size
        for r,c in self.blocked:
            board[0,r,c]=1.0
        for r,c in self.priority:
            board[7,r,c]=1.0

        path_counts={}
        for path in self.paths:
            for cell in set(path):
                board[4, cell[0], cell[1]]=1.0
                path_counts[cell]=path_counts.get(cell, 0)+1
                
        for (r,c),count in path_counts.items():
            if count>1:
                board[5, r,c]=1.0
        
        for r, c in self.endpoints:
            board[6, r, c]=1.0

        # 0-buildings 1-valid grid 2-moves 3-size 4-path 5-overlap 6-endpoints        
        car_features=np.zeros((MAX_CARS, CAR_FEATURES), dtype=np.float32)
        coordinate_scale=MAX_GRID_SIZE-1
        for car_index, (start, goal) in enumerate(self.cars):
            car_features[car_index]=(
                1.0,
                start[0]/coordinate_scale,
                start[1]/coordinate_scale,
                goal[0]/coordinate_scale,
                goal[1]/coordinate_scale,
            )
        return np.concatenate((
            board.flatten(), 
            car_features.flatten()
        ))
#
    def _layout_potential(self):
        if self.tunnels is None or not self.paths:
            return 0.0
        path_counts = {}
        for path in self.paths:
            for cell in set(path):
                path_counts[cell]=path_counts.get(cell, 0)+1

        tunnel_zone=set() # Cells close to overlapping routes
        path_zone=set() # Cells close to active routes
        for (r,c), cnt in path_counts.items():
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    path_zone.add((r+dr, c+dc))
            if cnt>1:
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        tunnel_zone.add((r+dr, c+dc))

        pressure = 0.0
        for cell in self.blocked:
            if cell in tunnel_zone:
                pressure+=1.0
            elif cell in path_zone:
                pressure+=0.35
        return -0.05*pressure
#
    def action_masks(self):
        mask=np.zeros(self.action_space.n, dtype=bool)
        route_cells=set()
        
        for path in self.paths:
            route_cells.update(path)
            
        nearby_cells=set()
        for pr, pc in route_cells:
            for dr in range(-ACTION_MASK_RADIUS, ACTION_MASK_RADIUS+1):
                remaining = ACTION_MASK_RADIUS-abs(dr)
                for dc in range(-remaining, remaining+1): #manhattan distance of 1
                    nr = pr+dr
                    nc = pc+dc
                    
                    if 0<=nr<self.size and 0<=nc<self.size:
                        nearby_cells.add((nr,nc))
        
        movable_buildings = self.blocked-self.priority
        
        candidate_buildings = movable_buildings.intersection(nearby_cells)
        if not candidate_buildings:
            candidate_buildings=candidate_buildings.copy()
            
        def add_legal_actions(buildings):
            for r,c in buildings:
                for directions, (dr, dc) in enumerate(MOVES):
                    nr=r+dr
                    nc=c+dc
                    if(0<=nr<self.size and 0<=nc<self.size and (nr,nc) not in self.blocked):
                        action=(r*MAX_GRID_SIZE+c)*4+directions
                        mask[action]=True
                        
            for action in self._rejected:
                mask[action]=False
                    
        add_legal_actions(candidate_buildings)
        if not mask.any():
            add_legal_actions(movable_buildings)
            
        if self.tunnels==0 or not mask.any():
            mask[STOP_ACTION]=True                    
        return mask

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.size=int(self.np_random.integers(self.min_size, self.max_size+1))
        
        requested_cars=int(self.np_random.integers(1, self.max_cars + 1))
        self.cars=self._sample_cars(self.size, requested_cars)
        self.endpoints={point for pair in self.cars for point in pair}
        self.max_moves=max(40, self.size*MAX_MOVES_PER_CELL)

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
        
        priority_count=round(len(self.blocked)*self.priority_fraction) 
        buildings = sorted(self.blocked)
        if priority_count > 0:
            selected = self.np_random.choice(
                len(self.blocked),
                size=priority_count,
                replace=False
            )
            self.priority={buildings[int(i)] for i in selected}
        else:
            self.priority=set()
        
        self.moves_used=0
        self._rejected=set()
        self.initial_cost=self.cost
        return self._obs(), {
            "size": self.size,
            "n_priority": len(self.priority),
            "n_cars": len(self.cars),
            "density": len(self.blocked)/(self.size*self.size),
            "cost": self.cost,
        }

    def step(self, action):
        action=int(action)
        if action==STOP_ACTION:
            return self._obs(), 0.0, True, False,{ #terminated=True Truncated=False
                "cost": self.cost,
                "tunnels": self.tunnels,
                "valid": True,
                "stopped": True,
                "size": self.size,
                "n_cars": len(self.cars),
            }
        
        self.moves_used+=1
        cell_index, direction=divmod(action, 4)
        r,c=divmod(cell_index, MAX_GRID_SIZE)
        
        dr, dc=MOVES[direction]
        nxt=(r+dr, c+dc)
        valid=(
            (r,c) in self.blocked
            and (r, c) not in self.priority
            and 0 <= nxt[0] < self.size
            and 0 <= nxt[1] < self.size
            and nxt not in self.blocked
            and nxt not in self.endpoints
        )
        reward=-1.0
        if valid:
            old_cost=self.cost
            old_potential=self._layout_potential()
            self.blocked.remove((r,c))
            self.blocked.add(nxt)
            
            new_result=calculate_scenario_cost(self.blocked, self.cars, self.size)
            if new_result[1] is None:
                self.blocked.remove(nxt)
                self.blocked.add((r,c))
                valid=False
                self._rejected.add(int(action))
            else:
                self.cost, self.length, self.tunnels, self.paths=new_result
                new_potential=self._layout_potential()
                cost_delta=float(np.clip((old_cost-self.cost)/SCALE, -5.0, 5.0))
                shaping=float(np.clip(new_potential - old_potential, -0.25, 0.25))
                reward=cost_delta + shaping
                self._rejected.clear()

        truncated=self.moves_used >= self.max_moves
        info={
            "cost": self.cost,
            "tunnels": self.tunnels,
            "valid": valid,
            "size": self.size,
            "n_cars": len(self.cars),
        }
        return self._obs(), reward, False, truncated, info

def make_env(**kwargs):
    return LayoutEnv(**kwargs)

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
        assert isinstance(terminated, (bool, np.bool_))
        assert isinstance(truncated, (bool, np.bool_))
    print("Dynamic environment check passed")

def train(
    total_timesteps=100_000,
    config=None,
    seed=1,
    steps_per_epoch=8192,
    minibatch_size=512,
    train_pi_iters=4,
    ent_coef=0.05,
    output="ppo_layout.zip",
    resume=None,
    n_envs=1,
    device="auto",
):
    from ppo1 import train_layout
    env_config = {
        **DEFAULT_CONFIG,
        **(config or {})
    }
    
    train_layout(
        total_timesteps=total_timesteps,
        config=env_config,
        seed=seed,
        steps_per_epoch=steps_per_epoch,
        minibatch_size=minibatch_size,
        train_pi_iters=train_pi_iters,
        train_v_iters=train_pi_iters,
        ent_coef=ent_coef,
        output=output,
        resume=resume,
        n_envs=n_envs,
        device=device,
    )

def evaluate(episodes=10, seed=1, model="ppo_layout.zip"):
    from ppo1 import evaluate_layout
    evaluate_layout(model=model, episodes=episodes, seed=seed)

def main():
    parser=argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", nargs="?", const=100_000, type=int, default=None, metavar="TIMESTEPS")
    mode.add_argument("--eval", action="store_true")
    mode.add_argument("--check", action="store_true")
    
    parser.add_argument("--steps-per-epoch", type=int, default=8192)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--train-pi-iters", type=int, default=4)
    parser.add_argument("--ent-coef", type=float, default=0.05)
    parser.add_argument("--resume", default=None)
    
    parser.add_argument("--output", default="ppo_layout.zip")
    parser.add_argument("--model", default="ppo_layout.zip")
    
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-envs", type=int, default=1, help="Parallel env workers (0 = all CPU cores)")
    parser.add_argument("--device", default="auto", help="PyTorch device (auto, cpu, cuda)")
        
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
    
    env_config = {
        **DEFAULT_CONFIG,
        **overrides
    }
    if args.train is not None:
        if args.train<=0:
            parser.error("--train must be +ve")
        
        train(
            total_timesteps=args.train,
            config=env_config,
            seed=args.seed,
            steps_per_epoch=args.steps_per_epoch,
            minibatch_size=args.minibatch_size,
            train_pi_iters=args.train_pi_iters,
            ent_coef=args.ent_coef,
            output=args.output,
            resume=args.resume,
            n_envs=args.n_envs,
            device=args.device,
        )
    elif args.eval:
        if args.episodes<=0:
            parser.error("--episodes must be +ve")
                
        evaluate(episodes=args.episodes, seed=args.seed, model=args.model)
    else:
        check()

if __name__ == "__main__":
    main()
