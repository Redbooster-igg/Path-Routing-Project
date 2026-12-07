import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from grid import SIZE as N, BUILDING
from main import calculate_cost, CARS, ENDPOINTS, N_BUILDINGS

MOVES=[
    (-1, 0), 
    (1, 0), 
    (0, -1), 
    (0, 1)
]
MAX_MOVES=40
STEP_PENALTY=0.02
SCALE=100.0
MODEL_PATH="layout_ppo"

class LayoutEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.endpoints=set(ENDPOINTS)
        self.observation_space=spaces.Box(0.0, 1.0, (3*N*N,), np.float32) #1200 numbers
        self.action_space=spaces.Discrete(N*N*4)
        self.blocked=set()
        
    def _obs(self):
        obs=np.zeros((3,N,N), np.float32)
        for r, c in self.blocked:# marks car start and goal cells
            obs[0,r,c]=1.0
            
        for r,c in self.endpoints:
            obs[1,r,c]=1.0
        
        obs[2,:,:]=(MAX_MOVES-self.moves_used)/MAX_MOVES
        return obs.flatten()
    
    def action_masks(self):
        mask=np.zeros(N*N*4, dtype=bool)
        for r,c in self.blocked:
            for d,(dr, dc) in enumerate(MOVES):
                nr, nc = r + dr, c + dc
                if (0 <= nr < N and 0 <= nc < N
                        and (nr, nc) not in self.blocked
                        and (nr, nc) not in self.endpoints):
                    mask[(r * N + c) * 4 + d] = True
        return mask
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        cells = [(r, c) for r in range(N) for c in range(N) 
                if (r, c) not in self.endpoints]
        idx = self.np_random.choice(len(cells), N_BUILDINGS, replace=False)
        self.blocked = {cells[i] for i in idx}
        self.moves_used = 0
        self.cost, self.length, self.tunnels, self.paths = calculate_cost(self.blocked)
        return self._obs(), {}
    
    def step(self, action):
        self.moves_used += 1
        cell_idx, d = divmod(int(action), 4)
        r, c = divmod(cell_idx, N)
        dr, dc = MOVES[d]
        nxt = (r + dr, c + dc)

        valid = ((r, c) in self.blocked
                 and 0 <= nxt[0] < N and 0 <= nxt[1] < N
                 and nxt not in self.blocked
                 and nxt not in self.endpoints)

        if not valid:
            reward = -1.0
        else:
            old_cost = self.cost
            self.blocked.remove((r, c))
            self.blocked.add(nxt)
            self.cost, self.length, self.tunnels, self.paths = calculate_cost(self.blocked)
            reward = (old_cost - self.cost) / SCALE - STEP_PENALTY
            reward = float(np.clip(reward, -5.0, 5.0))   # PENALTY spikes

        truncated = self.moves_used >= MAX_MOVES
        info = {"cost": self.cost, "tunnels": self.tunnels, "valid": valid}
        return self._obs(), reward, False, truncated, info
    
    def mask_fn(env):
        return env.unwrapped.action_masks()

    def make_env():
        return ActionMasker(LayoutEnv(), mask_fn)

    def check():
        env = LayoutEnv()
        obs, _ = env.reset(seed=0)
        print("start cost:", env.cost, "tunnels:", env.tunnels)
        rng = np.random.default_rng(0)
        for t in range(200):
            mask = env.action_masks()
            valid_actions = np.flatnonzero(mask)
            action = rng.choice(valid_actions)
            obs, reward, _, truncated, info = env.step(action)
            if t % 20 == 0:
                print(f"t={t:3d} reward={reward:+.3f} cost={info['cost']} tunnels={info['tunnels']}")
            if truncated:
                obs, _ = env.reset()
        print("check passed")


    def train(total_timesteps=20_000):
        from stable_baselines3.common.env_util import make_vec_env  # noqa: F401
        env = make_env()
        model = MaskablePPO(
            "MlpPolicy", env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=128,
            gamma=0.99,
            ent_coef=0.01,
            verbose=1,
            tensorboard_log="logs/",
        )
        model.learn(total_timesteps=total_timesteps)
        model.save(MODEL_PATH)
        print("saved", MODEL_PATH + ".zip")


    def run_policy(model, env, seed):
        obs, _ = env.reset(seed=seed)
        start_cost = env.unwrapped.cost
        done = trunc = False
        info = {}
        while not (done or trunc):
            mask = env.unwrapped.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _, done, trunc, info = env.step(action)
        return start_cost, info["cost"], info["tunnels"]


    def evaluate(episodes=20):
        model = MaskablePPO.load(MODEL_PATH)
        env = make_env()
        results = [run_policy(model, env, seed=s) for s in range(episodes)]
        starts = [r[0] for r in results]
        ends = [r[1] for r in results]
        tunnels = [r[2] for r in results]
        print(f"mean start cost: {np.mean(starts):.1f}")
        print(f"mean final cost: {np.mean(ends):.1f}")
        print(f"mean tunnels:    {np.mean(tunnels):.1f}")
        print(f"improved in {sum(e < s for s, e in zip(starts, ends))}/{episodes} episodes")


    if __name__ == "__main__":
        mode = sys.argv[1] if len(sys.argv) > 1 else "--check"
        if mode == "--check":
            check()
        elif mode == "--train":
            train(int(sys.argv[2]) if len(sys.argv) > 2 else 20_000)
        elif mode == "--eval":
            evaluate()
        else:
            print(__doc__)