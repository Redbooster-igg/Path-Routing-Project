import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import (MaskableActorCriticPolicy)
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.torch_layers import FlattenExtractor
from torch.optim.adam import Adam as Adam

from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

# Actor Policy
class ConvPolicy(nn.Module):
    def __init__(self, channels, grid_size, action_directions=4, car_dim=30):
        super().__init__()
        self.grid_size = grid_size
        self.action_directions = action_directions
        self.car_dim = car_dim
        self.backbone = nn.Sequential(
            # nn.Conv2d(in_channels=channels, out_channels=32, kernel_size=3, ..)
            nn.Conv2d(channels, 32, 3, stride=1, padding=1, dilation=1, groups=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1, padding=2, dilation=2, groups=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1, padding=1, dilation=1, groups=1), nn.ReLU(),
        )
        ctx_dim = 32*2+car_dim #94
        self.ctx_to_spatial = nn.Sequential( #local+global ctx
            nn.Linear(ctx_dim, 32),
            nn.ReLU()
        )
        self.board_head = nn.Conv2d(32, action_directions, 1)
        self.stop_head = nn.Sequential(
            nn.Linear(ctx_dim, 32), 
            nn.ReLU(), 
            nn.Linear(32, 1)
        )

    def forward(self, obs):
        from rl_layout import CHANNELS 
        spatial_len=CHANNELS * self.grid_size * self.grid_size
        
        # ...:6300. -1=figure the batch_size automatically    [-1,7,30,30]
        x=obs[..., :spatial_len].reshape(-1, CHANNELS, self.grid_size, self.grid_size)
        
        car_features=obs[..., spatial_len:spatial_len+self.car_dim].reshape(-1, self.car_dim)
        if car_features.shape[-1] < self.car_dim:
            pad = torch.zeros(x.shape[0], self.car_dim-car_features.shape[-1], device=x.device, dtype=x.dtype)
            car_features = torch.cat([car_features, pad], dim=1)

        features = self.backbone(x)
        global_ctx = torch.cat([features.mean((2, 3)), features.amax((2, 3)), car_features], dim=1)
        cond = self.ctx_to_spatial(global_ctx).unsqueeze(-1).unsqueeze(-1) #[1, 32, 1, 1] compatible w CNN
        fused = torch.relu(features+cond) #actual local+global
        
        # batch,row,col,dir
        board_logits = self.board_head(fused).permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        
        out=torch.cat([board_logits, self.stop_head(global_ctx)], dim=1)
        return out.squeeze(0) if obs.dim()==1 else out

# Critic
class ConvValue(nn.Module):
    def __init__(self, channels, grid_size, car_dim=30):
        super().__init__()
        self.grid_size = grid_size
        self.car_dim = car_dim
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        ctx_dim = 32*2+car_dim
        self.head = nn.Sequential(
            nn.Linear(ctx_dim, 64), nn.Tanh(), 
            nn.Linear(64, 1)
        )

    def forward(self, obs):
        from rl_layout import CHANNELS
        spatial_len = CHANNELS*self.grid_size*self.grid_size
        x = obs[..., :spatial_len].reshape(-1, CHANNELS, self.grid_size, self.grid_size)
        
        car_features = obs[..., spatial_len:spatial_len + self.car_dim].reshape(-1, self.car_dim)
        if car_features.shape[-1]<self.car_dim:
            pad = torch.zeros(x.shape[0], self.car_dim - car_features.shape[-1], device=x.device, dtype=x.dtype)
            car_features = torch.cat([car_features, pad], dim=1)

        features = self.conv(x)
        global_ctx = torch.cat([features.mean((2, 3)), features.amax((2, 3)), car_features], dim=1)
        out = self.head(global_ctx)
        return out.squeeze(0) if obs.dim()==1 else out

def make_networks():
    from rl_layout import MAX_GRID_SIZE, CHANNELS, MAX_CARS, CAR_FEATURES

    car_dim = MAX_CARS * CAR_FEATURES
    actor = ConvPolicy(CHANNELS, MAX_GRID_SIZE, car_dim=car_dim)
    critic = ConvValue(CHANNELS, MAX_GRID_SIZE, car_dim=car_dim)
    return actor, critic

# ACTOR+CRITIC -> SB3
class ExistingConvNetworks(nn.Module):
    def __init__(self, actor, critic):
        super().__init__()
        self.actor = actor
        self.critic = critic
        self.latent_dim_pi=(
            actor.action_directions*actor.grid_size**2+1
        )
        self.latent_dim_vf=1
        
    def forward_actor(self, obs):
        return self.actor(obs)
    def forward_critic(self, obs):
        return self.critic(obs)
    
    def forward(self, obs):
        return(
            self.forward_actor(obs),
            self.forward_critic(obs)
        )

class MyPPOPolicy(MaskableActorCriticPolicy):
    # def __init__(self, 
        # observation_space, 
        # action_space, 
        # lr_schedule, 
        # net_arch = None, 
        # activation_fn = nn.Tanh, 
        # ortho_init = True, 
        # features_extractor_class = ...,  FlattenExtractor
        # features_extractor_kwargs = None, 
        # share_features_extractor = True, 
        # normalize_images = True, 
        # optimizer_class = th.optim.Adam, 
        # optimizer_kwargs = None
    # ): THIS DA ORIGINAL CONSTRUCTOR
    
    def __init__(self, *args, **kwargs):
            kwargs.setdefault("features_extractor_class", FlattenExtractor)
            kwargs.setdefault("net_arch", [])
            kwargs.setdefault("ortho_init", False)
            kwargs.setdefault("normalize_images", False)
            super().__init__(*args, **kwargs)
            
    def _build(self, lr_schedule):
        actor, critic = make_networks()
        
        #
        expected_actions=actor.action_directions*actor.grid_size**2+1
        if self.action_space.n != expected_actions:
            raise ValueError(
                f"""Action mismatch: env has {self.action_space.n} actions
                    but ConvPolicy is configured for {expected_actions}
                """
            )
        self.mlp_extractor = ExistingConvNetworks(actor, critic)
        self.action_net = nn.Identity()
        self.value_net = nn.Identity()
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr = lr_schedule(1),
            **self.optimizer_kwargs
        )

def make_env(env_kwargs=None):
    from rl_layout import LayoutEnv
    return LayoutEnv(**(env_kwargs or {}))

def current_action_mask(env, n_actions):
    if hasattr(env, "action_masks"):
        mask = env.action_masks()
    elif hasattr(env.unwrapped, "action_masks"):
        mask = env.unwrapped.action_masks()
    else:
        raise RuntimeError("action_mask() ain't workin")

    mask=np.asarray(mask, dtype=bool)
    if mask.shape!=(n_actions,): # 3601 entries STRICT
        raise ValueError(f"Action mask has shape {mask.shape}, expected {(n_actions,)}")
    if not mask.any(): # sab False
        raise RuntimeError("The environment returned an action mask with no valid actions")
    
    return mask

def make_masked_env(env_kwargs=None):
    env=make_env(env_kwargs)
    
    def mask_function(e):
        return current_action_mask(e, e.action_space.n)
    
    return ActionMasker(env, mask_function)


class _MaskedEnvFactory:
    def __init__(self, env_kwargs, seed):
        self.env_kwargs = env_kwargs
        self.seed = seed

    def __call__(self):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        torch.set_num_threads(1)
        env = make_masked_env(self.env_kwargs)
        env.reset(seed=self.seed)
        return env

def resolve_n_envs(n_envs):
    if n_envs is None:
        return 1
    n_envs = int(n_envs)
    if n_envs <= 0:
        return max(1, os.cpu_count() or 1)
    return n_envs

def make_training_env(env_kwargs, n_envs, seed):
    if n_envs <= 1:
        return make_masked_env(env_kwargs)
    factories = [_MaskedEnvFactory(env_kwargs, seed + idx) for idx in range(n_envs)]
    return VecMonitor(SubprocVecEnv(factories))
    
def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    env_kwargs=getattr(args, "env_kwargs", {})or{}
    n_envs = resolve_n_envs(getattr(args, "n_envs", 1))
    device = getattr(args, "device", "auto") or "auto"
    env = make_training_env(env_kwargs, n_envs, args.seed)
    
    try:
        steps_per_epoch = int(getattr(args, "steps_per_epoch", 8192) or 8192)
        
        total_timesteps = getattr(args, "total_timesteps", None)
    
        if total_timesteps is None:
            total_timesteps = args.epochs*steps_per_epoch
        
        if total_timesteps <= 0:
            raise ValueError("Timesteps must be +ve")
        
        target_rollout = min(steps_per_epoch, total_timesteps)
        n_steps = max(2, target_rollout // n_envs)
        rollout_size = n_steps * n_envs
        
        batch_size = min(args.minibatch_size, rollout_size)
        if batch_size <= 1:
            raise ValueError("batch_size must be greater than 1")

        def lr_schedule(progress_remaining):
            return 3e-4*(0.15+0.85*progress_remaining)
        
        print(
            f"Training config: device={device}, n_envs={n_envs}, "
            f"n_steps={n_steps} (rollout={rollout_size}), batch_size={batch_size}"
        )
        resume_from = getattr(args, "resume", None)
        if resume_from:
            model = MaskablePPO.load(
                resume_from,
                env=env,
                device=device
            )
            print(f"Resuming: {resume_from}")
        else:
            model = MaskablePPO(
                policy=MyPPOPolicy,
                env=env,
                
                learning_rate=lr_schedule,
                
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=args.train_pi_iters,
                
                gamma=0.99,
                gae_lambda=0.97,
                clip_range=0.2,
                target_kl=0.025,
                
                ent_coef=args.ent_coef,
                max_grad_norm=0.5,
                
                seed=args.seed,
                verbose=1,
                
                tensorboard_log="./logs",
                device=device
            )
        checkpoint_callback=CheckpointCallback(
            save_freq=max(1, 5000 // n_envs),
            save_path="./checkpoints/",
            name_prefix="ppo_layout"
        )
        model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint_callback,
            reset_num_timesteps=(resume_from is None)
        )
        
        output_path = Path(args.output)
        if output_path.suffix != ".zip":
            output_path=output_path.with_suffix(".zip")
            
        output_path.parent.mkdir(parents=True,exist_ok=True)
        model.save(str(output_path))
        
        metadata_path=Path(f"{output_path}.meta.json")
        with metadata_path.open("w") as f:
            json.dump(
                {"env_kwargs": env_kwargs},f, indent=2
            )
        print("Training Complete !!")
        print(f"Timesteps: {model.num_timesteps}")
        print(f"Saved: {output_path}")
    finally: 
        env.close()

def train_layout(
    total_timesteps=100_000,
    config=None,
    seed=1,
    steps_per_epoch=8192,
    minibatch_size=512,
    train_pi_iters=4,
    train_v_iters=4,
    ent_coef=0.05,
    output="ppo_layout.zip",
    resume=None,
    n_envs=1,
    device="auto",
):
    args=argparse.Namespace(
        env_kwargs=config or {},
        epochs=math.ceil(total_timesteps / steps_per_epoch),
        total_timesteps=total_timesteps,
        steps_per_epoch=steps_per_epoch,
        minibatch_size=min(minibatch_size, total_timesteps),
        train_pi_iters=train_pi_iters,
        train_v_iters=train_v_iters,
        ent_coef=ent_coef,
        seed=seed,
        output=output,
        resume=resume,
        n_envs=n_envs,
        device=device,
    )
    train(args)

def evaluate(args):
    model_path = Path(args.model)
    if model_path.suffix.lower()==".pt":
        raise ValueError("Need an SB3 .zip instead")

    if model_path.suffix.lower()!=".zip":
        model_path=Path(f"{model_path}.zip")
        if not model_path.exists():
            raise FileNotFoundError("NOT FOUND")
      
    env_kwargs = getattr(args,"env_kwargs",None)  
    if env_kwargs is None:
        metadata_path=Path(f"{model_path}.meta.json")
        if metadata_path.exists():
            with metadata_path.open("r") as f:
                metadata = json.load(f)
            env_kwargs=metadata.get("env_kwargs", {})
        else:
            env_kwargs={}
            
    env=make_masked_env(env_kwargs)
    try:
        model = MaskablePPO.load(str(model_path), env=env, device="auto")
        eligible=[]
        
        for episode in range(args.episodes):
            episode_seed=args.seed+episode
            obs, info=env.reset(seed=episode_seed)
            
            initial_tunnels=env.unwrapped.tunnels
            if initial_tunnels <= 0:
                continue
            initial_cost = info.get("cost")
            initial_size = env.unwrapped.size
            initial_cars = len(env.unwrapped.cars)
            
            terminated=False
            truncated=False
            while not (terminated or truncated):
                action_masks=get_action_masks(env)
                action, _=model.predict(
                    obs,
                    deterministic=True,
                    action_masks=action_masks
                )
                action=int(np.asarray(action).item())
                
                obs, reward, terminated, truncated, info = (env.step(action))
                
            eligible.append((
                episode_seed,
                initial_tunnels,
                info["tunnels"],
                initial_cost,
                info["cost"],
                initial_size,
                initial_cars
            ))
            
        def report(name, rows):
            if not rows:
                print(f"{name}: no eligible layouts ")
                return
            removed=[
                before-after
                for _, before, after, *_ in rows
            ]
            improved=sum(value > 0 for value in removed)
            print(
                f"{name}: "
                f"tunnels removed per episode="
                f"{np.mean(removed):.2f}; "
                f"fraction improved="
                f"{improved}/{len(rows)} "
                f"({improved / len(rows):.1%})"
            )
            # Getting a better picture of my MODEL
            cost_improvements = [
                initial_cost - final_cost
                for _, _, _, initial_cost, final_cost, *_ in rows
            ]
            print(
                f"Average cost improvement="
                f"{np.mean(cost_improvements):.2f}"
            )
            print(
                f"Layouts with improved cost="
                f"{sum(x > 0 for x in cost_improvements)}/{len(rows)}"
            )
        report("Greedy PPO", eligible)
        random_rows = []
        for(episode_seed, initial_tunnels, _, initial_cost, _, size, n_cars) in eligible:
            obs, _=env.reset(seed=episode_seed)
            terminated=False
            truncated=False
            
            while not (terminated or truncated):
                valid_mask = get_action_masks(env)
                actions=np.flatnonzero(valid_mask[:-1])
                if len(actions)==0:
                    action=env.action_space.n-1
                else:
                    action=int(env.unwrapped.np_random.choice(actions))
                obs, reward, terminated, truncated, info=env.step(action)

            random_rows.append((
                episode_seed,
                initial_tunnels,
                info["tunnels"],
                initial_cost,
                info["cost"],
                size,
                n_cars
            ))
        report("Random valid", random_rows)
    finally:
        env.close()
        
def evaluate_layout(model="ppo_layout.zip", episodes=10, seed=1, config=None):
    args=argparse.Namespace(
        model=model,
        episodes=episodes, 
        seed=seed, 
        env_kwargs=config
    )
    evaluate(args)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--steps-per-epoch", type=int, default=8192)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--train-pi-iters", type=int, default=4)
    parser.add_argument("--train-v-iters", type=int, default=4)
    parser.add_argument("--ent-coef", type=float, default=0.05)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-envs", type=int, default=1, help="Parallel env workers (0 = all CPU cores)")
    parser.add_argument("--device", default="auto", help="PyTorch device (auto, cpu, cuda)")
    parser.add_argument("--output", default="ppo_layout.zip")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--model", default="ppo_layout.zip")
    parser.add_argument("--episodes", type=int, default=10)
    args=parser.parse_args()

    if args.eval:
        if args.episodes<=0:
            parser.error("--episodes must be +ve")
        evaluate(args)
    else:
        train(args)
        
if __name__ == "__main__":
    main()

# FROM SCRATCH
# python rl_layout.py --total-timesteps 100000

# REUSE THE TRAINING 
# python rl_layout.py --train 50000 \
#     --resume ppo_layout.zip \
#     --output ppo_layout.zip

# EVAL THE TEST
# python rl_layout.py --eval --episodes 30 --seed 42