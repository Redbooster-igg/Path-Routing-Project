import argparse
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

def mlp(sizes, act=nn.Tanh):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class ConvPolicy(nn.Module):
    def __init__(self, channels, grid_size, action_directions=4, car_dim=30):
        super().__init__()
        self.grid_size = grid_size
        self.action_directions = action_directions
        self.car_dim = car_dim
        self.backbone = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        ctx_dim = 32 * 2 + car_dim
        self.ctx_to_spatial = nn.Sequential(nn.Linear(ctx_dim, 32), nn.ReLU())
        self.board_head = nn.Conv2d(32, action_directions, 1)
        self.stop_head = nn.Sequential(nn.Linear(ctx_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, obs):
        from rl_layout import CHANNELS
        spatial_len = CHANNELS * self.grid_size * self.grid_size
        x = obs[..., :spatial_len].reshape(-1, CHANNELS, self.grid_size, self.grid_size)
        car_feat = obs[..., spatial_len:spatial_len + self.car_dim].reshape(-1, self.car_dim)
        if car_feat.shape[-1] < self.car_dim:
            pad = torch.zeros(x.shape[0], self.car_dim - car_feat.shape[-1], device=x.device, dtype=x.dtype)
            car_feat = torch.cat([car_feat, pad], dim=1)

        features = self.backbone(x)
        global_ctx = torch.cat([features.mean((2, 3)), features.amax((2, 3)), car_feat], dim=1)
        cond = self.ctx_to_spatial(global_ctx).unsqueeze(-1).unsqueeze(-1)
        fused = torch.relu(features + cond)
        board_logits = self.board_head(fused).permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        out = torch.cat([board_logits, self.stop_head(global_ctx)], dim=1)
        return out.squeeze(0) if obs.dim() == 1 else out


class ConvValue(nn.Module):
    def __init__(self, channels, grid_size, car_dim=30):
        super().__init__()
        self.grid_size = grid_size
        self.car_dim = car_dim
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
        )
        ctx_dim = 32 * 2 + car_dim
        self.head = nn.Sequential(nn.Linear(ctx_dim, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, obs):
        from rl_layout import CHANNELS
        spatial_len = CHANNELS * self.grid_size * self.grid_size
        x = obs[..., :spatial_len].reshape(-1, CHANNELS, self.grid_size, self.grid_size)
        car_feat = obs[..., spatial_len:spatial_len + self.car_dim].reshape(-1, self.car_dim)
        if car_feat.shape[-1] < self.car_dim:
            pad = torch.zeros(x.shape[0], self.car_dim - car_feat.shape[-1], device=x.device, dtype=x.dtype)
            car_feat = torch.cat([car_feat, pad], dim=1)

        features = self.conv(x)
        global_ctx = torch.cat([features.mean((2, 3)), features.amax((2, 3)), car_feat], dim=1)
        out = self.head(global_ctx)
        return out.squeeze(0) if obs.dim() == 1 else out


def make_networks(env_name, obs_dim, n_actions):
    if env_name == "layout":
        from rl_layout import MAX_GRID_SIZE, CHANNELS, MAX_CARS, CAR_FEATURES
        car_dim = MAX_CARS * CAR_FEATURES
        return (ConvPolicy(CHANNELS, MAX_GRID_SIZE, car_dim=car_dim),
                ConvValue(CHANNELS, MAX_GRID_SIZE, car_dim=car_dim))
    return mlp([obs_dim, 64, 64, n_actions]), mlp([obs_dim, 64, 64, 1])


def discount_cumsum(values, discount):
    result = np.zeros(len(values), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(values))):
        running = values[t] + discount * running
        result[t] = running
    return result


def make_env(env_name, env_kwargs=None):
    if env_name == "cartpole":
        return gym.make("CartPole-v1")

    from rl_layout import LayoutEnv
    return LayoutEnv(**(env_kwargs or {}))


def current_action_mask(env, n_actions):
    if hasattr(env, "action_masks"):
        mask = env.action_masks()
    elif hasattr(env.unwrapped, "action_masks"):
        mask = env.unwrapped.action_masks()
    else:
        mask = np.ones(n_actions, dtype=bool)

    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (n_actions,):
        raise ValueError(f"Action mask has shape {mask.shape}, expected {(n_actions,)}")
    if not mask.any():
        raise RuntimeError("The environment returned an action mask with no valid actions")
    return mask


def masked_logits(policy, observations, masks):
    logits = policy(observations)
    return logits.masked_fill(~masks, -1e9)


def publish_layout_state(dashboard, env, event, timestep, episode, reward=None,
                        episode_return=0.0, action=None, info=None,
                        episode_done=False):
    if dashboard is None:
        return
    from rl_layout import MAX_GRID_SIZE, MOVES

    state = env.unwrapped
    cars = []
    for (start, goal), path in zip(state.cars, state.paths):
        cars.append({
            "start": list(start),
            "goal": list(goal),
            "path": [list(cell) for cell in path],
        })

    decoded_action = None
    if action is not None:
        from rl_layout import STOP_ACTION
        if int(action) == STOP_ACTION:
            decoded_action = {"direction": "stop", "valid": True}
        else:
            cell_index, direction_index = divmod(int(action), len(MOVES))
            row, col = divmod(cell_index, MAX_GRID_SIZE)
            dr, dc = MOVES[direction_index]
            decoded_action = {
                "from": [row, col],
                "to": [row + dr, col + dc],
                "direction": ("up", "down", "left", "right")[direction_index],
                "valid": bool((info or {}).get("valid", False)),
            }

    dashboard.publish({
        "phase": "running",
        "event": event,
        "timestep": int(timestep),
        "episode": int(episode),
        "episode_step": int(state.moves_used),
        "size": int(state.size),
        "blocked": [list(cell) for cell in sorted(state.blocked)],
        "cars": cars,
        "cost": float(state.cost),
        "initial_cost": float(state.initial_cost),
        "path_length": int(state.length),
        "tunnels": int(state.tunnels),
        "reward": None if reward is None else float(reward),
        "episode_return": float(episode_return),
        "episode_done": bool(episode_done),
        "last_action": decoded_action,
    })


def publish_optimizer_state(dashboard, update_index, optimizer_kind, timestep,
                            epoch, pi_loss, value_loss, approx_kl,
                            policy_updates):
    if dashboard is None:
        return
    dashboard.publish({
        "phase": "running",
        "event": "optimizer",
        "timestep": int(timestep),
        "epoch": int(epoch),
        "update_index": int(update_index),
        "optimizer_kind": optimizer_kind,
        "pi_loss": pi_loss,
        "value_loss": value_loss,
        "approx_kl": approx_kl,
        "policy_updates": int(policy_updates),
    })


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env_kwargs = getattr(args, "env_kwargs", {}) or {}
    env = make_env(args.env, env_kwargs)
    dashboard = None
    if args.env == "layout" and getattr(args, "dashboard", False):
        from live_dashboard import LiveDashboard

        dashboard = LiveDashboard(port=getattr(args, "dashboard_port", 0))
    obs, _ = env.reset(seed=args.seed)
    obs_dim = int(np.asarray(obs).size)
    n_actions = int(env.action_space.n)
    steps_per_epoch = args.steps_per_epoch or (4000 if args.env == "cartpole" else 8192)
    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be positive")
    total_timesteps = getattr(args, "total_timesteps", None)
    if total_timesteps is None:
        total_timesteps = args.epochs * steps_per_epoch
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    num_epochs = math.ceil(total_timesteps / steps_per_epoch)

    pi_network, v_network = make_networks(args.env, obs_dim, n_actions)
    resume_from = getattr(args, "resume", None)
    if resume_from:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        pi_network.load_state_dict(ckpt["policy_state_dict"])
        v_network.load_state_dict(ckpt["value_state_dict"])
    base_pi_lr = 3e-4
    base_v_lr = 1e-3
    pi_opt = torch.optim.Adam(pi_network.parameters(), lr=base_pi_lr)
    v_opt = torch.optim.Adam(v_network.parameters(), lr=base_v_lr)

    gamma = 0.99
    lam = 0.97
    clip_ratio = 0.2
    target_kl = 0.025
    minibatch_size = min(args.minibatch_size, steps_per_epoch, total_timesteps)
    steps_collected = 0
    episode_id = 1
    optimizer_update_index = 0
    publish_layout_state(dashboard, env, "reset", steps_collected, episode_id)

    for epoch in range(num_epochs):
        rollout_steps = min(steps_per_epoch, total_timesteps - steps_collected)
        obs_b, act_b, mask_b, old_logp_b, adv_b, ret_b = [], [], [], [], [], []
        ep_rews, ep_vals = [], []
        ep_returns = []
        last_pi_loss = None
        last_value_loss = None
        last_kl = None
        policy_updates = 0
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)

        for t in range(rollout_steps):
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
            action_mask = current_action_mask(env, n_actions)
            mask_tensor = torch.as_tensor(action_mask, dtype=torch.bool)

            with torch.no_grad():
                distribution = Categorical(
                    logits=masked_logits(pi_network, obs_tensor, mask_tensor)
                )
                action_tensor = distribution.sample()
                old_logp = distribution.log_prob(action_tensor).item()
                value = v_network(obs_tensor).item()

            action = action_tensor.item()
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            ep_rews.append(float(reward))
            ep_vals.append(value)
            obs_b.append(obs.copy())
            act_b.append(action_tensor.item())
            mask_b.append(action_mask.copy())
            old_logp_b.append(old_logp)
            steps_collected += 1
            publish_layout_state(
                dashboard, env, "step", steps_collected, episode_id,
                reward=reward, episode_return=sum(ep_rews), action=action,
                info=step_info, episode_done=terminated or truncated,
            )

            obs = np.asarray(next_obs, dtype=np.float32).reshape(-1)
            epoch_end = t == rollout_steps - 1

            if terminated or truncated or epoch_end:
                if terminated:
                    last_v = 0.0
                else:
                    with torch.no_grad():
                        last_v = v_network(torch.as_tensor(obs, dtype=torch.float32)).item()

                rewards = np.asarray(ep_rews + [last_v], dtype=np.float32)
                values = np.asarray(ep_vals + [last_v], dtype=np.float32)
                deltas = rewards[:-1] + gamma * values[1:] - values[:-1]
                ep_advantages = discount_cumsum(deltas, gamma * lam)
                ep_returns_to_go = discount_cumsum(rewards, gamma)[:-1]
                adv_b.extend(ep_advantages.tolist())
                ret_b.extend(ep_returns_to_go.tolist())

                if terminated or truncated:
                    ep_returns.append(sum(ep_rews))

                obs, _ = env.reset()
                obs = np.asarray(obs, dtype=np.float32).reshape(-1)
                ep_rews, ep_vals = [], []
                episode_id += 1
                publish_layout_state(dashboard, env, "reset", steps_collected, episode_id)

        obs_t = torch.as_tensor(np.asarray(obs_b), dtype=torch.float32)
        act_t = torch.as_tensor(act_b, dtype=torch.int64)
        masks_t = torch.as_tensor(np.asarray(mask_b), dtype=torch.bool)
        old_logp_t = torch.as_tensor(old_logp_b, dtype=torch.float32)
        adv_t = torch.as_tensor(adv_b, dtype=torch.float32)
        ret_t = torch.as_tensor(ret_b, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        frac = 1.0 - (epoch / max(1, num_epochs))
        lr_mult = 0.15 + 0.85 * frac
        for pg in pi_opt.param_groups:
            pg["lr"] = base_pi_lr * lr_mult
        for pg in v_opt.param_groups:
            pg["lr"] = base_v_lr * lr_mult
        base_ent = float(getattr(args, "ent_coef", 0.05))
        ent_coef = base_ent * (0.2 + 0.8 * frac)

        stop_policy_update = False
        for _ in range(args.train_pi_iters):
            permutation = torch.randperm(len(obs_t))
            
            for start in range(0, len(obs_t), minibatch_size):
                indices = permutation[start:start+minibatch_size]
                dist = Categorical(
                    logits=masked_logits(pi_network, obs_t[indices], masks_t[indices])
                )
                
                logp = dist.log_prob(act_t[indices])
                log_ratio=logp-old_logp_t[indices]
                ratio=log_ratio.exp()
                approx_kl=((ratio-1)-log_ratio).mean().item()
                
                adv = adv_t[indices]
                clipped = torch.clamp(ratio, 1-clip_ratio, 1+clip_ratio)*adv
                pi_loss = -torch.minimum(ratio*adv, clipped).mean() - ent_coef*dist.entropy().mean()
                
                last_pi_loss=float(pi_loss.detach().item())
                last_kl = approx_kl
                if approx_kl > 1.5 * target_kl:
                    optimizer_update_index += 1
                    publish_optimizer_state(
                        dashboard, optimizer_update_index, "policy", steps_collected,
                        epoch + 1, last_pi_loss, last_value_loss, last_kl,
                        policy_updates,
                    )
                    stop_policy_update = True
                    break
                pi_opt.zero_grad()
                pi_loss.backward()
                torch.nn.utils.clip_grad_norm_(pi_network.parameters(), 0.5)
                pi_opt.step()
                policy_updates += 1
                optimizer_update_index += 1
                publish_optimizer_state(
                    dashboard, optimizer_update_index, "policy", steps_collected,
                    epoch + 1, last_pi_loss, last_value_loss, last_kl,
                    policy_updates,
                )
            if stop_policy_update:
                break

        for _ in range(args.train_v_iters):
            permutation = torch.randperm(len(obs_t))
            for start in range(0, len(obs_t), minibatch_size):
                indices = permutation[start : start + minibatch_size]
                value_loss = ((v_network(obs_t[indices]).squeeze(-1) - ret_t[indices]) ** 2).mean()
                v_opt.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(v_network.parameters(), 0.5)
                v_opt.step()
                last_value_loss = float(value_loss.detach().item())
                optimizer_update_index += 1
                publish_optimizer_state(
                    dashboard, optimizer_update_index, "value", steps_collected,
                    epoch + 1, last_pi_loss, last_value_loss, last_kl,
                    policy_updates,
                )

        mean_return = float(np.mean(ep_returns)) if ep_returns else None
        return_text = f"{mean_return:.2f}" if mean_return is not None else "n/a"
        print(f"epoch {epoch + 1}/{num_epochs}  mean episode return={return_text}")
        if dashboard is not None:
            dashboard.publish({
                "phase": "running",
                "event": "update",
                "timestep": int(steps_collected),
                "episode": int(episode_id),
                "epoch": int(epoch + 1),
                "episode_step": int(env.moves_used),
                "cost": float(env.cost),
                "reward": None,
                "episode_return": mean_return,
                "last_action": None,
                "pi_loss": last_pi_loss,
                "value_loss": last_value_loss,
                "approx_kl": last_kl,
                "policy_updates": int(policy_updates),
            })

    checkpoint = {
        "env": args.env,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
        "env_kwargs": env_kwargs,
        "policy_state_dict": pi_network.state_dict(),
        "value_state_dict": v_network.state_dict(),
        "seed": args.seed,
        "network": "conv" if args.env == "layout" else "mlp",
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    env.close()
    print(f"saved hand-written PPO model to {args.output}")
    if dashboard is not None:
        dashboard.publish({
            "phase": "complete",
            "event": "complete",
            "timestep": int(steps_collected),
        })
        if getattr(args, "dashboard_hold", True):
            dashboard.wait_until_stopped()
        else:
            dashboard.close()


def train_layout(
    total_timesteps=100_000,
    config=None,
    seed=1,
    steps_per_epoch=8192,
    minibatch_size=512,
    train_pi_iters=4,
    train_v_iters=4,
    ent_coef=0.05,
    output="ppo_layout.pt",
    resume=None,
    dashboard=False,
    dashboard_port=8765,
    dashboard_hold=True,
):
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    args = argparse.Namespace(
        env="layout",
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
        dashboard=dashboard,
        dashboard_port=dashboard_port,
        dashboard_hold=dashboard_hold,
    )
    train(args)


def evaluate(args):
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    env = make_env(checkpoint["env"], checkpoint.get("env_kwargs"))
    pi_network, _ = make_networks(
        checkpoint["env"], checkpoint["obs_dim"], checkpoint["n_actions"]
    )
    pi_network.load_state_dict(checkpoint["policy_state_dict"])
    pi_network.eval()

    eligible = []
    for episode in range(args.episodes):
        seed = args.seed + episode
        obs, info = env.reset(seed=seed)
        initial_tunnels = env.unwrapped.tunnels
        if initial_tunnels <= 0:
            continue
        initial_cost = info.get("cost")
        initial_size, initial_cars = env.unwrapped.size, len(env.unwrapped.cars)
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        terminated = truncated = False
        while not (terminated or truncated):
            mask = torch.as_tensor(current_action_mask(env, checkpoint["n_actions"]))
            with torch.no_grad():
                logits = masked_logits(pi_network, torch.as_tensor(obs), mask)
                action = int(torch.argmax(logits).item())
            obs, _, terminated, truncated, info = env.step(action)
            obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        eligible.append((seed, initial_tunnels, info["tunnels"], initial_cost,
                         info["cost"], initial_size, initial_cars))

    def report(name, rows):
        if not rows:
            print(f"{name}: no eligible layouts (initial tunnels > 0)")
            return
        removed = [before - after for _, before, after, *_ in rows]
        improved = sum(value > 0 for value in removed)
        print(f"{name}: tunnels removed per episode={np.mean(removed):.2f}; "
              f"fraction improved={improved}/{len(rows)} ({improved / len(rows):.1%})")

    report("greedy PPO", eligible)

    random_rows = []
    for seed, initial_tunnels, _, initial_cost, _, size, n_cars in eligible:
        obs, _ = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated):
            actions = np.flatnonzero(
                current_action_mask(env, checkpoint["n_actions"])[:-1]
            )
            if len(actions) == 0:
                action = checkpoint["n_actions"] - 1
            else:
                action = int(env.unwrapped.np_random.choice(actions))
            obs, _, terminated, truncated, info = env.step(action)
        random_rows.append((seed, initial_tunnels, info["tunnels"], initial_cost,
                            info["cost"], size, n_cars))
    report("random valid", random_rows)

    env.close()


def evaluate_layout(model="ppo_layout.pt", episodes=10, seed=1):
    evaluate(argparse.Namespace(model=model, episodes=episodes, seed=seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("cartpole", "layout"), default="cartpole")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--train-pi-iters", type=int, default=4)
    parser.add_argument("--train-v-iters", type=int, default=4)
    parser.add_argument("--ent-coef", type=float, default=0.05)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", default="ppo_model.pt")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--model", default="ppo_model.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--no-dashboard-hold", dest="dashboard_hold", action="store_false")
    parser.set_defaults(dashboard_hold=True)
    args = parser.parse_args()

    if args.eval:
        evaluate(args)
    else:
        if args.env == "layout" and args.output == "ppo_model.pt":
            args.output = "ppo_layout.pt"
        train(args)

if __name__ == "__main__":
    main()
