"""Curriculum training and fine-tuning script for ppo_layout.zip."""

import argparse
import tempfile
from pathlib import Path

from ppo1 import evaluate_layout, train_layout
from rl_layout import DEFAULT_CONFIG


def main():
    parser = argparse.ArgumentParser(
        description="Train or fine-tune ppo_layout.zip with curriculum and higher exploration."
    )
    parser.add_argument("--finetune", action="store_true", help="Resume and fine-tune existing model")
    parser.add_argument("--model", default="ppo_layout.zip", help="Output/checkpoint path")
    parser.add_argument("--stage1-steps", type=int, default=32_768, help="Stage 1 curriculum timesteps")
    parser.add_argument("--stage2-steps", type=int, default=49_152, help="Stage 2 full-board timesteps")
    parser.add_argument("--steps-per-epoch", type=int, default=4096, help="Rollout steps per PPO epoch")
    parser.add_argument("--ent-coef", type=float, default=0.008, help="Initial exploration entropy coefficient")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-envs", type=int, default=0, help="Parallel env workers (0 = all CPU cores)")
    parser.add_argument("--device", default="cpu", help="PyTorch device (cpu, auto, cuda)")
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    out_path = Path(args.model)
    if out_path.suffix.lower() != ".zip":
        out_path = out_path.with_suffix(".zip")

    if args.finetune:
        if not out_path.exists():
            raise FileNotFoundError(f"Cannot fine-tune missing checkpoint: {out_path}")
        print(f"=== Pre-finetune evaluation ({out_path}) ===")
        evaluate_layout(model=str(out_path), episodes=args.eval_episodes, seed=args.seed)

        print(f"\n=== Fine-tuning {out_path} for {args.stage2_steps} steps (ent_coef={args.ent_coef}) ===")
        train_layout(
            total_timesteps=args.stage2_steps,
            config=dict(DEFAULT_CONFIG),
            seed=args.seed,
            steps_per_epoch=args.steps_per_epoch,
            ent_coef=args.ent_coef,
            output=str(out_path),
            resume=str(out_path),
            n_envs=args.n_envs,
            device=args.device,
        )
    else:
        stage1_cfg = {
            "min_size": 10,
            "max_size": 16,
            "max_cars": 4,
            "min_density": 0.08,
            "max_density": 0.18,
        }
        stage1_ckpt = str(Path(tempfile.gettempdir()) / f"{out_path.stem}_stage1.zip")

        print(f"=== Stage 1: Compact-grid curriculum ({args.stage1_steps} steps, ent_coef={args.ent_coef}) ===")
        train_layout(
            total_timesteps=args.stage1_steps,
            config=stage1_cfg,
            seed=args.seed,
            steps_per_epoch=args.steps_per_epoch,
            ent_coef=args.ent_coef,
            output=stage1_ckpt,
            n_envs=args.n_envs,
            device=args.device,
        )

        print(f"\n=== Stage 2: Full-grid fine-tuning ({args.stage2_steps} steps, ent_coef={args.ent_coef}) ===")
        train_layout(
            total_timesteps=args.stage2_steps,
            config=dict(DEFAULT_CONFIG),
            seed=args.seed + 100,
            steps_per_epoch=args.steps_per_epoch,
            ent_coef=args.ent_coef,
            output=str(out_path),
            resume=stage1_ckpt,
            n_envs=args.n_envs,
            device=args.device,
        )

    print(f"\n=== Post-training evaluation ({out_path}) ===")
    evaluate_layout(model=str(out_path), episodes=args.eval_episodes, seed=args.seed)


if __name__ == "__main__":
    main()
