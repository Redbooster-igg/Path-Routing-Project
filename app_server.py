"""Interactive local web application backend for layout optimization using ppo_layout.zip."""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import torch

from sb3_contrib import MaskablePPO

from grid import TUNNEL_COST
from ppo1 import current_action_mask
from rl_layout import (
    DEFAULT_CONFIG,
    MAX_CARS,
    MAX_GRID_SIZE,
    MAX_MOVES_PER_CELL,
    MOVES,
    STOP_ACTION,
    LayoutEnv,
    calculate_scenario_cost,
)

DIRECTION_NAMES = ("up", "down", "left", "right")


def decode_action(action: int) -> dict[str, Any]:
    action = int(action)
    if action == STOP_ACTION:
        return {"action": action, "type": "stop", "direction": "stop"}
    cell_index, direction_index = divmod(action, len(MOVES))
    row, col = divmod(cell_index, MAX_GRID_SIZE)
    dr, dc = MOVES[direction_index]
    return {
        "action": action,
        "type": "move",
        "from": [int(row), int(col)],
        "to": [int(row + dr), int(col + dc)],
        "direction": DIRECTION_NAMES[direction_index],
    }


def parse_cars(raw_cars: list[Any], size: int) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    if not (1 <= len(raw_cars) <= MAX_CARS):
        raise ValueError(f"Number of cars must be between 1 and {MAX_CARS}")
    parsed: list[tuple[tuple[int, int], tuple[int, int]]] = []
    endpoints: set[tuple[int, int]] = set()
    for idx, item in enumerate(raw_cars):
        if isinstance(item, dict):
            s = item.get("start")
            g = item.get("goal")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            s, g = item[0], item[1]
        else:
            raise ValueError(f"Invalid car specification at index {idx}")
        if not (isinstance(s, (list, tuple)) and len(s) == 2 and isinstance(g, (list, tuple)) and len(g) == 2):
            raise ValueError(f"Car {idx + 1} start/goal must be [row, col] pairs")
        start = (int(s[0]), int(s[1]))
        goal = (int(g[0]), int(g[1]))
        for pt in (start, goal):
            if not (0 <= pt[0] < size and 0 <= pt[1] < size):
                raise ValueError(f"Car {idx + 1} endpoint {pt} is outside {size}x{size} grid")
            if pt in endpoints:
                raise ValueError(f"Duplicate car endpoint at {pt}")
            endpoints.add(pt)
        parsed.append((start, goal))
    return tuple(parsed)


def find_tunnel_cells(paths: list[list[tuple[int, int]]]) -> list[list[int]]:
    counts: dict[tuple[int, int], int] = {}
    for path in paths:
        for cell in set(path):
            counts[cell] = counts.get(cell, 0) + 1
    return [[r, c] for (r, c), cnt in sorted(counts.items()) if cnt > 1]


def serialize_env_state(env: LayoutEnv) -> dict[str, Any]:
    cars_payload = []
    for (start, goal), path in zip(env.cars, env.paths):
        cars_payload.append({
            "start": [int(start[0]), int(start[1])],
            "goal": [int(goal[0]), int(goal[1])],
            "path": [[int(r), int(c)] for r, c in path],
        })
    return {
        "size": int(env.size),
        "blocked": [[int(r), int(c)] for r, c in sorted(env.blocked)],
        "priority": [[int(r), int(c)] for r, c in sorted(env.priority)],
        "cars": cars_payload,
        "tunnel_cells": find_tunnel_cells(env.paths),
        "cost": float(env.cost),
        "initial_cost": float(env.initial_cost),
        "length": int(env.length) if env.length is not None else None,
        "tunnels": int(env.tunnels) if env.tunnels is not None else 0,
        "moves_used": int(env.moves_used),
        "max_moves": int(env.max_moves),
        "rejected": [int(a) for a in sorted(env._rejected)],
    }


class LayoutModelEngine:
    """Wraps loaded MaskablePPO (.zip) model for interactive layout optimization."""

    def __init__(self, model_path: Path, device: str = "cpu"):
        self.model_path = model_path
        if self.model_path.suffix.lower() == ".pt":
            raise ValueError("Legacy .pt checkpoints are not supported; pass a MaskablePPO .zip model.")
        self._lock = threading.Lock()
        try:
            self.model = MaskablePPO.load(str(model_path), device=device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load MaskablePPO model from {model_path} "
                f"using device={device}: {exc}"
            ) from exc
        self.policy = self.model.policy
        self.policy.set_training_mode(False)
        self.policy.eval()

        meta_path = Path(f"{model_path}.meta.json")
        if meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
            self.env_kwargs = metadata.get("env_kwargs") or dict(DEFAULT_CONFIG)
        else:
            self.env_kwargs = dict(DEFAULT_CONFIG)

        self.env_name = "layout"
        self.obs_dim = int(np.prod(self.model.observation_space.shape))
        self.n_actions = int(self.model.action_space.n)
        self.seed = getattr(self.model, "seed", None)
        self.num_timesteps = int(getattr(self.model, "num_timesteps", 0))
        self.network_kind = "MaskablePPO (conv)"

    def model_info(self) -> dict[str, Any]:
        return {
            "model_path": str(self.model_path.name),
            "env": self.env_name,
            "network": self.network_kind,
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "train_seed": self.seed,
            "num_timesteps": self.num_timesteps,
            "env_kwargs": self.env_kwargs,
            "max_grid_size": MAX_GRID_SIZE,
            "max_cars": MAX_CARS,
            "tunnel_cost": TUNNEL_COST,
        }

    def _evaluate_policy(self, env: LayoutEnv) -> tuple[np.ndarray, torch.Tensor, float, float]:
        obs = np.asarray(env._obs(), dtype=np.float32).reshape(-1)
        mask = current_action_mask(env, self.n_actions)
        with self._lock, torch.no_grad():
            obs_t, _ = self.policy.obs_to_tensor(obs)
            dist = self.policy.get_distribution(obs_t, action_masks=mask)
            probs = dist.distribution.probs.squeeze(0).cpu()
            value_est = float(self.policy.predict_values(obs_t).item())
        stop_prob = float(probs[STOP_ACTION].item())
        return mask, probs, value_est, stop_prob

    def _hydrate_env(
        self,
        size: int,
        blocked_raw: list[Any],
        cars_raw: list[Any],
        priority_raw: list[Any] | None = None,
        moves_used: int = 0,
        max_moves: int | None = None,
        initial_cost: float | None = None,
        rejected_raw: list[int] | None = None,
    ) -> LayoutEnv:
        size = int(size)
        if not (10 <= size <= MAX_GRID_SIZE):
            raise ValueError(f"Grid size must be between 10 and {MAX_GRID_SIZE}")

        cars = parse_cars(cars_raw, size)
        endpoints = {pt for pair in cars for pt in pair}

        blocked: set[tuple[int, int]] = set()
        for cell in blocked_raw:
            if not (isinstance(cell, (list, tuple)) and len(cell) == 2):
                raise ValueError("Each blocked cell must be [row, col]")
            pt = (int(cell[0]), int(cell[1]))
            if not (0 <= pt[0] < size and 0 <= pt[1] < size):
                raise ValueError(f"Blocked cell {pt} is outside {size}x{size} grid")
            if pt in endpoints:
                raise ValueError(f"Cell {pt} overlaps a car start/goal endpoint")
            blocked.add(pt)

        priority: set[tuple[int, int]] = set()
        for cell in (priority_raw or []):
            if not (isinstance(cell, (list, tuple)) and len(cell) == 2):
                raise ValueError("Each priority cell must be [row, col]")
            pt = (int(cell[0]), int(cell[1]))
            if pt not in blocked:
                raise ValueError(f"Priority cell {pt} must belong to an existing building")
            priority.add(pt)

        cost, length, tunnels, paths = calculate_scenario_cost(blocked, cars, size)
        if length is None:
            raise ValueError("Layout is unroutable: at least one car has no valid path around buildings.")

        env = LayoutEnv()
        env.np_random = np.random.default_rng()
        env.size = size
        env.cars = cars
        env.endpoints = endpoints
        env.blocked = blocked
        env.priority = priority
        env.cost = cost
        env.length = length
        env.tunnels = tunnels
        env.paths = paths
        env.moves_used = max(0, int(moves_used))
        env.max_moves = int(max_moves) if max_moves is not None else max(40, size * MAX_MOVES_PER_CELL)
        env.initial_cost = float(initial_cost) if initial_cost is not None else float(cost)
        env._rejected = {int(a) for a in (rejected_raw or [])}
        return env

    def generate_scenario(
        self,
        size: int = 18,
        n_cars: int = 4,
        density: float = 0.14,
        seed: int | None = None,
        priority_fraction: float = 0.10,
    ) -> dict[str, Any]:
        size = int(size)
        n_cars = int(n_cars)
        density = float(density)
        priority_fraction = float(priority_fraction)
        if not (10 <= size <= MAX_GRID_SIZE):
            raise ValueError(f"Grid size must be between 10 and {MAX_GRID_SIZE}")
        if not (1 <= n_cars <= MAX_CARS):
            raise ValueError(f"Car count must be between 1 and {MAX_CARS}")
        if not (0.0 <= density <= 0.25):
            raise ValueError("Building density must be between 0.0 and 0.25")
        if not (0.0 <= priority_fraction <= 1.0):
            raise ValueError("Priority fraction must be between 0.0 and 1.0")

        if seed is None:
            seed = int(np.random.default_rng().integers(0, 1_000_000))
        rng = np.random.default_rng(int(seed))

        env = LayoutEnv()
        env.np_random = rng
        env.size = size
        env.cars = env._sample_cars(size, n_cars)
        env.endpoints = {pt for pair in env.cars for pt in pair}
        env.max_moves = max(40, size * MAX_MOVES_PER_CELL)

        cells = [
            (r, c)
            for r in range(size)
            for c in range(size)
            if (r, c) not in env.endpoints
        ]
        building_count = min(round(size * size * density), len(cells))

        blocked: set[tuple[int, int]] = set()
        for _ in range(300):
            indices = rng.choice(len(cells), building_count, replace=False)
            candidate = {cells[int(i)] for i in indices}
            result = calculate_scenario_cost(candidate, env.cars, size)
            if result[1] is not None:
                blocked = candidate
                break

        env.blocked = blocked
        priority_count = round(len(env.blocked) * priority_fraction)
        buildings = sorted(env.blocked)
        if priority_count > 0 and buildings:
            selected = rng.choice(len(buildings), size=priority_count, replace=False)
            env.priority = {buildings[int(i)] for i in selected}
        else:
            env.priority = set()
        env.cost, env.length, env.tunnels, env.paths = calculate_scenario_cost(
            env.blocked, env.cars, size
        )
        env.moves_used = 0
        env._rejected = set()
        env.initial_cost = float(env.cost)

        analysis = self.inspect_state(env)
        return {
            "seed": int(seed),
            "requested_cars": n_cars,
            "actual_cars": len(env.cars),
            "actual_density": round(len(env.blocked) / (size * size), 4),
            "state": serialize_env_state(env),
            "analysis": analysis,
        }

    def inspect_state(self, env: LayoutEnv, top_k: int = 5) -> dict[str, Any]:
        mask, probs, value_est, stop_prob = self._evaluate_policy(env)
        mask_t = torch.as_tensor(mask, dtype=torch.bool)
        masked_probs = torch.where(mask_t, probs, torch.tensor(-1.0, dtype=probs.dtype))
        k = min(top_k, int(mask.sum()))
        top_probs, top_actions = torch.topk(masked_probs, k)

        candidates = []
        for p, a in zip(top_probs.tolist(), top_actions.tolist()):
            decoded = decode_action(int(a))
            decoded["prob"] = float(p)
            candidates.append(decoded)

        probs_np = probs.numpy()
        building_heat = []
        for r, c in sorted(env.blocked):
            base = (r * MAX_GRID_SIZE + c) * len(MOVES)
            heat = float(probs_np[base:base + len(MOVES)].sum())
            building_heat.append([int(r), int(c), heat])

        return {
            "value_estimate": value_est,
            "stop_prob": stop_prob,
            "valid_action_count": int(mask.sum()),
            "top_actions": candidates,
            "building_heat": building_heat,
        }

    def preset_scenario(self, name: str) -> dict[str, Any]:
        if name == "interchange":
            res = self.generate_scenario(size=30, n_cars=6, density=0.10, seed=0)
            return {
                "preset": name,
                "state": res["state"],
                "analysis": res["analysis"],
            }

        presets = {
            "crossroads": {
                "size": 16,
                "cars": [
                    [[0, 7], [15, 8]],
                    [[7, 0], [8, 15]],
                    [[0, 3], [15, 12]],
                    [[12, 0], [3, 15]],
                ],
                "blocked": [
                    [4, 6], [4, 7], [4, 9], [5, 5], [5, 10],
                    [6, 4], [6, 7], [6, 11], [7, 6], [7, 9],
                    [8, 6], [8, 9], [9, 4], [9, 8], [9, 11],
                    [10, 5], [10, 10], [11, 6], [11, 8], [11, 9],
                    [2, 5], [2, 10], [13, 5], [13, 10],
                ],
                "priority": [
                    [4, 7], [7, 6], [10, 10],
                ],
            },
            "downtown": {
                "size": 20,
                "cars": [
                    [[0, 5], [19, 14]],
                    [[0, 14], [19, 5]],
                    [[5, 0], [14, 19]],
                    [[14, 0], [5, 19]],
                    [[9, 0], [10, 19]],
                ],
                "blocked": [
                    [3, 4], [3, 5], [3, 13], [3, 14],
                    [5, 6], [5, 7], [5, 12], [6, 6], [6, 13],
                    [7, 4], [7, 9], [7, 10], [7, 15],
                    [8, 8], [8, 11], [9, 6], [9, 9], [9, 13],
                    [10, 6], [10, 10], [10, 13], [11, 8], [11, 11],
                    [12, 4], [12, 9], [12, 10], [12, 15],
                    [14, 6], [14, 12], [14, 13], [16, 5], [16, 14],
                ],
                "priority": [
                    [5, 6], [9, 9], [14, 12],
                ],
            },
        }
        if name not in presets:
            raise ValueError(f"Unknown preset '{name}'. Available: crossroads, downtown, interchange")
        spec = presets[name]
        env = self._hydrate_env(
            size=spec["size"],
            blocked_raw=spec["blocked"],
            cars_raw=spec["cars"],
            priority_raw=spec.get("priority", []),
        )
        return {
            "preset": name,
            "state": serialize_env_state(env),
            "analysis": self.inspect_state(env),
        }

    def step_once(
        self,
        env: LayoutEnv,
        deterministic: bool = True,
        forced_action: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        mask, probs, value_before, stop_prob = self._evaluate_policy(env)

        if forced_action is not None:
            action = int(forced_action)
            if not (0 <= action < self.n_actions and mask[action]):
                raise ValueError("Selected action is invalid for the current layout state")
        elif deterministic:
            mask_t = torch.as_tensor(mask, dtype=torch.bool)
            masked_probs = torch.where(mask_t, probs, torch.tensor(-1.0, dtype=probs.dtype))
            action = int(torch.argmax(masked_probs).item())
        else:
            p_np = probs.numpy().astype(np.float64)
            p_np[~mask] = 0.0
            p_np = p_np / p_np.sum()
            generator = rng or np.random.default_rng()
            action = int(generator.choice(self.n_actions, p=p_np))

        prev_cost = float(env.cost)
        prev_tunnels = int(env.tunnels)
        _, reward, terminated, truncated, info = env.step(action)
        decoded = decode_action(action)
        decoded["valid"] = bool(info.get("valid", False))
        decoded["stopped"] = bool(info.get("stopped", False))

        post_analysis = self.inspect_state(env)
        return {
            "reward": float(reward),
            "cost_delta": float(env.cost) - prev_cost,
            "tunnel_delta": int(env.tunnels) - prev_tunnels,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "done": bool(terminated or truncated),
            "last_action": decoded,
            "pre_value_estimate": value_before,
            "pre_stop_prob": stop_prob,
            "state": serialize_env_state(env),
            "analysis": post_analysis,
        }

    def optimize_episode(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        env = self._hydrate_env(
            size=payload["size"],
            blocked_raw=payload["blocked"],
            cars_raw=payload["cars"],
            priority_raw=payload.get("priority", []),
            moves_used=0,
            max_moves=payload.get("max_moves"),
            initial_cost=payload.get("initial_cost"),
            rejected_raw=[],
        )
        deterministic = bool(payload.get("deterministic", True))
        max_steps = int(payload.get("max_steps") or env.max_moves)
        max_steps = max(1, min(max_steps, env.max_moves))
        seed = payload.get("seed")
        rng = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()

        t0 = time.perf_counter()
        init_analysis = self.inspect_state(env)
        frames: list[dict[str, Any]] = [{
            "step_index": 0,
            "reward": 0.0,
            "cost_delta": 0.0,
            "tunnel_delta": 0,
            "done": False,
            "terminated": False,
            "truncated": False,
            "last_action": None,
            "state": serialize_env_state(env),
            "analysis": init_analysis,
        }]

        total_reward = 0.0
        best_cost = float(env.cost)
        best_frame_index = 0

        for step_idx in range(1, max_steps + 1):
            step_res = self.step_once(env, deterministic=deterministic, rng=rng)
            total_reward += step_res["reward"]
            frame = {
                "step_index": step_idx,
                "reward": step_res["reward"],
                "cost_delta": step_res["cost_delta"],
                "tunnel_delta": step_res["tunnel_delta"],
                "done": step_res["done"],
                "terminated": step_res["terminated"],
                "truncated": step_res["truncated"],
                "last_action": step_res["last_action"],
                "state": step_res["state"],
                "analysis": step_res["analysis"],
            }
            frames.append(frame)

            if step_res["state"]["cost"] < best_cost:
                best_cost = step_res["state"]["cost"]
                best_frame_index = step_idx

            if step_res["done"]:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        initial_state = frames[0]["state"]
        final_state = frames[-1]["state"]
        best_state = frames[best_frame_index]["state"]

        return {
            "frames": frames,
            "summary": {
                "steps_taken": len(frames) - 1,
                "stopped_early": bool(frames[-1]["terminated"]),
                "total_reward": round(total_reward, 4),
                "initial_cost": initial_state["cost"],
                "final_cost": final_state["cost"],
                "best_cost": best_state["cost"],
                "best_frame_index": best_frame_index,
                "cost_saved": initial_state["cost"] - final_state["cost"],
                "best_cost_saved": initial_state["cost"] - best_state["cost"],
                "initial_tunnels": initial_state["tunnels"],
                "final_tunnels": final_state["tunnels"],
                "best_tunnels": best_state["tunnels"],
                "tunnels_removed": initial_state["tunnels"] - final_state["tunnels"],
                "inference_ms": round(elapsed_ms, 1),
            },
        }


def create_app_server(
    host: str,
    port: int,
    engine: LayoutModelEngine,
    ui_path: Path,
) -> ThreadingHTTPServer:
    class AppHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/model-info":
                self._send_json(engine.model_info())
                return
            if path in ("/", "/index.html", "/layout_app.html"):
                try:
                    html = ui_path.read_bytes()
                except OSError:
                    self.send_error(404, f"{ui_path.name} not found")
                    return
                self._send_bytes(html, "text/html; charset=utf-8")
                return
            self.send_error(404, "Not found")

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            try:
                body = self._read_json()
                if path == "/api/generate":
                    res = engine.generate_scenario(
                        size=body.get("size", 18),
                        n_cars=body.get("n_cars", 4),
                        density=body.get("density", 0.14),
                        seed=body.get("seed"),
                        priority_fraction=body.get("priority_fraction", 0.10),
                    )
                    self._send_json(res)
                    return

                if path == "/api/custom-state":
                    env = engine._hydrate_env(
                        size=body["size"],
                        blocked_raw=body.get("blocked", []),
                        cars_raw=body["cars"],
                        priority_raw=body.get("priority", []),
                        moves_used=body.get("moves_used", 0),
                        max_moves=body.get("max_moves"),
                        initial_cost=body.get("initial_cost"),
                        rejected_raw=body.get("rejected", []),
                    )
                    self._send_json({
                        "routable": True,
                        "state": serialize_env_state(env),
                        "analysis": engine.inspect_state(env),
                    })
                    return

                if path == "/api/preset":
                    res = engine.preset_scenario(str(body.get("name", "crossroads")))
                    self._send_json(res)
                    return

                if path == "/api/step":
                    env = engine._hydrate_env(
                        size=body["size"],
                        blocked_raw=body.get("blocked", []),
                        cars_raw=body["cars"],
                        priority_raw=body.get("priority", []),
                        moves_used=body.get("moves_used", 0),
                        max_moves=body.get("max_moves"),
                        initial_cost=body.get("initial_cost"),
                        rejected_raw=body.get("rejected", []),
                    )
                    forced_action = body.get("forced_action")
                    forced_move = body.get("forced_move")
                    if forced_action is None and isinstance(forced_move, dict):
                        fr = forced_move.get("from")
                        to = forced_move.get("to")
                        if not (isinstance(fr, list) and len(fr) == 2 and isinstance(to, list) and len(to) == 2):
                            raise ValueError("forced_move must contain from and to [r, c]")
                        if (int(fr[0]), int(fr[1])) in env.priority:
                            raise ValueError("Priority buildings are locked and cannot be moved")
                        delta = (int(to[0]) - int(fr[0]), int(to[1]) - int(fr[1]))
                        if delta not in MOVES:
                            raise ValueError("Manual move must be 1 cell up/down/left/right")
                        dir_idx = MOVES.index(delta)
                        forced_action = (int(fr[0]) * MAX_GRID_SIZE + int(fr[1])) * len(MOVES) + dir_idx

                    res = engine.step_once(
                        env,
                        deterministic=bool(body.get("deterministic", True)),
                        forced_action=forced_action,
                    )
                    self._send_json(res)
                    return

                if path == "/api/optimize":
                    res = engine.optimize_episode(body)
                    self._send_json(res)
                    return

                self._send_json({"error": "Unknown endpoint"}, status=404)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": f"Server error: {exc}"}, status=500)

        def log_message(self, _format: str, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer((host, port), AppHandler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the interactive Layout Optimizer web application backed by ppo_layout.zip."
    )
    parser.add_argument("--model", default="ppo_layout.zip", help="Path to trained MaskablePPO model (.zip)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8502, help="HTTP port (default: 8502)")
    parser.add_argument(
        "--device",
        choices=("cpu", "auto", "cuda"),
        default="cpu",
        help="Inference device (default: cpu; auto uses CUDA when PyTorch detects it)",
    )
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = (root_dir / model_path).resolve()
    if not model_path.is_file() and model_path.suffix == "":
        zip_candidate = model_path.with_suffix(".zip")
        if zip_candidate.is_file():
            model_path = zip_candidate
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    ui_path = root_dir / "layout_app.html"
    engine = LayoutModelEngine(model_path=model_path, device=args.device)
    server = create_app_server(args.host, args.port, engine, ui_path)
    actual_port = server.server_address[1]
    print(f"Layout Optimizer App running at http://{args.host}:{actual_port}", flush=True)
    print(f"Loaded model: {model_path}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
