import math
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from grid import astar, reserve_path, SIZE as N, BUILDING, TUNNEL_COST
from matplotlib.animation import FuncAnimation, PillowWriter

CARS=[((0, 9), (19, 9)), ((9, 0), (9, 19)), ((19, 5), (12, 0)), ((5, 19), (0, 14))]
ENDPOINTS={p for pair in CARS for p in pair}
N_BUILDINGS=60
ITERATIONS=300
T_START, T_END=50.0, 0.1
MOVES=[(-1, 0), (1, 0), (0, -1), (0, 1)]
PENALTY=10_000

def route_all(blocked):
    """Route the cars one by one using grid.py's astar. Returns (length, tunnels, paths) or None."""
    maze=np.zeros((N, N), dtype=np.uint8)
    for r,c in blocked:
        maze[r,c]=BUILDING
    road_map=np.zeros((N, N), dtype=np.uint8)
    paths=[]
    length=0
    tunnels=0

    for start, goal in CARS:
        result=astar(maze, road_map, start, goal)
        if result is None:
            return None
        path, _=result
        tunnels += len(reserve_path(path, road_map))
        length += len(path) - 1
        paths.append(path)
    return length, tunnels, paths

def calculate_cost(blocked):
    """Cost=total path length + 100 * number of tunnels."""
    result=route_all(blocked)
    if result is None:
        return PENALTY, None, None, []
    length, tunnels, paths=result
    return length + TUNNEL_COST * tunnels, length, tunnels, paths


def random_layout(rng=None, max_attempts=1000):
    cells=[(r,c) for r in range(N) for c in range(N) if (r,c) not in ENDPOINTS]
    for _ in range(max_attempts):
        if rng is None:
            blocked=set(random.sample(cells, N_BUILDINGS))
        else:
            indices=rng.choice(len(cells), N_BUILDINGS, replace=False)
            blocked={cells[i] for i in indices}
        if route_all(blocked) is not None:
            return blocked
    raise RuntimeError(f"Could not generate a routable layout in {max_attempts} attempts")


def try_shift(blocked):
    """Pick a random building and shift it one cell. Return the new set, or None if invalid."""
    building=random.choice(list(blocked))
    dr, dc=random.choice(MOVES)
    new=(building[0] + dr, building[1] + dc)
    if not (0 <= new[0] < N and 0 <= new[1] < N):   # out of bounds
        return None
    if new in blocked or new in ENDPOINTS:          # hits a building or an endpoint
        return None
    candidate=set(blocked)
    candidate.remove(building)
    candidate.add(new)
    return candidate


CAR_COLORS=["blue", "green", "orange", "purple"]

def draw_frame(ax, blocked, paths, title):
    ax.clear()
    ax.set_xlim(-0.5, N - 0.5)
    ax.set_ylim(N - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.tick_params(labelsize=6)
    ax.grid(color="lightgray", linewidth=0.5)

    for r,c in blocked:
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="black", zorder=3))

    for path, color in zip(paths, CAR_COLORS):
        if path:
            ax.plot([p[1] for p in path], [p[0] for p in path],
                    color=color, linewidth=2, marker="o", markersize=3, zorder=5)

    # A cell used by more than one car is a tunnel
    counts={}
    for path in paths:
        for cell in set(path):
            counts[cell]=counts.get(cell, 0) + 1
    for (r,c), n in counts.items():
        if n > 1:
            ax.scatter(c, r,color="red", s=120, edgecolors="white", zorder=10)

    ax.set_title(title, fontsize=9)

def optimize(seed=1):
    random.seed(seed)
    blocked=random_layout()
    cost, length, tunnels, paths=calculate_cost(blocked)
    start_blocked, start_paths, start_cost, start_tunnels=set(blocked), paths, cost, tunnels
    print(f"start  cost={cost}  tunnels={tunnels}")

    # history holds one snapshot per iteration: (iter, blocked, cost, tunnels, paths, status)
    history=[(0, set(blocked), cost, tunnels, paths, "start")]

    for i in range(ITERATIONS):
        temp=T_START * (T_END / T_START) ** (i / ITERATIONS)
        status="skipped"
        candidate=try_shift(blocked)
        if candidate is not None:
            new_cost, new_len, new_tunnels, new_paths=calculate_cost(candidate)
            delta=new_cost - cost
            if delta < 0 or random.random() < math.exp(-delta / temp):
                blocked, cost, tunnels, paths=candidate, new_cost, new_tunnels, new_paths
                status="accepted"
            else:
                status="rejected"
        history.append((i + 1, set(blocked), cost, tunnels, paths, status))
        if (i + 1) % 50 == 0:
            print(f"iter {i+1:4d}  cost={cost}  tunnels={tunnels}  temp={temp:.2f}")
    print(f"final  cost={cost}  tunnels={tunnels}")
    
    fig, ax=plt.subplots(figsize=(7, 7))

    def update(frame):
        it, b, c, t, p, status=history[frame]
        draw_frame(ax, b, p, f"iter {it}/{ITERATIONS}  cost={c}  tunnels={t}  [{status}]")

    anim=FuncAnimation(fig, update, frames=len(history), interval=100, repeat=False)
    anim.save("optimization.gif", writer=PillowWriter(fps=10))   # saves a GIF copy
    plt.show()

    fig2, (a, b)=plt.subplots(1, 2, figsize=(12, 6))
    draw_frame(a, start_blocked, start_paths, f"Before: cost={start_cost}, tunnels={start_tunnels}")
    draw_frame(b, blocked, paths, f"After: cost={cost}, tunnels={tunnels}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    optimize()
