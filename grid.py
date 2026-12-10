import os
import heapq

import matplotlib
if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import networkx as nx
import numpy as np

SIZE=20
BUILDING_DENSITY=0.15

EMPTY=0
BUILDING=1

TUNNEL_COST=100

NO_ROAD=0
HORIZONTAL=1
VERTICAL=2
PROTECTED=3

DIR=[
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]

cars=[
    {
        "name": "Car-1", # N-S
        "start": (0, 9),
        "goal": (19, 9)
    },
    {
        "name": "Car-2", # W-E
        "start": (9, 0),
        "goal": (9, 19)
    },
    {
        "name": "Car-3", # S-W
        "start": (19, 5),
        "goal": (12, 0)
    },
    {
        "name": "Car-4", # E-N
        "start": (5, 19),
        "goal": (0, 14)
    },
]

def astar(maze, road_map, start, goal):
    rows, cols = maze.shape
    gr,gc = goal
    prev_direction = [(0,0)]+DIR
    
    def h(r,c):
        return abs(r-gr)+abs(c-gc)
    
    def neighbors(r,c,pdr,pdc):
        road=road_map[r,c]
        if(r,c)==goal:
            return []
        if road==PROTECTED:
            return []
        if(r,c) == start and (pdr, pdc) == (0,0):
            moves = DIR
        elif road==HORIZONTAL:
            if pdr == 0: return []
            moves = [(pdr, pdc)]
        elif road == VERTICAL:
            if pdc == 0: return []
            moves = [(pdr, pdc)]
        else:
            moves = DIR
            
        out=[]
        for dr,dc in moves:
            nr, nc = r+dr, c+dc
            if not (0 <= nr < rows and 0 <= nc < cols): continue
            if maze[nr, nc] == BUILDING: continue
            dest = road_map[nr, nc]
            if (nr, nc) == goal and dest != NO_ROAD: continue
            if dest == PROTECTED: continue
            cost = 1
            if dest == HORIZONTAL:
                if dr == 0: continue
                cost += TUNNEL_COST
            elif dest == VERTICAL:
                if dc == 0: continue
                cost += TUNNEL_COST
            out.append(((nr, nc, dr, dc), cost))
        return out

    start_state = (start[0], start[1], 0, 0)
    best = {start_state: 0}
    parent = {}
    heap = [(h(*start), 0, start_state)]
    while heap:
        _, g, state = heapq.heappop(heap)
        if g > best[state]:
            continue
        r, c, pdr, pdc = state
        if (r, c) == goal:
            path = [state]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.reverse()
            return [(s[0], s[1]) for s in path], g
        for nxt, w in neighbors(r, c, pdr, pdc):
            ng = g + w
            if ng < best.get(nxt, float("inf")):
                best[nxt] = ng
                parent[nxt] = state
                heapq.heappush(heap, (ng + h(nxt[0], nxt[1]), ng, nxt))
    return None

def reserve_path(path, road_map):
    tunnel_cells=[]
    for i,(row, col) in enumerate(path):
        existing_road=road_map[row, col]
        if existing_road == PROTECTED: continue
        if existing_road in (HORIZONTAL, VERTICAL):
            tunnel_cells.append((row, col))
            road_map[row, col]=PROTECTED
            continue
            
        if i==0 or i==len(path)-1:
            road_map[row, col] = PROTECTED
        else:
            prev=path[i-1]
            nxt=path[i+1]
            
            if prev[0]==row and nxt[0]==row:
                road_map[row, col]=HORIZONTAL
            elif prev[1]==col and nxt[1]==col:
                road_map[row, col]=VERTICAL
            else:
                road_map[row, col]=PROTECTED
    return tunnel_cells

if __name__ == "__main__":
    rng = np.random.default_rng()
    maze = (rng.random((SIZE, SIZE)) < BUILDING_DENSITY).astype(np.uint8)
    road_map = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for car in cars:
        maze[car["start"]] = EMPTY
        maze[car["goal"]] = EMPTY
        
    results=[]
    all_tunnels=[]
    for car in cars:
        print("Routing:", car["name"])
        path, total_cost=astar(maze, road_map, car["start"], car["goal"])
        
        if path is None:
            raise RuntimeError("NO valid Route")
        tunnels=reserve_path(path, road_map)
        results.append({
            "name": car["name"],
            "path": path,
            "cost": total_cost,
            "tunnels": tunnels,
            "start": car["start"],
            "goal": car["goal"]
        })
        all_tunnels.extend(tunnels)
        print("Steps:", len(path)-1)
        print("Tunnels: ", len(tunnels))
        print("Total weighted cost:", total_cost)
        
        
    print("Total cars:", len(results))
    print("Total tunnels:", len(all_tunnels))
    print("Total weighted cost:", sum(result["cost"] for result in results))


    fig, ax = plt.subplots(figsize=(8, 7))

    ax.set_xlim(-0.5, SIZE - 0.5)
    ax.set_ylim(SIZE - 0.5, -0.5)
    ax.set_aspect("equal")

    ax.set_xticks(range(SIZE))
    ax.set_yticks(range(SIZE))
    ax.set_xticks(np.arange(-0.5, SIZE, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, SIZE, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linewidth=0.7)

    # Draw buildings
    building_rows, building_cols = np.where(maze == BUILDING)
    for row, col in zip(building_rows, building_cols):
        ax.add_patch(
            Rectangle(
                (col - 0.5, row - 0.5),
                1, 1,
                facecolor="black",
                edgecolor="black",
                zorder=3
            )
        )

    colors = ["blue", "green", "orange", "purple"]

    # Draw paths
    for result, color in zip(results, colors):
        path = result["path"]
        rows = [cell[0] for cell in path]
        cols = [cell[1] for cell in path]

        ax.plot(
            cols, rows,
            color=color,
            linewidth=2.5,
            marker="o",
            markersize=5,
            label=result["name"],
            zorder=5
        )

        # Start (triangle) & Goal (X)
        ax.scatter(
            cols[0], rows[0],
            color=color, marker="^", s=120, edgecolors="white", zorder=7
        )
        ax.scatter(
            cols[-1], rows[-1],
            color=color, marker="X", s=120, edgecolors="white", zorder=7
        )

    # Red dots indicate tunnels
    for row, col in set(all_tunnels):
        ax.scatter(
            col, row,
            color="red", marker="o", s=180,
            edgecolors="white", linewidths=1, zorder=10
        )

    ax.set_title("20x20 Multi-Car A* Pathfinding with Tunnel Optimization", fontsize=13)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

    plt.tight_layout()
    plt.show()