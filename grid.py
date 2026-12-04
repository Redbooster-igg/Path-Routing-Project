import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import networkx as nx

SIZE=20
BUILDING_DENSITY=0.15
COST=100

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
    row, col = maze.shape
    G = nx.DiGraph()
    goal_node=("GOAL", goal)
    prev_direction = [(0,0)]+DIR
    #nodes
    for r in range(row):
        for c in range(col):
            if maze[r,c] == BUILDING:
                continue
            
            for prev_dr, prev_dc in prev_direction:
                state = (r,c, prev_dr, prev_dc)
                G.add_node(state)
    G.add_node(goal_node)
    #print(G)
    
    #edges
    for r in range(row):
            for c in range(col):
                if maze[r,c] == BUILDING:
                    continue
                
                current_road=road_map[r,c]
                for prev_dr, prev_dc in prev_direction:
                    curret_state = (r,c, prev_dr, prev_dc)
                    if(r, c) == goal:
                        G.add_edge(curret_state, goal_node, weight=0)
                        continue
                    
                    if current_road==PROTECTED: continue
                    if current_road==HORIZONTAL:
                        if prev_dr==0: continue
                        possible_moves=[(prev_dr, prev_dc)]
                    
                    elif current_road==VERTICAL:
                        if prev_dc==0: continue
                        possible_moves=[(prev_dr, prev_dc)]
                    
                    else:
                        possible_moves=DIR
                        
                    for dr, dc in possible_moves:
                        nr=r+dr
                        nc=c+dc
                        if not (0<=nr<row and 0<=nc<col):
                            continue
                        
                        if maze[nr, nc] == BUILDING: continue
                        
                        existing_road=road_map[nr, nc]
                        if((nr, nc)==goal and existing_road!=NO_ROAD):
                            continue
                        
                        if existing_road==PROTECTED: continue
                        
                        step_cost=1
                        if existing_road==HORIZONTAL:
                            if dr==0: continue
                            step_cost+=TUNNEL_COST
                        if existing_road==VERTICAL:
                            if dc==0: continue
                            step_cost+=TUNNEL_COST
                            
                        next_state=(nr, nc, dr, dc)
                        G.add_edge(
                            curret_state, 
                            next_state, 
                            weight=step_cost,
                        )
                        
    start_state=(
        start[0],
        start[1],
        0,
        0
    )
    
    def heuristic(u,v):
        if u==goal_node: return 0
        r, c = u[0],u[1]
        goal_row, goal_col = goal
        return abs(r-goal_row)+abs(c-goal_col)
                        
    try:
        node_path=nx.astar_path(
            G,
            source=start_state,
            target=goal_node,
            heuristic=heuristic,
            weight="weight"
        )                   
    except:
        return None
    
    path=[]
    for node in node_path:
        if(type(node)==tuple and len(node)==4):
            coords=(node[0], node[1])
            path.append(coords)
                        
    total_cost=0
    for i in range(len(node_path)-1):
        u=node_path[i]
        v=node_path[i+1]
        weight=G[u][v]["weight"]
        total_cost=total_cost+weight
        
    return path, total_cost

def reserve_path(path, road_map):
    tunnel_cells=[]
    for i,(row, col) in enumerate(path):
        existing_road=road_map[row, col]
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