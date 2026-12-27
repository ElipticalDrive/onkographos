# A* Pathfinding on Sparse Voxel Octree

Also called: A* Pathfinding, SVO A, findPath

## Overview
Finds a collision-free path between two points in a Sparse Voxel Octree (SVO) by treating free voxels as graph nodes and applying the A* search algorithm [S1, S2, unofficial]. It differs from its parent, [SVO Pathfinder with Lazy Theta* and LOS Recovery](7910-svo-pathfinder-with-lazy-theta-and-los-recovery.md), by strictly adhering to grid-based movement and using a consistent heuristic (Manhattan or squared Euclidean) to guarantee the shortest path on the voxel graph, whereas Lazy Theta* optimistically assumes line-of-sight to create smoother paths [S1, S2, unofficial].

## How it works
**Inputs:**
- `start`: The starting voxel coordinate $(x_s, y_s, z_s)$ [S2, unofficial].
- `goal`: The target voxel coordinate $(x_g, y_g, z_g)$ [S2, unofficial].
- `isPassable`: A predicate function that returns `true` if a voxel is free and `false` if it is an obstacle or out of bounds [S2, unofficial]. In SVO contexts, this often involves checking if a node exists in the tree and is marked as free [S1, unofficial].

**Outputs:**
- A list of voxel coordinates representing the path from `start` to `goal`, or `null` if no path exists [S2, unofficial].

**Data Structures:**
The algorithm maintains maps keyed by voxel coordinates:
1. `gScore`: Maps a voxel to the lowest known cost from `start` to that voxel [S2, unofficial].
2. `fScore`: Maps a voxel to the estimated total cost ($gScore + heuristic$) [S2, unofficial].
3. `cameFrom`: Maps a voxel to its predecessor in the optimal path found so far [S2, unofficial].
4. `openSet`: A collection of voxels to be evaluated [S2, unofficial].

**Heuristic:**
The heuristic $h(n)$ estimates the cost from voxel $n$ to `goal` [S2, unofficial]. The sources specify the Manhattan distance (L1 norm) as the standard heuristic:
$$ h(n) = |n.x - goal.x| + |n.y - goal.y| + |n.z - goal.z| $$
Some implementations may use squared Euclidean distance if the successor costs are adjusted accordingly [S1, unofficial].

**Algorithm Steps:**
1. Initialize `gScore[start] = 0`, `fScore[start] = h(start)`, and add `start` to `openSet` [S2, unofficial].
2. While `openSet` is not empty, find `current` in `openSet` with the lowest `fScore` [S2, unofficial].
3. If `current` equals `goal`, reconstruct the path by backtracking `cameFrom` from `current` to `start`, reverse it, and return it [S2, unofficial].
4. Remove `current` from `openSet` [S2, unofficial].
5. For each `neighbor` in `faceNeighbors(current)`: if out of bounds or `isPassable(neighbor)` is false, continue [S2, unofficial].
6. Compute `tentativeG = gScore[current] + 1` [S2, unofficial].
7. If `tentativeG < gScore[neighbor]`, update `cameFrom[neighbor] = current`, `gScore[neighbor] = tentativeG`, and `fScore[neighbor] = tentativeG + manhattan(neighbor, goal)` [S2, unofficial].
8. If `neighbor` is not in `openSet`, add it [S2, unofficial].
9. If `openSet` becomes empty and `goal` is not reached, return `null` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def find_path(start, goal, is_passable):
    def heuristic(a, b):
        return abs(a.x - b.x) + abs(a.y - b.y) + abs(a.z - b.z)

    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    came_from = {}
    open_set = [start]

    while len(open_set) > 0:
        current = min(open_set, key=lambda v: f_score.get(v, float('inf')))
        open_set.remove(current)

        if current == goal:
            return reconstruct_path(came_from, current)

        neighbors = face_neighbors(current)

        for neighbor in neighbors:
            if not is_passable(neighbor):
                continue

            tentative_g = g_score[current] + 1

            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor, goal)
                f_score[neighbor] = f

                if neighbor not in open_set:
                    open_set.append(neighbor)

    return None

def reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path

def face_neighbors(v):
    return [
        (v.x + 1, v.y, v.z), (v.x - 1, v.y, v.z),
        (v.x, v.y + 1, v.z), (v.x, v.y - 1, v.z),
        (v.x, v.y, v.z + 1), (v.x, v.y, v.z - 1)
    ]
```

**Edge Cases and Pitfalls:**
- Unreachable goal returns `null` [S2, unofficial].
- Start and goal voxels must be passable [G].

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage guidelines are Not given in the sources.

## Background
The A* algorithm is a classic graph search algorithm introduced by Peter Hart, Nils Nilsson, and Bertram Raphael in 1968 [G]. Its application to voxel grids and SVOs is a standard technique in game development and robotics for navigation [G]. The specific implementation details provided here are derived from modern TypeScript and Rust voxel logic libraries [S1, S2, unofficial].

## Sources
[S1] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
[S2] SuperInstance/voxel-logic, https://github.com/SuperInstance/voxel-logic, fetched 2026-11-06 (unofficial)
