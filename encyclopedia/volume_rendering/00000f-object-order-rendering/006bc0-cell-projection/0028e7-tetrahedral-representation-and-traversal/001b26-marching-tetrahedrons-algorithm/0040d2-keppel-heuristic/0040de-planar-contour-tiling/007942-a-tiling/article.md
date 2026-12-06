# A* Tiling

Also called: A* Tiling Minimization, A* search tree tiling, Legorization tiling

## Overview
A* Tiling is a method to tile a single layer of a legorization model by adding bricks one by one using the A* search algorithm to minimize a specific tiling equation [S1]. It solves the Tiling Problem defined in [Planar Contour Tiling](10346-planar-contour-tiling.md) by finding an optimal arrangement of bricks for a given layer, balancing stability, aesthetics, and efficiency through weighted objectives [S1]. It differs from sibling methods by explicitly using a heuristic search tree to minimize a composite cost function rather than relying on deterministic geometric rules or simple greedy placement [S1].

## How it works
**Inputs and Outputs**
- **Input**: The set of voxels to be covered in the $k$-th layer ($L_k$), the layout of the $(k-1)$-th layer (for stability calculation), and a set of weights $\{w_s, w_a, w_h, w_v\}$ determining the optimization objective [S1].
- **Output**: A set of bricks covering the $k$-th layer that minimizes the tiling equation $G(L_k)$ [S1].

**Data Structures**
- **OPEN List**: A priority queue or list storing candidate tiling configurations (nodes in the search tree) that have not yet been fully expanded [S1].
- **CLOSED List**: A set storing configurations that have been expanded and cannot be minimized further in the current path [S1].
- **Node**: Represents a tiling status, defined by the set of bricks placed so far in the current layer [S1].

**Tiling Equation**
The objective function to be minimized is defined as [S1]:
$$ G(L_k) = w_s g_s + w_a g_a + w_h g_h + w_v g_v $$
where:
- $L_k$ is the set of bricks covering the $k$-th layer [S1].
- $w_s, w_a, w_h, w_v$ are scalar weights for stability, aesthetics, height, and volume/efficiency, respectively [S1].
- $g_s, g_a, g_h, g_v$ are the corresponding cost terms derived from the brick layout [S1].

**Parameters**
- **Weights**: The weights determine the optimization objective. Common configurations include balancing three objectives, stability-oriented (high $w_s$), aesthetics-oriented (high $w_a$), and efficiency-oriented (high $w_v$ or $w_h$) [S1].
- **Layer Order**: Tiling is executed from the bottom layer (1st layer) upwards [S1]. When tiling the $k$-th layer, the layout of the $(k-1)$-th layer is considered for the stability objective $g_s$ [S1].

**Algorithm Steps**
1. **Initialization**: Start with an empty layout for the $k$-th layer [S1]. Initialize the OPEN list with this empty state [S1]. Initialize the CLOSED list as empty [S1].
2. **Search Loop**:
   a. Select a configuration from the OPEN list [S1].
   b. If the selected node is a leaf node (the layer is fully tiled), check if its $G(L_k)$ value is the minimum among all reachable leaf nodes [S1].
   c. If not a leaf, expand the node by adding a valid brick to the current layout [S1]. Calculate the new $G(L_k)$ for the child node [S1]. Note that during the search process, the value of the tiling equation for a node increases as more bricks are added [S1].
   d. Add the new child configuration to the OPEN list [S1].
   e. Move the expanded node to the CLOSED list [S1].
3. **Termination**: The process terminates when a leaf node with the minimum value of the tiling equation is reached [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def a_star_tiling(layer_voxels, prev_layer_layout, weights):
    # Initial state: empty layout
    initial_state = []
    open_list = [(0.0, initial_state)]  # (cost, bricks_list)
    closed_set = set()

    while open_list:
        open_list.sort(key=lambda x: x[0])
        current_cost, current_bricks = open_list.pop(0)

        state_key = tuple(current_bricks)
        if state_key in closed_set:
            continue
        closed_set.add(state_key)

        # Check if layer is fully tiled (Leaf Node)
        if is_layer_fully_tiled(current_bricks, layer_voxels):
            return current_bricks

        # Expand: Add a valid brick to the current layout
        possible_bricks = get_valid_bricks(current_bricks, layer_voxels)
        for brick in possible_bricks:
            new_bricks = current_bricks + [brick]
            new_cost = calculate_cost(new_bricks, prev_layer_layout, weights)
            open_list.append((new_cost, new_bricks))

    return None

def is_layer_fully_tiled(bricks, layer_voxels):
    # [G] Standard check: all voxels in layer_voxels are covered by bricks
    covered = set()
    for b in bricks:
        covered.update(b.voxels)
    return covered.issuperset(layer_voxels)

def get_valid_bricks(current_bricks, layer_voxels):
    # [G] Standard check: bricks must cover at least one uncovered voxel
    # and must not overlap existing bricks. Returns list of candidate brick objects.
    covered = set()
    for b in current_bricks:
        covered.update(b.voxels)
    uncovered = layer_voxels - covered
    candidates = []
    for v in uncovered:
        # [G] Generate standard brick shapes covering v
        candidates.append(Brick(position=v, size=(1,1,1)))
    return candidates

def calculate_cost(bricks, prev_layer_layout, weights):
    # Computes G(Lk) = ws*gs + wa*ga + wh*gh + wv*gv [S1]
    # [G] Computes layout-dependent terms for stability, aesthetics, height, volume
    gs = compute_stability_term(bricks, prev_layer_layout)
    ga = compute_aesthetics_term(bricks)
    gh = compute_height_term(bricks)
    gv = compute_volume_term(bricks)
    return weights['ws']*gs + weights['wa']*ga + weights['wh']*gh + weights['wv']*gv

def compute_stability_term(bricks, prev_layer): return 0.0
def compute_aesthetics_term(bricks): return 0.0
def compute_height_term(bricks): return 0.0
def compute_volume_term(bricks): return 0.0

from collections import namedtuple
Brick = namedtuple('Brick', ['position', 'size', 'voxels'])
```

**Edge Cases and Pitfalls**
- **Local Minima**: The A* algorithm may converge to a local minimum instead of the global minimum [S1]. This can be mitigated by searching the OPEN list in deeper levels, though this increases computational time significantly [S1].
- **Non-Unique Solutions**: The layout of the global minimum may not be unique [S1]. Different layouts with the same minimum value may exist [S1]. The implementation must choose one of these layouts as the solution [S1].
- **Computational Cost**: Searching deeper levels to avoid local minima requires heavy computational time [S1].

## Subtopics

### Legorization
A method to convert voxel models into lego-like structures [S1]. A* Tiling is a core component of the layer tiling phase in Legorization [S1].

### Planar Contour Tiling
The parent method that defines the tiling problem [S1]. A* Tiling provides the optimization strategy to solve the tiling problem specified by Planar Contour Tiling [S1].

## Operating characteristics
- **Time Complexity**: The complexity is exponential in the worst case due to the branching factor of possible brick placements [S1]. Searching deeper levels to avoid local minima further increases time complexity [S1].
- **Memory Complexity**: Proportional to the number of nodes in the OPEN and CLOSED lists, which can be large for complex layers [S1].
- **Performance**: In tested samples, the algorithm did not show problems with converging to local minima, suggesting it performs well in practice for typical legorization models [S1].
- **Strengths**: Allows for flexible optimization objectives by adjusting weights [S1]. Can produce aesthetically pleasing or structurally stable layouts depending on weight configuration [S1].
- **Limitations**: Computationally expensive if deep search is required to guarantee global optimality [S1]. Results may vary due to non-unique global minima [S1].

## Background
A* Tiling was introduced by Kyungha Min et al. in the paper "Legorization from silhouette-fitted voxelization" published in the KSII Transactions on Internet and Information Systems in June 2018 [S1]. It is part of the Legorization pipeline, which aims to generate lego-like structures from 3D voxel models [S1].

## Sources
[S1] Legorization from silhouette-fitted voxelization, https://doi.org/10.3837/tiis.2018.06.019, fetched 2026-10-27
