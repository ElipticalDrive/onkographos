# L-system Voxel Generation

Also called: L-system based tree generator, OldTreeGenerator, Turtle graphics voxel generator

## Overview
L-system Voxel Generation creates voxel-based tree structures by expanding an L-system string from an axiom and interpreting the result as turtle graphics instructions to place voxels in 3D space [S1, unofficial]. It differs from standard recursive branching by decoupling grammar expansion from spatial placement, enabling explicit trunk-height constraints and post-generation leaf logic [S1, unofficial].

## How it works
**Inputs and Parameters:**
- Axiom: Starting string (default `"F"`).
- Iterations: Number of rewrite steps (minimum `1`, default `4`).
- Angle: Rotation degrees for `'+'` and `'-'` (range `5`–`90`, default `25`).
- TrunkHeight: Height threshold below which rotation/branching is ignored (minimum `0.1`, default `3`).
- MaxHeight: Maximum Y-coordinate for voxel generation (minimum `1`, default `20`).
- LeafThickness: Vertical spread for leaf generation (minimum `0.1`, default `2`).
- LeafDensity: Number of leaf clusters per branch (minimum `1`, default `3`).
- Rules: Dictionary mapping symbols to replacement strings (default: `{"F": "F[+F]F[-F]F"}`).
- VoxelPrefab: Visual representation for voxels.
- BarkColour: Color for trunk voxels (default `(0.451, 0.325, 0.165)`).
- LeafColour: Color for leaf voxels (default `green`).

**Data Structures:**
- `_Voxels`: `HashSet<Vector3Int>` storing all generated voxel positions (trunk and branches).
- `_BranchVoxels`: `HashSet<Vector3Int>` storing positions identified as branch voxels.
- `_CurrentString`: String holding the current L-system expansion state.
- `Stack`: Stack of `(position, rotation)` tuples for turtle state management.

**Steps:**
1. **L-System Expansion:** Initialize `_CurrentString` with the Axiom [S1, unofficial]. Repeat `Iterations` times: for each character `c` in `_CurrentString`, if `c` is in `Rules`, replace `c` with `Rules[c]` [S1, unofficial]. Update `_CurrentString` with the new string [S1, unofficial].
2. **Turtle Graphics Interpretation:** Initialize turtle state: position `pos = (0, 0, 0)`, rotation `rot = Identity`, step size `1` [S1, unofficial]. Initialize `_Voxels` and `_BranchVoxels` as empty sets [S1, unofficial]. For each character `c` in `_CurrentString`: if `c` is `'F'`, update `pos = pos + (0, 1, 0)` (move up) [S1, unofficial]. If `pos.y >= MaxHeight`, break loop [S1, unofficial]. Add `pos` to `_Voxels` [S1, unofficial]. Instantiate voxel at `pos` with `BarkColour` [S1, unofficial]. If `c` is `'+'`, if `pos.y >= TrunkHeight`, rotate `rot` by `Angle` around Y-axis [S1, unofficial]. If `c` is `'-'`, if `pos.y >= TrunkHeight`, rotate `rot` by `-Angle` around Y-axis [S1, unofficial]. If `c` is `'['`, if `pos.y >= TrunkHeight`, push `pos` and `rot` to `Stack` [S1, unofficial]. Add `pos` to `_BranchVoxels` [S1, unofficial]. If `c` is `']'`, if `Stack` is not empty, pop `pos` and `rot` from `Stack` [S1, unofficial]. Add `pos` to `_BranchVoxels` [S1, unofficial].
3. **Leaf Generation:** Get distinct trunk heights from `_Voxels` where `y < TrunkHeight`, sorted ascending [S1, unofficial]. For each `height` in distinct heights: if `y < TrunkHeight`, continue [S1, unofficial]. Find first voxel at `y = height` in `_Voxels` [S1, unofficial]. Initialize empty `branches` list [S1, unofficial]. For each `offset` in `{(-1,0,0), (1,0,0), (0,0,-1), (0,0,1)}`: let `start = voxel + offset` [S1, unofficial]. If `start` in `_BranchVoxels` and `start` not in `usedBranchVoxels`, perform flood-fill from `start` using 4-connectivity (X/Z neighbors) to find all connected branch voxels [S1, unofficial]. Add all found voxels to `fullBranch` [S1, unofficial]. Add all found voxels to `usedBranchVoxels` [S1, unofficial]. For each `branch` in `fullBranch`, generate leaf voxels around `branch` positions within `LeafThickness` vertical range and `LeafDensity` horizontal spread [S1, unofficial]. Instantiate voxel at leaf position with `LeafColour` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxels(axiom, iterations, angle_deg, trunk_height, max_height, leaf_thickness, leaf_density, rules, bark_colour, leaf_colour):
    # 1. L-System Expansion
    current_string = axiom
    for _ in range(iterations):
        new_string = ""
        for char in current_string:
            if char in rules:
                new_string += rules[char]
            else:
                new_string += char
        current_string = new_string

    # 2. Turtle Graphics Interpretation
    pos = (0, 0, 0)
    rot = identity_quaternion()  # [G]
    stack = []
    voxels = set()
    branch_voxels = set()
    used_branch_voxels = set()

    for char in current_string:
        if char == 'F':
            pos = (pos[0], pos[1] + 1, pos[2])
            if pos[1] >= max_height:
                break
            voxels.add(pos)
            instantiate_voxel(pos, bark_colour)  # [G]
        elif char == '+':
            if pos[1] >= trunk_height:
                rot = rotate_y(rot, angle_deg)  # [G]
        elif char == '-':
            if pos[1] >= trunk_height:
                rot = rotate_y(rot, -angle_deg)  # [G]
        elif char == '[':
            if pos[1] >= trunk_height:
                stack.append((pos, rot))
                branch_voxels.add(pos)
        elif char == ']':
            if len(stack) > 0:
                pos, rot = stack.pop()
                branch_voxels.add(pos)

    # 3. Leaf Generation
    distinct_heights = sorted(set(v[1] for v in voxels))
    for height in distinct_heights:
        if height < trunk_height:
            continue
        start_voxel = next(v for v in voxels if v[1] == height)
        full_branch = []
        for offset in [(-1,0,0), (1,0,0), (0,0,-1), (0,0,1)]:
            start = (start_voxel[0]+offset[0], start_voxel[1]+offset[1], start_voxel[2]+offset[2])
            if start in branch_voxels and start not in used_branch_voxels:
                branch_nodes = flood_fill_4connect(start, branch_voxels)  # [G]
                full_branch.extend(branch_nodes)
                used_branch_voxels.update(branch_nodes)
        for branch_node in full_branch:
            leaf_positions = generate_leaf_cluster(branch_node, leaf_thickness, leaf_density)  # [G]
            for lp in leaf_positions:
                voxels.add(lp)
                instantiate_voxel(lp, leaf_colour)  # [G]
```

**Pitfalls:**
- Rotation and branching are strictly ignored below `TrunkHeight` to ensure a solid trunk base [S1, unofficial].
- Stack underflow is prevented by checking `Stack.Count <= 0` before popping on `']'` [S1, unofficial].
- Max height constraint is enforced both during turtle movement and before drawing/updating [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is a prototype implementation designed to generate voxel-based trees using a turtle graphics approach [S1, unofficial].

## Sources
[S1] Piotr-Piwoni/VoxBotanica, https://github.com/Piotr-Piwoni/VoxBotanica, fetched 2026-11-08 (unofficial)
