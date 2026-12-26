# X-face slashing criteria

Also called: Criterion 1, Criterion 2, Criterion 3, Criterion 4

## Overview
X-face slashing criteria are a set of four decision rules used in isosurface extraction algorithms to resolve X-face ambiguities by deciding whether to slash (merge) two loops across a shared face [S1]. They build on the [Cubical Marching Squares Algorithm](941-cubical-marching-squares-algorithm.md) by providing specific logic for handling these faces based on global topological objectives [S1].

## How it works
**Inputs:**
- A volumetric dataset discretized into a grid of cubes [S1].
- The current loop configurations and equivalence classes for each cube [S1].
- The X-face propagation graph identifying cubes with X-faces and their connectivity [S1].

**Outputs:**
- A binary decision for each X-face indicating whether to slash or not [S1].
- Updated loop counts $L_c$ for each cube $c$ sharing the face [S1].
- Updated equivalence class count $S$ [S1].

**Data Structures:**
- **X-face Propagation Graph $G=(V, E)$**: Nodes $V$ represent cubes $(i, j, k)$ with at least one X-face [S1]. Edges $E$ connect nodes $(i, j, k)$ to neighbors in $\{X+, Y+, Z+\}$ if the shared face is an X-face [S1]. Each edge stores a binary attribute for the slashing choice [S1].
- **Loop Count $L_c$**: An integer representing the number of loops in cube $c$ [S1].
- **Equivalence Classes $S$**: The number of distinct shells in the mesh [S1].

**Steps:**
1. Construct the X-face propagation graph in linear time by traversing the volumetric model [S1]. Insert a node labeled $(i, j, k)$ into $V$ if cube $(i, j, k)$ has at least one X-face [S1]. Insert an edge into $E$ connecting $(i, j, k)$ to its face-neighbors along $\{X+, Y+, Z+\}$ if the shared face is an X-face, avoiding duplication in the undirected graph [S1].
2. For each X-face $f$ shared by cubes $c_1$ and $c_2$, evaluate the slash outcome [S1]. If the borders of $f$ were in the same loop in a cube, the slash splits it and increases $L_c$ by one [S1]. If they were in different loops, the slash merges them and decreases $L_c$ by one [S1]. Depending on the situation, an X-face slash may leave the total count $L$ unchanged, or increase or decrease it by two [S1].
3. Apply the chosen criterion to select the slash direction [S1]:
   - Criterion 1: Take the option that maximizes $L_c$ in every cube $c$ sharing $f$ [S1]. If $L_c$ increases by one, the neighbor's $L$ cannot decrease by more than one, so total $L$ never decreases [S1].
   - Criterion 2: Minimize $L_c$ in every cube $c$ sharing $f$, tending to minimize total $L$ [S1].
   - Criterion 3: Take the option that does not decrease the number of equivalence classes $S$ (if one of the possible choices does so), tending to maximize $S$ [S1].
   - Criterion 4: Take the option that decreases the number of equivalence classes $S$ (if one of the possible choices decreases it), tending to minimize $S$ [S1].
4. Assign a single sheet to each loop obtained by applying these criteria [S1]. Loops in cubes with X-faces cannot be joined by triangulations that do not include additional vertices or triangles coplanar with a cube's face [S1].

**Formulas:**
- Loop change per cube $c$: If borders of $f$ were in the same loop, slash splits it: $L_c \leftarrow L_c + 1$ [S1]. If borders were in different loops, slash merges them: $L_c \leftarrow L_c - 1$ [S1].
- Total loop count: $L = \sum_c L_c$ [S1].
- Equivalence classes: Final $S$ equals the number of shells [S1].

**Parameters:**
- Criterion selection: One of $\{1, 2, 3, 4\}$ [S1].
- Graph construction: Linear time traversal [S1].

**Edge Cases and Pitfalls:**
- Graph cycles may appear but are rare; most components are trees [S1].
- Once loops are set, they cannot be joined by triangulations without extra vertices or coplanar triangles [S1].
- Cube configurations: $0$, $1$, $2$, $3$, or $6$ X-faces are possible [S1]. $4$ or $5$ X-faces do not exist [S1]. Frequencies over $256$ configurations: $0$ ($135$ configs, $52.7\%$), $1$ ($72$ configs, $28.1\%$), $2$ ($30$ configs, $11.7\%$), $3$ ($16$ configs, $6.2\%$), $6$ ($2$ configs, $0.7\%$) [S1].

## Subtopics

### [X-cube loop connection criteria](2091-x-cube-loop-connection-criteria.md)
X-cube loop connection criteria determine how to resolve topological ambiguities within X-cubes after X-faces have been processed. Unlike X-face slashing criteria, which merge loops across cube faces, these criteria operate on loops contained entirely within an X-cube. The choice of criterion directly influences the topological invariants of the resulting mesh, specifically the number of shells ($S$) and handles ($H$), allowing the algorithm to prioritize either mesh simplicity (fewer shells) or feature preservation (more shells).

### X-face propagation graph
The X-face propagation graph is an abstract graph $G = (V, E)$ used to decide on X-face slashing [S1]. Nodes represent cubes with at least one X-face, and edges represent X-faces connecting incident cubes [S1]. Construction time is linear with respect to the number of voxels in the volumetric model [S1]. Graph cycles may appear, although very rarely in practice, and most connected components are trees [S1]. Each graph edge is assigned a binary value indicating its slashing choice [S1]. Cubes can have $0$, $1$, $2$, $3$, or $6$ X-faces [S1]. Frequencies over $256$ configurations: $0$ X-faces ($135$ configs, $52.7\%$), $1$ X-face ($72$ configs, $28.1\%$), $2$ X-faces ($30$ configs, $11.7\%$), $3$ X-faces ($16$ configs, $6.2\%$), $6$ X-faces ($2$ configs, $0.7\%$) [S1]. Cubes with $4$ or $5$ X-faces do not exist [S1].

## Operating characteristics
- **Time Complexity**: Graph construction runs in linear time with respect to the number of voxels in the volumetric model [S1].
- **Memory Complexity**: Memory usage is proportional to the number of cubes containing at least one X-face, since the propagation graph stores nodes only for these cubes [S1].
- **Measured Performance**: On a ship engine room model and two random $8 \times 8 \times 8$ datasets, the graph exhibits many connected components, few high-degree nodes, and rare cycles [S1].
- **Strengths**: Systematic resolution of X-face ambiguities with control over global topology ($L$ and $S$) [S1].
- **Limitations**: Requires global graph information for local decisions; topology depends on criterion choice [S1].
- **When to Use**: Cubic grid extraction with X-face ambiguities requiring topological control [S1].
- **When Not to Use**: Not given in the sources.

## Background
The X-face slashing criteria were introduced in the context of optimizing the topological and combinatorial complexity of isosurfaces extracted from volumetric data [S1]. The approach uses global information, such as the X-face propagation graph and the merge tree of equivalence classes, to make informed local decisions about loop merging and splitting [S1].

## Sources
[S1] Optimizing the topological and combinatorial complexity of isosurfaces, https://doi.org/10.1016/j.cad.2004.09.013, fetched 2026-10-30
