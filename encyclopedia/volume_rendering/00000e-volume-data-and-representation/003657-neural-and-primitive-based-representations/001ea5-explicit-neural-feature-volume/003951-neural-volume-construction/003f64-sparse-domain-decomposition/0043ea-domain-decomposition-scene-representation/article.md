# Domain Decomposition Scene Representation

Also called: Domain Decomposition of Models, Model-Parallel Domain Decomposition

## Overview
Domain Decomposition Scene Representation is a model-parallel technique for representing large-scale volumetric data by partitioning the spatial domain into a grid of bricks, each modeled by a dedicated neural network [S1]. It replaces a single monolithic network with multiple independent experts arranged in a grid, eliminating the need for out-of-core sampling methods during training [S1]. Unlike single-model approaches, it requires no communication between networks during training or inference [S1].

## How it works
**Inputs:** Large-scale volumetric dataset; grid dimensions defining the spatial decomposition [S1].
**Outputs:** A set of independent neural networks (one per brick) and a spatial indexing structure to map query coordinates to the correct brick [S1].

**Data Structures:**
1. **Brick Grid:** A 3D grid partitioning the scene, where each cell corresponds to one neural network [S1].
2. **Expert Networks:** A collection of neural network architectures, where each network is trained exclusively on data points falling within its assigned brick [S1].
3. **Spatial Index:** A mapping structure that takes a 3D query coordinate and returns the index of the brick containing that point [G].

**Steps:**
1. **Partition Data:** Divide the input dataset into disjoint sets based on spatial coordinates [S1]. Each point is assigned to exactly one brick based on its position in the grid [S1].
2. **Train Experts:** For each brick, train a dedicated neural network using only the data points assigned to that brick [S1]. No communication occurs between networks during training [S1].
3. **Build Index:** Construct a spatial hash or grid lookup table that maps any 3D coordinate to the corresponding brick index [G].
4. **Inference Query:** To evaluate the volume at a query point $q$:
   a. Use the spatial index to identify the brick containing $q$ [G].
   b. Pass $q$ to the neural network associated with that brick [G].
   c. Return the output of that network [G].

**Formulas:**
Let $B$ be the set of bricks, and $N_b$ be the neural network for brick $b \in B$ [G].
For a query point $q$, let $idx(q)$ be the brick index returned by the spatial index [G].
The volume value $V(q)$ is:
$$ V(q) = N_{idx(q)}(q) $$

**Parameters:**
* **Brick Size:** Not given in the sources.
* **Grid Resolution:** Not given in the sources.

**Edge Cases and Pitfalls:**
* **Boundary Points:** Points lying exactly on brick boundaries must be assigned to exactly one brick to avoid ambiguity or double-counting during training [G].
* **Empty Bricks:** Bricks with no data points may result in untrained networks [G].
* **Indexing Overhead:** The spatial hash lookup must be efficient to maintain real-time performance [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_domain_decomposition(data, grid_shape):
    # Partition data into bricks based on spatial coordinates
    bricks = partition_data_into_bricks(data, grid_shape)
    # Train one network per brick in parallel (no communication)
    networks = [train_network(brick_data) for brick_data in bricks]
    # Build spatial index for fast lookup
    index = build_spatial_index(grid_shape)
    return networks, index

def query_volume(q, networks, index):
    # Map query point to brick index
    brick_idx = index.lookup(q)
    # Evaluate the corresponding network
    return networks[brick_idx].forward(q)
```

## Subtopics

### [Domain Decomposition Training and Inference](11132-domain-decomposition-training-and-inference.md)
A model-parallel strategy for fitting large-scale volumes by partitioning the data into a grid of bricks, where one SRN is trained per brick in parallel on multiple GPUs. It avoids out-of-core I/O overhead by ensuring each brick fits in GPU memory and accelerates inference using spatial hashing to map query points to the correct model. It is distinguished from single-model approaches by enabling the reconstruction of volumes (e.g., 450 GB) in under 7 minutes on 8 GPUs while increasing accuracy over a single model with the same total parameter count.

## Operating characteristics
* **Time Complexity:** Training is $O(N)$ where $N$ is the total number of data points, parallelized across bricks [G]. Inference is $O(1)$ for spatial lookup plus the cost of one network evaluation [G].
* **Memory Complexity:** Total memory scales with the number of bricks and the size of each expert network [G]. Not given in the sources.
* **Measured Performance:** Not given in the sources.
* **Strengths:** Eliminates out-of-core sampling bottlenecks; enables independent training of each brick; avoids inter-network communication overhead [S1].
* **Limitations:** Potential discontinuities at brick boundaries [G]; overhead of managing multiple independent networks [G].
* **When to Use:** Large-scale volumetric data that exceeds single-network capacity [S1].
* **When Not to Use:** Small datasets where a single network suffices; scenes requiring high continuity across arbitrary boundaries without post-processing [G].

## Background
Proposed by Wu et al. in "Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization" (2023) [S1]. The approach addresses the limitations of single-network neural volume representations by replacing them with a domain decomposition of models arranged in a grid [S1]. It builds on the concept of sparsely-gated Mixture-of-Experts but applies it to spatial domain decomposition without gating, relying on strict spatial partitioning [G].

## Sources
[S1] Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization, https://doi.org/10.1109/tvcg.2023.3327194, fetched 2026-10-26
