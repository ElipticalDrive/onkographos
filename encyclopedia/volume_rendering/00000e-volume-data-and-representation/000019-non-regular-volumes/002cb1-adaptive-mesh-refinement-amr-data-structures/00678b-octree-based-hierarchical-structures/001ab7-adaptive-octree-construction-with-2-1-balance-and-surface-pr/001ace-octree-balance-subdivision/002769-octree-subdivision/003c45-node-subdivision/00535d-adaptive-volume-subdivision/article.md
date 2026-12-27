# Adaptive Volume Subdivision

Also called: Adaptive Octree Subdivision

## Overview
Adaptive Volume Subdivision is a method for managing the resolution of irradiance samples in a scene by using an octree data structure to store samples [S1, unofficial]. It solves the problem of efficiently representing scenes with varying spatial complexity, where some areas have slowly changing irradiance (requiring coarse sampling) and others have rapidly changing irradiance (requiring fine sampling) [S1, unofficial]. Unlike uniform grids which become unwieldy for large, complex scenes, this scheme subdivides only where beneficial, balancing memory usage against visual fidelity [S1, unofficial].

## How it works
The method specifies minimum and maximum subdivision levels, evaluates heuristics during sampling, and performs post-sampling culling of redundant nodes [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Scene geometry, camera parameters, minimum subdivision level ($L_{min}$), maximum subdivision level ($L_{max}$), and thresholds for each subdivision heuristic [S1, unofficial].
*   **Output:** An octree of irradiance samples with variable resolution [S1, unofficial].

**Data Structures:**
*   **Octree Node:** Contains a level index, spatial bounds, a leaf flag, pointers to eight child nodes (if not a leaf), and an irradiance sample value (e.g., spherical harmonic coefficients) if it is a leaf [S1, unofficial].

**Steps:**
1. Specify $L_{min}$ and $L_{max}$ for the octree, and set thresholds for each subdivision heuristic [S1, unofficial].
2. Traverse the octree to find the voxel containing the sample point or object centroid, then determine irradiance using surrounding samples via trilinear interpolation of spherical harmonic coefficients or a weighted sum by $1/distance$ [S1, unofficial].
3. Evaluate subdivision heuristics (e.g., harmonic mean of scene depth or voxel geometry presence) against their thresholds to flag nodes for refinement [S1, unofficial].
4. Execute node subdivision for flagged nodes: allocate eight subnode tiles, initialize the children, and update the parent to indicate it is no longer a leaf [S1, unofficial].
5. After fully sampling the volume, traverse the octree to reject redundant samples: if a voxel has been subdivided and its children do not differ enough from the parent, these samples may be culled [S1, unofficial].

**Formulas:**
*   **Harmonic Mean of Scene Depth:** $HM = \frac{N}{\sum_{i=1}^N \frac{1}{d_i}}$, where $N$ is the total number of rays fired and $d_i$ is the distance the $i$-th ray traveled before intersecting scene geometry [S1, unofficial].
*   **Priority-driven Footprint Eligibility:** $h_v > \kappa \delta_v$, where $h_v$ is the voxel half-size, $\delta_v$ is the local inter-ray spacing, and $\kappa \approx 1$ [S2, unofficial].
*   **Priority-driven Depth Normalization:** $\tilde{z}_v = \text{clip}\left(\frac{z_v - z_{p5}}{z_{p95} - z_{p5}}, 0, 1\right)$, where $z_v$ is camera-space depth and $z_{p5}, z_{p95}$ are running 5th/95th percentiles [S2, unofficial].
*   **Priority-driven Depth Bias:** $b(z_v) = 1 + \beta \tilde{z}_v$, where $\beta \in [0.1, 0.3]$ [S2, unofficial].
*   **Priority-driven Usefulness Update:** $P_v \leftarrow P_v b(z_v)$ [S2, unofficial].

**Parameters:**
*   $L_{min}$: Minimum subdivision level. Not given in the sources [S1, unofficial].
*   $L_{max}$: Maximum subdivision level. Not given in the sources [S1, unofficial].
*   Thresholds: Specific values for heuristics (e.g., depth threshold, gradient threshold). Not given in the sources [S1, unofficial].
*   $\kappa$: Footprint eligibility constant. $\kappa \approx 1$ [S2, unofficial].
*   $\beta$: Depth bias factor. $\beta \in [0.1, 0.3]$ [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Infinite Depth:** If no geometry exists in a given direction, depth is infinite [S1, unofficial]. The arithmetic mean would be biased to a large value, which is why the harmonic mean is preferred for depth-based heuristics [S1, unofficial].
*   **Redundant Subdivision:** Subdividing areas where irradiance changes slowly wastes memory [S1, unofficial]. Post-sampling culling is necessary to remove these redundant nodes [S1, unofficial].
*   **Boundary Conditions:** When sampling near the edge of the octree bounds, ray casting or interpolation may require special handling to avoid out-of-bounds access [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, level, bounds):
        self.level = level
        self.bounds = bounds
        self.is_leaf = True
        self.children = None
        self.sample_value = None
        self.parent_value = None  # Store value before subdivision for culling

    def subdivide(self, parent_val):
        self.parent_value = parent_val
        self.is_leaf = False
        # [G] Standard octree child bounds calculation based on level and index
        self.children = [OctreeNode(self.level + 1, self.bounds) for _ in range(8)]
        self.sample_value = None

def harmonic_mean_depth_heuristic(node, num_rays=32):
    # [G] Cast rays from node center into scene, collect intersection distances
    distances = []
    for _ in range(num_rays):
        d = scene.cast_ray(node.bounds.center)
        if d is not None:
            distances.append(d)
    if not distances:
        return 0.0
    return len(distances) / sum(1.0 / d for d in distances)

def adaptive_volume_subdivision(scene, camera, L_min, L_max, depth_threshold):
    root = OctreeNode(0, scene.bounds)
    queue = [root]

    # Phase 1: Adaptive Subdivision & Sampling
    while queue:
        node = queue.pop(0)
        if node.level < L_max:
            hm = harmonic_mean_depth_heuristic(node)
            if hm > depth_threshold:
                node.subdivide(node.sample_value)
                queue.extend(node.children)
            else:
                node.sample_value = compute_sample(node, scene, camera)
        else:
            node.sample_value = compute_sample(node, scene, camera)

    # Phase 2: Post-Sampling Culling
    queue = [root]
    while queue:
        node = queue.pop(0)
        if node.is_leaf:
            continue
        # Check if children differ enough from parent
        if node.parent_value is not None and all(abs(c.sample_value - node.parent_value) < 1e-6 for c in node.children):
            # Cull redundant children
            node.children = None
            node.is_leaf = True
            node.sample_value = aggregate_children(node)
        else:
            queue.extend(node.children)
    return root

def compute_sample(node, scene, camera):
    # [G] Standard trilinear interpolation of spherical harmonic coefficients or weighted sum by 1/distance
    return 0.0

def aggregate_children(node):
    # [G] Representative value of culled children
    return sum(c.sample_value for c in node.children) / len(node.children)
```

## Subtopics

### Harmonic Mean of Scene Depth
A heuristic to determine when subdivision is needed by computing the harmonic mean of scene depth at a sample point [S1, unofficial]. It sets itself apart by using geometric density as a proxy for irradiance variation, rather than direct irradiance gradients [S1, unofficial]. Choose it when geometry density reliably indicates shadowing and bounced lighting complexity, such as in dense indoor scenes [S1, unofficial]. Link: [Harmonic Mean of Scene Depth](#).

### Priority-driven subdivision
A subdivision method that permits splits only where image formation can justify extra capacity, using footprint eligibility and depth-aware priority [S2, unofficial]. It sets itself apart by preventing near-surface over-refinement and VRAM spikes through camera-resolution tests and budgeted selection [S2, unofficial]. Choose it in high-fidelity rendering pipelines where VRAM is constrained and view-dependent detail is critical [S2, unofficial]. Link: [Priority-driven subdivision](#).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, S2, unofficial].
*   **Measured Performance:** Not given in the sources [S1, S2, unofficial].
*   **Strengths:** Efficiently handles scenes with varying complexity and reduces memory usage for uniform areas [S1, unofficial].
*   **Limitations:** Heuristic computation can be costly and post-sampling culling requires a second traversal pass [S1, unofficial].
*   **When to use:** Scenes with significant variation in irradiance or geometry density [S1, unofficial].
*   **When not to use:** Uniform scenes where a fixed grid is sufficient [S1, unofficial].

## Background
The concept of adaptive volume subdivision for irradiance volumes was introduced in the context of real-time game rendering [S1, unofficial]. The primary source is a GDC 2005 presentation by Chris Oat titled "Irradiance Volumes for Games" [S1, unofficial]. The presentation discusses the limitations of uniform grids and proposes adaptive octrees to handle scenes with quickly changing irradiance more finely and slowly changing areas coarsely [S1, unofficial]. The harmonic mean heuristic is attributed to Pharr [S1, unofficial], and the geometry presence heuristic to Greger [S1, unofficial]. The priority-driven subdivision method is a more recent development from the LiteVoxel paper, addressing issues in sparse-voxel rasterization [S2, unofficial].

## Sources
[S1] Irradiance Volumes for Games, https://chrisoat.com/papers/Oat_GDC2005_IrradianceVolumesForGames.pdf, fetched 2026-10-28 (unofficial)
[S2] LiteVoxel: Low-memory Intelligent Thresholding for Efficient Voxel Rasterization, https://doi.org/10.48550/arxiv.2511.02510, fetched 2026-10-26 (unofficial)
