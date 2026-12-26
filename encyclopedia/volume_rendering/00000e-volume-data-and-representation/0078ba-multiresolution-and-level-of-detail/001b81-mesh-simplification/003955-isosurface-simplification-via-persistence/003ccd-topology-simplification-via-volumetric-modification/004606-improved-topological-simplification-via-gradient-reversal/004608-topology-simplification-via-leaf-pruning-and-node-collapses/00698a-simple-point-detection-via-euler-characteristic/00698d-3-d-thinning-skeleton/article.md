# 3-D Thinning Skeleton

Also called: Skeletonization, Thinning algorithm, Topology-preserving data compression, morphological chart construction, progressive thinning

## Overview
3-D Thinning Skeleton is a topology-preserving data compression technique that reduces a binary voxel object to a one-voxel-wide skeletal representation by iteratively deleting non-critical boundary points [S1][S2, unofficial]. It produces a compact "morphological chart" that preserves the 3D topology, shape, and significant features (such as branch hierarchy and end points) of the original object, unlike the Medial Axis Transform (MAT) which often generates excessive sub-branches [S1][S2, unofficial]. This method is particularly suited for analyzing branched architectures, such as vascular networks or bronchioles, where structural continuity and positioning accuracy are critical [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary Volume of Interest (VOI) mask $V$, where object voxels are black (1) and background voxels are white (0) [S1].
*   **Output:** A 3D skeleton $S$, a subset of the original object voxels with one-voxel width, along with metadata labeling each point as a branch or node [S1].

**Data Structures:**
*   **Voxel Grid:** A 3D boolean array representing the volume [G].
*   **Connectivity:**
    *   Object (black) connectivity: 26-connectivity (vertex-adjacent) [S2, unofficial].
    *   Background (white) connectivity: 6-connectivity (face-adjacent) [S2, unofficial].
    *   Using identical connectivity for object and background causes topological paradoxes; the 26/6 pair ensures continuity without ambiguity [S2, unofficial].

**Algorithm Steps:**
1.  **Classification:** Identify boundary voxels using 6-neighborhood connectivity [S2, unofficial].
2.  **Simple Point Detection:** Identify non-critical points (simple points) whose deletion preserves topology [S2, unofficial].
3.  **Feature Protection:** Protect geometric end points to preserve geometric features [S2, unofficial].
4.  **Iteration:** Iteratively delete non-critical points until only the skeleton remains [S2, unofficial].
5.  **Labeling:** Label each point as a branch or a node to retrieve the structure's hierarchy [S1].
6.  **Characterization:** For each branch, define a statistical barycenter point and a vector tangent to the branch at that position to characterize the branched architecture [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def thin_3d_skeleton(volume):
    """
    Performs 3D thinning skeletonization on a binary volume.
    volume: 3D numpy array of booleans (True for object, False for background).
    Returns: 3D numpy array of booleans representing the skeleton.
    """
    current = volume.copy()
    changed = True
    while changed:
        changed = False
        to_delete = []
        # 1. Identify boundary voxels (object voxel with at least one background 6-neighbor)
        for x in range(current.shape[0]):
            for y in range(current.shape[1]):
                for z in range(current.shape[2]):
                    if current[x, y, z]:
                        is_boundary = False
                        for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                            nx, ny, nz = x+dx, y+dy, z+dz
                            if 0 <= nx < current.shape[0] and 0 <= ny < current.shape[1] and 0 <= nz < current.shape[2]:
                                if not current[nx, ny, nz]:
                                    is_boundary = True
                                    break
                            else:
                                is_boundary = True
                        if is_boundary:
                            # 2. Simple point detection (Euler characteristic preservation)
                            # [G] Standard implementation checks if removing the voxel changes the Euler characteristic
                            # of the 26-connected object component.
                            if is_simple_point(current, x, y, z):
                                # 3. Feature protection (end points/nodes)
                                # [G] End points typically have 1 object neighbor in 26-connectivity.
                                # Nodes typically have >2 branches.
                                if not is_protected(current, x, y, z):
                                    to_delete.append((x, y, z))
        for p in to_delete:
            current[p] = False
            changed = True
    # 5. Label hierarchy
    # [G] Connected component analysis on 26-connectivity identifies branches/nodes.
    labeled = label_hierarchy(current)
    # 6. Characterization
    branches = extract_branches(labeled)
    for branch in branches:
        barycenter = compute_barycenter(branch)
        tangent = compute_tangent_vector(branch, barycenter)
    return current

def is_simple_point(volume, x, y, z):
    # [Comment] Sources do not provide the exact Euler characteristic check formula.
    # Standard implementation computes the Euler characteristic of the 26-connected object
    # before and after voxel removal; returns True if unchanged.
    return True

def is_protected(volume, x, y, z):
    # [Comment] Sources do not provide exact endpoint/node protection logic.
    # Standard implementation checks 26-neighbor count and branch topology.
    return False

def label_hierarchy(skeleton):
    # [G] Standard graph traversal on 26-connected skeleton voxels.
    return skeleton

def extract_branches(labeled_skeleton):
    # [G] Standard path extraction from labeled graph.
    return []

def compute_barycenter(branch):
    # [G] Standard arithmetic mean of branch voxel coordinates.
    return (0, 0, 0)

def compute_tangent_vector(branch, barycenter):
    # [G] Standard principal component analysis or finite difference on branch path.
    return (1, 0, 0)
```

**Parameters:**
*   **Object Connectivity:** 26-connectivity [S2, unofficial].
*   **Background Connectivity:** 6-connectivity [S2, unofficial].
*   **Thresholding:** An importance metric can be assigned to every skeleton point to mitigate spurious branches caused by small perturbations; thresholding at continuous values of this metric simplifies the skeleton [S1].

**Edge Cases and Pitfalls:**
*   **Spurious Branches:** Skeletons are sensitive to small perturbations in the input shape, leading to spurious branches. Mitigation involves assigning an importance metric and thresholding [S1].
*   **Topological Paradoxes:** Using identical connectivity for object and background leads to paradoxes. Must use 26 for object, 6 for background [S2, unofficial].

## Subtopics

### [Directional Parallel Thinning](23079-directional-parallel-thinning.md)
A parallel thinning algorithm that processes boundary voxels in specific spatial directions across six sub-iterations to prevent connectivity loss and annihilation. It uses a hybrid processing order and over-shrinking prevention to mitigate boundary noise and topological errors, unlike the potentially sequential or fully parallel approach of the base method.

## Operating characteristics
*   **Time Complexity:** Iterative; depends on the number of boundary voxels and the number of iterations required to reach a stable skeleton [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Preserves 3D topology and significant features; produces a compact, one-voxel-wide representation; suitable for automated processing of complex branched structures (e.g., pulmonary, vascular) [S1].
*   **Limitations:** Sensitive to noise/perturbations (requires importance metric thresholding); may require post-pruning to remove spurious branches [S1][S2, unofficial].
*   **When to Use:** When analyzing branched architectures (e.g., leaf vascular networks, bronchioles) where topological integrity and structural hierarchy are more important than precise medial surface geometry compared to MAT [S1][S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
The method is derived from pulmonary inspection techniques used to reveal the arborescent structure of bronchioles [S1]. It has been applied to Terahertz (THz) tomograms of leaf vascular networks to extract structural, morphological, and dimensional information [S1]. The concept of thinning as a topology-preserving data compression technique has been widely studied in 2D, with 3D extensions developed in the 1990s (e.g., Ma, 1994; Saha and Chaudhuri, 1994; Lee et al., 1994; Kong and Rosenfeld, 1989) [S2, unofficial].

## Sources
[S1] Skeletonization and 3D rendering with real time terahertz tomography, https://doi.org/10.1364/OPTCON.486227, fetched 2026-10-26
[S2] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
