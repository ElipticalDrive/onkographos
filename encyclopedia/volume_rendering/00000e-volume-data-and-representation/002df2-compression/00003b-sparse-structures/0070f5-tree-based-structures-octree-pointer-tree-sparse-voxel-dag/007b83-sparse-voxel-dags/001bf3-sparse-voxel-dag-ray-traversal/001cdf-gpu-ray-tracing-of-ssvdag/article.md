# GPU Ray-tracing of SSVDAG

Also called: Inverse transformation approach, SSVDAG Ray Traversal (Ray Transformation)

## Overview
A GPU-based ray traversal method for Sparse Voxel Symmetry-aware Voxel DAGs (SSVDAG) that adapts standard octree traversal to handle variable-rate encoded child pointers and apply symmetry transformations upon entering subtrees [S2, unofficial]. It differs from standard SVDAG traversal by explicitly managing the coordinate system transformations associated with symmetry nodes, enabling efficient visibility queries and primary ray intersection on compressed data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** SSVDAG structure stored in GPU memory; ray origin, direction, and span (near/far).
*   **Output:** Intersection point or `None` if no non-empty voxel is found within the span.

**Data Structures:**
The dataset is stored in two Texture Buffer Objects (TBOs):
1.  **Inner Nodes TBO:** Stores the layout of inner nodes.
2.  **Leaves TBO:** Stores leaf node data.
*   **Constraint:** If the dataset exceeds texture buffer object addressing limits, 3D textures are used instead of TBOs [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Push the root node and initial ray state onto a full stack to support backtracking [S2, unofficial].
2.  **Traversal Loop:** Perform a depth-first visit of the octree using a recursive Digital Differential Analyzer (DDA) implemented via the full stack [S2, unofficial].
3.  **Voxel Intersection:** Determine the next voxel intersected by the ray within the current node's bounds.
4.  **Termination Check:** Stop traversal if a non-empty voxel is found or the ray span is terminated [S2, unofficial].
5.  **Child Pointer Handling:** When following child pointers, decode the variable-rate encoding and apply the transformation stored with the pointer every time a child subtree is entered [S2, unofficial].
6.  **Transformation Application:** Apply the inverse transformation to the ray using mirroring with respect to the node's center `c` [S1, unofficial].
7.  **Backtracking:** If a branch is exhausted, pop the stack to restore the previous node context [S2, unofficial].

**Formulas:**
The ray transformation uses a mirroring vector `s ∈ R^3` where each component is `-1` for mirrored axes and `+1` otherwise [S1, unofficial]:
$$ \text{org} = c + s \cdot (\text{org} - c) $$
$$ \text{dir} *= s $$
where `c` is the node center maintained during tree descent [S1, unofficial].

**Parameters:**
*   **Rendering Setup:** Deferred shading with screen-space normal estimation and hard shadows for one point light [S2, unofficial].
*   **Normals:** Obtained by finite differences in the frame buffer using a discontinuity preserving filter [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Addressing Limits:** Large datasets may exceed texture buffer object addressing limits, requiring a switch to 3D textures [S2, unofficial].
*   **Memory Pressure:** In pushdown or short-stack implementations, storing the modified local ray together with the restart node increases register or local memory pressure and reduces GPU parallelization efficiency [S1, unofficial].
*   **Book-keeping Costs:** Handling direction changes during traversal due to reflections increases book-keeping costs in methods not based on repeated octree point location, such as kd-restart [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_ssvdag(ray_origin, ray_dir, t_min, t_max):
    # Initialize DDA state for the root ray
    o = list(ray_origin)
    d = list(ray_dir)
    t = t_min
    step = [1.0 if d[i] > 0 else -1.0 for i in range(3)]
    t_max_dda = [0.0, 0.0, 0.0]
    for i in range(3):
        if d[i] == 0:
            t_max_dda[i] = float('inf')
        elif d[i] > 0:
            t_max_dda[i] = (1.0 - o[i]) / d[i]
        else:
            t_max_dda[i] = (0.0 - o[i]) / d[i]
    # Stack stores (node_idx, o, d, t, t_max_dda, step, mirroring_s)
    stack = [(0, o, d, t, t_max_dda, step, [1.0, 1.0, 1.0])]

    while stack:
        node_idx, cur_o, cur_d, cur_t, cur_t_max, cur_step, cur_s = stack.pop()

        while cur_t <= t_max:
            # Fetch voxel type from TBO based on current traversal position
            # [G] Direct fetch from inner/leaf TBO; implementation depends on exact SSVDAG node layout
            voxel_type = fetch_voxel_type(node_idx)

            if voxel_type == "LEAF":
                # Non-empty leaf found; compute intersection point
                return [cur_o[i] + cur_d[i] * cur_t for i in range(3)]

            if voxel_type == "INNER":
                # Find axis with smallest t_max to determine next voxel
                a = 0
                if cur_t_max[1] < cur_t_max[a]: a = 1
                if cur_t_max[2] < cur_t_max[a]: a = 2

                # Advance to next boundary
                cur_t = cur_t_max[a]
                cur_t_max[a] += cur_step[a] / cur_d[a] if cur_d[a] != 0 else float('inf')

                # Push current state back to stack for backtracking
                stack.append((node_idx, cur_o, cur_d, cur_t, cur_t_max, cur_step, cur_s))

                # Decode child pointer (variable-rate encoding)
                # [G] Variable-rate decoding extracts child node index and mirroring signs
                child_idx, child_s = decode_child_pointer(node_idx, a)

                # Apply inverse transformation to ray
                c = get_node_center(child_idx) # [G] Node center maintained during descent
                new_o = [c[i] + child_s[i] * (cur_o[i] - c[i]) for i in range(3)]
                new_d = [cur_d[i] * child_s[i] for i in range(3)]

                # Recompute DDA state for transformed ray
                new_step = [1.0 if new_d[i] > 0 else -1.0 for i in range(3)]
                new_t_max = [0.0, 0.0, 0.0]
                for i in range(3):
                    if new_d[i] == 0:
                        new_t_max[i] = float('inf')
                    elif new_d[i] > 0:
                        new_t_max[i] = (1.0 - new_o[i]) / new_d[i]
                    else:
                        new_t_max[i] = (0.0 - new_o[i]) / new_d[i]

                # Push child frame
                stack.append((child_idx, new_o, new_d, cur_t, new_t_max, new_step, child_s))
                break # Continue traversal in child

    return None

def fetch_voxel_type(node_idx):
    # [G] Standard GPU texture buffer fetch; returns "INNER" or "LEAF"
    return "INNER"

def decode_child_pointer(node_idx, axis):
    # [G] Variable-rate decoding from SSVDAG compact format
    return (node_idx + 1, [1.0, 1.0, 1.0])

def get_node_center(child_idx):
    # [G] Node center maintained during descent
    return [0.0, 0.0, 0.0]
```

## Operating characteristics
*   **Performance:** Interactive frame rates are achieved on large models; for the Powerplant model at 64K³ resolution, SSVDAG achieved 74fps, compared to 86fps for USSVDAG and 87fps for SVDAG [S2, unofficial].
*   **Strengths:** Supports interactive navigation of very large models compressed to the GPU without requiring additional acceleration or shading structures beyond the SSVDAG itself [S2, unofficial].
*   **Limitations:** The basic setup focuses on hard shadows and primary rays; soft shadows and ambient occlusion are not covered in the primary implementation details [S2, unofficial]. Voxelization artifacts are most evident in these effects [S2, unofficial].

## Background
The method was implemented as part of an experimental software library, preprocessor, and viewer application on Linux using C++, OpenGL, and GLSL [S2, unofficial]. It was designed to test the SSVDAG structure in a simple setting, focusing on visibility queries and secondary ray effects where voxelization artifacts are evident [S2, unofficial]. The approach demonstrates that a terse compressed structure can support real-time navigation of very large scenes [S2, unofficial].

## Sources
[S1] Symmetry-aware Sparse Voxel DAGs (SSVDAGs) for compression-domain tracing of high-resolution geometric scenes, https://albertojaspe.net/publications/2017-JCGT-ssvdags.pdf, fetched 2026-10-24 (unofficial)
[S2] PDF SSVDAGs: Symmetry-aware Sparse Voxel DAGs - CRS4, https://www.crs4.it/vic/data/papers/i3d2016-symmetry-dags.pdf, fetched 2026-10-27 (unofficial)
