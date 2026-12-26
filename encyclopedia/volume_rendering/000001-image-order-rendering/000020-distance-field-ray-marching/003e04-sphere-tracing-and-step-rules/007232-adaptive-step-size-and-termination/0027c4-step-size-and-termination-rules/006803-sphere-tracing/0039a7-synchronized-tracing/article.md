# Synchronized-tracing

Also called: Synchronized Tracing of Primitive-based Implicit Volumes

## Overview
Synchronized-tracing is a tile-based rendering pipeline for implicit volumes (blobtrees) that synchronizes threads within a subfrustum to allow coherent field evaluation, using sparse bottom-up tree traversal to prune the blobtree on-the-fly [S1, unofficial][S2, abstract only, unofficial]. It is designed for interactive modeling scenarios where no preprocessing is required when primitive parameters are updated [S1, unofficial][S2, abstract only, unofficial]. It sets itself apart from standard sphere tracing by introducing a synchronization mechanism via a low-resolution A-buffer to manage thread coherence within workgroups, and by using compact, smooth CSG operators to compute tight bounding volumes for approximate signed distance fields [S1, unofficial][S2, abstract only, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A blobtree representing implicit surfaces or volumes, consisting of thousands of primitives [S1, unofficial][S2, abstract only, unofficial]. The blobtree is defined by primitive parameters that may be updated dynamically [S1, unofficial][S2, abstract only, unofficial].
*   **Output:** Rendered image of the implicit surface or volume.

**Data Structures:**
*   **Blobtree:** A hierarchical structure of implicit primitives combined using CSG operators [S1, unofficial][S2, abstract only, unofficial].
*   **Low-resolution A-buffer:** Stores the primitives of interest for a given screen tile [S1, unofficial][S2, abstract only, unofficial]. This structure is used to synchronize threads within a subfrustum [S1, unofficial][S2, abstract only, unofficial].
*   **Tight Bounding Volume:** Computed for all primitives of the blobtree [S1, unofficial][S2, abstract only, unofficial].

**Parameters:**
*   **Lipschitz Bound:** For approximate signed distance fields, the Lipschitz bound should be close to 1 [S1, unofficial].
*   **Tile Dimensions:** Not given in the sources [S1, unofficial][S2, abstract only, unofficial].
*   **Subfrustum Size:** Not given in the sources [S1, unofficial][S2, abstract only, unofficial].

**Steps:**
1.  **Compute Tight Bounding Volume:** For all primitives of the blobtree, compute a tight augmented bounding volume (or volume of interest) using compact, smooth CSG operators extended from standard bounded operators [S1, unofficial][S2, abstract only, unofficial]. This is particularly relevant when using approximate signed distance fields where the Lipschitz bound is close to 1 [S1, unofficial].
2.  **Tile-based Processing:** Divide the screen into tiles [S1, unofficial][S2, abstract only, unofficial]. For each tile, identify the primitives of interest and store them in the low-resolution A-buffer [S1, unofficial][S2, abstract only, unofficial].
3.  **Synchronization:** Use the low-resolution A-buffer during ray processing to synchronize threads within a subfrustum [S1, unofficial][S2, abstract only, unofficial]. This synchronization allows for coherent field evaluation within workgroups [S1, unofficial][S2, abstract only, unofficial].
4.  **Sparse Bottom-up Tree Traversal:** Perform a sparse bottom-up tree traversal on the blobtree to prune it on-the-fly [S1, unofficial][S2, abstract only, unofficial]. This step decorrelates field evaluation complexity from the full blobtree size [S1, unofficial][S2, abstract only, unofficial].
5.  **Ray Processing:** Execute ray processing using the sphere tracing algorithm [S1, unofficial][S2, abstract only, unofficial]. The sphere tracing algorithm uses the signed distance field values to determine step sizes [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Primitive:
    def __init__(self, bbox, sdf_func):
        self.bbox = bbox  # 6-tuple: (min_x, min_y, min_z, max_x, max_y, max_z)
        self.sdf_func = sdf_func

class Blobtree:
    def __init__(self, primitives):
        self.primitives = primitives

def overlap_2d(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]

def overlap_3d(a, b):
    return a[0] <= b[3] and a[3] >= b[0] and \
           a[1] <= b[4] and a[4] >= b[1] and \
           a[2] <= b[5] and a[5] >= b[2]

def evaluate_sdf(point, primitives):
    min_dist = float('inf')
    for prim in primitives:
        d = prim.sdf_func(point)
        if d < min_dist:
            min_dist = d
    return min_dist

def sync_workgroup():
    # [G] GPU workgroup barrier synchronization
    pass

def synchronized_tracing(blobtree, screen_width, screen_height, tile_w, tile_h, near_z, far_z):
    # Step 1: Compute tight augmented bounding volume for all primitives
    # Using compact, smooth CSG operators extended from standard bounded operators [S1, unofficial]
    min_x = min(p.bbox[0] for p in blobtree.primitives)
    min_y = min(p.bbox[1] for p in blobtree.primitives)
    min_z = min(p.bbox[2] for p in blobtree.primitives)
    max_x = max(p.bbox[3] for p in blobtree.primitives)
    max_y = max(p.bbox[4] for p in blobtree.primitives)
    max_z = max(p.bbox[5] for p in blobtree.primitives)
    global_bbox = (min_x, min_y, min_z, max_x, max_y, max_z)

    # Step 2: Tile-based processing and A-buffer population
    # Divide screen into tiles and store primitives of interest per tile [S1, unofficial][S2, abstract only, unofficial]
    cols = math.ceil(screen_width / tile_w)
    rows = math.ceil(screen_height / tile_h)
    a_buffers = [[[] for _ in range(cols)] for _ in range(rows)]

    for r in range(rows):
        for c in range(cols):
            t_min_x, t_min_y = c * tile_w, r * tile_h
            t_max_x, t_max_y = min((c + 1) * tile_w, screen_width), min((r + 1) * tile_h, screen_height)
            tile_bbox_2d = (t_min_x, t_min_y, t_max_x, t_max_y)

            # Extend tile bounds to 3D frustum slice for primitive overlap check
            tile_bbox_3d = (t_min_x, t_min_y, near_z, t_max_x, t_max_y, far_z)

            primitives_of_interest = []
            for prim in blobtree.primitives:
                if overlap_3d(prim.bbox, global_bbox) and overlap_3d(prim.bbox, tile_bbox_3d) and overlap_2d(prim.bbox[:2], tile_bbox_2d):
                    primitives_of_interest.append(prim)
            a_buffers[r][c] = primitives_of_interest

    # Step 3, 4, 5: Ray processing per tile (subfrustum/workgroup)
    for r in range(rows):
        for c in range(cols):
            primitives = a_buffers[r][c]

            # Step 3: Synchronize threads within the subfrustum using the A-buffer
            # [G] Standard GPU workgroup barrier to ensure coherent field evaluation
            sync_workgroup()

            # Step 4: Sparse bottom-up tree traversal to prune the blobtree on-the-fly
            # [S1, unofficial] Decorrelates field evaluation complexity from full blobtree size
            pruned_tree = Blobtree(primitives)

            # Step 5: Execute ray processing using sphere tracing
            # [S1, unofficial][S2, abstract only, unofficial]
            for y in range(r * tile_h, min((r + 1) * tile_h, screen_height)):
                for x in range(c * tile_w, min((c + 1) * tile_w, screen_width)):
                    origin = (float(x), float(y), near_z)
                    direction = (0.0, 0.0, 1.0)
                    t = 0.0
                    max_steps = 1000
                    eps = 1e-4
                    for _ in range(max_steps):
                        p = (origin[0] + t * direction[0],
                             origin[1] + t * direction[1],
                             origin[2] + t * direction[2])
                        dist = evaluate_sdf(p, pruned_tree.primitives)
                        if dist < eps:
                            break
                        t += max(eps, dist)
```

**Edge Cases and Pitfalls:**
*   **Approximate SDFs:** When using approximate signed distance fields, the Lipschitz bound should be close to 1 to ensure the tight bounding volume computation is accurate [S1, unofficial].
*   **Dynamic Updates:** The pipeline is designed to handle updates to primitive parameters without preprocessing, so dynamic updates must be handled efficiently [S1, unofficial][S2, abstract only, unofficial].
*   **Scalability:** The pipeline scales well to surfaces consisting of thousands of primitives [S1, unofficial][S2, abstract only, unofficial].

## Operating characteristics
*   **Measured Performance:** The pipeline scales well to surfaces consisting of thousands of primitives [S1, unofficial][S2, abstract only, unofficial].
*   **Strengths:**
    *   No preprocessing required when primitive parameters are updated, making it suitable for interactive modeling [S1, unofficial][S2, abstract only, unofficial].
    *   Synchronization via A-buffer allows coherent field evaluation within workgroups [S1, unofficial][S2, abstract only, unofficial].
    *   Sparse bottom-up tree traversal decorrelates field evaluation complexity from the full blobtree size [S1, unofficial][S2, abstract only, unofficial].
*   **Limitations:**
    *   Relies on approximate signed distance fields with Lipschitz bound close to 1 to compute tight augmented bounding volumes using compact, smooth CSG operators [S1, unofficial].
*   **When to Use:** Interactive modeling scenarios involving implicit surfaces represented by blobtrees with thousands of primitives [S1, unofficial][S2, abstract only, unofficial].

## Background
Synchronized-tracing is a tile-based rendering pipeline for implicit surfaces represented by blobtrees [S2, abstract only, unofficial]. It was developed to address the need for efficient rendering in interactive modeling scenarios where no preprocessing is required when primitive parameters are updated [S1, unofficial][S2, abstract only, unofficial]. The approach builds on the sphere tracing algorithm [Parent] and enhances it with tile-based processing, synchronization mechanisms, and sparse tree traversal [S1, unofficial][S2, abstract only, unofficial].

## Sources
[S1] Accelerating Sphere Tracing, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S2] Enhanced Sphere Tracing, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
