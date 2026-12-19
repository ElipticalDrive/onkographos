# Bounded Execution of Rasterization
Also called: BoundedGS Rasterization, Leaf-based Rasterization

## Overview
Bounded Execution of Rasterization (BoundedGS) is a memory-constrained rasterization strategy for 3D Gaussian Splatting that partitions the image into non-overlapping leaves to bound peak memory usage [S1, unofficial]. It solves the problem of high memory peaks during training by processing leaves sequentially, releasing local state after each leaf, and accumulating gradients into a shared buffer [S1, unofficial]. It sets itself apart from its parent [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md) by explicitly separating the rasterization and projection backward passes, ensuring that rasterization caches do not coexist with projection gradients, thereby reducing the mean working set significantly [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D Gaussian parameters (position, covariance, opacity, SH coefficients), camera view $v$, rasterization budget $L_{rast}$, minimum leaf size (16x16 pixels) [S1, unofficial].
*   **Outputs:** Rendered image, accumulated projected gradients for optimizer update [S1, unofficial].

**Data Structures:**
*   **Leaf Tree:** A CPU-cached tree structure storing leaf boundaries per camera [S1, unofficial]. Nodes represent regions of the image, subdivided based on measured Gaussian-tile intersection load estimates [S1, unofficial].
*   **Shared Projected-Gradient Buffer:** A global buffer accumulating gradients from all leaves for a single view before the optimizer step [S1, unofficial].
*   **Local Leaf State:** Per-leaf buffers for intersections, sorting, pixel compositing, checkpoints, output, and loss [S1, unofficial]. These are allocated and released per leaf [S1, unofficial].

**Parameters:**
*   $L_{rast}$: Rasterization budget. The maximum allowed memory for intersection, sorting, pixel, checkpoint, and output buffers for a single leaf [S1, unofficial]. Regions exceeding this budget are split [S1, unofficial].
*   Minimum leaf size: 16x16 pixels. Leaves are subdivided down to this size if they exceed the rasterization budget [S1, unofficial].
*   Auto Leaf Budget: 384 MiB. A specific configuration for load-subdivided leaves to manage memory [S1, unofficial].

**Steps:**

1.  **Leaf Partitioning (Pre-computation):**
    1.  Count Gaussian-tile intersections for the current view [S1, unofficial].
    2.  Estimate rasterization allocations for potential leaf regions without materializing or sorting the intersection lists, combining intersection counts with pixel counts and buffer layout [S1, unofficial].
    3.  Identify regions where the estimated allocation exceeds $L_{rast}$ [S1, unofficial].
    4.  Split these regions along tile boundaries to form smaller leaves [S1, unofficial].
    5.  Subdivide until the estimated allocation fits within $L_{rast}$ or the minimum leaf size (16x16 pixels) is reached [S1, unofficial].
    6.  Cache the resulting CPU tree of leaf boundaries for the camera [S1, unofficial]. On later visits, recount load, further split leaves above budget, and merge siblings if their combined and parent estimates pass a conservative test [S1, unofficial].

2.  **Sequential Leaf Processing:**
    For each leaf $\ell$ in the view $v$:
    1.  **Generate Intersections:** Identify Gaussians affecting the leaf's bounding box [S1, unofficial].
    2.  **Sort:** Sort the intersections for the leaf (e.g., by depth or opacity) [S1, unofficial].
    3.  **Composite:** Compute pixel colors for the leaf's pixels using the sorted Gaussians [S1, unofficial].
    4.  **Compute Loss and Backward:**
        *   Compute the local loss for the leaf [S1, unofficial].
        *   Compute local backward contributions (gradients) [S1, unofficial].
        *   Apply weight $w_\ell = P_\ell / P_v$ to the additive L1 loss term, where $P_\ell$ is the number of pixels in leaf $\ell$ and $P_v$ is the total pixels in view $v$, to preserve the full-image pixel mean [S1, unofficial].
        *   Note: SSIM is computed using independent leaf windows, so its boundary treatment differs from full-image SSIM and changes with leaf layout [S1, unofficial].
    5.  **Accumulate Gradients:** Add the computed projected gradients to the shared projected-gradient buffer [S1, unofficial].
    6.  **Release State:** Release all local state for leaf $\ell$, including intersection, sorting, pixel, checkpoint, output, and loss buffers [S1, unofficial].

3.  **Optimizer Update:**
    After all leaves in view $v$ are processed:
    1.  Perform the projection backward pass using the accumulated projected gradients [S1, unofficial].
    2.  Execute one optimizer update using the accumulated gradients [S1, unofficial]. Parameters remain fixed during the leaf processing phase [S1, unofficial].

**Formulas:**
*   Leaf Weight: $w_\ell = P_\ell / P_v$ [S1, unofficial].
*   Peak Rasterization/Loss State for View $v$: $B^{leaf}_v = \max_{\ell \in R_v} B_\ell$, where $R_v$ is the set of leaves for view $v$ and $B_\ell$ is the peak state local to leaf $\ell$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bounded_execution_rasterization(gaussians, camera, L_rast, min_leaf_size=16):
    # 1. Leaf Partitioning (Pre-computation)
    # Count Gaussian-tile intersections and estimate allocations without materializing lists [S1, unofficial]
    # Split regions exceeding L_rast along tile boundaries down to min_leaf_size [S1, unofficial]
    # Cache CPU tree of leaf boundaries per camera [S1, unofficial]
    leaf_tree = build_leaf_tree(gaussians, camera, L_rast, min_leaf_size) # [G] Constructs tree from intersection counts and buffer layout estimates

    # Shared projected-gradient buffer for the view [S1, unofficial]
    shared_gradients = allocate_shared_gradient_buffer() # [G] Initializes zero buffer matching Gaussian attribute dimensions

    # 2. Sequential Leaf Processing
    for leaf in leaf_tree:
        # Generate intersections for Gaussians affecting leaf bounding box [S1, unofficial]
        intersections = [g for g in gaussians if intersects_bbox(g, leaf.bbox)] # [G] Standard AABB overlap check

        # Sort intersections (e.g., by depth or opacity) [S1, unofficial]
        sorted_intersections = sort_intersections(intersections) # [G] Standard depth/opacity sort

        # Composite pixels for the leaf [S1, unofficial]
        leaf_pixels = composite_pixels(sorted_intersections, leaf.bbox, camera) # [G] Alpha compositing loop over leaf pixels

        # Compute local loss and backward contributions [S1, unofficial]
        local_loss = compute_loss(leaf_pixels, leaf.target) # [G] L1/SSIM computation
        local_gradients = compute_backward(local_loss, leaf_pixels, sorted_intersections) # [G] Backprop through compositing

        # Weight for L1 loss preservation: w_l = P_l / P_v [S1, unofficial]
        P_leaf = leaf.pixel_count
        P_view = camera.image_width * camera.image_height
        w_leaf = P_leaf / P_view
        # Apply weight to L1 component if applicable [S1, unofficial]
        # Note: SSIM uses independent leaf windows, boundary treatment differs from full-image SSIM [S1, unofficial]

        # Accumulate gradients to shared buffer [S1, unofficial]
        accumulate_gradients(shared_gradients, local_gradients) # [G] Element-wise addition to shared buffer

        # Release local state for leaf [S1, unofficial]
        release_local_state(intersections, sorted_intersections, leaf_pixels, local_loss, local_gradients) # [G] Frees per-leaf memory

    # 3. Optimizer Update
    # Perform projection backward pass using accumulated projected gradients [S1, unofficial]
    projection_gradients = compute_projection_backward(shared_gradients) # [G] Backprop through camera projection matrices

    # Execute one optimizer update using accumulated gradients [S1, unofficial]
    optimizer.step(projection_gradients) # [G] Standard parameter update (e.g., Adam)

    # Release shared buffer [S1, unofficial]
    release_shared_buffer(shared_gradients) # [G] Frees shared memory

    return rendered_image # [G] Final composited image

# Helper definitions [G]
def build_leaf_tree(gaussians, camera, L_rast, min_leaf_size):
    # Count intersections, estimate memory, split along tile boundaries, cache tree
    pass
def allocate_shared_gradient_buffer(): pass
def intersects_bbox(g, bbox): return True # [G] Standard check
def sort_intersections(intersections): return sorted(intersections) # [G] Standard sort
def composite_pixels(intersections, bbox, camera): return [] # [G] Alpha compositing
def compute_loss(pixels, target): return 0.0 # [G] L1/SSIM
def compute_backward(loss, pixels, intersections): return {} # [G] Backprop
def accumulate_gradients(shared, local): pass # [G] Add
def release_local_state(*args): pass # [G] Free
def compute_projection_backward(shared): return {} # [G] Backprop projection
def release_shared_buffer(buf): pass # [G] Free
```

## Subtopics

### Auto Leaf
A load-subdivided 384 MiB leaf structure that manages rasterization memory to expose subsequent memory peaks [S1, unofficial]. It is added to the pipeline after stage separation [S1, unofficial]. In the Bicycle 15K model, this variant reduces the mean working set to 5.05 GiB [S1, unofficial].

## Operating characteristics
*   **Memory Complexity:** Significantly reduces peak memory usage [S1, unofficial]. By processing leaves sequentially and releasing state, the peak rasterization/loss state is bounded by the largest leaf's requirement ($B^{leaf}_v = \max_{\ell \in R_v} B_\ell$) [S1, unofficial].
*   **Measured Performance:** In ablation studies on 5K outdoor scenes, the complete BoundedGS configuration (with 384 MiB Auto Leaf and compact gradients) reduced the mean working set from 9.98 GiB (Original) to 1.66 GiB, a reduction of 83.3% [S1, unofficial]. Time decreased from 12.19s to 10.46s (14.2% reduction) [S1, unofficial].
*   **Scaling:** At higher resolutions, a fixed budget distributes added pixels and intersections among more sequential leaves, maintaining bounded principal raster allocations [S1, unofficial].
*   **Strengths:** Enables high-resolution training by preventing memory overflow [S1, unofficial]. Separates rasterization and projection peaks, allowing for better memory management [S1, unofficial].
*   **Limitations:** SSIM boundary treatment differs from full-image SSIM due to independent leaf windows, though final quality is evaluated on complete images [S1, unofficial]. Requires pre-computation of leaf trees, which may add overhead if Gaussians change frequently (though only layout is cached) [S1, unofficial].
*   **When to Use:** When training 3D Gaussian Splatting models at high resolutions where memory is a bottleneck [S1, unofficial].
*   **When Not to Use:** When memory is not a constraint and the overhead of leaf management is undesirable, or when real-time inference with minimal latency is required (though this method is primarily for training) [S1, unofficial].

## Background
BoundedGS was introduced in the paper "BoundedGS: Memory-Efficient High-Resolution Training for 3D Gaussian Splatting" [S1, unofficial]. It addresses the limitations of original rasterization methods where rasterization, projection, and parameter gradients coexist, leading to high memory peaks (e.g., 9.98 GiB) [S1, unofficial]. The method builds on the concept of tiled rasterization but introduces leaf-based partitioning and stage separation to bound memory usage [S1, unofficial].

## Sources
[S1] BoundedGS: Memory-Efficient High-Resolution Training for 3D Gaussian Splatting, https://arxiv.org/abs/2610.34233v1, fetched 2026-10-26 (unofficial)
