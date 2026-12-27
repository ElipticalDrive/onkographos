# Brick Classification and Empty Space Skipping

Also called: Brick-based Empty Space Skipping, Empty space leaping, Shared Array Brick Classification

## Overview
Brick Classification and Empty Space Skipping is an acceleration technique that categorizes volume bricks into three states—skipped (empty), early-terminated (saturated), or sampled—to bypass unnecessary computation for transparent or fully opaque regions [S2]. It distinguishes itself from sibling methods by maintaining a shared, per-brick classification table on both host and GPU memory, enabling ray-guided feedback where the renderer directly updates brick states during traversal [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dataset partitioned into bricks; current transfer function; ray-caster traversal state [S1, S2].
*   **Output:** Classification metadata array; optimized ray traversal that skips or terminates early [S2].

**Data Structures:**
The core data structure is a classification array shared between host and GPU memory [S2].
*   **Layout:** An array of 32-bit integers, one per brick in the dataset [S2].
*   **Values:** Each integer encodes the brick's state: 1 for Skipped (empty), 2 for Early Termination (saturated), and 0 for Sampled [S2].

**Algorithm Steps:**
1.  **Initialization:** Determine which bricks are completely empty based on data validity or zero opacity mapping [S1, S2].
2.  **Classification:** Classify each brick into one of the three categories based on the transfer function and data content [S2].
3.  **Storage:** Store the classification state in the shared 32-bit integer array [S2].
4.  **Ray Casting:** For each ray, check the classification state of the current brick [S2]. If the state is Skipped, leap over the brick's spatial extent without sampling [S2]. If the state is Early Termination, terminate the ray immediately [S2]. If the state is Sampled, perform dense volume integration within the brick [S2].
5.  **Feedback:** The ray-caster writes accurate usage information back to the classification table, updating states for subsequent frames [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Shared array: brick_states[brick_id] : int32
# Values: 0=Sampled, 1=Skipped, 2=EarlyTermination

def classify_bricks(volume_data, transfer_function):
    num_bricks = volume_data.num_bricks
    states = [0] * num_bricks
    for i in range(num_bricks):
        brick = volume_data.get_brick(i)
        if is_empty(brick, transfer_function):
            states[i] = 1
        elif is_saturated(brick, transfer_function):
            states[i] = 2
        else:
            states[i] = 0
    return states

def is_empty(brick, transfer_function):
    # Returns True if brick has no valid data or all voxels map to zero opacity [S1, S2]
    if brick.is_missing:
        return True
    for v in brick.voxels:
        if transfer_function(v) > 0.0:
            return False
    return True

def is_saturated(brick, transfer_function):
    # Returns True if the brick causes ray saturation (early termination) [S2]
    alpha = 0.0
    for v in brick.voxels:
        a = transfer_function(v)
        alpha += (1.0 - alpha) * a
        if alpha >= 1.0:
            return True
    return False

def render_ray(ray_origin, ray_direction, brick_states, volume_data, brick_size, grid_dims):
    opacity = 0.0
    color = (0.0, 0.0, 0.0)
    # Robust 3D DDA initialization to avoid division by zero on zero direction components
    inv_dir = (1.0 / ray_direction[0] if ray_direction[0] != 0.0 else 0.0,
               1.0 / ray_direction[1] if ray_direction[1] != 0.0 else 0.0,
               1.0 / ray_direction[2] if ray_direction[2] != 0.0 else 0.0)
    step = (1 if ray_direction[0] > 0 else -1,
            1 if ray_direction[1] > 0 else -1,
            1 if ray_direction[2] > 0 else -1)
    # Initial brick coordinates
    brick_x = int(ray_origin[0] / brick_size)
    brick_y = int(ray_origin[1] / brick_size)
    brick_z = int(ray_origin[2] / brick_size)
    # Distance to next brick boundary
    t_max_x = (brick_x * brick_size + (brick_size if step[0] > 0 else 0) - ray_origin[0]) * inv_dir[0] if inv_dir[0] != 0 else float('inf')
    t_max_y = (brick_y * brick_size + (brick_size if step[1] > 0 else 0) - ray_origin[1]) * inv_dir[1] if inv_dir[1] != 0 else float('inf')
    t_max_z = (brick_z * brick_size + (brick_size if step[2] > 0 else 0) - ray_origin[2]) * inv_dir[2] if inv_dir[2] != 0 else float('inf')
    t_delta_x = brick_size * inv_dir[0] if inv_dir[0] != 0 else float('inf')
    t_delta_y = brick_size * inv_dir[1] if inv_dir[1] != 0 else float('inf')
    t_delta_z = brick_size * inv_dir[2] if inv_dir[2] != 0 else float('inf')

    while True:
        # Check brick bounds
        if brick_x < 0 or brick_x >= grid_dims[0] or brick_y < 0 or brick_y >= grid_dims[1] or brick_z < 0 or brick_z >= grid_dims[2]:
            break
        brick_id = brick_z * grid_dims[0] * grid_dims[1] + brick_y * grid_dims[0] + brick_x
        state = brick_states[brick_id]
        if state == 1:
            # Skip empty brick
            pass
        elif state == 2:
            # Early termination
            break
        else:
            # Sample densely
            for sample in ray.samples_in_brick(ray_origin, ray_direction, brick_x, brick_y, brick_z, brick_size):
                c, a = volume_data.sample_voxel(sample)
                color = tuple(color[i] + (1.0 - opacity) * c[i] * a for i in range(3))
                opacity += (1.0 - opacity) * a
                if opacity >= 1.0:
                    break
            if opacity >= 1.0:
                break
        # Advance to next brick
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                brick_x += step[0]
                t_max_x += t_delta_x
            else:
                brick_z += step[2]
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                brick_y += step[1]
                t_max_y += t_delta_y
            else:
                brick_z += step[2]
                t_max_z += t_delta_z
    return color
```

**Parameters:**
*   **Brick Size:** Not given in the sources.
*   **Update Frequency:** Continuous or per-frame, depending on transfer function changes [S2].

**Edge Cases and Pitfalls:**
*   **Transfer Function Changes:** Changing the transfer function invalidates existing metadata [S2]. Recomputing the classification for large datasets causes noticeable delays [S2].
*   **Concurrent Updates:** To maintain responsiveness, updates are offloaded to a background thread [S2]. Unprocessed bricks are treated as missing during the update period, causing the renderer to request and filter them via empty checks [S2].
*   **Precision:** The method relies on accurate determination of empty and saturated states, which depends on the transfer function's opacity mapping [S1, S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Measured performance is approximately 7.5 million bricks per second for metadata updates [S2].
*   **Memory Complexity:** $O(N)$ for the classification array, using 32 bits per brick [S2].
*   **Performance:** On a test platform (Dual Quad-Core Xeon 2.2 GHz, NVIDIA GeForce GTX 680, 24 GB RAM), the system processes approximately 7.5 million bricks per second for metadata updates [S2].
*   **Strengths:** Effective for large datasets where most bricks are either empty or saturated, significantly reducing computation [S2]. Ray-guided feedback ensures accuracy [S1].
*   **Limitations:** Transfer function changes require recomputation that induces noticeable delays [S2]. Background updates can lead to temporary performance drops or incorrect culling if not managed carefully [S2].
*   **When to Use:** Large-scale volume rendering with static or slowly changing transfer functions [S2].
*   **When Not to Use:** When transfer functions change frequently and low latency is critical, or when the dataset has a high proportion of non-saturated, non-empty bricks [S2].

## Background
*   **Origin:** The technique is part of the broader development of ray-guided volume rendering, which incorporates feedback loops between the ray-caster and culling mechanisms [S1].
*   **History:** It builds on earlier empty space skipping techniques that used BSP trees or octrees [S1, S2]. The specific brick-based classification with shared arrays was analyzed in the context of scalable GPU-based rendering [S2].
*   **Usage:** Used in large-scale volume visualization systems to achieve real-time performance on commodity hardware [S1, S2].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] An Analysis of Scalable GPU-Based Ray-Guided Volume Rendering, https://pmc.ncbi.nlm.nih.gov/articles/PMC4260263/, fetched 2026-10-26
