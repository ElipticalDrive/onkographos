# MultiFAB Convexification and Parallel Volume Rendering


## Overview
A parallel volume rendering strategy for Adaptive Mesh Refinement (AMR) meshes where MultiFABs are processed independently by a GPU renderer (Viskores) and results are combined via MPI reduction [S1, unofficial]. It differs from standard brick renderers by explicitly handling topological dependencies and non-convexities inherent in AMR grids through a convexification preprocessing step, ensuring correct alpha blending for color and emissivity cases [S1, unofficial].

## How it works
**Inputs:**
- A MultiFAB dataset representing an AMR mesh, consisting of a hierarchy of boxes (grids) at various refinement levels [S1, unofficial].
- Optical properties: absorption coefficient, emission coefficient, and/or color/opacity data associated with the cells [G].
- Camera parameters: viewing direction and projection type (assumed orthogonal for tie-breaking logic) [G].

**Outputs:**
- A final composite image (e.g., PNG) representing the volume rendering [S1, unofficial].

**Data Structures:**
- **MultiFAB:** A collection of `Box` objects. Each `Box` defines a contiguous chunk of 3D grid data [G].
- **Image Buffer:** A 2D array of pixels, typically RGBA, initialized to zero for accumulation [G].

**Algorithm Steps:**

1.  **Convexify the MultiFABs:**
    The raw AMR boxes may overlap or be non-convex due to the hierarchy [G]. To enable independent processing and correct merging:
    -   **Remove Covered Parts:** For any box, identify regions covered by coarser parent cells and exclude them from the current box's data [S1, unofficial].
    -   **Split Disconnected Pieces:** If removing covered parts leaves a box topologically disconnected, split it into multiple separate boxes [S1, unofficial].
    -   **Break Dependency Loops:** In 3D AMR meshes, dependency loops can form where each grid depends on another. Break these loops by splitting grids into smaller pieces using cutting planes perpendicular to the z-axis, reducing the layout to 2D layers where no loops are possible [S1, unofficial].
    -   **Split Size-Mismatched Boxes:** If boxes of different sizes prevent a valid topological ordering, split the problematic boxes along any Cartesian axis, most efficiently along the axis most nearly orthogonal to the viewing plane [S1, unofficial]. For BoxLib grids, the z-axis is preferred because it leaves two contiguous chunks of data, which is more efficient for underlying numerical routines [S1, unofficial].

2.  **Render Each FAB Independently:**
    -   Call the GPU volume renderer (Viskores) separately for each resulting FAB [S1, unofficial].
    -   Each renderer produces a partial image containing the accumulated color and opacity for the rays passing through that FAB's boxes [G].

3.  **Merge Partial Images (Local):**
    -   **Attenuation Only:** If the volume only has absorption (no color/emissivity), simply add the images from all local FABs together [S1, unofficial].
    -   **Color/Emissivity:** If color or emissivity is present, simple addition is insufficient. The boxes must be topologically sorted and merged in back-to-front order using alpha blending [S1, unofficial].
        -   Use a binary tree merge structure since the merge operator is associative [S1, unofficial].
        -   **Topological Sort:** Sort boxes based on their depth relative to the viewer [S1, unofficial].
        -   **Tie-Breaking:** For geometrically degenerate cases where boxes are at the same depth, sort by maximum distance from the viewer (assuming orthogonal projection) [S1, unofficial]. Boxes with the same maximum distance are tied; one is picked arbitrarily to go first [S1, unofficial]. For tied boxes A and C, the order can be either $(A \text{ merge } C) \text{ merge } B$ or $(C \text{ merge } A) \text{ merge } B$ [S1, unofficial].

4.  **MPI Reduction:**
    -   Perform an MPI reduction operation to sum all images from all MPI ranks [S1, unofficial].

5.  **Output:**
    -   Write the final composite image (e.g., PNG file) from rank 0 [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_fab_convexify_render(multifab, camera, mpi_comm, rank, has_color_or_emissivity):
    # Step 1: Convexify MultiFABs
    # Remove covered parts, split disconnected pieces, break dependency loops (z-axis),
    # split size-mismatched boxes (axis most orthogonal to view).
    convexified_fabs = [] # [G] Standard AMR box decomposition not detailed in sources

    # Step 2: Render each FAB independently
    local_images = []
    for fab in convexified_fabs:
        img = ray_march_fab(fab, camera) # [G] GPU volume rendering call
        local_images.append((fab, img))

    # Step 3: Merge partial images locally
    if has_color_or_emissivity:
        # Topological sort with tie-breaking
        sorted_fabs = sorted(local_images, key=lambda x: -x[0].max_distance_from(camera))
        merged_image = merge_binary_tree(sorted_fabs)
    else:
        # Attenuation only: simple addition
        merged_image = sum_images([img for _, img in local_images])

    # Step 4: MPI reduction
    global_image = mpi_comm.allreduce(merged_image, op=mpi_comm.SUM) # [G] Standard MPI reduction

    # Step 5: Output
    if rank == 0:
        write_png(global_image, "output.png") # [G] Standard image encoding

    return global_image

def ray_march_fab(fab, camera):
    width, height = camera.resolution
    img = [[0.0, 0.0, 0.0, 0.0] for _ in range(width * height)] # [G] Initialize to zero
    dt = camera.step_size
    for y in range(height):
        for x in range(width):
            o, d = camera.ray_origin(x, y), camera.ray_direction(x, y)
            d_norm = d / length(d)
            t_min, t_max = box_intersection(fab.bbox, o, d_norm)
            if t_max < t_min: continue
            # Fix boundary/sign cases: swap t_min/t_max if direction component is negative
            if d_norm.x < 0: t_min, t_max = t_max, t_min
            if d_norm.y < 0: t_min, t_max = t_max, t_min
            if d_norm.z < 0: t_min, t_max = t_max, t_min
            t_min = max(t_min, 0.0)
            t_max = min(t_max, fab.max_extent)
            if t_max <= t_min: continue
            num_steps = int((t_max - t_min) / dt) + 1
            alpha_dst, color_dst = 0.0, [0.0, 0.0, 0.0]
            for i in range(num_steps):
                t = t_min + i * dt
                alpha_src, color_src = sample_volume(fab, o + d_norm * t)
                # Back-to-front compositing
                alpha_dst = alpha_src + alpha_dst * (1.0 - alpha_src)
                if alpha_dst > 0.0:
                    color_dst = [(color_src[j] * alpha_src + color_dst[j] * alpha_dst * (1.0 - alpha_src)) / alpha_dst for j in range(3)]
                if alpha_dst >= 1.0: break
            img[y * width + x] = color_dst + [alpha_dst]
    return img

def merge_binary_tree(sorted_fabs):
    if len(sorted_fabs) == 1:
        return sorted_fabs[0].image
    mid = len(sorted_fabs) // 2
    left = merge_binary_tree(sorted_fabs[:mid])
    right = merge_binary_tree(sorted_fabs[mid:])
    return alpha_blend(left, right)

def alpha_blend(back, front):
    b = back.image; f = front.image
    res = []
    for i in range(len(b)):
        ba, ca = b[i][3], b[i][:3]
        fa, cf = f[i][3], f[i][:3]
        out_a = fa + ba * (1.0 - fa)
        if out_a > 0.0:
            out_c = [(cf[j] * fa + ca[j] * ba * (1.0 - fa)) / out_a for j in range(3)]
        else:
            out_c = cf
        res.append(out_c + [out_a])
    return res

def sum_images(images):
    if not images: return zero_image()
    res = zero_image()
    for img in images:
        for i in range(len(res)):
            res[i][0] += img[i][0]
            res[i][1] += img[i][1]
            res[i][2] += img[i][2]
            res[i][3] += img[i][3]
    return res

def zero_image():
    return [[0.0, 0.0, 0.0, 0.0]] # [G] Size determined by camera resolution at runtime

def write_png(image, filename):
    with open(filename, 'wb') as f:
        for pixel in image:
            f.write(bytes([int(c * 255) for c in pixel[:3]])) # [G] Simplified raw pixel write
```

## Operating characteristics
-   **Time and Memory Complexity:** Not given in the sources.
-   **Measured Performance:** Not given in the sources.
-   **Scaling:** Not given in the sources.
-   **Strengths:** Handles complex AMR topologies correctly, including dependency loops and non-convex shapes [S1, unofficial]. Efficient for large-scale parallel rendering using MPI and GPUs [S1, unofficial].
-   **Limitations:** The convexification step adds CPU overhead. Splitting boxes may increase the number of boxes. Dependency loop breaking requires cutting planes [S1, unofficial].
-   **When to Use:** Suitable for AMR meshes where topological correctness is crucial, especially for color and emissivity rendering [S1, unofficial].
-   **When Not to Use:** For octree meshes, which do not have the dependency loop problem [S1, unofficial]. If a physically-accurate solution is not required, alternative tie-breaking or pixel-independent merging might be considered, though this increases MPI communication [S1, unofficial].

## Background
This method was proposed in the context of the Quokka astro codebase for outputting volume renderings of AMR data [S1, unofficial]. It builds on the Parallel Brick Renderer concept but adapts it for the specific challenges of AMR grids, such as dependency loops and non-convexity. The approach leverages the Viskores GPU renderer and MPI for parallelism. The idea of breaking dependency loops by cutting along the z-axis to reduce to 2D layers is a key insight for handling 3D AMR meshes [S1, unofficial].

## Sources
[S1] output volume renderings, https://github.com/quokka-astro/quokka/issues/1078, fetched 2026-10-28 (unofficial)
