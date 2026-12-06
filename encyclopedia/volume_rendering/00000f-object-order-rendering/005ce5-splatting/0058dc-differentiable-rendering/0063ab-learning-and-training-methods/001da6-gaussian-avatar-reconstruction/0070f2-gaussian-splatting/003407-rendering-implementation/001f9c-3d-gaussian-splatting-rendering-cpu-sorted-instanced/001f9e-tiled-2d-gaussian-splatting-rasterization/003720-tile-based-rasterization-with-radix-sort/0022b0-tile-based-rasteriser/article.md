# Tile-based Rasteriser

Also called: Tile-based Rasterizer

## Overview
The tile-based rasteriser is the core rendering component of 3D Gaussian Splatting that sorts projected Gaussian splats once per frame to serve both forward rendering and backpropagation [S1, unofficial]. It divides the image into 16×16-pixel tiles, assigns each splat to overlapping tiles, and uses a single global GPU radix sort to resolve depth ordering within each tile in parallel [S2][S3, unofficial][S4, unofficial]. This approach eliminates sequential primitive processing steps, producing more compact per-tile lists and enabling real-time performance by sharing one sort for both rendering and training [S1, unofficial][S3, unofficial].

## How it works
**Inputs:**
- $N$ 3D Gaussians defined by mean $\mu_i$, covariance $\Sigma_i$, color $c_i$, and opacity $\alpha_i$ in world space [S1, unofficial][S2].
- Camera view configuration (projection matrix, intrinsics) [G].
- Image dimensions $W \times H$ [G].

**Outputs:**
- Final color image buffer [G].
- Gradients for training (position, shape, opacity, color) [S1, unofficial].

**Data Structures:**
1. **Splat List:** An array of structures, one per (Gaussian, tile) pair [S1, unofficial][S2]. Each element contains:
   - `tile_id`: 1D tile index ($y \times W_{tile} + x$) [S2].
   - `depth`: Camera-space depth $Z_c$ (cast to 32-bit unsigned integer) [S2].
   - `gaussian_id`: Index of the original Gaussian [G].
   - `projected_params`: 2D mean $(x, y)$, projected covariance $\Sigma'$, color $c$, opacity $\alpha$ [S2].
2. **Sort Keys:** An array of 64-bit integers, one per splat instance [S2].
   - Layout: $\text{key} = (\text{tile\_id} \ll 32) \mid (\text{uint32\_t})Z_c$ [S2][S3, unofficial].
   - The high 32 bits encode the tile ID; the low 32 bits encode the depth $Z_c$ [S2].
   - The cast to `uint32_t` preserves monotonicity of depth for sorting [S2].
3. **Tile Ranges:** An array of start and end indices into the sorted splat list for each tile, computed by comparing higher 32 bits of adjacent keys [S2][S3, unofficial].

**Parameters:**
- Tile size: 16×16 pixels [S2][S3, unofficial][S4, unofficial].
- Key size: 64 bits [S2][S3, unofficial].
- Alpha threshold for skipping: $\alpha < 1/255$ [S2].
- Max accumulated opacity: 0.9999 [S2].
- Alpha clamp: 0.99 [S2].

**Steps:**

1. **Projection and Assignment:**
   Project each 3D Gaussian to 2D screen space using EWA projection [S1, unofficial]. For each Gaussian, determine which 16×16 tiles its projected 2D ellipse overlaps [S1, unofficial]. If a splat overlaps multiple tiles, instantiate it in the splat list for each relevant tile, creating one work item per (Gaussian, tile) pair [S1, unofficial][S2][S3, unofficial][S4, unofficial].

2. **Key Generation:**
   For each splat instance, construct a 64-bit sort key:
   $$ \text{key} = (\text{tile\_id} \ll 32) \mid (\text{uint32\_t})Z_c $$
   where `tile_id` is the 1D tile index and $Z_c$ is the camera-space depth [S2][S3, unofficial][S4, unofficial].

3. **Global Radix Sort:**
   Perform a single GPU radix sort over all splat instances using the 64-bit keys [S1, unofficial][S2][S3, unofficial][S4, unofficial]. This simultaneously bins splats by tile ID (ensuring contiguity) and sorts them by depth within each tile [S4, unofficial]. The result is a sorted array where splats belonging to the same tile are contiguous and ordered front-to-back [S1, unofficial][S4, unofficial].

4. **Tile Range Identification:**
   Identify the start and end indices in the sorted array for each tile [S2][S3, unofficial]. This is done in parallel by launching one thread per 64-bit element to compare its higher 32 bits with its two neighbors [S2][S3, unofficial].

5. **Forward Rendering (Compositing):**
   For each tile, launch one GPU thread block [S1, unofficial]. The block walks the sorted list of splats for that tile and applies front-to-back alpha compositing for each pixel in the tile [S1, unofficial][S4, unofficial].
   - For each pixel $\mathbf{x}$ in the tile, iterate through the sorted splats [S4, unofficial].
   - Compute per-pixel alpha $\alpha_i(\mathbf{x})$ for the current splat [S4, unofficial].
   - Update accumulated opacity $T$ and color $C$:
     $$ C = C + \alpha_i(\mathbf{x}) \cdot c_i \cdot T $$
     $$ T = T \cdot (1 - \alpha_i(\mathbf{x})) $$
   - Stop early when $T < \epsilon$ or accumulated opacity exceeds 0.9999 [S2][S4, unofficial].
   - Clamp alpha with 0.99 from above [S2].
   - Skip blending updates with $\alpha < 1/255$ [S2].

6. **Backward Pass:**
   Reuse the same sorted lists from the forward pass to compute gradients [S1, unofficial]. Gradients flow to position, shape, opacity, and color of every Gaussian without additional sorting [S1, unofficial].
   - Reconstruct intermediate opacity values needed for gradient computation by dividing accumulated opacity by Gaussian opacity $\alpha$ [S2].
   - Handle numerical instability by skipping blending updates with $\alpha < 1/255$ and clamping $\alpha$ with 0.99 [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tile_based_rasterizer(gaussians, camera, image_width, image_height):
    TILE_SIZE = 16
    GRID_WIDTH = (image_width + TILE_SIZE - 1) // TILE_SIZE
    GRID_HEIGHT = (image_height + TILE_SIZE - 1) // TILE_SIZE
    ALPHA_SKIP = 1.0 / 255.0
    ALPHA_CLAMP = 0.99
    OPAQUE_THRESH = 0.9999

    def project_gaussian_2d(g, cam):
        # EWA projection to screen space [S1, unofficial]
        # Returns: x, y, sigma_prime (2x2 list), z_c, color (3-tuple), opacity
        pass # Standard graphics projection step [G]

    def inverse_2x2(M):
        # Standard 2x2 matrix inverse [G]
        det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
        return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]

    def compute_pixel_alpha(px, py, mx, my, sigma_prime, base_alpha):
        # 2D Gaussian alpha at pixel [G]
        dx, dy = px - mx, py - my
        inv_s = inverse_2x2(sigma_prime)
        exponent = -0.5 * (dx*(inv_s[0][0]*dx + inv_s[0][1]*dy) + dy*(inv_s[1][0]*dx + inv_s[1][1]*dy))
        return base_alpha * max(0.0, min(1.0, math.exp(exponent)))

    def radix_sort(keys):
        # GPU-optimized radix sort for 64-bit integers [S2]
        return sorted(range(len(keys)), key=lambda i: keys[i]) # Placeholder for radix sort [G]

    splat_instances = []
    for i, g in enumerate(gaussians):
        x, y, sigma_prime, z_c, color, opacity = project_gaussian_2d(g, camera)
        radius_x = 2.0 * math.sqrt(sigma_prime[0][0])
        radius_y = 2.0 * math.sqrt(sigma_prime[1][1])
        tx_start = max(0, int((x - radius_x) // TILE_SIZE))
        tx_end = min(GRID_WIDTH - 1, int((x + radius_x) // TILE_SIZE))
        ty_start = max(0, int((y - radius_y) // TILE_SIZE))
        ty_end = min(GRID_HEIGHT - 1, int((y + radius_y) // TILE_SIZE))
        for ty in range(ty_start, ty_end + 1):
            for tx in range(tx_start, tx_end + 1):
                tile_id = ty * GRID_WIDTH + tx
                splat_instances.append({
                    'gaussian_id': i, 'tile_id': tile_id, 'depth': z_c,
                    'x': x, 'y': y, 'sigma_prime': sigma_prime,
                    'color': color, 'opacity': opacity
                })

    keys = [(inst['tile_id'] << 32) | (inst['depth'] & 0xFFFFFFFF) for inst in splat_instances]
    sorted_idx = radix_sort(keys)
    sorted_inst = [splat_instances[i] for i in sorted_idx]
    sorted_keys = [keys[i] for i in sorted_idx]

    # Tile Range Identification: compare higher 32 bits of adjacent keys [S2][S3, unofficial]
    tile_ranges = {}
    for ty in range(GRID_HEIGHT):
        for tx in range(GRID_WIDTH):
            tile_id = ty * GRID_WIDTH + tx
            start, end = None, None
            for idx in range(len(sorted_inst)):
                if (sorted_keys[idx] >> 32) == tile_id:
                    if start is None: start = idx
                    end = idx + 1
            if start is not None:
                tile_ranges[tile_id] = (start, end)

    image = [[0.0, 0.0, 0.0] for _ in range(image_height * image_width)]

    for tile_id, (start_idx, end_idx) in tile_ranges.items():
        ty, tx = divmod(tile_id, GRID_WIDTH)
        tile_splats = sorted_inst[start_idx:end_idx]
        for py in range(TILE_SIZE):
            for px in range(TILE_SIZE):
                pixel_x, pixel_y = tx * TILE_SIZE + px, ty * TILE_SIZE + py
                if pixel_x >= image_width or pixel_y >= image_height: continue
                acc_color = [0.0, 0.0, 0.0]
                acc_opacity = 0.0
                T = 1.0
                for inst in tile_splats:
                    alpha = compute_pixel_alpha(pixel_x, pixel_y, inst['x'], inst['y'], inst['sigma_prime'], inst['opacity'])
                    if alpha < ALPHA_SKIP: continue
                    alpha = min(alpha, ALPHA_CLAMP)
                    if acc_opacity >= OPAQUE_THRESH: break
                    acc_color[0] += alpha * inst['color'][0] * T
                    acc_color[1] += alpha * inst['color'][1] * T
                    acc_color[2] += alpha * inst['color'][2] * T
                    acc_opacity += alpha * T
                    T *= (1.0 - alpha)
                image[pixel_y * image_width + pixel_x] = acc_color
    return image, sorted_inst, sorted_keys
```

## Subtopics

### Opacity-Thresholded Tile Intersection Filtering
- **What it is:** A filtering technique that excludes splats from tile processing if their projected opacity is below a threshold.
- **Difference:** Reduces the number of splats processed per tile by ignoring negligible contributions.
- **When to choose:** When performance is critical and some visual quality loss is acceptable.
- **Link:** [Opacity-Thresholded Tile Intersection Filtering](2109-opacity-thresholded-tile-intersection-filtering.md)

### Tile-Based Culling
- **What it is:** A culling technique that removes splats that do not overlap with any tile.
- **Difference:** Reduces the number of splats assigned to tiles, decreasing memory and computation.
- **When to choose:** When many splats are outside the view frustum or very small.
- **Link:** [Tile-Based Culling](2819-tile-based-culling.md)

### Gaussian Rasterization Key Generation
- **What it is:** The process of generating 64-bit sort keys for splat instances.
- **Difference:** Focuses on the key packing strategy (tile ID and depth).
- **When to choose:** When implementing the sorting step.
- **Link:** [Gaussian Rasterization Key Generation](5133-gaussian-rasterization-key-generation.md)

### Tile Range Identification
- **What it is:** The process of finding the start and end indices of splats for each tile in the sorted array.
- **Difference:** Enables efficient per-tile processing by avoiding linear scans.
- **When to choose:** After sorting to access tile-specific splats.
- **Link:** [Tile Range Identification](5135-tile-range-identification.md)

### FlashGS
- **What it is:** An optimized version of 3D Gaussian Splatting with faster rendering.
- **Difference:** Uses additional optimizations beyond tile-based rasterization.
- **When to choose:** When maximum performance is required.
- **Link:** [FlashGS](7331-flashgs.md)

### Tile-based Depth Sorting
- **What it is:** Sorting splats by depth within each tile.
- **Difference:** General concept of depth sorting within tiles.
- **When to choose:** When implementing depth-ordered compositing.
- **Link:** [Tile-based Depth Sorting](8038-tile-based-depth-sorting.md)

### CUDA Voxelizer Pipeline
- **What it is:** A pipeline for voxelizing 3D Gaussians.
- **Difference:** Uses voxelization instead of splatting.
- **When to choose:** When voxel-based rendering is preferred.
- **Link:** [CUDA Voxelizer Pipeline](19191-cuda-voxelizer-pipeline.md)

## Operating characteristics
- **Time Complexity:** One $O(n)$ radix sort over all (splat, tile) pairs replaces thousands of per-tile sorts [S4, unofficial]. Sorting is shared by both rendering and training [S1, unofficial].
- **Memory Complexity:** Moderate increase in Gaussians to process due to duplication across tiles, amortized by simpler control flow and high parallelism [S2].
- **Measured Performance:** On the Mip-NeRF360 benchmark, the method reaches 27.21 dB PSNR and 0.214 LPIPS at 134 fps, surpassing previous quality leaders in perceptual similarity while trailing marginally in PSNR and rendering roughly three orders of magnitude faster [S1, unofficial].
- **Scaling:** Scales well with resolution due to tile-based processing and parallel radix sort [S2][S4, unofficial].
- **Strengths:** Real-time performance, shared sort for rendering and training, eliminates sequential primitive processing [S1, S3, unofficial].
- **Limitations:** Numerical instability during backward pass when reconstructing intermediate opacity values [S2].
- **When to use:** Real-time rendering and training of 3D Gaussian Splatting [S1, unofficial].
- **When not:** When per-pixel sorting is feasible (e.g., very few splats) or when voxelization is preferred [G].

## Background
The tile-based rasteriser was introduced in the 3D Gaussian Splatting paper by Kerbl et al. [S2][S3, unofficial]. It was designed to address the bottleneck of sorting millions of splats per pixel, which is too slow for real-time performance [S1, unofficial]. The method leverages GPU radix sort for parallel sorting and tile-based processing to reduce redundant computations [S4, unofficial]. It has become a standard component in 3D Gaussian Splatting implementations, enabling real-time novel-view synthesis [S1, unofficial].

## Sources
[S1] An Architectural Review of the 3D Gaussian Splatting Rendering Pipeline, https://doi.org/10.5281/zenodo.21739653, fetched 2026-10-26 (unofficial)
[S2] 3D Gaussian Splatting for Real-Time Radiance Field Rendering, https://arxiv.org/abs/2308.04079, fetched 2026-10-26
[S3] 3D Gaussian Splatting for Real-Time Radiance Field Rendering [pdf], https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf, fetched 2026-10-26 (unofficial)
[S4] 3DGS-101/textbook/05-alpha-compositing.md at main - GitHub, https://github.com/Chamud/3DGS-101/blob/main/textbook/05-alpha-compositing.md, fetched 2026-10-28 (unofficial)
