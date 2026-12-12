# Rasterization-based Splatting Pipeline

Also called: Point Splatting Rasterization, RASTERIZE

## Overview
The Rasterization-based Splatting Pipeline renders volumetric data by decomposing it into geometric primitives, transforming them to screen space, and rasterizing them as 2D footprints that are accumulated via alpha blending [S1]. It differs from ray-casting methods by compositing contributions along sheets (all pixels at once for a set of voxels) rather than along individual rays, leveraging GPU rasterization hardware for real-time performance .

## How it works
### Inputs and Outputs
- **Inputs**:
  - $C$: Camera model containing intrinsic and extrinsic parameters [S1].
  - $P$: Set of primitive positions in world space [S1].
  - $A$: Per-primitive attributes including opacity $\alpha$ and features [S1].
  - $F$: Feature data (e.g., color, spherical harmonics coefficients) associated with splats [S1].
- **Output**:
  - $I$: Rendered 2D image buffer [S1].

### Data Structures
- **Primitives**: Each primitive $k$ is defined by position $\mathbf{p}_k$, opacity $\alpha_k$, and feature vector $\mathbf{f}_k$ [S1].
- **Rasterized Attributes**: After projection, each primitive contributes to a 2D pixel footprint, producing:
  - $A'$: Rasterized attributes mapped to screen space [S1].
  - $K$: Pixel keys (screen coordinates or tile indices) identifying the target pixel for each splat contribution [S1].
  - $N$: Per-pixel splat counts, where $N[i]$ is the number of splats contributing to pixel $i$ [S1].
  - $L$: Exclusive prefix sum of $N$, where $L[i]$ gives the starting index in the sorted splat array for pixel $i$ [S1].

### Steps
1. **Project and Cull**: Transform primitive positions from world space to clip space using $C$, and discard primitives outside the view frustum [S1].
   $$ P' \leftarrow \text{PROJECTANDCULL}(P, C) $$
2. **Bilinear Splatting**: Rasterize the projected primitives onto the screen grid. For each primitive, compute its contribution to the surrounding 2×2 pixel neighborhood, recording screen-space attributes $A'$, pixel keys $K$, and per-pixel counts $N$ [S1].
   $$ A', K, N \leftarrow \text{BILINEARSPLATTING}(P', A) $$
3. **Exclusive Sum**: Compute the exclusive prefix sum of $N$ to determine the starting index in the sorted output array for each pixel's splats [S1].
   $$ L \leftarrow \text{EXCLUSIVESUM}(N) $$
4. **Radix Sort**: Sort the splats based on their keys $K$, using the exclusive sums $L$ as offsets to group splats by pixel and order them for compositing [S1].
   $$ \text{RADIXSORTPAIRS}(K, L) $$
5. **Blend Sorted Splats**: Iterate through the sorted splats. For each pixel, accumulate the color and opacity using front-to-back alpha blending [S1].
   $$ I \leftarrow \text{BLENDSORTEDSPLATS}(A', F, L, N) $$

### Formulas
- **Splat Footprint**: The contribution of a primitive to a screen point $(x,y)$ is determined by a reconstruction kernel $h$, typically a Gaussian [S1].
- **Alpha Blending**: For a pixel receiving multiple splats sorted front-to-back, the final color $C_{final}$ and opacity $\alpha_{final}$ are computed iteratively:
  $$ C_{final} \leftarrow C_{final} + C_{splat} \cdot \alpha_{splat} \cdot (1 - \alpha_{final}) $$
  $$ \alpha_{final} \leftarrow \alpha_{final} + \alpha_{splat} \cdot (1 - \alpha_{final}) $$
  where $C_{splat}$ and $\alpha_{splat}$ are the color and opacity of the current splat [G].

### Parameters
- **Kernel Width**: The reconstruction kernel $h$ is typically truncated at $2\sigma$ or $3\sigma$ to limit the footprint to a small pixel neighborhood [S1].
- **Sorting Algorithm**: Radix sort is preferred over comparison-based sorts due to its $O(N)$ complexity and GPU-friendly memory access patterns [S1].
- **Typical Values**: Screen resolution follows the display device; kernel width is usually 2–4 pixels for real-time rendering [G].

### Edge Cases and Pitfalls
- **Sorting Order**: Correct alpha blending requires splats to be sorted front-to-back relative to the camera; incorrect depth ordering causes transparency artifacts [S1].
- **Precision**: Floating-point precision in position and depth calculations affects culling and sorting accuracy, particularly for distant or small primitives [G].
- **Empty Pixels**: Pixels with no splats must be initialized to a background color or transparent value to prevent undefined memory reads [G].
- **Degenerate Input**: Primitives with zero size or zero opacity should be culled early to avoid division-by-zero or zero-weight blending overhead [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def RASTERIZE(C, P, A, F):
    # Step 1: Project and cull primitives
    P_prime = []
    for p, attr in zip(P, A):
        clip_pos = transform_to_clip_space(p, C)
        if is_inside_view_frustum(clip_pos):
            P_prime.append((p, attr))

    # Step 2: Bilinear splatting
    # Each primitive contributes to a 2x2 pixel neighborhood.
    A_prime = []
    K = []
    N = [0] * (width * height)
    for p, attr in P_prime:
        screen_pos = project_to_screen_space(p, C)
        for dy in range(2):
            for dx in range(2):
                pixel = (int(screen_pos.x) + dx, int(screen_pos.y) + dy)
                if 0 <= pixel[0] < width and 0 <= pixel[1] < height:
                    key = pixel[1] * width + pixel[0]
                    A_prime.append(attr)
                    K.append(key)
                    N[key] += 1

    # Step 3: Exclusive sum
    L = [0] * len(N)
    current = 0
    for i in range(len(N)):
        L[i] = current
        current += N[i]

    # Step 4: Radix sort pairs (K, L)
    splat_data = list(zip(K, L, A_prime, F))
    splat_data.sort(key=lambda x: x[0])
    K, L, A_prime, F = zip(*splat_data)

    # Step 5: Blend sorted splats per pixel
    I = initialize_image_buffer()
    for i in range(len(N)):
        start = L[i]
        count = N[i]
        # Sort splats for this pixel front-to-back by depth [G]
        pixel_splats = A_prime[start:start+count]
        pixel_splats.sort(key=lambda x: x.depth)
        for attr in pixel_splats:
            I = accumulate_alpha_blend(I, attr.color, attr.opacity)
    return I
```

## Subtopics

### [Tile-based Gaussian Rasterizer](22316-tile-based-gaussian-rasterizer.md)
The tile-based Gaussian rasterizer is a GPU-accelerated rendering method for 3D Gaussian splats that pre-sorts primitives across the entire image to enable approximate alpha-blending for anisotropic splats. It distinguishes itself from previous per-pixel sorting approaches by eliminating hard limits on the number of blended primitives receiving gradient updates, thereby supporting arbitrary depth complexity without scene-specific hyperparameter tuning. Choose this variant when rendering scenes with high depth complexity and dense anisotropic splats where gradient propagation limits in per-pixel sorting would cause artifacts.

### 4D Voxel Cloud Rendering
Rendering a 4D volume by slicing it into multiple 3D cross-sections, rendering each slice to a texture, and then blending these textures together to form a 3D voxel cloud image [S2, unofficial].
- **Steps**: Render each 3D cross-section slice to a frame buffer (texture). Use Alpha Blending to overlay the textures of the slices. Render one layer, project it to the 2D canvas, and reuse the frame buffer texture for the next layer to save memory [S2, unofficial].
- **Formula**: Opacity can be adjusted per pixel based on the angle between the view direction and the slice normal, following exponential decay. Light passing through layers at a steep angle travels a longer distance and should be more attenuated (less transparent) [S2, unofficial].
- **Parameters**: Opacity can be assigned per object (e.g., ground/sky transparent, objects opaque) to improve visibility. Slicing direction is typically aligned with coordinate axes; arbitrary directions are possible but may incur high computational overhead [S2, unofficial].

### Surface Splatting
A renderer that takes point clouds, rasterizes them to fragments, computes splat weights based on a quadratic form $Q$ and a scaler, and composites the point colors into an image with an occupancy mask [S3, unofficial].
- **Steps**:
  1. Rasterize the input point clouds using the configured rasterizer to obtain fragments and filtered point clouds [S3, unofficial].
  2. Permute the weights tensor from shape $(N, H, W, C)$ to $(N, C, H, W)$ to align with the compositor's expected input format [S3, unofficial].
  3. Extract point colors from the filtered point clouds, permute from $(C, N)$ to $(N, C)$, and clamp values to $[0, 1]$ [S3, unofficial].
  4. Extract the fragment indices (idx), permute from $(N, H, W, C)$ to $(N, C, H, W)$, and convert to long integer type [S3, unofficial].
  5. Composite the image using either a custom compositor or the default weighted_sum function from pytorch3d, passing fragment indices, weights, and point colors [S3, unofficial].
  6. Permute the resulting image tensor from $(N, C, H, W)$ to $(N, H, W, C)$ and concatenate the occupancy mask (fragments.occupancy) as an additional channel [S3, unofficial].
- **Formula**: Weights are computed as $w = \exp(-0.5 \cdot Q) \cdot \text{scaler}$, where $Q$ is the quadratic form from fragments.qvalue and scaler is from fragments.scaler. The weights are then clamped to $[0, 2000]$ [S3, unofficial].

### Cross-view Coherent Attribute Reuse
A strategy to eliminate redundant computation by grouping neighboring viewpoints into clusters and reusing projected attributes (covariance, depth, color) computed at the cluster center for all views in the cluster [S4].
- **Steps**:
  1. Clustering: Uniformly partition viewpoints $V$ into $K$ disjoint clusters $\{V_0, ..., V_{K-1}\}$. Represent each cluster $V_k$ by its geometric center view $v'_k \in V_k$ [S4].
  2. Projection (Means): Compute 2D mean $\boldsymbol{\mu}_{i,j}^{2D}$ independently for every view $v_j$ to avoid geometric artifacts from tile assignment changes [S4].
  3. Key Generation: For each Gaussian, include tiles overlapping with at least one view in the cluster. Assign a single 64-bit key per Gaussian-tile-cluster pair [S4].
- **Formula**: Sorting Key: $\text{key}_{i,t} = (t, k, d_{i,k})$, where $t$ is tile ID, $k$ is cluster ID, and $d_{i,k}$ is depth from cluster center $v'_k$ [S4].
- **Comparison**: Reduces sorting workload significantly compared to per-view key generation because the number of Gaussian-tile pairs is reduced by clustering [S4].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [G]
- **Memory Complexity**: Not given in the sources. [G]
- **Performance**: Enables real-time rendering on modern GPUs due to hardware acceleration of rasterization and sorting [S1].
- **Strengths**: High performance, supports arbitrary depth complexity, and is compatible with standard graphics APIs [S1].
- **Limitations**: Sorting can be expensive for very high primitive counts [S1].

## Background
The INPC method formalized this pipeline for radiance field rendering, integrating view-specific sampling and efficient GPU-based sorting and blending [S1]. The 4D voxel cloud rendering approach extends these concepts to higher-dimensional data by slicing and blending [S2, unofficial]. Surface splatting techniques have been adapted for point cloud rendering and diffusion models, emphasizing efficient weight computation and compositing [S3, unofficial]. Cross-view coherent attribute reuse optimizes rendering for light field displays by clustering viewpoints and reusing projected attributes [S4].

## Sources
[S1] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
[S2] 四维计算机图形学：渲染篇, https://wxyhly.github.io/archives/cg4d/, fetched 2026-10-30 (unofficial)
[S3] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
[S4] CoherentRaster: Efficient 3D Gaussian Splatting for Light Field Displays, https://doi.org/10.1145/3799902.3811217, fetched 2026-11-08
