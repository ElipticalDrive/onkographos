# XPR Rendering Pipeline

Also called: Extensible Cross-Platform Point-Based Differentiable Renderer, Extensible Cross-Platform Point-Based Differentiable Renderer pipeline, XPR Framework, XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer

## Overview
XPR is a framework for point-based differentiable rendering that decouples method-specific logic from the shared rendering pipeline, allowing new rendering methods to be implemented in a few hundred lines of code [S1, unofficial]. It separates the core rasterization mechanics—parallelization, data layout, tiling, and differentiation—from the primitive evaluation logic, enabling portable execution across GPUs, TPUs, and CPUs via the XLA compiler [S1, unofficial]. Unlike traditional CUDA/Vulkan implementations that require thousands of lines and manual backward passes for each new primitive type, XPR exposes a four-function interface that captures only the method-specific math, while the framework handles the rest [S1, unofficial].

## How it works
XPR decomposes the rendering pipeline into modular, statically shaped parallel operations [S1, unofficial]. The pipeline is driven by four user-defined functions that capture method-specific logic: `project`, `tile_cull`, `pixel_info`, and `evaluate` [S1, unofficial]. The framework handles primitive filtering, tile assignment, depth sorting, alpha-blending, and automatic differentiation via JAX/XLA [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** A set of $M$ 3D primitives (e.g., Gaussians) [G], camera parameters (intrinsics/extrinsics), and image dimensions ($W \times H$) [S1, unofficial].
*   **Outputs:** A rendered image tensor of shape $(H, W, C)$ and gradients for the primitive parameters [S1, unofficial].

### Data Structures
*   **Primitives:** Defined by the parent article's Gaussian representation [G].
*   **Tile Map (`tile_prim_map`):** A mapping from tile coordinates to a list of candidate 2D primitives that intersect the tile [S1, unofficial].
*   **Static Bounds:** All tensor dimensions and loop trip counts are fixed at compile time [S1, unofficial]. Dynamic sizes (e.g., number of visible primitives) are handled by padding unused entries and using fixed-trip-count loops with early exits [S1, unofficial].
*   **Trip-Count Bins:** Tiles are sorted by primitive count and partitioned into bins [S1, unofficial]. Each bin is processed with a static trip count equal to its upper bound to optimize parallelization [S1, unofficial].
*   **Tile Size:** Not given in the sources.

### Parameters
*   **$P_{max}$:** Maximum number of primitives per tile/pixel. Default is 4096 (XPR-4K). Lowering this increases frame rate but may skip contributions from distant or small primitives [S1, unofficial].

### Numbered Steps

1.  **Preprocess (Project):** Apply `project` to each of the $N$ primitives independently via `map_fn` [S1, unofficial].
2.  **Filter (Cull):**
    *   Perform a conservative bounding-box check for each primitive against the image bounds [S1, unofficial].
    *   Assign visible primitives to tiles.
    *   For each primitive-tile pair, call `tile_cull` to refine the intersection test [S1, unofficial]. If the primitive does not intersect the tile, discard it [S1, unofficial].
    *   Append surviving primitive-tile pairs to `tile_prim_map` [S1, unofficial].
3.  **Rasterizer (Shader):**
    *   Sort tiles by primitive count and partition them into bins to determine static loop bounds [S1, unofficial].
    *   Iterate over each tile $t$ in `tile_prim_map` [S1, unofficial].
    *   For each pixel $(x, y)$ in tile $t$:
        *   Call `pixel_info(x, y, cam, view)` to generate pixel-specific data `px_data` (e.g., ray direction, view vector) [S1, unofficial].
        *   Initialize accumulated color $C = 0$ and transmittance $T = 1$ [S1, unofficial].
        *   Iterate over each candidate primitive $p_{2D}$ in `tile_prim_map[t]` [S1, unofficial].
        *   Retrieve shader data `p_sd` for the primitive [S1, unofficial].
        *   Call `evaluate(px_data, p_sd)` to compute opacity $\alpha$, validity `valid`, and color $c$ [S1, unofficial].
        *   Accumulate color: $C = C + c \cdot \alpha \cdot \text{valid} \cdot T$ [S1, unofficial].
        *   Update transmittance: $T = (1 - \alpha \cdot \text{valid}) \cdot T$ [S1, unofficial].
        *   Store $C$ in the output image at $(x, y)$ [S1, unofficial].

### Formulas
The alpha-blending accumulation for each pixel is:
$$ C = C + c \cdot \alpha \cdot \text{valid} \cdot T $$
$$ T = (1 - \alpha \cdot \text{valid}) \cdot T $$
Where:
*   $C$: Accumulated color.
*   $c$: Primitive color (from `evaluate`).
*   $\alpha$: Primitive opacity (from `evaluate`).
*   `valid`: Validity flag (from `evaluate`, typically 1 if the primitive contributes, 0 otherwise) [S1, unofficial].
*   $T$: Accumulated transmittance [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# User-defined interface functions (implemented by the user)
def project(primitive_3D):
    # Returns 2D representation data
    pass

def tile_cull(t_min, t_max, primitive_tile_data):
    # Returns True if primitive intersects tile [t_min, t_max]
    pass

def pixel_info(px, cam, view):
    # Returns pixel-specific data (e.g., ray direction)
    pass

def evaluate(px_data, primitive_shader_data):
    # Returns (alpha, valid, color)
    pass

# Framework helper functions
def get_visible(prim_2D):
    # Conservative bounding-box check against image bounds
    return True

def get_intersecting_tiles(prim_2D):
    # Returns list of tile coordinates intersecting the primitive
    return []

def compute_tile_boundaries(t):
    # Returns (t_min, t_max) for tile t
    return (0, 0)

def get_tile_cull_data(prim_2D):
    # Returns data needed for tile_cull
    return None

def get_shader_data(prim_2D):
    # Returns shader-ready data for a primitive
    return None

def map_fn(func, items):
    # Applies func independently to each element
    return [func(item) for item in items]

def sort_tiles_by_primitive_count(tile_prim_map):
    # Sorts tiles by the number of primitives they contain
    return sorted(tile_prim_map.keys(), key=lambda t: len(tile_prim_map[t]))

def partition_into_bins(sorted_tiles, tile_prim_map):
    # Partitions tiles into bins based on primitive count upper bounds
    bins = []
    current_bin = []
    current_max = 0
    for t in sorted_tiles:
        count = len(tile_prim_map[t])
        if count > current_max:
            if current_bin:
                bins.append((current_max, current_bin))
            current_max = count
            current_bin = [t]
        else:
            current_bin.append(t)
    if current_bin:
        bins.append((current_max, current_bin))
    return bins

def pad_to_size(candidates, size):
    # Pads list to size with None
    padded = list(candidates)
    padded.extend([None] * (size - len(candidates)))
    return padded

def get_bin_upper_bound(bin_tuple):
    # Returns the maximum primitive count for a bin
    return bin_tuple[0]

# XPR Framework Shader Logic
def render(primitives, cam, view, image_shape):
    # 1. Preprocess: Project all primitives
    prims_2D = map_fn(project, primitives)

    # 2. Filter: Assign to tiles and cull
    tile_prim_map = {}

    # Filter visible primitives
    prims_2D_visible = [p for p in prims_2D if get_visible(p)]

    # Assign to tiles and cull
    for prim_2D in prims_2D_visible:
        tiles = get_intersecting_tiles(prim_2D)
        for t in tiles:
            t_min, t_max = compute_tile_boundaries(t)
            p_tcd = get_tile_cull_data(prim_2D)
            if not tile_cull(t_min, t_max, p_tcd):
                continue
            if t not in tile_prim_map:
                tile_prim_map[t] = []
            tile_prim_map[t].append(prim_2D)

    # 3. Rasterize: Render each tile
    sorted_tiles = sort_tiles_by_primitive_count(tile_prim_map)
    bins = partition_into_bins(sorted_tiles, tile_prim_map)

    img = [[0.0] * image_shape[1] for _ in range(image_shape[0])]

    for bin_tuple in bins:
        max_prims_in_bin = get_bin_upper_bound(bin_tuple)
        bin_tiles = bin_tuple[1]
        
        for t in bin_tiles:
            candidates = tile_prim_map[t]
            padded_candidates = pad_to_size(candidates, max_prims_in_bin)

            for (x, y) in t.pixels:
                px_data = pixel_info((x, y), cam, view)
                C = 0.0
                T = 1.0

                for i in range(max_prims_in_bin):
                    prim_2D = padded_candidates[i]
                    if prim_2D is None:
                        break
                    p_sd = get_shader_data(prim_2D)
                    alpha, valid, c = evaluate(px_data, p_sd)
                    C = C + c * alpha * valid * T
                    T = (1 - alpha * valid) * T

                img[x][y] = C

    return img
```

### Edge Cases and Pitfalls
*   **Dynamic Sizes:** The number of visible primitives and tile intersections varies per frame. XPR handles this by fixing dimensions to compile-time upper bounds and padding unused entries [S1, unofficial].
*   **Performance vs. Quality Trade-off:** Lowering $P_{max}$ (e.g., to 4096) increases frame rate but may skip contributions from primitives that exceed the limit, potentially reducing PSNR [S1, unofficial].
*   **JAX Overhead:** JAX incurs a small kernel launch overhead that is more significant when frame rates are very high, as in Synthetic [S1, unofficial].
*   **Method-Specific Costs:** Methods like 3DGUT, which require per-pixel world-space ray directions, may be slower in XPR than in hand-optimized CUDA because the ray direction computation is exposed via `pixel_info` rather than fused into the blending loop [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The pipeline is decomposed into modules with explicit parallelism dimensions (primitives, tiles, pixels) [S1, unofficial]. Exact Big-O complexity formulas are not given in the sources.
*   **Memory Complexity:** Memory usage is bounded by the static upper bounds of primitives per tile and the number of tiles. Padding unused entries increases memory usage slightly [S1, unofficial]. Exact formulas are not given in the sources.
*   **Performance:** On NVIDIA L40S GPUs, XPR achieves rendering speeds that are, on average, 97.18% of hand-optimized CUDA baselines [S1, unofficial]. It can be up to 208.18% faster than baseline implementations for certain methods (e.g., LinPrim) due to more aggressive culling strategies [S1, unofficial]. XPR-3DGUT runs at 69.52% of Base performance on average due to per-pixel ray direction overhead [S1, unofficial].
*   **Scalability:** XPR scales across hardware platforms (GPUs, TPUs, CPUs) without code changes, though absolute performance depends on the XLA backend for each target [S1, unofficial].
*   **Strengths:**
    *   **Portability:** Runs on NVIDIA, AMD, Intel GPUs, TPUs, and CPUs [S1, unofficial].
    *   **Ease of Use:** New methods can be implemented in 260–304 lines of Python, compared to thousands in CUDA [S1, unofficial].
    *   **Automatic Differentiation:** Gradients flow through the four interface functions automatically via JAX [S1, unofficial].
*   **Limitations:**
    *   **Compiler Dependency:** A key resulting limitation is that rendering efficiency on any given platform is bounded by the maturity of the compiler backend for that target [S1, unofficial].
    *   **Not for Ray Marching:** Techniques involving ray marching or ray tracing (e.g., NeRFs, physically-based rendering) cannot be expressed with XPR [S1, unofficial].
    *   **Overhead for Complex Pixel Info:** Methods requiring complex per-pixel computations (like 3DGUT) may suffer from overhead compared to fused CUDA implementations [S1, unofficial].

## Background
XPR was introduced in the paper "XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer" [S1, unofficial]. It addresses the limitations of existing frameworks (written in CUDA/Vulkan) that require thousands of lines of code per method and manual backward passes [S1, unofficial]. XPR leverages JAX/XLA to provide a high-level programming interface that separates method-specific logic from the shared rendering pipeline [S1, unofficial]. It was demonstrated with implementations of 3DGS, 3DGUT, and LinPrim [S1, unofficial].

## Sources
[S1] XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer, https://doi.org/10.48550/arxiv.2606.11529, fetched 2026-10-26 (unofficial)
