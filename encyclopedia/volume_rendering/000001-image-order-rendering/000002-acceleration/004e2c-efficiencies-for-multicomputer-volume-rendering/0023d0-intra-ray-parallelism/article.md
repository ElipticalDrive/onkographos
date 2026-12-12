# Intra-ray Parallelism

Also called: GPU-acceleration through intra-ray parallelism

## Overview
Intra-ray parallelism is a rendering acceleration scheme that partitions each ray into depth bins to enable efficient parallel accumulation of primitive contributions during rendering [S1, unofficial]. It differs from sibling methods like [Octant-based Distributed Volume Rendering](14033-octant-based-distributed-volume-rendering.md) and [Streaming Model for Acceleration](18307-streaming-model-for-acceleration.md) by explicitly managing depth-wise granularity via binning rather than relying solely on spatial subdivision or streaming buffers, allowing for fine-grained parallelism within the ray integration process [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Image dimensions $w, h$; number of depth bins $b$; set of ellipsoid primitives $E$ (where each $E$ has mean $\mu$ and covariance $\Sigma$); transfer function $TF$; camera view configuration $View$ [S1, unofficial].
*   **Output:** Rendered image $I$ [S1, unofficial].

**Data Structures:**
*   **Tiles ($T$):** 3D grid cells defined by image width, height, and depth bins, where each tile $t$ covers a specific range of pixels and a specific depth interval [S1, unofficial].
*   **Lists ($L, K$):** $L$ contains visible primitives and $K$ contains 3D keys mapping primitives to tiles [S1, unofficial].
*   **Ranges ($R$):** Start and end indices in $L$ for each tile [S1, unofficial].
*   **Per-bin Canvas ($I_{bin}$):** A 3D buffer of size $w \times h \times b$, initialized to 0, storing partial ray results for each bin [S1, unofficial].

**Algorithm Steps:**
1.  **Tile Creation:** Create tiles $T$ from $w, h, b$ [S1, unofficial].
2.  **Culling:** Cull ellipsoids $E$ based on $View$ to produce visible set $E_{visible}$ [S1, unofficial].
3.  **Key Generation:** Duplicate $E_{visible}$ with 3D keys relative to $T$ to produce lists $L$ and $K$ [S1, unofficial].
4.  **Sorting:** Sort $K$ and $L$ by tile keys [S1, unofficial].
5.  **Range Identification:** Identify ranges $R$ for each tile $t$, defining the range of primitives assigned to that 3D tile [S1, unofficial].
6.  **Initialization:** Initialize per-bin canvas $I_{bin}$ to 0 [S1, unofficial].
7.  **Tile Processing:** Loop over all tiles $t \in T$:
    *   Extract primitives $E_t$ assigned to tile $t$ from $L$ using range $R[t]$ [S1, unofficial].
    *   For all pixels $i$ in $t$:
        *   Compute ray $ray[i, t_z]$ through the tile [S1, unofficial].
        *   Sample intensity from $E_t$ using $TF$ [S1, unofficial].
        *   Blend partial ray result into $I_{bin}[i, t_z]$ [S1, unofficial].
8.  **Reset:** Reset tile grid $z=1$ by creating new tiles $T$ with bin count 1: $T \leftarrow CreateTiles(w, h, 1)$ [S1, unofficial].
9.  **Merge:** Loop over all pixels $i$ in image $I$:
    *   Merge Z-bins by blending across $b$ bins: $I[i] \leftarrow MergeZBins(I_{bin}[i, 0:b])$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def RENDER(w, h, b, E, TF, View):
    # 1. Create tiles with depth subdivisions
    T = CreateTiles(w, h, b)  # Implementation details not given in sources [G]
    
    # 2. Cull primitives
    E_visible = CullEllipsoid(E, View)
    
    # 3. Generate keys and lists
    L, K = DuplicateWithKeys3D(E_visible, T)
    
    # 4. Sort by tile keys (no intra-tile depth sorting)
    SortByTileKeys(K, L)
    
    # 5. Identify ranges for each tile
    R = IdentifyTileRanges(K)
    
    # 6. Initialize per-bin canvas
    I_bin = [0.0] * (w * h * b)
    
    # 7. Process each tile
    for t in T:
        # Extract primitives for this tile
        E_t = L[R[t].start : R[t].end]
        
        # Process pixels in this tile
        for i in t.pixels:
            # Compute ray/sample for this pixel and depth bin
            ray = IntensitySample(i, E_t, TF)  # Signature adapted from truncated evidence [S1, unofficial]
            # Blend partial result into bin
            I_bin[i * b + t.z] = BlendPartialRay(ray)
            
    # 8. Reset tiles for final merge (bin count 1)
    T_final = CreateTiles(w, h, 1)  # Implementation details not given in sources [G]
    
    # 9. Merge Z-bins
    I = [0.0] * (w * h)
    for i in range(w * h):
        I[i] = MergeZBins(I_bin[i * b : (i + 1) * b])
        
    return I
```

**Parameters:**
*   $w, h$: Width and height of the image [S1, unofficial].
*   $b$: Number of depth bins [S1, unofficial].
*   $TF$: Transfer function mapping intensity to color and opacity [S1, unofficial].
*   $View$: Camera view configuration [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Blending operations across bins may accumulate floating-point errors; standard alpha compositing order must be maintained [G].
*   **Boundaries:** Tile boundaries must align with pixel and depth bin indices to avoid interpolation artifacts [G].
*   **Degenerate Input:** If $E_{visible}$ is empty, $I$ remains zero [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Efficient on GPUs due to parallel tile processing and bin accumulation [S1, unofficial].
*   **Strengths:** Reduces redundant shading by culling and binning; allows parallel accumulation [S1, unofficial].
*   **Limitations:** Memory usage scales with bin count $b$; no intra-tile depth sorting may lead to overdraw if not managed [S1, unofficial].
*   **When to Use:** High-resolution rendering with many primitives where depth coherence exists [S1, unofficial].
*   **When Not to Use:** Scenes with extreme depth complexity where binning overhead outweighs benefits [G].

## Background
Originated in the context of 3D ellipsoid-based sparse volume rendering, specifically in the ESVR method [S1, unofficial]. It addresses the need for efficient parallel accumulation in distributed and GPU-based volume rendering systems [S1, unofficial].

## Sources
[S1] ESVR: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling, https://arxiv.org/abs/2608.05564v1, fetched 2026-10-26 (unofficial)
