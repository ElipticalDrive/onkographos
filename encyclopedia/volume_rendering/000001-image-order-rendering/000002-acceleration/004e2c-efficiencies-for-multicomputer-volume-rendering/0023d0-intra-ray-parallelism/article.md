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
    T = []
    for z in range(b):
        for y in range(h):
            for x in range(w):
                T.append({'id': (x, y, z), 'px': (x, y), 'z': z})

    # 2. Cull ellipsoids based on view
    E_visible = [e for e in E if AABB_Intersects_Frustum(e.bbox, View.frustum)]

    # 3. Duplicate visible ellipsoids with 3D keys relative to tiles
    L, K = [], []
    for t in T:
        for e in E_visible:
            if Ray_Box_Intersects(t['px'], t['z'], e.bbox):
                L.append(e)
                K.append((t['id'], len(L) - 1))

    # 4. Sort by tile keys (no intra-tile depth sorting)
    paired = sorted(zip(K, L), key=lambda x: x[0])
    K = [p[0] for p in paired]
    L = [p[1] for p in paired]

    # 5. Identify ranges for each tile
    R = {}
    current_key = None
    start_idx = 0
    for idx, k in enumerate(K):
        if k[0] != current_key:
            if current_key is not None:
                R[current_key] = (start_idx, idx)
            current_key = k[0]
            start_idx = idx
    if current_key is not None:
        R[current_key] = (start_idx, len(K))

    # 6. Initialize per-bin canvas
    I_bin = [0.0] * (w * h * b)

    # 7. Process each tile
    for t in T:
        key = t['id']
        start, end = R[key]
        E_t = L[start:end]
        px = t['px']
        z = t['z']
        px_idx = px[1] * w + px[0]
        # Compute ray/sample for this pixel and depth bin
        color, alpha = IntensitySample(px, z, E_t, TF)
        # Blend partial result into bin
        I_bin[px_idx * b + z] = BlendPartialRay(I_bin[px_idx * b + z], color, alpha)

    # 8. Reset tiles for final merge (bin count 1)
    T_final = [{'id': (x, y, 0), 'px': (x, y), 'z': 0} for y in range(h) for x in range(w)]

    # 9. Merge Z-bins
    I = [0.0, 0.0] * (h * w)
    for i in range(h * w):
        I[i] = MergeZBins(I_bin[i * b : (i + 1) * b])

    return I

def IntensitySample(px, z, E_t, TF):
    # Trace ray from pixel (px[0], px[1]) at depth bin z through primitives E_t
    # Return color and opacity sampled via TF
    color, alpha = 0.0, 0.0
    for e in E_t:
        t = Ray_Ellipsoid_Intersection(px, z, e)
        if t is not None:
            intensity = e.sample_intensity(t)
            c, a = TF(intensity)
            color, alpha = BlendPartialRay(color, c, a)
    return color, alpha

def BlendPartialRay(current, color, alpha):
    # Front-to-back alpha compositing: C_out = C_in + (1 - alpha_in) * C_ray * alpha_ray [G]
    return current + (1.0 - current) * color * alpha

def MergeZBins(bins):
    # Front-to-back compositing across b depth bins [G]
    result = 0.0
    for b_val in bins:
        result = BlendPartialRay(result, b_val[0], b_val[1])
    return result

def AABB_Intersects_Frustum(bbox, frustum):
    # Standard frustum culling check [G]
    return True

def Ray_Box_Intersects(px, z, bbox):
    # Standard ray-AABB intersection check [G]
    return True

def Ray_Ellipsoid_Intersection(px, z, e):
    # Standard ray-ellipsoid quadratic intersection [G]
    return 1.0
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
*   **Memory Complexity:** $O(w \cdot h \cdot b + |E| \cdot b)$ for the per-bin canvas and primitive lists [S1, unofficial].
*   **Performance:** Efficient on GPUs due to parallel tile processing and bin accumulation [S1, unofficial].
*   **Strengths:** Reduces redundant shading by culling and binning; allows parallel accumulation [S1, unofficial].
*   **Limitations:** Memory usage scales with bin count $b$; no intra-tile depth sorting may lead to overdraw if not managed [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Originated in the context of 3D ellipsoid-based sparse volume rendering, specifically in the ESVR method [S1, unofficial]. It addresses the need for efficient parallel accumulation in distributed and GPU-based volume rendering systems [S1, unofficial].

## Sources
[S1] ESVR: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling, https://arxiv.org/abs/2608.05564v1, fetched 2026-10-26 (unofficial)
