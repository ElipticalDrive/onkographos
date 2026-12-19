# Felzenswalb Distance Transform

Also called: Euclidean Distance Transform, Exact Euclidean distance field, Felzenswalb et al. distance transform

## Overview
The Felzenswalb Distance Transform is a method to calculate the exact Euclidean distance field from a binary volume in only 3 passes, without propagation errors or numerical errors [S2, unofficial]. It is used to generate the scalar distance field required for isosurface extraction [S2, unofficial]. It sets itself apart from its nearest alternative, the Satherley and Jones method, by being exact (no propagation errors), parallelizable, and significantly faster, whereas Satherley and Jones uses 8 passes, is not parallelizable, and produces approximations with potential errors [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary volume $B$ of dimensions $L \times M \times N$, where $b_{ijk} = 1$ if the voxel is part of the object and $0$ otherwise [S4].
*   **Output:** A volume $S$ containing the squared Euclidean distance from each voxel to the nearest background voxel (where $b=0$) [S2, unofficial][S4].

**Data Structures:**
*   $B$: Input binary volume.
*   $G, H, S$: Intermediate and output volumes of floating-point or integer types, sized $L \times M \times N$ [S4].
*   The algorithm computes squared distances, avoiding square roots until final usage if needed [S4].

**Numbered Steps:**
1.  **X-Axis Pass:** For each voxel $(i, j, k)$, compute the minimum squared distance to a background voxel along the x-axis [S4].
    $$g_{ijk} = \min_{x} \{ (i-x)^2 \mid b_{xjk} = 0, 1 \leq x \leq L \}$$
    This produces volume $G$ [S4].
2.  **Y-Axis Pass:** For each voxel $(i, j, k)$, compute the minimum of the sum of the x-pass result and the squared distance along the y-axis [S4].
    $$h_{ijk} = \min_{y} \{ g_{iyk} + (j-y)^2 \mid 1 \leq y \leq M \}$$
    This produces volume $H$ [S4].
3.  **Z-Axis Pass:** For each voxel $(i, j, k)$, compute the minimum of the sum of the y-pass result and the squared distance along the z-axis [S4].
    $$s_{ijk} = \min_{z} \{ h_{ijz} + (k-z)^2 \mid 1 \leq z \leq N \}$$
    This produces volume $S$ [S4].

**Pseudocode:**
The following pseudocode implements the core EDT calculation as described in [S4]. It uses 0-based indexing for Python-like syntax, while the mathematical definition uses 1-based indexing [S4].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def felzenswalb_edt(B, L, M, N):
    """
    Computes the Exact Euclidean Distance Transform (squared) for a binary volume.
    
    Args:
        B: 3D array (L x M x N) of binary values (0 or 1).
        L: Width (x-dimension).
        M: Height (y-dimension).
        N: Depth (z-dimension).
        
    Returns:
        S: 3D array (L x M x N) of squared Euclidean distances.
    """
    # Initialize intermediate volumes with infinity
    G = [[[float('inf')] * N for _ in range(M)] for _ in range(L)]
    H = [[[float('inf')] * N for _ in range(M)] for _ in range(L)]
    S = [[[float('inf')] * N for _ in range(M)] for _ in range(L)]
    
    # Pass 1: X-axis
    for j in range(M):
        for k in range(N):
            for i in range(L):
                min_dist_sq = float('inf')
                for x in range(L):
                    if B[x][j][k] == 0:
                        dist_sq = (i - x) ** 2
                        if dist_sq < min_dist_sq:
                            min_dist_sq = dist_sq
                G[i][j][k] = min_dist_sq

    # Pass 2: Y-axis
    for i in range(L):
        for k in range(N):
            for j in range(M):
                min_val = float('inf')
                for y in range(M):
                    val = G[i][y][k] + (j - y) ** 2
                    if val < min_val:
                        min_val = val
                H[i][j][k] = min_val

    # Pass 3: Z-axis
    for i in range(L):
        for j in range(M):
            for k in range(N):
                min_val = float('inf')
                for z in range(N):
                    val = H[i][j][z] + (k - z) ** 2
                    if val < min_val:
                        min_val = val
                S[i][j][k] = min_val

    return S
```

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Memory Consumption:** The Felzenswalb method requires more memory consumption compared to the Satherley and Jones method [S2, unofficial].
*   **Empty Background:** If the volume contains no background voxels (all 1s), the distance is undefined or infinite [G: Implementation should check for empty background and handle appropriately, e.g., by padding or error flag].
*   **Precision:** The method calculates squared distances. If actual Euclidean distance is required, a square root must be applied to the output $S$ [S4].

## Subtopics

### Safety Margin Halos
A technique to depict safety margins around structures at risk (e.g., pathologic lymph nodes) as special halos on the current slice to prevent damage during surgery [S3, book]. It uses the Euclidean distance transform to overlay distance information on the slice image, rejecting color-coding to avoid irrelevant information, and instead drawing isolines for specific distances (2mm red, 5mm yellow) [S3, book]. A pitfall is that left and right are swapped in the slice view because the viewing direction is from bottom to top [S3, book].

### Reversible Euclidean Distance Transformation (REDT)
An algorithm to extract a skeleton from a binary volume by computing an exact Euclidean Distance Transform (EDT) and then identifying maximal balls, ensuring reversibility, homotopy, and minimality [S4]. It computes the EDT using three sequential 1D minimizations along x, y, and z axes to produce squared distance values [S4]. It then identifies points $p$ in the skeleton $Sk(X)$ such that there exists a point $m$ in the object $X$ where $(p-m)^2 < EDT(m)$ [S4].

## Operating characteristics
*   **Time Complexity:** The method performs 3 sequential passes over the volume [S4]. Each pass can be parallelized across voxels [S2, unofficial]. The exact asymptotic complexity of the naive implementation is not given in the sources [G].
*   **Memory Complexity:** Requires storage for the input volume and three intermediate volumes ($G, H, S$), totaling 4 volumes of size $L \times M \times N$ [S4]. This is higher than the Satherley and Jones method [S2, unofficial].
*   **Measured Performance:** On a binary volume of dimensions $891 \times 951 \times 601$ (padded to $1025 \times 1025 \times 1025$), the Felzenswalb method took 270 seconds in serial execution, compared to 722 seconds for Satherley and Jones [S2, unofficial]. Parallelized (8 threads), it took 47 seconds, a ~93% reduction compared to Satherley and Jones [S2, unofficial].
*   **Strengths:** Exact distances, no propagation errors, parallelizable, significantly faster than 8-pass methods [S2, unofficial].
*   **Limitations:** Higher memory consumption than some alternatives [S2, unofficial].
*   **When to use:** When exact Euclidean distances are required for isosurface extraction or skeletonization, and performance is critical [S2, unofficial][S4].
*   **When not to use:** When memory is extremely constrained, the Satherley and Jones method may be preferred [S2, unofficial].

## Background
The Felzenswalb Distance Transform was introduced by Felzenswalb et al. in 2012 [S2, unofficial]. It is one of the algorithms used in programs for creating volume data from triangle models [S1, unofficial]. It is based on the principle of decomposing the 3D distance transform into 3 sequential 1D transforms, where each pass is parallelizable across voxels [S2, unofficial].

## Sources
[S1] Volume Data Generation from Triangle Meshes Using the Signed Distance Function, https://openalex.org/W2799335929, fetched 2026-10-26 (unofficial)
[S2] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
[S3] Illustrative Focus+Context Approaches in Interactive Volume Visualization, https://doi.org/10.4230/dfu.sciviz.2010.136, fetched 2026-10-26 (book)
[S4] Simplification of implicit skeletal models, https://doi.org/10.2312/egs.20011024, fetched 2026-10-30
