# CoherentRaster Rasterization Pipeline


## Overview
CoherentRaster is a GPU-parallel rasterization pipeline designed for efficient 3D Gaussian Splatting on light field displays (LFDs), synthesizing interlaced light field images by separating view-dependent attributes from cluster-shared ones [S1]. It distinguishes itself from standard 3D Gaussian Splatting [13469-3d-gaussian-splatting-gpu.md] and tiled variants [2061-tiled-2d-gaussian-splatting-rasterization.md] by employing Cross-view Coherent Attribute Reuse to eliminate redundant projection computations and View-coherent Remapping to enable coalesced memory accesses during alpha blending [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ 3D Gaussians (defined by 3D mean $\mu_i$, covariance $\Sigma_i$, opacity $o_i$, and spherical harmonic coefficients for color); a set of target viewpoints $\mathcal{V} = \{v_j\}_{j=0}^{N-1}$; a tile grid $\mathcal{T}$; cluster size $|\mathcal{V}_k|$ [S1].
*   **Outputs:** An interlaced light field image $\mathbf{I}_{LF}$ of resolution $W \times H \times 3$ (subpixels) [S1].

**Data Structures:**
*   **Viewpoint Clusters:** The viewpoints $\mathcal{V}$ are uniformly partitioned into $K$ disjoint clusters $\{\mathcal{V}_k\}_{k=0}^{K-1}$ [S1]. Cameras are indexed sequentially along the viewing trajectory and grouped into contiguous clusters [S1]. If $N$ is not divisible by cluster size, the final cluster is padded by duplicating the last camera $v_{N-1}$ [S1].
*   **Sorting Key Buffer ($\mathcal{P}$):** Stores tuples of `<key, Gaussian Index i>` [S1].
*   **Sorted List ($\mathcal{L}$):** The result of sorting $\mathcal{P}$, containing Gaussian indices ordered by key [S1].
*   **Attribute Buffers:**
    *   Per-view 2D means: $\mu_{i,j}^{2D}$ for each Gaussian $i$ and view $j$ [S1].
    *   Cluster-shared attributes: 2D covariance $\Sigma_{i,k}^{2D}$, depth $d_{i,k}$, and color $\mathbf{c}_{i,k}$ for each Gaussian $i$ and cluster $k$ [S1].

**Parameters:**
*   **Bit_K:** The number of bits required to represent the maximum Cluster ID $K$ [S1].
*   **Tile Size:** Default 32x32 pixels, inherited from tiled rasterization [2061-tiled-2d-gaussian-splatting-rasterization.md].

**Numbered Steps:**

1.  **Viewpoint Clustering:** Partition $\mathcal{V}$ into $K$ clusters $\mathcal{V}_k$ [S1]. Define the cluster center $v'_k$ as the viewpoint at index $\lfloor |\mathcal{V}_k|/2 \rfloor$ within the clustered sequence [S1].
2.  **Stage 1: Projection with Cross-view Coherent Attribute Reuse:**
    *   Initialize buffers for $\mu_{i,j}^{2D}$, $\Sigma_{i,k}^{2D}$, $d_{i,k}$, and $\mathbf{c}_{i,k}$ [S1].
    *   **Per-view Means:** Launch $M \times N$ threads (where $M$ is number of Gaussians, $N$ is number of views) [S1]. Thread $r$ computes $\mu_{i,j}^{2D} = \Pi_{\text{mean}}(v_j; \mu_i)$, projecting the 3D mean to 2D screen space for view $v_j$ [S1].
    *   **Cluster-shared Attributes:** Launch $M \times K$ threads [S1]. Thread $r$ computes $\Sigma_{i,k}^{2D}$, $d_{i,k}$, and $\mathbf{c}_{i,k}$ using the cluster center $v'_k$: $\Sigma_{i,k}^{2D}, d_{i,k}, \mathbf{c}_{i,k} = \Pi_{\text{cov,depth,SH}}(v'_k; \Sigma_i, \text{SH}_i)$ [S1]. These attributes are reused for all views $j \in \mathcal{V}_k$ [S1].
3.  **Stage 2: Key Generation:**
    *   Initialize empty buffer $\mathcal{P}$ [S1].
    *   Launch $M \times K$ threads [S1]. Thread $r$ retrieves Gaussian index $i$ and cluster index $k$ [S1].
    *   Call `GenerateKeys` (see Subroutine below) to produce keys $K_{i,k}$ and save `<key, i>` to $\mathcal{P}$ [S1].
4.  **Sorting:**
    *   Sort the buffer $\mathcal{P}$ using the generated keys to produce the ordered list $\mathcal{L}$ [S1].
5.  **Stage 4: Alpha Blending with View-coherent Remapping:**
    *   Initialize output image $\mathbf{I}_{LF}$ [S1].
    *   Launch $W \times H \times 3$ pixel threads [S1]. Thread $r$ obtains remapped coordinate $\hat{x} = \Psi_{\text{remap}}(r)$ [S1].
    *   Identify tile ID $t$ from $\hat{x}$ [S1].
    *   Identify per-subpixel viewpoint index $j = V[\hat{x}]$ and cluster ID $k = \text{GetClusterID}(j)$ [S1].
    *   Identify Gaussian list range $[S_{t,k}, E_{t,k}]$ for tile $t$ and cluster $k$ via `IdentifyGaussianList` on $\mathcal{L}$ [S1].
    *   Initialize accumulator $p = 0$ [S1].
    *   Loop $e$ from $S_{t,k}$ to $E_{t,k} - 1$:
        *   Retrieve Gaussian index $i = \mathcal{L}[e]$ [S1].
        *   Compute $p = \text{BlendColor}(p, \hat{x}, \mu_{i,j}^{2D}, \Sigma_{i,k}^{2D}, \mathbf{c}_{i,k}, o_i)$ [S1].
    *   Set $\mathbf{I}_{LF}[\hat{x}] = p$ [S1].

**Subroutines:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GenerateKeys(mu_2D, Sigma_2D, d, T_all, r):
    # Source does not specify implementation for GetIndex(r) [G]
    i, k = GetIndex(r)
    T_ik = set()
    for l in range(len(V_k)):
        # Source does not specify implementation for GetViewpointIndex(k, l) [G]
        j = GetViewpointIndex(k, l)
        # Source does not specify implementation for ComputeRegionAccuTile [G]
        region = ComputeRegionAccuTile(mu_2D[i, j], Sigma_2D[i, k])
        for t in T_all:
            if region_overlaps_tile(region, t):
                T_ik.add(t)
    K_ik = []
    for t in T_ik:
        # Bitwise integer representation of depth as per source formula [S1]
        key = (t << (32 + Bit_K)) | (k << 32) | int(d[i, k])
        K_ik.append((key, i))
    return K_ik

def AlphaBlend(r):
    # Source does not specify implementation for Psi_remap(r) [G]
    x_hat = Psi_remap(r)
    # Source does not specify implementation for GetTileID(x_hat) [G]
    t = GetTileID(x_hat)
    # Source does not specify implementation for V[x_hat] [G]
    j = V[x_hat]
    # Source does not specify implementation for GetClusterID(j) [G]
    k = GetClusterID(j)
    # Source does not specify implementation for IdentifyGaussianList [G]
    S_tk, E_tk = IdentifyGaussianList(L, t, k)
    p = 0
    for e in range(S_tk, E_tk):
        i = L[e]
        # Source does not specify implementation for BlendColor [G]
        p = BlendColor(p, x_hat, mu_2D[i, j], Sigma_2D[i, k], c_2D[i, k], o_i)
    I_LF[x_hat] = p
    return I_LF
```

**Sorting Key Layout:**
The sorting key is constructed as:
$$ \text{key} = (t \ll (32 + \text{Bit}_K)) \mid (k \ll 32) \mid \overline{d_{i,k}} $$
where $t$ is Tile ID, $k$ is Cluster ID, and $\overline{d_{i,k}}$ is the bitwise integer representation of depth $d_{i,k}$ [S1]. This layout sorts Gaussians primarily by spatial location (tile), then by cluster, and finally by depth [S1].

**Edge Cases and Pitfalls:**
*   **Specular Artifacts:** Cross-view Coherent Attribute Reuse can introduce artifacts on highly specular surfaces due to angular deviation within clusters [S1]. This is mitigated in practice by high angular density sampling in commercial Light Field Displays and the natural attenuation of high-frequency specular components by spherical harmonics [S1].
*   **Cluster Padding:** If the number of viewpoints $N$ is not perfectly divisible by the cluster size, the final cluster must be padded by duplicating the last camera $v_{N-1}$ [S1].

## Operating characteristics
*   **Time Complexity:** The method reduces projection, key generation, and sorting times by eliminating redundant computations via attribute reuse [S1]. It decreases blending time by enabling coalesced memory accesses via view-coherent remapping [S1].
*   **Memory Complexity:** Significantly reduces VRAM usage compared to baselines without reuse/remapping by storing cluster-shared attributes once per cluster instead of per view [S1].
*   **Measured Performance (RTX 3090, 6MB L2 Cache):**
    *   Synthetic Blender 2K: 36 FPS, 3.01GB VRAM, 15.6M Gaussian-tile pairs, 4.45ms blending time [S1].
    *   Synthetic Blender 4K: 23 FPS [S1].
    *   Mip-NeRF 360 2K: 12 FPS [S1].
    *   Mip-NeRF 360 4K: 6.0 FPS, 5.01GB VRAM, 129.7M Gaussian-tile pairs, 32.41ms blending time [S1].
*   **Comparison:** Outperforms 3DGS (batch=18) which achieves 8.5, 5.4, 3.1, and 1.7 FPS on the respective resolutions [S1]. Compared to 'Ours w/o Reuse w/o Remap' on Synthetic Blender 2K, it reduces VRAM from 4.22GB to 3.01GB and blending time from 15.73ms to 4.45ms [S1]. On Mip-NeRF 360 4K, it reduces VRAM from 18.12GB to 5.01GB and blending time from 67.43ms to 32.41ms [S1].

## Background
CoherentRaster was introduced in the paper "CoherentRaster: Efficient 3D Gaussian Splatting for Light Field Displays" [S1]. It addresses the computational bottleneck of rendering 3D Gaussian Splats for light field displays, which require synthesizing multiple viewpoints per pixel [S1]. The method builds on the standard 3D Gaussian Splatting rasterizer [13469-3d-gaussian-splatting-gpu.md] and tiled rasterization techniques [2061-tiled-2d-gaussian-splatting-rasterization.md].

## Sources
[S1] CoherentRaster: Efficient 3D Gaussian Splatting for Light Field Displays, https://doi.org/10.1145/3799902.3811217, fetched 2026-11-08
