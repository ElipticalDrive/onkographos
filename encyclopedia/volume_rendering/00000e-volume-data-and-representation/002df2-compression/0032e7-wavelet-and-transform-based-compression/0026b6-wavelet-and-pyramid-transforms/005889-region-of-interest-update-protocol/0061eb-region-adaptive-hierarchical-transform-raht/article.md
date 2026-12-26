# Region Adaptive Hierarchical Transform (RAHT)
Also called: MPEG PCC TMC1 Attribute Coding, SLF Coefficient Compression via RAHT

## Overview
Region Adaptive Hierarchical Transform (RAHT) is a bottom-up transform that reorganizes color attributes along an octree, pairing neighboring voxels to produce low-frequency (DC) and high-frequency coefficients [S1]. It solves the problem of compressing sparse point cloud attributes by adaptively applying a 2-point Haar transform to spatially neighboring points, progressively grouping them to exploit local correlation [S2]. Unlike graph-based transforms that require costly eigen-decompositions, RAHT relies on simple pairwise operations, making it computationally efficient and suitable for real-time compression [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An octree structure representing the spatial distribution of points, where each leaf node (voxel) carries attribute values (e.g., color) [S1, S2]. Each node has an associated weight, defined as the number of underlying voxels it represents [S1].
*   **Output:** A bitstream containing entropy-coded quantized coefficients. The decoder reconstructs the attributes via inverse RAHT [S2].

**Data Structures:**
*   **Octree Node:** Contains attribute values, weight (count of underlying voxels), and pointers to children [S1, S2].
*   **Coefficients:** For each pair, one DC coefficient (low-frequency) and one high-frequency coefficient are generated [S1].

**Parameters:**
*   $Q$: Quantization step-size. Larger $Q$ yields lower bitrate but inferior reconstruction quality [S2].
*   **Colorspace:** Can be RGB or YUV (BT.709). YUV provides significant gain in RGB PSNR at low bit rates, but this falls off at high bit rates [S3].

**Algorithm Steps:**
1.  **Pairing:** At each level of the octree, pair neighboring voxels according to their weights (number of underlying voxels) [S1].
2.  **Transform:** Apply a 2-point Haar transform to the spatially neighboring points [S2]. This produces one DC coefficient (propagated upward for further merging) and one high-frequency coefficient [S1].
3.  **Quantization:** Quantize the resulting coefficients using uniform scalar quantization [S3]. The quantized coefficient $\hat{F}_i$ is calculated as:
    $$ \hat{F}_i = \text{Round}\left(\frac{F_i}{Q}\right) $$
    where $F_i$ are the RAHT transformed coefficients and $\hat{F}_i$ are the quantized coefficients [S2].
4.  **Encoding High-Frequency:** Encode the high-frequency coefficients immediately [S1].
5.  **Propagation:** Propagate the DC coefficients upward to the parent level for further merging [S1].
6.  **Concatenation:** Concatenate the quantized coefficients by level from the root to the leaves [S3].
7.  **Entropy Coding:** Entropy code the concatenated coefficients using an arithmetic coder with a Laplacian model [S1]. Sub-band parameters are encoded with a Run-Length Golomb-Rice (RLGR) coder [S1]. The coding is performed independently for each color component [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raht_transform(node, Q):
    """
    Recursively applies RAHT to an octree node.
    Returns: (dc_coefficient, high_freq_coefficients_list)
    """
    if node.is_leaf():
        return node.attribute, []

    dc_list = []
    hf_list = []

    for child in node.children:
        dc, hfs = raht_transform(child, Q)
        dc_list.append(dc)
        hf_list.extend(hfs)

    for i in range(0, len(dc_list) - 1, 2):
        val1, val2 = dc_list[i], dc_list[i+1]
        w1, w2 = node.children[i].weight, node.children[i+1].weight

        # Weighted 2-point Haar transform [S1, S2]
        total_w = w1 + w2
        dc_val = (w1 * val1 + w2 * val2) / total_w
        hf_val = val1 - val2

        # Quantization [S2]
        q_dc = round(dc_val / Q)
        q_hf = round(hf_val / Q)

        dc_list.append(q_dc)
        hf_list.append(q_hf)

    return dc_list[0], hf_list

def encode_raht(node, Q, components):
    """
    Encodes RAHT coefficients using RLGR.
    components: list of attribute names (e.g., ['R', 'G', 'B'])
    """
    all_levels = {}
    def collect(node, level):
        dc, hfs = raht_transform(node, Q)
        if level not in all_levels:
            all_levels[level] = {c: [] for c in components}
        for c in components:
            all_levels[level][c].append(dc)
        for hf in hfs:
            for c in components:
                all_levels[level][c].append(hf)
        for child in node.children:
            collect(child, level + 1)

    collect(node, 0)

    bitstream = []
    for c in components:
        coeffs = []
        for level in sorted(all_levels.keys()):
            coeffs.extend(all_levels[level][c])
        # Entropy code concatenated coefficients using RLGR, independently per component [S3]
        # RLGR implementation details are not provided in the sources [G]
        bitstream.append(b"") # Conceptual RLGR output
    return bitstream
```

## Subtopics

### [Rate-Distortion Optimized RAHT](21040-rate-distortion-optimized-raht.md)
Rate-Distortion Optimized RAHT (RDO RAHT) is a standard-compatible quantization framework for the Region Adaptive Hierarchical Transform (RAHT) in G-PCC, designed to optimize bit allocation for high-dynamic-range attributes such as those in 3D Gaussian Splatting (3DGS). It distinguishes itself from standard RAHT by introducing a configurable fixed-point precision extension to mitigate numerical error floors and deriving an analytical rate-distortion model that allocates bits according to the hierarchical contribution of RAHT layers, achieving significant BD-rate gains without requiring neural training.

### RAHT + RLGR
RAHT + RLGR is a baseline compression method using the Region-Adaptive Hierarchical Transform (RAHT) coupled with the adaptive Run-Length Golomb-Rice (RLGR) entropy coder [S3]. It serves as a core transform in MPEG G-PCC [S3]. In this variant, RAHT coefficients are uniformly scalar quantized, concatenated by level from the root to the leaves, and entropy coded using RLGR, independently for each color component [S3]. The choice of colorspace (RGB vs YUV BT.709) affects performance: YUV provides significant gain in RGB PSNR at low bit rates, but this advantage falls off at high bit rates [S3].

## Operating characteristics
*   **Complexity:** RAHT relies on simple pairwise operations at each level, avoiding costly eigen-decompositions required by graph-based transforms, making it computationally efficient and suitable for real-time compression [S1].
*   **Performance:** Achieves compression performance comparable to state-of-the-art methods for point-cloud compression, but at significantly lower complexity [S1].
*   **Suitability:** Especially effective for attributes that exhibit strong local correlation, such as color or density for 3D Gaussian splatting [S1].
*   **Limitations:** The performance gain of YUV over RGB falls off at high bit rates [S3].

## Background
RAHT is at the core of the MPEG Point Cloud Codec (PCC) Test Model Category 1 (TMC1) [S2]. It was developed to compress point cloud attributes by treating them as additional attributes of the point cloud, leveraging the sparse nature of point clouds to adaptively apply the 2-point Haar transform [S2]. The RLGR entropy coder used in conjunction with RAHT was introduced by Malvar [S3].

## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S2] Surface Light Field Compression Using a Point Cloud Codec, https://doi.org/10.1109/jetcas.2018.2883479, fetched 2026-10-28
[S3] LVAC: Learned volumetric attribute compression for point clouds using coordinate based networks, https://doi.org/10.3389/frsip.2022.1008812, fetched 2026-10-26
