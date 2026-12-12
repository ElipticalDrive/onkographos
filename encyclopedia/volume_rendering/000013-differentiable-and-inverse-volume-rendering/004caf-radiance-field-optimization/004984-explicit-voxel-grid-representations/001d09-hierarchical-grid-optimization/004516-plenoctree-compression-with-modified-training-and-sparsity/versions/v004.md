# PlenOctree Compression with Modified Training and Sparsity

Also called: Sparse PlenOctree Training

## Overview
This method reduces the storage size of PlenOctree models by modifying the NeRF-SH training loss to optimize sparsity and compressing the resulting voxelized point cloud attributes [S1]. It differs from the original PlenOctree by using a Cauchy loss instead of the standard sparsity loss, adding total variation regularization, using half-pixel ray offsets, and performing post-thresholding fine-tuning [S1].

## How it works
**Inputs:** Training images and camera poses [G].
**Outputs:** Compressed PlenOctree model (encoded point cloud) [G].

**Data Structures:**
The PlenOctree is represented as a hierarchical grid [G]. The specific layout cited in the source for the uncompressed model includes:
*   **Child:** Array of size $2,982,398 \times 8$, 32-bit integers [S1].
*   **Parent depth:** Array of size $2,982,398 \times 2$, 32-bit integers [S1].
*   **Data ($\sigma, k$):** Array of size $2,982,398 \times 8 \times 49$, 16-bit floats [S1]. This stores volume density $\sigma$ and Spherical Harmonics (SH) coefficients $k$ [S1].
*   **Metadata:** 32/64-bit fields [S1].

**Steps:**

1.  **Modified NeRF-SH Training:** Train a NeRF-SH network [6]. Modify ray generation to add a half-pixel offset to ray directions so they pass through pixel centers instead of corners [S1]. This reduces the generalization gap between trained and novel views [S1]. The total training loss $L$ is:
    $$ L = L_r + L_{cauchy} + L_{TV} $$
    where:
    *   $L_r$ is the rendering loss [S1].
    *   $L_{cauchy}$ is the Cauchy sparsity loss [S1]:
        $$ L_{cauchy} = \lambda_s \sum_{i,k} \log(1 + 2\sigma(r_i(t_k))^2) $$
        where $\lambda_s$ is a hyperparameter [S1].
    *   $L_{TV}$ is the total variation regularization term [S1]:
        $$ L_{TV} = \frac{\eta}{|R|} \sum_{i,k} \| \nabla \sigma(r_i(t_k)) \|_2 $$
        where $R$ is the ray batch, $\eta$ is a hyperparameter, and $\sigma$ is volume density [S1].

2.  **PlenOctree Extraction:** Sample the trained NeRF-SH to extract density $\sigma$ and SH coefficients $k$ into octree leaves [S1]. The NeRF-SH outputs SH coefficients $k$ of degree $\ell_{max}$, which are evaluated according to ray direction $(\theta, \phi)$ to obtain view-dependent color [S1].

3.  **PlenOctree Optimization:** Fine-tune the extracted octree using the rendering loss $L_r$ on training images [S1].

4.  **Thresholding for Sparsity:** Estimate opacity $\alpha$ for each node to remove nodes with low influence [S1]. The opacity is estimated as:
    $$ \alpha = 1 - \exp(-\sigma \delta) $$
    where $\delta \approx 2/2^N$ and $N$ is the octree depth [S1]. Remove nodes with low $\alpha$.

5.  **Post-thresholding Fine-tuning:** Re-fine-tune the "distilled" PlenOctree with cross-validation to compensate for knowledge loss from removed points [S1].

6.  **Compression Preparation:** View the octree leaves as a voxelized point cloud $P$ with $N$ voxels [S1]. Coordinates: $x_{pc} = x_{oct} \times 2^M - 0.5$, where $M$ is the octree depth [S1]. Attributes: $s(n) = [\sigma_n, k^0_{n0}, k^{-1}_{n1}, k^1_{n1}, \dots, k^\ell_{n\ell}]$ [S1].

7.  **Attribute Encoding:** Encode $\sigma$ and $k$ coefficients as attributes of the point cloud $P$ using a point cloud compression method, specifically Geometry-Based Point Cloud Coding (G-PCC) [S1].

**Parameters:**
*   Total variation hyperparameter $\eta$: $10^{-11}$ [S1].
*   Cauchy loss hyperparameter $\lambda_s$: $10^{-4}$ [S1].

**Edge Cases and Pitfalls:**
*   The source notes that $\sigma$ and SH coefficients account for ~95% of the model size, with SH coefficients (degree $\ell=3$, 48 coefficients) being the biggest bottleneck [S1].
*   Child and Parent depth structures must be conveyed losslessly for fast rendering [S1].

## Operating characteristics
*   **Compression:** Reduces bit rates by ~8x with higher quality than original PlenOctree, or ~50x with minimal degradation for novel view synthesis [S1].
*   **Memory:** The uncompressed PlenOctree for the Lego scene is ~2.3 GB [S1].
*   **Strengths:** Maintains high rendering speed and quality while significantly reducing storage [S1].
*   **Limitations:** The original PlenOctree size can be up to two orders of magnitude larger than NeRF-like models [S1].

## Background
*   **Origin:** Proposed in [S1] to address the large storage requirements of PlenOctrees [S1].
*   **Development:** Builds on PlenOctree [6] and NeRF-SH [6], incorporating techniques from Mip-NeRF [11] for ray offsets and SNeRG [7] for Cauchy loss [S1].
*   **Usage:** Real-time volume rendering and communication of neural radiance fields [S1].

## Sources
[S1] Compression of PlenOctree Model Attributes Enabling Fast Communication and Rendering of Neural Radiance Fields, https://hal.science/hal-04195520v1, fetched 2026-10-26
