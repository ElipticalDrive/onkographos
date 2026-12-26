# Improved RAHT-based Compression of 3D Gaussian Splats

Also called: RAHT-based Compression for 3DGS

## Overview
This method compresses 3D Gaussian Splats (3DGS) by treating the scene as a point cloud with rich attributes, applying the Region-Adaptive Hierarchical Transform (RAHT) for decorrelation, fine-tuning to promote sparsity, and channel-wise bit allocation based on rendering impact [S1]. Unlike [MesonGS](18388-paretogs-continuous-budget-decoding.md) which applies RAHT to only a subset of attributes, this method systematically applies transform coding to all Gaussian attributes [S1]. Unlike [Scaffold-GS](23286-adaptive-spherical-harmonics-band-adjustment.md) which requires significant changes to the training pipeline, this method operates on pre-trained models and requires no additional side information in the bitstream [S1].

## How it works
**Inputs:** A set of $N$ pre-trained 3D Gaussians, each defined by mean position $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation quaternion $q \in \mathbb{R}^4$, opacity $\alpha \in \mathbb{R}$, and spherical harmonic coefficients $\mathbf{c}$ [S1].
**Outputs:** A compressed bitstream containing geometry, attributes, and metadata [S1].

**Data Structures:**
1. **Octree:** Used for voxelizing 3D positions [S1]. The depth $d$ is selected to preserve most Gaussians and minimize rendering distortion [S1].
2. **Morton Order:** Used to partition attribute channels into blocks based on spatial coherence [S1].
3. **Attribute Representation:** For merged Gaussians, the rotation quaternion $q \in \mathbb{R}^4$ is replaced with an Euler angle representation $e \in \mathbb{R}^3$ [S1].
Exact layouts and bit-packing schemes are Not given in the sources.

**Steps:**
1. **Gaussian Pruning:** Remove redundant Gaussians using importance-based pruning [S1]. Compute an importance score for each Gaussian as the product of a view-dependent score $I_d$ and a view-independent score $I_i$ derived from the Gaussian’s volume [S1]. Discard the least relevant Gaussians [S1].
2. **Geometry Compression:** Voxelize the 3D positions of the remaining Gaussians using an Octree structure [S1]. Encode the geometry bitstream using the MPEG GPCC codec [S1].
3. **Attribute Pre-processing:** For Gaussians merged during the voxelization process, average their attributes [S1]. Replace the rotation quaternion $q \in \mathbb{R}^4$ with the Euler angle representation $e \in \mathbb{R}^3$ [S1].
4. **Fine-Tuning:** Perform a short fine-tuning of the 3DGS parameters to balance the rate-distortion (RD) tradeoff and improve compression efficiency by minimizing sparsity loss in the transform domain [S1].
5. **RAHT Transform:** Partition each attribute channel into blocks based on Morton ordering to ensure spatially coherent grouping of Gaussians [S1]. Apply the RAHT transform independently to each attribute channel [S1]. RAHT operates along the Octree hierarchy, applying successive transforms across spatial axes to progressively decorrelate neighboring attribute values [S1].
6. **Quantization:** Quantize each block independently using uniform scalar quantizers [S1]. A distinct quantization parameter is chosen per channel based on its energy and significance [S1].
7. **Entropy Coding:** Entropy code all data (geometry, attributes, and metadata) using the deflate algorithm to produce the final bitstream [S1].

**Formulas:**
Rendering distortion $D_{render}$ is analyzed as a function of the per-channel bitrate $R_i$ for each attribute $i$:
$$ D_{render} = f(R_i), \quad i \in [1, n_{attr}] $$
where $n_{attr}$ is the number of attribute channels [S1].

**Parameters:**
Quantization bits $b$ for attribute testing are selected from $\{2, 4, 6, 8, 16, 32\}$ [S1]. All other attributes $j \neq i$ are coded at a fixed length of 8 bits during RD curve analysis [S1].

**Edge Cases and Pitfalls:**
*   **Octree Depth Selection:** The depth $d$ must be selected to preserve most Gaussians and minimize rendering distortion; improper depth causes merging artifacts or increased overhead [S1].
*   **Quaternion to Euler Conversion:** Replacing quaternions with Euler angles reduces dimensionality from $\mathbb{R}^4$ to $\mathbb{R}^3$ [S1].
*   **Fine-Tuning Constraints:** Fine-tuning must be short to balance the RD tradeoff and improve compression efficiency by minimizing sparsity loss in the transform domain [S1].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
The method achieves competitive performance while maintaining compatibility with existing standard coding tools [S1].

**Strengths and Limitations:**
*   **Strengths:** Operates on pre-trained models without requiring changes to the training pipeline [S1]. No additional side information is required in the bitstream [S1]. Systematic application of RAHT to all attributes provides consistent compression [S1].
*   **Limitations:** Not given in the sources.

**When to use it:**
Use this method when compressing pre-trained 3DGS models where compatibility with standard codecs is desired and retraining is infeasible [S1].

**When not to use it:**
Not given in the sources.

## Background
The method was proposed by researchers from the Laboratoire d'Informatique du Partage et des Systèmes (LIP6), France, and published in 2025 [S1]. It addresses the significant storage and bandwidth costs of 3D Gaussian Splatting by interpreting 3DGS as point clouds with rich attributes [S1]. Previous attempts to apply RAHT to 3DGS showed limited coding efficiency due to redundant and unstructured data; this method addresses that with fine-tuning and systematic bit allocation [S1].

## Sources
[S1] Improved RAHT-based Compression of 3D Gaussian Splats, https://doi.org/10.1109/pcs65673.2025.11417628, fetched 2026-10-26
