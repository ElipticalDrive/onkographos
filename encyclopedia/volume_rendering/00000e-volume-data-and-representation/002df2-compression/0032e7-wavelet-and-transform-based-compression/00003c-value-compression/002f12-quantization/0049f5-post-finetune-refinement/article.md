# Post-finetune Refinement

Also called: Post-finetune process, finetuning procedure, post-finetune

## Overview
Post-finetune Refinement is a compression method that uses a small number of bits to enhance the reconstruction quality of important voxels, compensating for losses introduced by coarse quantization [S1]. It operates as a residual correction step on decoded features or voxel grids, jointly training for rate and distortion to enhance spatial correlation and reduce model size [S1]. Unlike sibling methods that focus on the quantization mapping itself (e.g., [Scalar Quantization](5726-scalar-quantization.md)) or vector-level optimization (e.g., [Vector Quantization](907-vector-quantization.md)), this method refines features after initial encoding to maintain rate-distortion performance [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The quantized and decoded feature tensor $\hat{F}_c$ (or voxel grid), and optionally side information such as depth maps $D$ or camera parameters for geometric refinement [S1][S2, unofficial].
*   **Output:** The refined feature tensor $F_{dec}$ (or refined voxel values) [S1][S2, unofficial].

**Data Structures:**
*   **Feature Tensor:** A tensor representing the compressed latent features or voxel values, often structured as a geometry-aligned multi-view feature tensor in multi-view contexts [S2, unofficial].
*   **Depth Map:** A 2D array of depth values $D$ corresponding to the view, used for geometric alignment and warping [S2, unofficial].

**Steps:**
1.  **Decode:** Perform standard entropy decoding and inverse quantization to obtain the coarse reconstructed feature $\hat{F}_c$ [S2, unofficial].
2.  **Refinement (Residual Update):** Compute a residual based on the coarse feature and auxiliary geometric information, then add it to the coarse feature [S1][S2, unofficial].
    *   In general voxel-based compression (SPC-NeRF), this is a learned refinement process that uses a small number of bits to enhance important voxels [S1].
    *   In depth-guided multi-view feature refinement (CodecSplat), the process involves:
        a.  **Geometry-Aligned Multi-View Feature Aggregation:** For each reference view $r$, obtain geometry-aligned features $A_r$ by warping neighboring source-view features to the reference view, fusing each view pair, and aggregating valid pairwise features [S2, unofficial].
        b.  **Residual Calculation:** Compute the refinement residual using a refiner network $R_{post}$ (or $R_{pre}$ for pre-codec, but post-finetune uses $R_{post}$) [S2, unofficial].

**Formulas:**
*   **Geometry-Aligned Aggregation:**
    $$ A_r(F, D) = \text{Avg}_{s \neq r} \Phi \left( F_r, \text{Warps}_{\rightarrow r}(F_s; D_r, K_r, T_r, K_s, T_s), E(d^{-1}_{r \rightarrow s}) \right) $$
    where:
    *   $F_r$ and $F_s$ are the feature tensors for reference view $r$ and source view $s$ [S2, unofficial].
    *   $\text{Warps}_{\rightarrow r}$ back-projects reference-view pixels using reference depth $D_r$, projects them to source view $s$, and bilinearly samples $F_s$ [S2, unofficial].
    *   $K_r, T_r$ and $K_s, T_s$ are the intrinsic and extrinsic camera parameters for views $r$ and $s$ [S2, unofficial].
    *   $d_{r \rightarrow s}$ is the depth of the back-projected reference point in the source camera [S2, unofficial].
    *   $E$ encodes the inverse depth of the back-projected point [S2, unofficial].
    *   $\Phi$ is a learned pairwise feature fusion operator [S2, unofficial].
    *   $\text{Avg}$ averages valid pairwise features [S2, unofficial].
*   **Post-Codec Refinement:**
    $$ F_{dec} = \hat{F}_c + R_{post}(\hat{F}_c, A(\hat{F}_c, \hat{D})) $$
    where $\hat{D}$ is the codec-side depth [S2, unofficial].

**Parameters:**
*   **Refinement Network:** A neural network (e.g., $R_{post}$) that predicts the residual [S2, unofficial].
*   **Fusion Operator $\Phi$:** A learned operator for pairwise feature fusion [S2, unofficial].
*   **Encoding Function $E$:** Encodes inverse depth [S2, unofficial].
*   **Typical Values:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Bitrate Overhead:** Disabling post-finetune saves bits (e.g., -0.079 MB in SPC-NeRF ablation) but deteriorates rendering quality (e.g., -1.72 dB PSNR, -0.07 SSIM) [S1].
*   **Training Integration:** The refinement residual bitrate is incorporated into the loss function, requiring joint training for rate and distortion to balance model size and rendering quality [S1].

## Subtopics

### Depth-guided Multi-view Feature Refinement
A pre- and post-codec refinement step that uses depth-guided multi-view interaction to align features geometrically and reduce cross-view redundancy before latent coding, and to compensate for compression artifacts after decoding [S2, unofficial]. It is chosen when multi-view consistency and geometric alignment are critical for compression efficiency, such as in 3D Gaussian Splatting compression [S2, unofficial]. It differs from standard post-finetune by explicitly using depth and multi-view warping [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Adds inference time for the refinement network(s) $R_{post}$ and the aggregation step $A$ [S2, unofficial].
*   **Memory Complexity:** Requires storage for the refinement network parameters and potentially intermediate aggregated features [S2, unofficial].
*   **Performance:** In SPC-NeRF, disabling post-finetune causes a -1.72 dB drop in PSNR and -0.07 drop in SSIM on the Synthetic-NeRF dataset, while saving 0.079 MB [S1].
*   **Strengths:** Recovers high-frequency details lost during coarse quantization; improves RD performance by enhancing spatial correlation of the voxel grid [S1].
*   **Limitations:** Requires additional bits for the refinement residual; increases computational complexity [S1][S2, unofficial].
*   **When to Use:** When the quality gain from recovering coarse quantization losses outweighs the bitrate overhead [S1].
*   **When Not to Use:** When the bitrate overhead cannot be afforded and the resulting quality drop is acceptable [S1].

## Background
Post-finetune Refinement was introduced in the context of Spatial Predictive Compression for Voxel-Based Radiance Fields (SPC-NeRF) [S1]. It addresses the trade-off between compression efficiency and rendering quality by allowing coarse quantization while recovering quality through a learned refinement process [S1]. The method was further adapted in CodecSplat for 3D Gaussian Splatting compression, where it was extended to include depth-guided multi-view feature refinement [S2, unofficial].

## Sources
[S1] SPC-NeRF: Spatial Predictive Compression for Voxel-Based Radiance Field, https://doi.org/10.1145/3795528, fetched 2026-10-26
[S2] CodecSplat: Ultra-Compact Latent Coding for Feed-Forward 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.25563, fetched 2026-10-29 (unofficial)
