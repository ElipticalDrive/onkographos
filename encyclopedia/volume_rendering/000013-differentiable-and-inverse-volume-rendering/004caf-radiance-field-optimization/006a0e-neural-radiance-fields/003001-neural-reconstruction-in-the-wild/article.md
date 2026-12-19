# Neural Reconstruction in the Wild

## Overview
Neural Reconstruction in the Wild is a method for reconstructing large-scale, unbounded outdoor scenes from monocular video, addressing the geometric inaccuracy and poor generalization of standard NeRF in such environments [S1, unofficial]. It distinguishes itself from standard radiance-field optimization by incorporating surface-guided sampling to enforce geometric consistency, thereby improving reconstruction accuracy for large-scale scenes [S1, unofficial].

## How it works
The method extends the standard Neural Radiance Field (NeRF) framework [4972-neural-radiance-fields.md] by modifying the sampling strategy to prioritize surface proximity, which is critical for recovering detailed geometry in large-scale settings where standard volume rendering tends to produce blurry or inaccurate surfaces [S1, unofficial].

**Inputs and Outputs:**
- **Inputs:** A sequence of monocular images (video) of a large-scale outdoor scene; initial camera poses; a bounding box or spatial extent of the scene [G].
- **Outputs:** A trained implicit neural radiance field representing the scene's geometry (density) and appearance (color); reconstructed 3D point cloud or mesh derived from the density field [G].

**Data Structures:**
- **Neural Network:** A Multi-Layer Perceptron (MLP) mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ to density $\sigma$ and color $\mathbf{c}$, as defined in [4972-neural-radiance-fields.md] [G].
- **Sampling Points:** A set of 3D points $\{\mathbf{x}_i\}$ along rays, sampled based on the surface-guided strategy [G].

**Algorithm Steps:**
1. **Camera Pose Initialization:** Estimate initial camera poses and sparse point cloud from input images using standard Structure-from-Motion techniques [G].
2. **Surface-Guided Sampling:** For each ray $\mathbf{r}$, sample points with higher density near the estimated surface using surface-guided sampling [S1, unofficial].
3. **Neural Field Evaluation:** Evaluate the MLP at sampled points $\mathbf{x}_i$ to obtain density $\sigma_i$ and color $\mathbf{c}_i$ [G].
4. **Rendering:** Compute the predicted color $\hat{C}(\mathbf{r})$ using the volume rendering equation [G].
5. **Optimization:** Compute photometric loss against ground truth images and minimize it using gradient descent (e.g., Adam) to update the MLP weights [G].

**Formulas:**
The volume rendering equation remains:
$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
$$
where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [G].

**Parameters:**
- **Sampling Points per Ray:** [G]
- **Learning Rate:** [G]
- **Number of Epochs:** [G]

**Edge Cases and Pitfalls:**
- **Large-Scale Scenes:** Standard NeRF struggles with large-scale scenes due to the vast volume and lack of geometric cues [S1, unofficial]. Surface-guided sampling mitigates this by focusing on the surface [S1, unofficial].
- **Monocular Ambiguity:** Without stereo or depth cues, the method relies on the surface-guided sampling to disambiguate geometry, which may still be challenging in textureless regions [G].

## Subtopics

### [Inverse Projection for Single-View Reconstruction](10296-inverse-projection-for-single-view-reconstruction.md)
Inverse Projection for Single-View Reconstruction is a technique that performs single-view 3D reconstruction by optimizing the periodic activation parameters (frequencies and phase shifts) of a frozen implicit radiance field generator to match a target image, without modifying the network weights. It differs from standard latent inversion methods by treating the sinusoidal embedding parameters as the optimization variables, allowing the frozen generator to interpret the input as a valid 3D scene representation. This method builds on [Neural Reconstruction in the Wild](6202-neural-reconstruction-in-the-wild.md) by providing a specific mechanism for inverting single images into the latent space of periodic implicit representations.

## Operating characteristics
- **Time Complexity:** [G]
- **Memory Complexity:** [G]
- **Measured Performance:** The method improves reconstruction accuracy for large-scale scenes compared to standard NeRF [S1, unofficial].
- **Strengths:** Better geometric accuracy for large-scale outdoor scenes; handles unbounded environments [G].
- **Limitations:** Relies on initial camera poses; may still struggle with highly dynamic or textureless regions [G].
- **When to Use:** Large-scale outdoor scene reconstruction from monocular video [G].
- **When Not to Use:** Small-scale indoor scenes where standard NeRF performs well; scenes with significant dynamic elements [G].

## Background
The method was introduced in the paper "Neural Reconstruction in the Wild" at SIGGRAPH 2022 [S1, unofficial]. It addresses the limitations of NeRF in large-scale, unbounded environments, where standard volume rendering leads to poor geometric reconstruction [S1, unofficial]. The key innovation is the use of surface-guided sampling to improve accuracy [S1, unofficial].

## Sources
[S1] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
