# Object-NeRF

Also called: ObjectNeRF

## Overview
Object-NeRF is a voxel-based radiance field optimization method that decomposes a composite 3D scene into distinct object and background layers to enable per-object editing and re-rendering [S1, S2]. It differs from standard voxel-based representations by explicitly partitioning the scene into a "scene branch" (background) and an "object branch" (foreground), allowing objects to be isolated, shifted, or added without requiring explicit objectness priors during the initial training phase [S1, S2]. The method builds on [Voxel-based Representation](10852-voxel-based-representation.md).

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view RGB images with corresponding camera poses, plus instance segmentation labels for each in-scene object [S1].
*   **Outputs:** A hybrid representation comprising a shared 3D voxel grid of latent features, two separate neural networks (scene and object branches), and object activation latent codes [S1]. The method produces rendered RGB images decomposed into scene and object components [S1].

**Data Structures:**
1.  **Voxel Grid ($V$):** A 3D tensor storing latent features, jointly optimized with the neural network parameters [S1]. Exact dimensions and bit-packing are not given in the sources [G].
2.  **Scene Network ($f_{\text{scene}}$):** A neural network mapping interpolated voxel features to scene density $\sigma_{\text{scene}}$ and color $\mathbf{c}_{\text{scene}}$ [S1].
3.  **Object Network ($f_{\text{obj}}$):** A neural network mapping interpolated voxel features and object-specific latent codes to object density $\sigma_{\text{obj}}$ and color $\mathbf{c}_{\text{obj}}$ [S1].
4.  **Object Activation Latent Codes ($\mathbf{z}_k$):** A set of learnable vectors, one per object instance $k$, conditioning the object network [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For a camera ray $\mathbf{r}$, sample points $\mathbf{x}_i$ along the ray within the voxel grid bounds [G].
2.  **Feature Interpolation:** Retrieve latent features $\mathbf{f}_i$ from the voxel grid $V$ at $\mathbf{x}_i$ using trilinear interpolation [G].
3.  **Scene Branch Evaluation:** Compute scene density and color: $(\sigma_{\text{scene}, i}, \mathbf{c}_{\text{scene}, i}) = f_{\text{scene}}(\mathbf{f}_i)$ [S1].
4.  **Object Branch Evaluation:** For each object $k$, compute object density and color conditioned on the object's latent code $\mathbf{z}_k$: $(\sigma_{\text{obj}, i}^{(k)}, \mathbf{c}_{\text{obj}, i}^{(k)}) = f_{\text{obj}}(\mathbf{f}_i, \mathbf{z}_k)$ [S1].
5.  **Volume Rendering:** Render scene and object contributions independently using standard volume rendering principles, then combine them to form the final pixel color [G].

**Formulas:**
*   **Scene Attributes:** $(\sigma_{\text{scene}, i}, \mathbf{c}_{\text{scene}, i}) = f_{\text{scene}}(\mathbf{f}_i)$, where $\mathbf{f}_i$ is the interpolated feature vector at sample point $i$ [S1].
*   **Object Attributes:** $(\sigma_{\text{obj}, i}^{(k)}, \mathbf{c}_{\text{obj}, i}^{(k)}) = f_{\text{obj}}(\mathbf{f}_i, \mathbf{z}_k)$, where $\mathbf{z}_k$ is the activation code for object instance $k$ [S1].
*   **Volume Integration:** $\hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i$, applied independently to scene and object branches before compositing [G].

**Parameters:**
*   **Voxel Grid Resolution:** Not given in the sources [G].
*   **Number of Objects:** Determined by the number of instance segmentation labels provided in the training data [S1].

**Edge Cases and Pitfalls:**
*   **Label Dependency:** The method relies on accurate instance segmentation labels for supervision and object identification [S1].
*   **Missing Specifications:** Occlusion handling strategies, exact combination formulas for scene/object contributions, and computational complexity metrics are not given in the sources [G].

## Subtopics

### [Scene Editing and Decomposition](16868-scene-editing-and-decomposition.md)
This method decomposes a composite radiance field into individual object layers and distinct background layers (near and far) to enable per-object editing and re-rendering. It differs from standard volume rendering by explicitly partitioning the ray integration domain based on 3D bounding boxes, allowing objects to be isolated from the background without requiring explicit objectness priors during training.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Scaling:** Not given in the sources [G].
*   **Performance:** The method was evaluated on ScanNet and an in-house ToyDesk dataset [S1].
*   **Strengths:** Enables explicit object manipulation (shifting, addition) and decomposition without requiring explicit objectness priors during training [S1, S2].
*   **Limitations:** Requires instance segmentation labels for training [S1].
*   **When to use:** Suitable for scenes requiring per-object editing, decomposition, or re-rendering where instance segmentation annotations are available [S1, S2].
*   **When not to use:** Unsuitable for scenes lacking instance segmentation labels or requiring real-time performance without known complexity bounds [G].

## Background
Object-NeRF was introduced by Yang et al. in September 2021 [S1]. The method builds on a hybrid voxel-based approach [S1] and was trained and evaluated on ScanNet and an in-house ToyDesk dataset [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
