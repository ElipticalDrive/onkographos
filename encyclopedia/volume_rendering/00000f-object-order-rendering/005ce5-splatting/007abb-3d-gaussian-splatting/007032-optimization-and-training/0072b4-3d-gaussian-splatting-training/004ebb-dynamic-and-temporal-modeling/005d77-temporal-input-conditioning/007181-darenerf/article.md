# DaReNeRF

Also called: DaReNeRF architecture, Direction-Aware Representation, Direction-aware Representation for Dynamic Scenes

## Overview
DaReNeRF is a method for novel view synthesis of dynamic scenes that replaces standard 2D Discrete Wavelet Transforms (DWT) with a Direction-Aware Representation (DaRe) based on the Dual-Tree Complex Wavelet Transform (DTCWT) [S1]. It solves the shift variance and direction ambiguity (checkerboard effect) inherent in traditional DWT-based plane decompositions, which cause ghosting artifacts around moving objects [S1]. Unlike [D-NeRF](8660-d-nerf.md), which models dynamic scenes using explicit deformation fields or time-conditioned MLPs [G], DaReNeRF decomposes the 4D spatiotemporal volume into learned 2D plane-based representations enhanced with six directional wavelet coefficients, achieving state-of-the-art performance with reduced memory complexity [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of posed 2D images of a dynamic scene, each timestamped. The scene is placed in Normalized Device Coordinates (NDC) [S1].
*   **Output:** Rendered RGB images for arbitrary camera poses and time steps via differentiable volumetric rendering [S1].

**Data Structures:**
1.  **Plane-based Representations ($M^{AB}_r$):** 2D tensors representing spatial or spatiotemporal planes. Dimensions depend on the plane type (e.g., $X \times Y$, $Z \times T$) [S1].
2.  **Learned Vectors ($v_{ri}$):** 1D vectors of feature size $F$ (typically $F=3$ for RGB) [S1].
3.  **Wavelet Coefficients:** For each plane $M^{AB}_r$, DaReNeRF learns:
    *   One approximation coefficient $W^{AB}_{a,r} \in \mathbb{R}^{m/2 \times n/2}$ [S1].
    *   Six real direction-aware coefficients $R\{W^{AB}_{i,r}\}_{i=1}^6 \in \mathbb{R}^{m/2 \times n/2}$ [S1].
    *   Six imaginary direction-aware coefficients $I\{W^{AB}_{i,r}\}_{i=1}^6 \in \mathbb{R}^{m/2 \times n/2}$ [S1].
    *   Here, $m, n$ are the resolution of the 2D plane, and $l$ is the DTCWT transformation level [S1].
4.  **Trainable Masks ($M^{AB}$):** 2D tensors used to sparsify the wavelet coefficients via a stop-gradient masking operation [S1].
5.  **Feature Tensor ($V_{RF}$):** A 2D tensor stacking all $v_{ri}$ vectors [S1].
6.  **Emptiness Voxel:** A small 3D voxel grid indicating empty regions by aggregating maximum opacities across time steps [S1].
7.  **MLP:** A compact multi-layer perceptron for color regression [S1].

**Parameters:**
*   $R_1, R_2, R_3$: Number of low-rank components for each plane pair combination.
*   $R = R_1 + R_2 + R_3 \ll N$ (where $N$ is spatial resolution) [S1].
*   Spatial grid size: 512 [S1].
*   Temporal grid size: 300 [S1].
*   Batch size: 4,096 [S1].
*   Hardware: Single A100 GPU [S1].

**Numbered Steps:**

1.  **Decompose the 4D Volume:**
    Represent the 4D spatiotemporal volume $D$ as a sum of three terms, each combining two 2D plane-based representations and a learned vector via Hadamard product ($\circ$) [S1]:
    $$ D = \sum_{r=1}^{R_1} M_{rXY} \circ M_{rZT} \circ v_{r1} + \sum_{r=1}^{R_2} M_{rXZ} \circ M_{rYT} \circ v_{r2} + \sum_{r=1}^{R_3} M_{rYZ} \circ M_{rXT} \circ v_{r3} $$
    where $(A, B) \in \{X, Y, Z, T\}^2 | A \neq B$ [S1].

2.  **Construct Direction-Aware Planes:**
    For each plane $M^{AB}_r$, compute it using the Inverse Dual-Tree Complex Wavelet Transform (IDTCWT) on the learned coefficients [S1]:
    $$ M^{AB}_r = \text{IDTCWT}([W^{AB}_{a,r}, \{R\{W^{AB}_{i,r}\}\}_{i=1}^6, \{I\{W^{AB}_{i,r}\}\}_{i=1}^6]) $$
    The DTCWT uses two complex wavelets (real and imaginary parts) satisfying Hilbert transform properties, providing 6 directional coefficients to eliminate the checkerboard pattern of standard 2D DWT [S1].

3.  **Apply Trainable Masking (Optional for Sparsity):**
    To address storage issues and sparsity, apply a trainable mask to the wavelet coefficients [S1]:
    $$ \tilde{W}^{AB} = \text{sg}(H(M^{AB}) - \text{sigmoid}(M^{AB})) \odot W^{AB} $$
    where $\text{sg}$ is the stop-gradient operator, $H$ is the Heaviside step function, and $M^{AB}$ are the learned masks [S1].

4.  **Query Features for a Space-Time Point:**
    Given a query point $(x, y, z, t)$:
    a. Extract feature vectors from paired planes (e.g., $XY$ and $ZT$) at the corresponding coordinates [S1].
    b. Multiply the feature vectors from the paired planes element-wise [S1].
    c. Concatenate the multiplied results into a single vector [S1].
    d. Multiply the concatenated vector by $V_{RF}$ (the tensor stacking all $v_{ri}$) to obtain density and appearance features [S1].

5.  **Compute Opacity:**
    Query point opacities directly from the computed density features [S1].

6.  **Regress Color:**
    Input the appearance features and the view direction into a compact MLP to regress RGB color values [S1].

7.  **Synthesize Image:**
    Perform differentiable volumetric rendering along rays using the computed opacities and colors [S1].

8.  **Optimization:**
    Minimize the total loss function [S1]:
    $$ L = \frac{1}{|R|} \sum_{r \in R} ||C(r) - \hat{C}(r)||^2 + \lambda_{reg} L_{reg} + \lambda_m L_m $$
    where $C(r)$ is the rendered color, $\hat{C}(r)$ is the ground-truth color, $L_{reg}$ is the total variation loss (enforcing spatio-temporal continuity), and $L_m$ is the mask sparsity loss (sum of all masks) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DaReNeRF:
    def __init__(self, R1, R2, R3, F=3, spatial_res=512, temporal_res=300):
        self.R1, self.R2, self.R3 = R1, R2, R3
        self.F = F
        self.v_r1 = nn.Parameter(torch.randn(R1, F))
        self.v_r2 = nn.Parameter(torch.randn(R2, F))
        self.v_r3 = nn.Parameter(torch.randn(R3, F))
        
        self.planes = {}
        for plane_type in ['XY', 'ZT', 'XZ', 'YT', 'YZ', 'XT']:
            self.planes[plane_type] = {
                'approx': nn.Parameter(torch.randn(1, 1, spatial_res//2, temporal_res//2)),
                'real_coeffs': nn.Parameter(torch.randn(6, 1, spatial_res//2, temporal_res//2)),
                'imag_coeffs': nn.Parameter(torch.randn(6, 1, spatial_res//2, temporal_res//2)),
                'mask': nn.Parameter(torch.zeros(1, 1, spatial_res//2, temporal_res//2))
            }
            
        self.color_mlp = nn.Sequential(
            nn.Linear(F, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def apply_mask(self, coeffs, mask):
        binary_mask = (mask > 0).float()
        sigmoid_mask = torch.sigmoid(mask)
        mask_factor = binary_mask - sigmoid_mask
        mask_factor = mask_factor.detach() + sigmoid_mask - sigmoid_mask.detach()
        return coeffs * mask_factor

    def get_plane(self, plane_type):
        p = self.planes[plane_type]
        masked_real = self.apply_mask(p['real_coeffs'], p['mask'])
        masked_imag = self.apply_mask(p['imag_coeffs'], p['mask'])
        # IDTCWT reconstruction is a standard filter bank operation not detailed in the source.
        plane = p['approx'] 
        return plane

    def query_features(self, x, y, z, t):
        def sample_plane(plane_type, coords):
            plane = self.get_plane(plane_type)
            return F.grid_sample(plane, coords, align_corners=False)

        feat_xy = sample_plane('XY', torch.tensor([[[x, y]]]))
        feat_zt = sample_plane('ZT', torch.tensor([[[z, t]]]))
        prod1 = feat_xy * feat_zt

        feat_xz = sample_plane('XZ', torch.tensor([[[x, z]]]))
        feat_yt = sample_plane('YT', torch.tensor([[[y, t]]]))
        prod2 = feat_xz * feat_yt

        feat_yz = sample_plane('YZ', torch.tensor([[[y, z]]]))
        feat_xt = sample_plane('XT', torch.tensor([[[x, t]]]))
        prod3 = feat_yz * feat_xt

        combined = torch.cat([prod1, prod2, prod3], dim=1)
        v_rf = torch.cat([self.v_r1, self.v_r2, self.v_r3], dim=0)
        features = combined @ v_rf.T
        return features, features
```

## Operating characteristics
*   **Time Complexity:** Training time is reduced by a factor of two compared to prior work [S2, unofficial].
*   **Memory Complexity:** Reduced from $O(N^3 T F)$ for direct 4D volume modeling to $O(R N^2 T F)$ using the plane-based decomposition, where $R \ll N$ [S1].
*   **Performance:** Achieves state-of-the-art performance on Plenoptic Video and D-NeRF datasets [S1]. Evaluation uses PSNR, DSSIM, and LPIPS metrics [S1].

## Background
DaReNeRF was introduced in the paper "DaReNeRF: Direction-aware Representation for Dynamic Scenes" published in CVPR 2024 [S1]. It builds on the plane-based 4D volume decomposition methods [7, 10] and addresses their limitations in handling dynamic scenes [S1]. The method is inspired by the Dual-Tree Complex Wavelet Transform (DTCWT) [47], which provides shift invariance and better direction selectivity than standard 2D DWT [S1]. It is used for novel view synthesis of dynamic scenes on datasets like Plenoptic Video and D-NeRF [S1].

## Sources
[S1] DaReNeRF: Direction-aware Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52733.2024.00481, fetched 2026-10-27
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
