# Cross-scale geometric adaptation

Also called: Lgeo, Reprojection error supervision, Reprojection-based cross-scale geometric adaptation

## Overview
Cross-scale geometric adaptation is a self-adaptive regularization method that uses reprojection errors across multiple voxel scales to guide geometry learning without requiring explicit depth ground truth [S1]. It sets itself apart from sibling methods like [Frequency Regularization](6130-frequency-regularization.md) and [Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md) by dynamically selecting pseudo-labels based on geometric consistency across views rather than relying on fixed depth priors or frequency-domain constraints [S1]. This approach significantly reduces floaters and improves convergence quality across scales compared to training without geometric adaptation [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training views with known camera poses (rotation $R_i$, translation $t_i$) and intrinsics $K_i$; multi-scale voxel representations (low, mid, high resolution) storing depth values $D_l$ and RGB colors $C$; current Gaussian parameters [S1].
*   **Outputs:** A geometric adaptation loss $\mathcal{L}_{geo}$ used to update Gaussian parameters [S1].

**Data Structures:**
The method relies on multi-scale voxels. Each scale $l \in \{0, 1, 2\}$ (Low, Mid, High) maintains a depth map $D_l$ and color map $C_l$ derived from volume rendering [S1]. The specific bit-packing or memory layout of the voxels is not given in the sources [S1].

**Parameters:**
*   $\lambda$: Weight for the geometric adaptation loss in the total loss function. Typical values are not explicitly given in the sources [S1].
*   Scales: Low, Mid, High resolution voxels. The exact resolution ratios are not given [S1].

**Steps:**
1.  **Ray Sampling:** For each training ray $r_{train}$, sample the depth $D_l(r_{train})$ at each scale $l$ from the current voxel representation [S1].
2.  **3D Point Reconstruction (Frame $i$):** For a pixel coordinate $p_i$ in frame $i$, compute the 3D point in camera coordinates $x_{li}$ using the depth at scale $l$:
    $$ x_{li} = D_{il}(p_i) K_i^{-1} \tilde{p}_i $$
    where $\tilde{p}_i$ is the homogeneous augmentation of $p_i$ [S1].
3.  **World Coordinate Transformation:** Transform $x_{li}$ to world coordinates $x_l$ using frame $i$'s rotation $R_i$ and translation $t_i$:
    $$ x_l = R_i x_{li} + t_i $$
    [S1]
4.  **Reprojection to Frame $j$:** Transform the world coordinate point $x_l$ to the camera coordinate system of a different training frame $j$ using frame $j$'s rotation $R_j$ and translation $t_j$:
    $$ x_{li \to j} = R_j^T (x_l - t_j) $$
    [S1]
5.  **2D Projection:** Project $x_{li \to j}$ back to the 2D pixel coordinate system of frame $j$:
    $$ \tilde{p}_{li \to j} = \pi(K_j x_{li \to j}) $$
    where $\pi([x, y, z]^T) = [x/z, y/z]^T$ [S1].
6.  **Reprojection Error Calculation:** Compute the reprojection error $e_l(p_i)$ for scale $l$ as the difference between the original RGB pixel $C_i(p_i)$ and the warped pixel from frame $j$'s color map $C_j(\tilde{p}_{li \to j})$:
    $$ e_l(p_i) = C_i(p_i) - C_j(\tilde{p}_{li \to j}) $$
    [S1]
7.  **Pseudo-Label Selection:** Identify the scale $l^*$ with the minimal reprojection error for each ray. This scale's depth is selected as the pseudo-ground truth depth $D'(r_{train})$:
    $$ l^* = \arg \min_l \|e_l(r_{train})\|^2, \quad D'(r_{train}) = D_{l^*}(r_{train}) $$
    [S1]
8.  **Loss Computation:** Compute the geometric adaptation loss $\mathcal{L}_{geo}$ as the Mean Squared Error (MSE) between the current depth $\hat{D}_l(r_{train})$ at each scale and the pseudo-ground truth depth $D'(r_{train})$ across all training rays:
    $$ \mathcal{L}_{geo} = \sum_{r_{train} \in R_{train}} \sum_{l} \| \hat{D}_l(r_{train}) - D'(r_{train}) \|^2 $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_cross_scale_geometric_adaptation_loss(rays, frames, voxel_scales, camera_intrinsics):
    """
    rays: List of ray objects, each with frame_i, frame_j, and pixel_coordinate p_i.
    frames: List of frame objects, each with rotation R, translation t, and color_map C.
    voxel_scales: List of scale objects (Low, Mid, High), each with get_depth(ray) returning D_l.
    camera_intrinsics: Dictionary mapping frame_id to K matrix.
    Returns: Scalar geometric adaptation loss.
    """
    total_loss = 0.0
    for ray in rays:
        frame_i = ray.frame_i
        frame_j = ray.frame_j
        p_i = ray.pixel_coordinate
        K_i = camera_intrinsics[frame_i.id]
        K_j = camera_intrinsics[frame_j.id]
        
        reprojection_errors = []
        depths_per_scale = []
        
        for scale in voxel_scales:
            D_l = scale.get_depth(ray)
            p_i_hom = [p_i.x, p_i.y, 1.0]
            
            # x_li = D_l * K_i^{-1} * p_i_hom
            K_i_inv = invert_3x3(K_i)
            x_li = [D_l * (K_i_inv[0][0]*p_i_hom[0] + K_i_inv[0][1]*p_i_hom[1] + K_i_inv[0][2]*p_i_hom[2]),
                    D_l * (K_i_inv[1][0]*p_i_hom[0] + K_i_inv[1][1]*p_i_hom[1] + K_i_inv[1][2]*p_i_hom[2]),
                    D_l * (K_i_inv[2][0]*p_i_hom[0] + K_i_inv[2][1]*p_i_hom[1] + K_i_inv[2][2]*p_i_hom[2])]
            
            # x_l = R_i * x_li + t_i
            x_l = [sum(frame_i.R[k][m] * x_li[m] for m in range(3)) + frame_i.t[k] for k in range(3)]
            
            # x_li_to_j = R_j^T * (x_l - t_j)
            x_l_minus_tj = [x_l[k] - frame_j.t[k] for k in range(3)]
            x_li_to_j = [sum(frame_j.R[m][k] * x_l_minus_tj[m] for m in range(3)) for k in range(3)]
            
            # p_proj = pi(K_j * x_li_to_j)
            p_proj_hom = [sum(K_j[k][m] * x_li_to_j[m] for m in range(3)) for k in range(3)]
            p_proj = [p_proj_hom[0] / p_proj_hom[2], p_proj_hom[1] / p_proj_hom[2]]
            
            C_i_val = frame_i.color_map.sample(p_i)
            C_j_val = frame_j.color_map.sample(p_proj)
            e_l = [C_i_val[k] - C_j_val[k] for k in range(3)]
            reprojection_errors.append(e_l)
            depths_per_scale.append(D_l)
        
        # l* = argmin_l ||e_l||^2
        l_star = min(range(len(reprojection_errors)), key=lambda k: sum(x*x for x in reprojection_errors[k]))
        D_prime = depths_per_scale[l_star]
        
        scale_loss = sum((D_l - D_prime)**2 for D_l in depths_per_scale)
        total_loss += scale_loss
    return total_loss

def invert_3x3(M):
    inv_det = 1.0 / (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    return [[inv_det*(M[1][1]*M[2][2]-M[1][2]*M[2][1]), inv_det*(M[0][2]*M[2][1]-M[0][1]*M[2][2]), inv_det*(M[0][1]*M[1][2]-M[0][2]*M[1][1])],
            [inv_det*(M[1][2]*M[2][0]-M[1][0]*M[2][2]), inv_det*(M[0][0]*M[2][2]-M[0][2]*M[2][0]), inv_det*(M[0][2]*M[1][0]-M[0][0]*M[1][2])],
            [inv_det*(M[1][0]*M[2][1]-M[1][1]*M[2][0]), inv_det*(M[0][1]*M[2][0]-M[0][0]*M[2][1]), inv_det*(M[0][0]*M[1][1]-M[0][1]*M[1][0])]]
```

**Edge Cases and Pitfalls:**
*   **Sparse Views:** The method relies on accurate camera poses. In scenarios with significant changes in viewpoint or sparse training views (e.g., 360° datasets), the model may face challenges in generalization [S1].
*   **Local Minima:** Omitting novel view rays risks local minima, causing incorrect geometry [S1].
*   **Scale Mismatches:** Using only depth priors ($L_d$) can suffer from scale mismatches later in training, whereas $L_{geo}$ refines depth progressively [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. Requires reprojection for each ray across multiple scales and frames, which is computationally intensive [G].
*   **Memory Complexity:** Requires storing multi-scale voxel representations [G].
*   **Performance:** Significantly reduces floaters and improves convergence quality across scales compared to training without geometric adaptation [S1]. Achieves lower final depth error than depth prior ($L_d$) alone [S1].
*   **Strengths:** Self-adaptive, no complex scheduling required, robust to geometric noise compared to feature-warping methods like GeCoNeRF [S1].
*   **Limitations:** Few-shot NeRF relies on accurate camera poses. In scenarios with significant changes in viewpoint or sparse training views, the model may face challenges in generalization [S1].

## Background
Cross-scale geometric adaptation was proposed in **FrugalNeRF** (2025) by authors of [S1]. It is designed for extreme few-shot novel view synthesis [S1]. The method uses weight-sharing voxels across scales to capture varying scene frequencies and employs geometric adaptation via reprojection errors to guide multi-scale geometry [S1]. It is used in conjunction with photometric loss and novel view regularization to accelerate training and improve geometry accuracy without external priors [S1].

## Sources
[S1] FrugalNeRF: Fast Convergence for Extreme Few-shot Novel View Synthesis without Learned Priors, https://doi.org/10.1109/cvpr52734.2025.01049, fetched 2026-10-29
