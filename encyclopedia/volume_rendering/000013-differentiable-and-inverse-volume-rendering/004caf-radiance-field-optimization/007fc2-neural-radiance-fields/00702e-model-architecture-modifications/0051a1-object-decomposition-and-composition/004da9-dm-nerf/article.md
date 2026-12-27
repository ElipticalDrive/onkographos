# DM-NeRF
## Overview
DM-NeRF simultaneously reconstructs continuous 3D scene geometry, decomposes individual objects in 3D space, and supports flexible object shape manipulation (translation, rotation, size adjustment, deformation) using only 2D images [S1, unofficial]. It extends the standard NeRF backbone by introducing an object field that predicts a unique one-hot object code for every 3D point, enabling semantic decomposition without 3D ground truth labels [S1, unofficial]. Unlike sibling methods such as [Fig-NeRF](12006-fig-nerf.md), [Unified Decompositional and Compositional NeRF](14413-unified-decompositional-and-compositional-nerf.md), [Detail-based Segmentation](15935-detail-based-segmentation.md), and [Neural Articulated Radiance Field (NARF)](18597-neural-articulated-radiance-field-narf.md) which often rely on explicit mesh extraction or separate segmentation networks, DM-NeRF integrates decomposition and manipulation into a single differentiable pipeline using a lightweight inverse query algorithm to handle occlusions and collisions during editing [S1, unofficial]. It builds on [Object Decomposition and Composition](14518-object-decomposition-and-composition.md) by adding an object field component to enable semantic decomposition and manipulation without explicit mesh extraction or 3D supervision [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
*   A set of $L$ images for a static scene with known camera poses and intrinsics: $\{(I_l, \xi_l, K_l)\}_{l=1}^L$ [S1, unofficial].
*   $I_l$: Color image at view $l$ [S1, unofficial].
*   $\xi_l$: Camera pose (extrinsics) for view $l$ [S1, unofficial].
*   $K_l$: Camera intrinsic matrix for view $l$ [S1, unofficial].
*   2D object masks for supervision (ground truth labels) aligned with the input images [S1, unofficial].

**Outputs:**
*   Volume density $\sigma$ and color $\mathbf{c} = (r, g, b)$ for any 3D point and viewing direction [S1, unofficial].
*   Object code $\mathbf{o}$ (one-hot vector) for any 3D point, identifying its semantic object instance [S1, unofficial].
*   Manipulated scene geometry and novel views after applying transformations to specific objects [S1, unofficial].

### Data Structures and Network Layout
The core network is an MLP that takes positional encodings of 3D location and viewing direction as input [S1, unofficial].

**Network Architecture:**
The MLP processes the concatenated positional encodings [S1, unofficial]. The layer dimensions are:
1.  Input: concatenated positional encodings of location and direction [S1, unofficial].
2.  128 units
3.  256 units
4.  256 units
5.  256 units
6.  256 units
7.  256 units
8.  256 units
9.  256 units
10. 256 units
11. 256 units
12. 128 units (bottleneck)
13. Branching outputs:
    *   Volume Density $\sigma \in \mathbb{R}^1$ (function of location only) [S1, unofficial].
    *   Object Code $\mathbf{o} \in \mathbb{R}^{H+1}$ (function of location only) [S1, unofficial].
    *   Color $\mathbf{c} \in \mathbb{R}^3$ (function of location and viewing direction) [S1, unofficial].

**Parameters:**
*   $H$: Predefined number of objects. Determines the channel dimension of the predicted object code tensor (excluding the background/empty class) [S1, unofficial].
*   $T$: Number of ground truth objects. Determines the channel dimension of the ground truth label tensors [S1, unofficial].
*   $L$: Number of training images [S1, unofficial].
*   $U, V$: Spatial width and height of the 2D object prediction and ground truth label images [S1, unofficial].

### Algorithm Steps

1.  **Positional Encoding:**
    Compute positional encoding $\text{PE}(x, y, z)$ for the 3D query point $\mathbf{p} = (x, y, z)$ and $\text{PE}(\theta, \phi)$ for the viewing direction $\mathbf{v} = (\theta, \phi)$ [S1, unofficial].

2.  **Forward Pass (Object Field & Radiance Field):**
    Feed the concatenated encodings into the MLP [S1, unofficial]. The network outputs:
    *   $\sigma(\mathbf{p})$: Volume density [S1, unofficial].
    *   $\mathbf{o}(\mathbf{p})$: Object code vector of size $H+1$ [S1, unofficial].
    *   $\mathbf{c}(\mathbf{p}, \mathbf{v})$: Color [S1, unofficial].

3.  **2D Projection and Matching (Supervision):**
    During training, project the 3D object codes to 2D image planes to generate predicted 2D object masks [S1, unofficial].
    *   Generate $L$ images of 2D object predictions $\{I_1 \dots I_L\}$, where $I_l \in \mathbb{R}^{U \times V \times (H+1)}$ [S1, unofficial].
    *   Reshape the first $H$ channels of the prediction for image $l$ into a matrix $M \in \mathbb{R}^{N \times H}$, where $N = U \times V$ [S1, unofficial].
    *   Reshape the ground truth labels $\bar{I}_l \in \mathbb{R}^{U \times V \times T}$ into a matrix $\bar{M} \in \mathbb{R}^{N \times T}$ [S1, unofficial].
    *   Use the Hungarian algorithm to associate each ground truth 2D object mask with a unique predicted 2D object mask according to Soft Intersection-over-Union (sIoU) and Cross-Entropy Score (CES) [S1, unofficial].

4.  **Loss Computation:**
    Optimize the network using multiple carefully designed loss functions under the supervision of color images with 2D object masks only [S1, unofficial]. Apply loss functions $\ell^{3d}_{empty} + \ell^{3d}_{obj}$ to jointly learn correct codes for empty 3D points and object points [S1, unofficial].

5.  **Object Manipulation (Inverse Query):**
    To edit a specific object:
    *   Identify the target object code [S1, unofficial].
    *   Apply the desired transformation (translation, rotation, scaling, deformation) to the coordinates of points belonging to that object [S1, unofficial].
    *   **Tackle Visual Occlusions:** Execute a lightweight inverse query algorithm to automatically edit the scene geometry [S1, unofficial]. This step explicitly handles object collisions and visual occlusions without evaluating dense 3D points from implicit fields explicitly, which would be inefficient [S1, unofficial].
    *   Render the new view using the transformed coordinates and the learned radiance field [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_freq_bands=6):
    """Standard sinusoidal positional encoding [G]."""
    scales = np.array([2**i for i in range(num_freq_bands)])
    x = np.expand_dims(x, axis=-1) * scales
    return np.concatenate([np.sin(x), np.cos(x)], axis=-1).flatten()

def mlp_forward(x, weights):
    """Standard feedforward MLP pass [G]."""
    for W, b in weights:
        x = np.maximum(0, x @ W + b)
    return x

def concat(a, b):
    return np.concatenate([a, b], axis=-1)

def compute_siou(pred_mask, gt_mask):
    """Soft Intersection over Union. Source does not give exact formula [S1, unofficial]."""
    intersection = np.sum(pred_mask * gt_mask)
    union = np.sum(pred_mask) + np.sum(gt_mask) - intersection
    return intersection / (union + 1e-6)

def compute_cross_entropy(pred_mask, gt_mask):
    """Cross-Entropy Score. Source does not give exact formula [S1, unofficial]."""
    return -np.sum(gt_mask * np.log(pred_mask + 1e-6))

def compute_matching_loss(pred_objects, gt_masks, row_ind, col_ind):
    """Compute loss from matched pairs. Source does not give exact loss formula [S1, unofficial]."""
    loss = 0.0
    for r, c in zip(row_ind, col_ind):
        loss += compute_siou(pred_objects[r], gt_masks[c])
    return loss

def apply_transformation(points, transformation):
    """Apply transformation matrix to points. Standard linear algebra [G]."""
    return points @ transformation.T

def tackle_visual_occlusions(transformed_points, original_points):
    """Lightweight inverse query algorithm to handle occlusions. Source does not give implementation details [S1, unofficial]."""
    return np.ones(len(transformed_points), dtype=bool)

def dm_nerf_forward(p, v, mlp_weights, H):
    pe_loc = positional_encoding(p)
    pe_view = positional_encoding(v)
    x = mlp_forward(concat(pe_loc, pe_view), mlp_weights)
    sigma = x[..., 0]
    o = x[..., 1:H+2]
    c = x[..., H+2:H+5]
    return sigma, o, c

def compute_2d_matching_loss(pred_3d_codes, gt_2d_masks, H, T):
    pred_objects = pred_3d_codes[:, :H]
    cost_matrix = np.zeros((H, T))
    for h in range(H):
        for t in range(T):
            # Hungarian algorithm minimizes cost, so we invert IoU and add CE
            cost_matrix[h, t] = 1 - compute_siou(pred_objects[:, h], gt_2d_masks[:, t]) + compute_cross_entropy(pred_objects[:, h], gt_2d_masks[:, t])
    # Use standard Hungarian algorithm solver [G]
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return compute_matching_loss(pred_objects, gt_2d_masks, row_ind, col_ind)

def manipulate_object(scene_points, target_object_code, transformation):
    mask = (scene_points['object_code'] == target_object_code)
    transformed_points = apply_transformation(scene_points['coords'][mask], transformation)
    occlusion_mask = tackle_visual_occlusions(transformed_points, scene_points['coords'])
    return transformed_points, occlusion_mask
```

### Edge Cases and Pitfalls
*   **No 3D Ground Truth:** Learning the object code faces the critical issue that no ground truth 3D object codes are available [S1, unofficial]. The method relies on 2D masks and carefully designed losses ($\ell^{3d}_{empty} + \ell^{3d}_{obj}$) to regularize empty space [S1, unofficial].
*   **Variable Object Count:** The number of total objects is variable, and there is no fixed order for objects [S1, unofficial]. The predefined $H$ must be sufficient to cover the maximum number of objects in the scene, with the $(H+1)$-th channel handling empty space [S1, unofficial].
*   **Occlusion Artifacts:** Manipulating originally occluded objects or parts may produce artifacts due to inaccuracies in the learned radiance fields [S1, unofficial]. These can be repaired by heuristics like surface continuity or better neural backbones [S1, unofficial].
*   **Lighting Discrepancies:** Lighting factors are not decomposed [S1, unofficial]. Consequently, illumination on edited objects may show discrepancies compared to non-manipulated scenes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The inverse query algorithm for manipulation is designed to be lightweight, avoiding the inefficiency of evaluating dense 3D points from implicit fields explicitly [S1, unofficial].
*   **Memory Complexity:** Depends on the MLP size and the storage of $L$ images and their 2D masks [S1, unofficial]. The object code adds a channel dimension of $H+1$ to the output [S1, unofficial].
*   **Performance:** Novel view rendering quality is clearly better than PointNeRF [S1, unofficial]. Quality decreases after manipulation compared to non-manipulation baselines, primarily due to undecomposed lighting factors [S1, unofficial].
*   **Strengths:** Simultaneous reconstruction, decomposition, and manipulation in a single pipeline from 2D images only [S1, unofficial]. Robust object decomposition [S1, unofficial].
*   **Limitations:** Cannot decompose lighting factors [S1, unofficial]. Manipulation of occluded parts may yield artifacts [S1, unofficial]. Requires predefined $H$ and 2D object masks for supervision [S1, unofficial].

## Background
DM-NeRF was published as a conference paper at ICLR 2023 [S1, unofficial]. It addresses the need for mixed reality applications where users desire to virtually manipulate objects in 3D scenes (e.g., moving a chair) from real-world images [S1, unofficial]. It builds upon the success of NeRF by adding an object field component to enable semantic decomposition and manipulation without explicit mesh extraction or 3D supervision [S1, unofficial].

## Sources
[S1] DM-NeRF: 3D Scene Geometry Decomposition and Manipulation from 2D Images, https://arxiv.org/abs/2208.07227v2, fetched 2026-10-26 (unofficial)
