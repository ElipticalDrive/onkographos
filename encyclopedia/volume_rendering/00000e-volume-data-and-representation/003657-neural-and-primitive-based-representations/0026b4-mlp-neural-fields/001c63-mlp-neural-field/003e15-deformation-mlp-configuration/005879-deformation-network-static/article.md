# Deformation Network (Static)
## Overview
The Deformation Network (Static) is a neural module that maps 3D points from an original camera space to a canonical voxel space by predicting time-varying deformation vectors [S2]. It solves the problem of temporal alignment in dynamic scenes by ensuring that corresponding 3D points from different time steps map to the same position in the canonical space [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D point coordinates $\mathbf{p} = (x, y, z)$ and a time index $t_i$ [S2].
*   **Output:** A deformed 3D point $\mathbf{p}' = (x', y', z')$ in the canonical space [S2].

**Data Structures:**
*   **Grid Field:** A 3D feature grid storing latent features at voxel locations [S1, unofficial]. The exact interpolation method is not given in the sources [G].
*   **Static MLP:** A shallow Multi-Layer Perceptron (typically 2–3 layers) that takes grid features as input and outputs a 3D displacement vector [S1, unofficial][S2].

**Steps:**
1.  **Feature Query:** Query the grid field for features at the input 3D point coordinates $\mathbf{p}$ [S1, unofficial].
2.  **Displacement Prediction:** Pass the queried features through the static MLP to predict the time-varying deformation vector $\Delta \mathbf{p} = (\Delta x, \Delta y, \Delta z)$ [S1, unofficial][S2].
3.  **Deformation:** Add the displacement vector to the original coordinates to obtain the deformed point $\mathbf{p}'$ [S2].

**Formulas:**
$$ \mathbf{f} = \text{Grid}(\mathbf{p}) $$
$$ \Delta \mathbf{p} = \text{MLP}(\mathbf{f}) $$
$$ \mathbf{p}' = \mathbf{p} + \Delta \mathbf{p} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_static(grid, static_mlp, rays_pts_emb):
    """
    Deforms 3D points from camera space to canonical space.
    
    Args:
        grid: 3D feature grid lookup function
        static_mlp: Shallow MLP (2-3 layers) taking grid features and outputting 3D displacement
        rays_pts_emb: Tensor of shape (N, D) containing ray embeddings. 
                      The first 3 columns are the 3D coordinates (x, y, z).
    
    Returns:
        deformed_pts: Tensor of shape (N, 3) containing deformed 3D coordinates.
    """
    # Step 1: Query grid features at 3D point coordinates
    grid_feature = grid(rays_pts_emb[:, :3])
    # Step 2: Compute displacement using the static MLP
    dx = static_mlp(grid_feature)
    # Step 3: Return deformed points by adding displacement to original coordinates
    deformed_pts = rays_pts_emb[:, :3] + dx
    return deformed_pts
```

**Parameters:**
*   **MLP Depth:** 2 to 3 layers [S2].
*   **Loss Function (Static Part):** The static deformation is optimized using a composite loss:
    $$ \mathcal{L}^s = \mathcal{L}^s_c + \lambda_{\text{reproj}}^s \mathcal{L}_{\text{reproj}}^s + \lambda_{\text{disp}}^s \mathcal{L}_{\text{disp}}^s + \lambda_{\text{monodepth}}^s \mathcal{L}_{\text{monodepth}}^s $$
    where $\mathcal{L}^s_c$ is the color reconstruction loss, and the other terms are reprojection, disparity, and monodepth losses weighted by $\lambda$ [S2].

**Edge Cases and Pitfalls:**
*   **Precision:** Not given in the sources [G].
*   **Boundary Conditions:** Not given in the sources [G].

## Subtopics

### [ObjectNet Training](19834-objectnet-training.md)
ObjectNet Training introduces a category-specific prior by inserting a dedicated network (ObjectNet) before the PatchNet to regress patch latent codes and extrinsics from a shared object latent code. This architecture increases network capacity and establishes coarse geometric correspondences across different instances of the same category. It is distinct from standard PatchNet training by decoupling the object-level identity from patch-level details via a two-stage latent regression process.

### Deformation MLP
A neural network that deforms 3D points from the original camera space to a canonical voxel space, indicating that the voxel is a canonical space where corresponding 3D points from different times point to the same position [S2]. It typically consists of shallow MLPs (two to three layers) that enhance queried features from the canonical voxel to predict time-varying color and density [S2]. Most time-varying effects are carried out by the coordinate deformation MLP [S2]. The process involves: 1. Passing 3D coordinates $(x, y, z)$ and time index $t_i$ to a coordinate deformation MLP [S2]. 2. The MLP predicts 3D time-varying deformation vectors $(\Delta x, \Delta y, \Delta z)$ [S2]. 3. Adding these deformations to original coordinates to get deformed coordinates $(x', y', z')$ [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Efficiently handles dynamic scenes by mapping them to a canonical space, allowing temporal alignment of corresponding 3D points [S2].
*   **Limitations:** Not given in the sources [G].
*   **When to Use:** Suitable for dynamic view synthesis where a canonical representation can effectively align temporal data [S2].
*   **When Not to Use:** Not given in the sources [G].

## Background
The Deformation Network (Static) originates from research in dynamic radiance field reconstruction, specifically in methods that handle temporal information by mapping points to a canonical space [S2]. The approach was introduced in "Robust Dynamic Radiance Fields" (CVPR 2023) [S2]. It builds on the idea that dynamic scenes can be represented more efficiently if points from different times are aligned in a canonical coordinate system [S2].

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
