# SDF Smoothness Loss

Also called: Gradient Penalty Loss, SDF Gradient Regularization, Smooth Loss (Ls)

## Overview
SDF Smoothness Loss regularizes the reconstructed surface by penalizing the difference between the spatial gradients of the Signed Distance Function (SDF) at adjacent sampled points, thereby encouraging geometric smoothness [S1]. Unlike the Eikonal loss which enforces a unit-norm constraint on the gradient magnitude, this loss enforces continuity of the gradient across local neighborhoods [S1].

## How it works
**Inputs and Outputs:**
- Input: A set of sampled 3D points $\mathcal{X}$, the SDF network $d_\Omega(\mathbf{p})$, and a small perturbation vector $\varepsilon$ [S1].
- Output: A scalar loss value $\mathcal{L}_s$ [S1].

**Data Structures:**
- $\mathcal{X}$: Set of $N_{sm}$ query points $\mathbf{p}$ [S1].
- $d_\Omega(\mathbf{p})$: Scalar SDF value predicted by the MLP for point $\mathbf{p}$ [S1].
- $\nabla d_\Omega(\mathbf{p})$: Spatial gradient of the SDF at $\mathbf{p}$, computed via automatic differentiation [S1].

**Steps:**
1. For each point $\mathbf{p} \in \mathcal{X}$, compute the SDF gradient $\nabla d_\Omega(\mathbf{p})$ with respect to $\mathbf{p}$ [S1].
2. Compute a perturbed point $\mathbf{p}' = \mathbf{p} + \varepsilon$ [S1].
3. Compute the SDF gradient at the perturbed point $\nabla d_\Omega(\mathbf{p}')$ [S1].
4. Calculate the Euclidean distance between the two gradient vectors [S1].
5. Average these distances over all $N_{sm}$ points [S1].

**Formula:**
The smooth loss $\mathcal{L}_s$ is defined as [S1]:
$$ \mathcal{L}_s = \frac{1}{N_{sm}} \sum_{\mathbf{p} \in \mathcal{X}} \| \nabla d_\Omega(\mathbf{p}) - \nabla d_\Omega(\mathbf{p} + \varepsilon) \|_2 $$
where:
- $N_{sm}$ is the number of points used to compute the loss [S1].
- $\varepsilon$ is a small perturbation applied to the point [S1].
- $\nabla d_\Omega(\mathbf{p})$ is the gradient of the SDF output produced by the geometry MLP at $\mathbf{p}$ [S1].

**Parameters:**
- $\varepsilon$: Small perturbation magnitude. Not given in the sources.
- $N_{sm}$: Number of sampled points. Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient(f, x):
    # Automatic differentiation step to compute ∇f(x) [G]
    pass

def compute_sdf_smooth_loss(sdf_network, points, epsilon):
    # points: array of shape (N, 3)
    # epsilon: array of shape (3,) or (N, 3)
    
    # 1. Compute gradients at original points
    sdf_original = sdf_network(points)
    grad_original = compute_gradient(sdf_original, points)
    
    # 2. Compute perturbed points
    points_perturbed = points + epsilon
    
    # 3. Compute gradients at perturbed points
    sdf_perturbed = sdf_network(points_perturbed)
    grad_perturbed = compute_gradient(sdf_perturbed, points_perturbed)
    
    # 4 & 5. Calculate L2 distance and average
    diff = grad_original - grad_perturbed
    norms = [norm(d) for d in diff]
    loss = sum(norms) / len(norms)
    
    return loss
```

## Subtopics

### SDF Field Regularization
A variant for discrete SDF fields (e.g., on tetrahedral meshes) that uses normal smoothing via gradient alignment and K-nearest neighbor weighted averaging [S2, unofficial]. It expresses the gradient within a tetrahedron as a function of SDF values at vertices and spatial gradients of interpolation weights, then aligns these gradients with those of a smoothed SDF field [S2, unofficial]. The regularization term is [S2, unofficial]:
$$ \mathcal{L}_{reg} = 0.5 \sum_t \left(1 - \frac{\nabla sdf_t \cdot \nabla sdf_{t,smooth}}{\|\nabla sdf_t\| \|\nabla sdf_{t,smooth}\|}\right)^2 $$
where $\nabla sdf_t$ is the gradient in tetrahedron $t$, and $\nabla sdf_{t,smooth}$ is the gradient of the smoothed SDF [S2, unofficial]. It also employs a total variation loss on mesh edges [S2, unofficial]. Parameters include weight factors $w_{reg}$ and $w_{tv}$ [S2, unofficial].

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Strengths: Encourages geometric smoothness by penalizing gradient differences between adjacent points [S1].
- Limitations: Not given in the sources.

## Background
The SDF Smoothness Loss was introduced in the context of ray-distance volume rendering for neural scene reconstruction to address depth ambiguities and improve surface quality [S1].

## Sources
[S1] Ray-Distance Volume Rendering for Neural Scene Reconstruction, https://doi.org/10.1007/978-3-031-72630-9_22, fetched 2026-10-26
[S2] WACV 2025 Open Access Repository, https://openaccess.thecvf.com/content/WACV2025/html/Thomas_VortSDF_3D_Modeling_with_Centroidal_Voronoi_Tesselation_on_Signed_Distance_WACV_2025_paper.html, fetched 2026-10-30 (unofficial)
