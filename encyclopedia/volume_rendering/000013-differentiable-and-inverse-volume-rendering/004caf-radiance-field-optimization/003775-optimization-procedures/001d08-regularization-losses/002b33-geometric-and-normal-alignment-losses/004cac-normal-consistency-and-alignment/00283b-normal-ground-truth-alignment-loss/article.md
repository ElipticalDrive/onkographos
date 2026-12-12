# Normal Ground Truth Alignment Loss

Also called: Normal GT Alignment Loss, Normal GT Loss

## Overview
The Normal Ground Truth Alignment Loss is a regularization term in differentiable inverse rendering and radiance field optimization that enforces geometric consistency by minimizing the angular deviation between predicted surface normals and provided ground truth normals [S1][S2, unofficial]. It directly supervises geometry using external annotations, distinguishing it from [Normal Ray Alignment Loss](4202-normal-ray-alignment-loss.md) which aligns normals with viewing rays, and [Predicted Normal Loss](7713-predicted-normal-loss.md) which enforces consistency between rendered and predicted normals [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $\mathbf{n}_p$ (predicted normal vector), $\mathbf{n}_{gt}$ (ground truth normal vector), $w$ (scalar weight) [S1][S2, unofficial].
*   **Outputs:** $\mathcal{L}_{normal}$ (scalar loss value) [S1][S2, unofficial].

**Data Structures:**
*   Normals are represented as 3D vectors $(x, y, z)$ [G].
*   Ground truth normals correspond to the same spatial locations as the predicted normals [S1].

**Numbered Steps:**
1. Normalize predicted and ground truth vectors to unit length [G].
2. Compute the dot product between corresponding normalized vectors [G].
3. Apply the scalar weight to the angular deviation [G].
4. Average the loss over all sample points or pixels [G].

**Formulas:**
The primary formulation uses the weighted cosine similarity [S2, unofficial]:
$$ \mathcal{L}_{normal} = w \cdot (1 - \mathbf{n}_p \cdot \mathbf{n}_{gt}) $$
Where $\mathbf{n}_p \cdot \mathbf{n}_{gt}$ is the dot product of the two unit vectors, equivalent to $\cos(\theta)$ where $\theta$ is the angle between them [G]. The term $1 - \cos(\theta)$ ranges from $0$ (perfect alignment) to $2$ (opposite directions) [G].

An alternative formulation in inverse rendering literature uses the L1 norm of the inverse cosine [S1]:
$$ \mathcal{L}_{normal} = \left\| \cos^{-1} \left( \mathbf{N} \cdot \frac{\hat{\mathbf{N}}}{|\hat{\mathbf{N}}|} \right) \right\|_1 $$
Where $\mathbf{N}$ is the ground truth normal and $\hat{\mathbf{N}}$ is the predicted normal [S1]. The $L_1$ norm aggregates the angular error across all pixels or sample points [G].

**Parameters:**
*   $w$: Scalar weight controlling loss influence. Typical value is $1.0$ [S2, unofficial].
*   $\lambda_N$: Balances the normal loss against other terms in multi-task optimization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normal_ground_truth_alignment_loss(predicted_normals, ground_truth_normals, weight=1.0):
    # predicted_normals, ground_truth_normals: array of shape (N, 3)
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def norm(a): return (a[0]**2 + a[1]**2 + a[2]**2)**0.5
    
    loss_sum = 0.0
    count = 0
    for p, g in zip(predicted_normals, ground_truth_normals):
        p_hat = (p[0]/(norm(p)+1e-6), p[1]/(norm(p)+1e-6), p[2]/(norm(p)+1e-6))
        g_hat = (g[0]/(norm(g)+1e-6), g[1]/(norm(g)+1e-6), g[2]/(norm(g)+1e-6))
        d = dot(p_hat, g_hat)
        loss_sum += 1.0 - d
        count += 1
    return weight * (loss_sum / count)
```

**Edge Cases and Pitfalls:**
*   **Degenerate Normals:** If predicted normals have zero magnitude, normalization fails. A small epsilon ($10^{-6}$) is added to the denominator [G].
*   **Orientation Consistency:** Ground truth normals must be consistently oriented relative to predictions. Flipped normals will incur maximum loss [G].
*   **Missing GT:** In regions without ground truth normals, the loss should be masked out to prevent spurious gradients [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of pixels or sample points, as it involves element-wise dot products and reductions [G].
*   **Memory Complexity:** $O(N)$ to store the intermediate dot product tensor [G].
*   **Strengths:** Provides direct geometric supervision, which accelerates convergence and improves surface quality when high-quality ground truth normals are available [S1][S2, unofficial].
*   **Limitations:** Requires annotated normal maps, which are not always available in standard datasets. It does not enforce consistency in regions without GT [G].
*   **When to use:** Training on datasets with annotated normals where geometric accuracy is prioritized over photometric fidelity alone [G].

## Background
The Normal Ground Truth Alignment Loss originates from inverse rendering frameworks that jointly predict albedo, geometry, and lighting [S1]. It was introduced in the context of "Learning Indoor Inverse Rendering with 3D Spatially-Varying Lighting" [S1]. It is part of a multi-task loss formulation that includes albedo, depth, and lighting losses [S1].

## Sources
[S1] Learning Indoor Inverse Rendering with 3D Spatially-Varying Lighting, https://doi.org/10.1109/iccv48922.2021.01231, fetched 2026-10-26
[S2] JackZhouSz/tlir, https://github.com/JackZhouSz/tlir, fetched 2026-10-27 (unofficial)
