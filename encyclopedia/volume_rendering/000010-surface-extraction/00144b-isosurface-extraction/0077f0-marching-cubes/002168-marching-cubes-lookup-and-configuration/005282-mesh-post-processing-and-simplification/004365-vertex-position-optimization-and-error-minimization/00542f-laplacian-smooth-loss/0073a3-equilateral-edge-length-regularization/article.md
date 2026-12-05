# Equilateral Edge Length Regularization

Also called: Edge Length Variance Regularization

## Overview
Equilateral Edge Length Regularization is a mesh post-processing technique that penalizes the variance of edge lengths on an extracted surface to encourage equilateral triangles, which are preferred for applications like physics simulation [S1]. Unlike rigid isosurface methods such as Marching Cubes (MC) or DMTet, which suffer significant geometric degradation (e.g., increased Chamfer Distance) when applying this regularizer, flexible representations like FlexiCubes can adapt their topology to maintain high reconstruction quality while improving triangle metrics [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A mesh $M$ extracted from a scalar field (typically via FlexiCubes, MC, or DMTet), defined by vertices $V$, edges $E$, and triangles $T$ [S1].
- **Output:** Optimized vertex positions $V'$ that minimize the regularization loss [S1].

**Data Structures:**
- $E$: Set of all unique edges in the mesh, stored as pairs of vertex indices.
- $T$: Set of all triangles in the mesh, stored as triplets of vertex indices.
- $|e|$: Euclidean length of edge $e$.

**Formulas:**
The average edge length $\bar{e}$ is computed as the mean of the squared edge lengths:
$$ \bar{e} = \frac{1}{|E|} \sum_{e \in E} |e|^2 $$
The regularization loss $L_{edge}$ is the mean squared deviation of each edge length from this average:
$$ L_{edge} = \frac{1}{|T|} \sum_{t \in T, e \in t} (|e| - \bar{e})^2 $$
where $|T|$ is the number of triangles, and the inner sum iterates over the three edges of each triangle $t$ [S1].

**Parameters:**
- Pre-optimization steps: 1000 [S1].
- Post-optimization steps with regularization: 300 [S1].
- Maximum regularization weight: 100 [S1].

**Algorithm:**
1. **Pre-optimization:** Run optimization to reconstruct the input mesh without regularization for 1000 steps [S1].
2. **Regularized Optimization:** Continue optimization for an additional 300 steps using both reconstruction loss and regularization loss [S1].
3. **Weight Schedule:** Progressively increase the regularization weight from 0 to 100 during these 300 steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def equilateral_edge_length_regularization(mesh, reconstruction_loss_fn, steps_pre=1000, steps_post=300, max_weight=100, lr=0.01):
    """
    Optimizes mesh vertices to minimize edge length variance after initial reconstruction.
    
    Args:
        mesh: Object containing vertices V, edges E, and triangles T.
        reconstruction_loss_fn: Function returning reconstruction loss given current V.
        steps_pre: Number of steps without regularization.
        steps_post: Number of steps with regularization.
        max_weight: Maximum weight for the regularization term.
        lr: Learning rate for gradient descent.
        
    Returns:
        Optimized vertices V.
    """
    V = mesh.vertices.clone()
    E = mesh.edges
    T = mesh.triangles

    def compute_gradient(loss):
        # Standard automatic differentiation step [G]
        return loss.backward(retain_graph=True)

    # Step 1: Pre-optimization without regularization
    for step in range(steps_pre):
        loss_rec = reconstruction_loss_fn(V)
        V -= lr * compute_gradient(loss_rec)

    # Step 2 & 3: Regularized optimization with linearly increasing weight
    for step in range(steps_post):
        # Compute average edge length squared
        sum_sq_lengths = sum((V[e[0]] - V[e[1]]).norm() ** 2 for e in E)
        bar_e = sum_sq_lengths / len(E)

        # Compute regularization loss
        loss_reg = sum((V[e[0]] - V[e[1]]).norm() - bar_e) ** 2 for t in T for e in t.edges) / len(T)

        # Compute reconstruction loss
        loss_rec = reconstruction_loss_fn(V)

        # Linearly schedule weight from 0 to max_weight
        weight = max_weight * step / max(steps_post - 1, 1)

        # Total loss
        total_loss = loss_rec + weight * loss_reg

        # Backpropagate and update V
        V -= lr * compute_gradient(total_loss)

    return V
```

**Edge Cases and Pitfalls:**
- **Rigid Representations:** Applying this regularizer to Marching Cubes or DMTet causes significant drops in geometric quality (Chamfer Distance, Inaccurate Normals) because these representations lack the degrees of freedom to adapt to the objective [S1].
- **Degenerate Edges:** Edges with length 0 may cause numerical instability in gradients [G].

## Subtopics

### FlexiCubes
A flexible isosurface representation that supports gradient-based mesh optimization. It sets itself apart by allowing topology and vertex positions to adapt during optimization. Choose it when equilateral triangles are required without sacrificing reconstruction quality. See [FlexiCubes](52-flexicubes.md).

### Marching Cubes (MC)
A rigid isosurface extraction method based on a fixed voxel grid [S1]. It sets itself apart by having no degrees of freedom for post-extraction optimization [S1]. Choose it when extraction speed is prioritized over mesh quality tuning [S1]. See [Marching Cubes](52-marching-cubes.md).

### DMTet
A differentiable tetrahedron-based isosurface method. It sets itself apart by operating on a tetrahedral grid rather than a cubic one. Choose it for volumetric representations where slight geometric degradation under regularization is acceptable. See [DMTet](52-dmtet.md).

## Operating characteristics
**Time and Memory Complexity:**
- The regularization loss requires iterating over all edges and triangles, resulting in $O(|E| + |T|)$ complexity per optimization step [G].
- Memory overhead is minimal, storing only edge and triangle indices [G].

**Measured Performance:**
- On the test set (Table 4 in [S1]), FlexiCubes + Reg. achieves 0.39% Aspect Ratio > 4, 0.69% Radius Ratio > 4, and 0.24% Min Angle < 10°, compared to MC + Reg. (11.46%, 11.43%, 11.62%) and DMTet(80) + Reg. (0.29%, 0.46%, 0.26%) [S1].
- FlexiCubes + Reg. has a Chamfer Distance (CD) of 5.46, compared to MC + Reg. (8.56) and DMTet(80) + Reg. (6.69) [S1].

**Strengths and Limitations:**
- **Strengths:** Significantly improves triangle quality metrics (Aspect Ratio, Radius Ratio, Min Angle) for flexible representations [S1].
- **Limitations:** Incompatible with rigid representations like MC and DMTet, which suffer significant geometric quality drops [S1]. Requires a gradient-based optimization framework [S1].

**When to Use:**
- Use when equilateral triangles are required for downstream applications like physics simulation [S1].
- Use with flexible isosurface representations like FlexiCubes [S1].

**When Not to Use:**
- Do not use with Marching Cubes or DMTet if geometric accuracy (CD, Normals) is critical, as the regularizer degrades these metrics significantly [S1].

## Background
Equilateral Edge Length Regularization was introduced in the context of gradient-based mesh optimization for flexible isosurface extraction [S1]. It addresses the issue of thin or distorted triangles in extracted meshes, which are problematic for physics simulations [S1]. The method was evaluated alongside other regularizers in the FlexiCubes paper, demonstrating its effectiveness when combined with a flexible representation [S1].

## Sources
[S1] Flexible Isosurface Extraction for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2308.05371v1, fetched 2026-10-26
