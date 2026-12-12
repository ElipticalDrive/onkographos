# Tetrahedral Regularization

Also called: Softplus Quality Regularizer

## Overview
Tetrahedral Regularization is a loss term added to the optimization of tetrahedral mesh representations to prevent elements from becoming inverted (negative volume) or degenerate (volume approaching zero) during gradient-based vertex optimization [S1, unofficial]. It distinguishes itself from sibling methods by using a smooth quality metric $Q$ passed through a Softplus function to ensure differentiability while penalizing geometric invalidity [S1, unofficial].

## How it works
**Inputs:** Vertex positions $p_0, p_1, p_2, p_3$ for each tetrahedron $t$ in the mesh $T$ [S1, unofficial].
**Outputs:** A scalar regularization loss value and its gradient with respect to vertex positions [S1, unofficial].

**Data Structures:**
*   **Tetrahedron:** Defined by 4 vertices, each a 3D vector $(x, y, z)$ [S1, unofficial].
*   **Edges:** 6 edges per tetrahedron, defined by pairs of vertex indices [S1, unofficial].

**Steps:**
1.  Compute the signed volume $V$ using the scalar triple product of vectors formed by the vertices [S1, unofficial].
2.  Compute the root-mean-square edge length $l_{rms}$ from the lengths of the 6 edges [S1, unofficial].
3.  Calculate the smooth quality measure $Q$ [S1, unofficial].
4.  Apply the Softplus function to the quality measure to generate the penalty [S1, unofficial].
5.  Sum the penalties over all tetrahedra and scale by weight $\lambda$ [S1, unofficial].

**Formulas:**
The signed volume $V$ is calculated as [S1, unofficial]:
$$V = \langle (p_3 - p_0), (p_1 - p_0) \times (p_2 - p_0) \rangle$$

The root-mean-square edge length $l_{rms}$ is calculated as [S1, unofficial]:
$$l_{rms} = \sqrt{\frac{1}{6} \sum_{i=0}^5 l_i^2}$$

The quality measure $Q$ is defined as [S1, unofficial]:
$$Q = 6\sqrt{2} \frac{V}{l_{rms}^3}$$

The Softplus function is [S1, unofficial]:
$$\text{Softplus}(x) = \frac{1}{\beta} \log(1 + \exp(\beta x))$$

The total loss is [S1, unofficial]:
$$\text{loss} = \text{loss}_{\text{img}} + \lambda \sum_{t \in T} \text{Softplus}(Q(t))$$
Note: The source text describes the regularization term as $\text{Softplus}(-Q)$ to penalize negative/degenerate volumes, but Eq. 21 explicitly writes $\text{Softplus}(Q(t))$ [S1, unofficial].

**Parameters:**
*   $\beta$: Controls the steepness of the penalty. Typical values are 10 or 100 [S1, unofficial].
*   $\lambda$: Weight of the regularization term. Typical value is 10 [S1, unofficial].

**Pitfalls:**
*   High learning rates or C0-continuity of the color field can cause vertex crossing, resulting in negative volume or near-zero volume [S1, unofficial].
*   Analytic derivatives of $Q$ with respect to vertex positions are complex and are computed automatically via SymPy, then implemented in GLSL [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tetrahedral_regularization_loss(tetrahedra, beta=10.0, lambda_weight=10.0):
    total_loss = 0.0
    for tet in tetrahedra:
        p0, p1, p2, p3 = tet
        v1 = [p1[i] - p0[i] for i in range(3)]
        v2 = [p2[i] - p0[i] for i in range(3)]
        v3 = [p3[i] - p0[i] for i in range(3)]
        cross = [v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0]]
        V = sum(v3[i] * cross[i] for i in range(3))
        edge_pairs = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
        sum_sq = 0.0
        for i, j in edge_pairs:
            diff = [tet[i][k] - tet[j][k] for k in range(3)]
            sum_sq += sum(d*d for d in diff)
        l_rms = math.sqrt(sum_sq / 6.0)
        if l_rms < 1e-9:
            Q = 0.0
        else:
            Q = 6.0 * math.sqrt(2.0) * V / (l_rms ** 3)
        x = Q
        if beta * x > 20:
            softplus_val = x
        elif beta * x < -20:
            softplus_val = math.exp(beta * x) / beta
        else:
            softplus_val = math.log(1.0 + math.exp(beta * x)) / beta
        total_loss += softplus_val
    return lambda_weight * total_loss
```

## Subtopics

### Shape Operator
The Shape Operator weights a tetrahedron's contribution based on its deviation from a regular tetrahedron to suppress degenerated elements in smoke volume rendering [S2, unofficial]. It modifies the effective density $\sigma(T)$ rather than adding a loss term, using an exponent $s \approx 0.5$ to control penalty strength [S2, unofficial]. Formula: $\text{shape}(T) = \left( \frac{12}{\sqrt{2}} \frac{\text{vol}(T)}{a^3} \right)^s$, where $a$ is the longest edge of a regular tetrahedron [S2, unofficial]. Effective density: $\sigma(T) = \frac{1}{|\text{vol}(T)|} \cdot T_s \cdot k \cdot \text{shape}(T)$ [S2, unofficial].

### Hexagonal Mesh Regularization
Hexagonal Mesh Regularization applies a loss term $L_h(S)$ to enforce equality of sides and centrosymmetry in hexagonal meshes for surface reconstruction [S3, unofficial]. It uses a sparse matrix $K$ derived from the mesh structure [S3, unofficial]. Formula: $L_h(S) = \sum_{i=1}^{n} \sum_{j=1}^{3} (2x_i - x_k - x'_{k'})^2$ [S3, unofficial]. Parameters: $\lambda_1 = 2$ in the initial phase, $\lambda'_1 = 4$ in the later phase [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of tetrahedra, as each tetrahedron's quality is computed independently [S1, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory per tetrahedron for intermediate calculations [S1, unofficial].
*   **Performance:** The regularizer effectively prevents mesh collapse during optimization, allowing for higher learning rates [S1, unofficial].
*   **Strengths:** Smooth differentiability enables gradient-based optimization; prevents inverted/degenerate elements which cause rendering artifacts [S1, unofficial].
*   **Limitations:** Requires careful tuning of $\beta$ and $\lambda$ [S1, unofficial].
*   **When to use:** When optimizing vertex positions of tetrahedral meshes using differentiable rendering [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Tetrahedral Regularization using the Softplus quality metric was introduced in the context of Differentiable Tetrahedral Volume Rendering (DiffTetVR) [S1, unofficial]. The quality metric $Q$ is attributed to Parthasarathy et al., citing Shewchuk's work on tetrahedral quality measures [S1, unofficial]. The method addresses the instability of C0-continuous color fields and high learning rates in neural rendering optimization [S1, unofficial].

## Sources
[S1] DiffTetVR: Differentiable Tetrahedral Volume Rendering, https://doi.org/10.48550/arxiv.2601.00114, fetched 2026-10-26 (unofficial)
[S2] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
[S3] FastMESH: Fast Surface Reconstruction by Hexagonal Mesh-based Neural Rendering, https://doi.org/10.48550/arxiv.2305.17858, fetched 2026-10-26 (unofficial)
