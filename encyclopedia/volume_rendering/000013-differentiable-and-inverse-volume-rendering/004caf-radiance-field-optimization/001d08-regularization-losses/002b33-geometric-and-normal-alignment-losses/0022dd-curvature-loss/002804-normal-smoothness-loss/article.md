# Normal Smoothness Loss

Also called: Normal Continuity Loss, Normal Smoothness

## Overview
Normal Smoothness Loss is a regularization term used in differentiable volume rendering that encourages consecutive surface normals along a ray to be similar, thereby enforcing spatial smoothness in the predicted geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** The normal vector at the current sample point $\mathbf{n}_p$, the normal vector at the previous sample point along the same ray $\mathbf{n}_{prev}$, and a scalar weight $w$ [S1, unofficial].
- **Output:** A scalar loss value $L$ [S1, unofficial].

**Data Structures:**
The method requires tracking the normal vector at the previous sample point during the ray marching integration loop [S1, unofficial]. This state is not natively maintained by standard integrators and must be explicitly managed by a custom integrator wrapper [S1, unofficial].

**Steps:**
1. Retrieve the normal vector $\mathbf{n}_p$ at the current sample point $p$ [S1, unofficial].
2. Retrieve the normal vector $\mathbf{n}_{prev}$ at the previous sample point along the ray [S1, unofficial].
3. Compute the dot product between the two normalized normal vectors: $\mathbf{n}_p \cdot \mathbf{n}_{prev}$ [S1, unofficial].
4. Calculate the raw loss as $1.0 - (\mathbf{n}_p \cdot \mathbf{n}_{prev})$ [S1, unofficial].
5. Scale the result by the weight $w$ to obtain the final loss term $L$ [S1, unofficial].

**Formula:**
$$L = w \cdot (1 - \mathbf{n}_p \cdot \mathbf{n}_{prev})$$

Where:
- $L$ is the computed loss [S1, unofficial].
- $w$ is the scalar weight (typical value: 1.0) [S1, unofficial].
- $\mathbf{n}_p$ is the normal vector at the current sample point [S1, unofficial].
- $\mathbf{n}_{prev}$ is the normal vector at the previous sample point along the ray [S1, unofficial].

**Parameters:**
- **weight ($w$):** A float scalar multiplying the loss term. The typical or default value is 1.0 [S1, unofficial].

**Pitfalls:**
- **State Tracking:** The method requires tracking adjacent sample normals along a ray, which is not natively supported by standard integrators [S1, unofficial]. Implementation requires modifying the integration loop to store the previous normal [S1, unofficial].
- **Degenerate Cases:** If the previous sample is the first sample on the ray, $\mathbf{n}_{prev}$ is undefined [S1, unofficial]. A guard must be implemented to skip the loss calculation for the first sample or initialize $\mathbf{n}_{prev}$ appropriately [G].
- **Precision:** The dot product of normalized vectors should be clamped to $[-1, 1]$ before subtraction to avoid numerical artifacts resulting from floating-point inaccuracies [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_normal_smoothness_loss(normals, weight=1.0):
    """
    Computes the Normal Smoothness Loss for a batch of rays.
    Args:
        normals: A list of lists or array-like of shape (num_rays, num_samples, 3) containing surface normals.
        weight: Float scalar weight for the loss term.
    Returns:
        A scalar representing the mean loss over all rays and samples.
    """
    total_loss = 0.0
    valid_count = 0
    for ray_normals in normals:
        for i in range(1, len(ray_normals)):
            n_p = ray_normals[i]
            n_prev = ray_normals[i-1]
            # Dot product
            dot = n_p[0]*n_prev[0] + n_p[1]*n_prev[1] + n_p[2]*n_prev[2]
            # Clamp to [-1, 1] for numerical stability
            if dot > 1.0: dot = 1.0
            if dot < -1.0: dot = -1.0
            # Loss calculation
            loss = weight * (1.0 - dot)
            total_loss += loss
            valid_count += 1
    if valid_count > 0:
        return total_loss / valid_count
    return 0.0
```

## Subtopics

### Jacobian-based Normal Regularization
A regularization term that uses the Jacobian of the map of normals to regularize scene geometry, derived from differential geometry principles [S2, unofficial]. It differs from the basic smoothness loss by considering the spatial derivative of the normal field rather than just adjacent sample coherence [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Time:** Normals regularization is significantly slower than depth regularization. On an NVIDIA V100 GPU, normals regularization processes approximately 1100 rays/s, compared to ~5000 rays/s for depth regularization [S2, unofficial].
- **Memory:** Requires storing the normal vector from the previous sample for each ray during integration, adding minimal overhead to the integrator state [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Intended to enforce local geometric smoothness, reducing artifacts such as floaters or noisy surfaces in reconstructed radiance fields [S1, unofficial].
- **Limitations:** Computationally expensive compared to other regularization methods [S2, unofficial]. Requires custom integrator modifications to track previous sample normals [S1, unofficial].

**When to Use:**
- Use when enforcing spatial smoothness along ray paths is desired [S1, unofficial].

**When Not to Use:**
- Avoid when training speed is a primary constraint and depth regularization is sufficient [S2, unofficial].
- Avoid if the integrator cannot be easily modified to track previous sample states [S1, unofficial].

## Background
The concept of using normal smoothness as a regularization term in differentiable rendering has been explored in the context of NeRF optimization [S1, unofficial]. The specific formulation $L = w \cdot (1 - \mathbf{n}_p \cdot \mathbf{n}_{prev})$ is documented in the `tlir` codebase [S1, unofficial]. Additionally, differential geometry-based regularization, including Jacobian-based normal regularization, has been proposed in the context of RegNeRF and DiffNeRF to improve scene estimation from sparse views [S2, unofficial].

## Sources
[S1] JackZhouSz/tlir, https://github.com/JackZhouSz/tlir, fetched 2026-10-27 (unofficial)
[S2] Regularization of NeRFs using differential geometry, https://doi.org/10.48550/arxiv.2206.14938, fetched 2026-10-29 (unofficial)
