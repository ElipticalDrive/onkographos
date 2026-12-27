# Multiple Importance Sampling for Boundary Segments

Also called: MIS with Primary-Sample-Space Guiding

## Overview
This method combines Multiple Importance Sampling (MIS) with primary-sample-space guiding to estimate the boundary segment contribution in differentiable volume rendering, specifically addressing the issue where light-source sampling yields invalid directions due to occlusion [S1]. It differs from a full 5D MIS sampler by applying guiding separately to two mappings from a 2D primary sample space, thereby avoiding the computational expense of guiding a higher-dimensional space while maintaining unbiased estimation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The boundary segment function components $\hat{f}_B$, $\tilde{h}_S$, $\tilde{h}_D$; the error threshold $\epsilon$ for tree construction [S1].
*   **Output:** An unbiased estimator for the boundary integral [S1].

**Data Structures:**
Two K-d trees are built during preprocessing, one for each sampling strategy [S1]. Each node in the tree stores:
*   An axis-aligned bounding box (`aabb`) bounding the current region in the primary sample space [S1].
*   A first-order linear fit approximation of the target function within that box [S1].
*   A probability mass proportional to the integral of the first-order fit over the bounding box, used for discrete sampling of leaf nodes [S1].
*   A global list of leaf nodes is maintained to allow discrete sampling [S1].

**Numbered Steps:**

1.  **Preprocessing (Guiding):**
    Construct two K-d trees to approximate the target functions $\tilde{F}_{light}$ and $\tilde{F}_{dir}$ in a piecewise linear fashion [S1].
    *   Recursively split the axis-aligned bounding box along the axis with the maximum fitting error [S1].
    *   At each node, compute a first-order fit of the function within the current `aabb` [S1].
    *   If the fitting error exceeds $\epsilon$, split the box along the axis with the maximum error [S1].
    *   If the error is below $\epsilon$, make the node a leaf and add it to a global list [S1].
    *   During preprocessing, apply primary-sample-space guiding to both $\tilde{F}_{light}$ and $\tilde{F}_{dir}$ to obtain two probability densities $p_{light}$ and $p_{dir}$ approximately proportional to them [S1].

2.  **Render Time (Sampling):**
    Draw two independent sets of primary samples from the precomputed distributions [S1].
    *   Sample $(u_{1\_light}, u_{2\_light})$ with density $p_{light}$ [S1].
    *   Sample $(u_{1\_dir}, u_{2\_dir})$ with density $p_{dir}$ [S1].

3.  **Evaluation:**
    Compute the two unbiased estimators and combine them [S1]. The total estimator is the sum of the contributions from both sampling strategies:
    $$
    \text{Estimator} = \left\langle \frac{\tilde{F}_{light}(u_{1\_light}, u_{2\_light})}{p_{light}(u_{1\_light}, u_{2\_light})} \right\rangle + \left\langle \frac{\tilde{F}_{dir}(u_{1\_dir}, u_{2\_dir})}{p_{dir}(u_{1\_dir}, u_{2\_dir})} \right\rangle
    $$
    [S1]

**Formulas:**
The target functions for the two sampling strategies are defined as [S1]:

$$
\tilde{F}_{light}(u_1, u_2) = \hat{f}_B(\mathbf{p}_{0S}, \mathbf{p}_{0D}) J^{light}_B(u_1, u_2) \tilde{h}_S(\mathbf{p}_{0S}, \mathbf{p}_{0D}) \tilde{h}_D(\mathbf{p}_{0S}, \mathbf{p}_{0D})
$$

$$
\tilde{F}_{dir}(u_1, u_2) = \hat{f}_B(\mathbf{p}_{0S}, \mathbf{p}_{0D}) J^{dir}_B(u_1, u_2) \tilde{h}_S(\mathbf{p}_{0S}, \mathbf{p}_{0D}) \tilde{h}_D(\mathbf{p}_{0S}, \mathbf{p}_{0D})
$$

Where:
*   $\hat{f}_B(\mathbf{p}_{0S}, \mathbf{p}_{0D})$ is the boundary scattering function [S1].
*   $J^{light}_B$ is the Jacobian for light-source sampling of the boundary segment direction $\omega_B$ [S1].
*   $J^{dir}_B$ is the Jacobian for direct direction sampling of $\omega_B$ [S1].
*   $\tilde{h}_S$ and $\tilde{h}_D$ are terms appearing in the integrand [S1].
*   $\mathbf{p}_{0S}$ and $\mathbf{p}_{0D}$ are determined by $\omega_B$ via the specific sampling mappings [S1]. Note that $\mathbf{p}_{0S}$ and $\mathbf{p}_{0D}$ take different values in the two equations for the same primary sample, but within each estimator, they are consistent with the sampled $\omega_B$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class LeafNode:
    def __init__(self, aabb, fit, mass):
        self.aabb = aabb  # [min_x, max_x, min_y, max_y]
        self.fit = fit    # [offset, slope_x, slope_y]
        self.mass = mass

def compute_first_order_fit(func, aabb, num_samples=10):
    # [G] Standard least-squares linear regression over uniform samples in aabb
    # Returns (offset, slope_x, slope_y) and fitting error
    return [0.0, 0.0, 0.0], 0.0

def split_aabb(aabb, axis):
    # axis is 0 for x, 1 for y
    mid = (aabb[axis * 2] + aabb[axis * 2 + 1]) / 2.0
    aabb1 = list(aabb)
    aabb1[axis * 2 + 1] = mid
    aabb2 = list(aabb)
    aabb2[axis * 2] = mid
    return aabb1, aabb2

def build_kd_tree(target_function, aabb, epsilon):
    fit, error = compute_first_order_fit(target_function, aabb)
    if error > epsilon:
        errors = []
        for ax in range(2):
            _, err_ax = compute_first_order_fit(target_function, split_aabb(aabb, ax)[0])
            errors.append(err_ax)
        best_axis = max(range(2), key=lambda i: errors[i])
        aabb1, aabb2 = split_aabb(aabb, best_axis)
        return build_kd_tree(target_function, aabb1, epsilon) + build_kd_tree(target_function, aabb2, epsilon)
    else:
        # Probability mass proportional to the integral of the fit over the box
        width = aabb[1] - aabb[0]
        height = aabb[3] - aabb[2]
        mass = abs(fit[0] * width * height)
        return [LeafNode(aabb=aabb, fit=fit, mass=mass)]

def sample_from_distribution(leaves):
    total_mass = sum(leaf.mass for leaf in leaves)
    r = random.uniform(0, total_mass)
    cumulative = 0.0
    for leaf in leaves:
        cumulative += leaf.mass
        if r <= cumulative:
            u1 = leaf.aabb[0] + random.uniform(0, 1) * (leaf.aabb[1] - leaf.aabb[0])
            u2 = leaf.aabb[2] + random.uniform(0, 1) * (leaf.aabb[3] - leaf.aabb[2])
            return u1, u2
    leaf = leaves[-1]
    u1 = leaf.aabb[0] + random.uniform(0, 1) * (leaf.aabb[1] - leaf.aabb[0])
    u2 = leaf.aabb[2] + random.uniform(0, 1) * (leaf.aabb[3] - leaf.aabb[2])
    return u1, u2

def evaluate_F_light(u1, u2):
    # [S1] Not specified in sources: sample point on light source
    # [S1] Not specified in sources: compute boundary segment direction omega_B = normalize(x_0S - x_B)
    # [S1] Not specified in sources: check occlusion and return 0.0 if invalid
    # [S1] Not specified in sources: compute path points p_0S, p_0D
    # [S1] Not specified in sources: compute Jacobian for light sampling J_light
    # [S1] Not specified in sources: return f_hat_B * J_light * h_tilde_S * h_tilde_D
    return 0.0

def evaluate_F_dir(u1, u2):
    # [S1] Not specified in sources: sample direction directly omega_B
    # [S1] Not specified in sources: compute path points p_0S, p_0D
    # [S1] Not specified in sources: compute Jacobian for direct sampling J_dir
    # [S1] Not specified in sources: return f_hat_B * J_dir * h_tilde_S * h_tilde_D
    return 0.0

def evaluate_pdf_from_tree(u, tree_leaves):
    # [G] Standard lookup or interpolation over the discrete leaf distribution
    # Returns the probability density at point u
    return 1.0

def main_estimator():
    p_light_tree = build_kd_tree(F_tilde_light, [0, 1, 0, 1], epsilon)
    p_dir_tree = build_kd_tree(F_tilde_dir, [0, 1, 0, 1], epsilon)
    u_light = sample_from_distribution(p_light_tree)
    u_dir = sample_from_distribution(p_dir_tree)
    val_light = evaluate_F_light(u_light[0], u_light[1])
    pdf_light = evaluate_pdf_from_tree(u_light, p_light_tree)
    val_dir = evaluate_F_dir(u_dir[0], u_dir[1])
    pdf_dir = evaluate_pdf_from_tree(u_dir, p_dir_tree)
    return (val_light / pdf_light) + (val_dir / pdf_dir)
```

**Edge Cases and Pitfalls:**
*   **Occlusion:** When sampling $\omega_B$ by drawing a point $x_{0S}$ on a light source and setting $\omega_B = \text{normalize}(x_{0S} - x_B)$, the resulting direction may be invalid because the boundary segment would penetrate the object due to occlusion [S1]. The direct direction sampling strategy is used to mitigate this, as it can often produce valid directions where light-source sampling fails [S1].
*   **Parameter Dependence:** The domain of the boundary integral $\partial \hat{\Omega}$ generally depends on the scene parameter $\theta$, unlike the interior term [S1].

## Operating characteristics
*   **Complexity:** The preprocessing step involves building K-d trees to approximate the target functions [S1]. The render-time cost is dominated by the sampling and evaluation of the two estimators, which requires two sets of primary samples [S1].
*   **Comparison:** Unlike a full MIS sampler which guides a 5D primary sample space $(u_1, u_2, u_{2dir})$, this method applies primary-sample-space guiding separately to two mappings from a 2D primary sample space to avoid the expense of guiding the higher-dimensional space [S1].
*   **Strengths:** It effectively handles occlusion issues in complex lighting by combining light-source and direct direction sampling [S1]. It is more efficient than full 5D guiding [S1].
*   **Limitations:** It requires preprocessing to build the guiding trees. The validity of the light-source sampled direction must be checked [S1].

## Background
This method is part of the framework for efficient estimation of boundary integrals in path-space differentiable rendering [S1]. The specific technique of combining MIS with primary-sample-space guiding for boundary segments was introduced by Zhang et al. in 2020 [S1].

## Sources
[S1] Efficient estimation of boundary integrals for path-space differentiable rendering, https://doi.org/10.1145/3528223.3530080, fetched 2026-10-28
