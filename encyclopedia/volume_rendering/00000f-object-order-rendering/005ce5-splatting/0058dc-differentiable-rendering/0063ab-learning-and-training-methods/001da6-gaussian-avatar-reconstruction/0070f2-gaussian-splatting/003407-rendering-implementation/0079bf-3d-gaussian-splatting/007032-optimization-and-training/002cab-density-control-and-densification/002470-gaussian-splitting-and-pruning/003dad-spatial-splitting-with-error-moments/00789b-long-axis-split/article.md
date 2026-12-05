# Long-Axis Split
## Overview
Long-Axis Split (LAS) is a deterministic densification technique for 3D Gaussian Splatting that replaces a large parent Gaussian with two smaller child Gaussians to reduce geometric distortion and accelerate optimization [S1]. Unlike the probabilistic sampling used in standard 3DGS splitting, LAS fixes child positions symmetrically along the parent's longest axis and analytically derives child scales to minimize the geometric difference between the pre-split and post-split states [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A parent Gaussian $G_p$ with mean $\mu_p$, covariance matrix $\Sigma_p$ (or scale $s_p$ and rotation $R_p$), opacity $\alpha_p$, and color $c_p$ [G]. Selection criteria based on gradient magnitude [S1].
*   **Output:** Two child Gaussians $G_{c1}, G_{c2}$ with parameters $\mu_{c1}, \Sigma_{c1}, \alpha_{c1}, c_{c1}$ and $\mu_{c2}, \Sigma_{c2}, \alpha_{c2}, c_{c2}$ [S1]. The parent $G_p$ is removed [S1].

**Data Structures:**
The Gaussian is represented by:
*   $\mu \in \mathbb{R}^3$: Position [G].
*   $\Sigma \in \mathbb{R}^{3 \times 3}$: Covariance matrix, decomposed into scale $s \in \mathbb{R}^3$ (log-scale) and rotation $q \in \mathbb{R}^4$ (quaternion) or rotation matrix $R \in SO(3)$ [G].
*   $\alpha \in [0, 1]$: Opacity [G].
*   $c \in \mathbb{R}^3$: Color [G].

**Selection Criteria:**
A Gaussian is selected for splitting if its average absolute coordinate gradient exceeds a threshold [S1]. The gradient is computed as [S1]:
$$
\frac{\partial L_k}{\partial \mu_{k,x}^i} = \sum_{j=1}^m \left| \frac{\partial L_j}{\partial \mu_{i,x}} \right|, \quad
\frac{\partial L_k}{\partial \mu_{k,y}^i} = \sum_{j=1}^m \left| \frac{\partial L_j}{\partial \mu_{i,y}} \right|
$$
where $L_k$ is the loss for view $k$, $\mu_{i,x}$ is the x-coordinate of Gaussian $i$, and $m$ is the number of views [S1]. The probability of splitting is proportional to this average edge-aware score [S1].

**Steps:**
1.  **Identify Longest Axis:** Compute the eigenvalues and eigenvectors of the parent covariance matrix $\Sigma_p$ [S1]. Let $v_{max}$ be the eigenvector corresponding to the largest eigenvalue (longest axis) [S1]. Let $L_0$ be the semi-length of this axis (derived from the scale parameter) [S1].
2.  **Determine Split Distance $d$:** Set the distance $d$ from the parent center to each child center [S1]. The constraint is $d \leq 0.5 L_0$ [S1]. The standard value is $d = 0.45 L_0$ [S1].
3.  **Compute Child Positions:** Place the two children symmetrically along $v_{max}$ with the parent center as the midpoint [S1]:
    $$
    \mu_{c1} = \mu_p - d \cdot v_{max}
    $$
    $$
    \mu_{c2} = \mu_p + d \cdot v_{max}
    $$
4.  **Compute Child Scales:**
    *   **Longest Axis:** The semi-length of the child's longest axis $L_s$ is set to [S1]:
        $$
        L_s = L_0 - d
        $$
    *   **Minor Axes:** The semi-lengths of the two minor axes $R_s$ are calculated to ensure the child endpoints lie on the original Gaussian surface [S1]:
        $$
        R_s = R_0 \cdot \sqrt{1 - \frac{d^2}{L_0^2}}
        $$
        where $R_0$ is the original minor axis semi-length [S1].
    *   Initialize the child scales $s_{c1}, s_{c2}$ using $L_s$ for the component along $v_{max}$ and $R_s$ for the components orthogonal to $v_{max}$ [S1]. The three axes of the child Gaussians are initialized with the same values as the original, then gradually optimized to become anisotropic [S1].
5.  **Set Opacity:** Set the opacity of both children to 60% of the parent's opacity to mitigate density distribution discrepancy [S1]:
    $$
    \alpha_{c1} = \alpha_{c2} = 0.6 \cdot \alpha_p
    $$
6.  **Set Color:** Copy the parent's color to both children [S1]:
    $$
    c_{c1} = c_{c2} = c_p
    $$
7.  **Replace Parent:** Remove $G_p$ from the scene and insert $G_{c1}$ and $G_{c2}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def long_axis_split(parent_gaussian, threshold):
    """
    Performs Long-Axis Split on a parent Gaussian.
    
    Args:
        parent_gaussian: Object with attributes .mu (3,), .cov (3x3), .alpha (float), .color (3,), .avg_abs_grad (float)
        threshold: float, minimum average absolute gradient to trigger split
        
    Returns:
        list of two child Gaussian objects, or None if not selected
    """
    # 1. Check selection criteria (gradient threshold) [S1]
    if parent_gaussian.avg_abs_grad < threshold:
        return None

    # 2. Decompose covariance to find longest axis [S1]
    eigenvalues, eigenvectors = np.linalg.eigh(parent_gaussian.cov)
    
    # Sort eigenvalues in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    v_max = eigenvectors[:, 0] # Longest axis direction [S1]
    L_0 = np.sqrt(eigenvalues[0]) # Semi-length of longest axis [S1]
    R_0 = np.sqrt(eigenvalues[1]) # Semi-length of first minor axis [S1]

    # 3. Determine split distance d [S1]
    # Constraint: d <= 0.5 * L_0
    # Standard value: d = 0.45 * L_0
    d = 0.45 * L_0
    
    # 4. Compute child positions [S1]
    mu_p = parent_gaussian.mu
    mu_c1 = mu_p - d * v_max
    mu_c2 = mu_p + d * v_max
    
    # 5. Compute child scales [S1]
    # Longest axis semi-length
    L_s = L_0 - d
    
    # Minor axis semi-length
    # Formula: R_s = R_0 * sqrt(1 - (d^2 / L_0^2))
    factor = np.sqrt(max(0.0, 1.0 - (d**2 / L_0**2)))
    R_s = R_0 * factor
    
    # Initialize child scales. 
    # The scale vector is typically log-scale in optimization, but here we define the geometric semi-axes.
    # We construct the new covariance matrices or scale vectors.
    # For simplicity, we define the new semi-axes lengths.
    # The rotation remains the same initially.
    
    # Child 1
    child1 = Gaussian()
    child1.mu = mu_c1
    child1.alpha = 0.6 * parent_gaussian.alpha
    child1.color = parent_gaussian.color
    
    # Child 2
    child2 = Gaussian()
    child2.mu = mu_c2
    child2.alpha = 0.6 * parent_gaussian.alpha
    child2.color = parent_gaussian.color
    
    # Set scales for children
    # The longest axis of the child is aligned with v_max
    # The minor axes are orthogonal to v_max
    # We need to construct the new covariance or scale/rotation representation.
    # Assuming a representation where scale is a vector s and rotation is R:
    # s_new = [L_s, R_s, R_s] in the local frame of the parent
    
    # Reconstruct covariance for children to ensure correct initialization
    # R_parent is the rotation matrix from parent_gaussian
    R_parent = eigenvectors # Columns are the axes
    
    # Construct new covariance matrices
    # Sigma_new = R * diag(s^2) * R^T
    # For child, the axes are the same as parent, but lengths change
    
    # Child 1 Covariance
    # The longest axis direction is v_max. The minor axes are the other two eigenvectors.
    # We keep the rotation basis but change the scale along v_max and the minor axes.
    # Actually, the formula implies the child's longest axis is still v_max?
    # "The three axes of the child Gaussians are initialized with the same values and then gradually optimized"
    # "Child longest axis semi-length: L_s ... Child minor axis semi-length: R_s"
    # This implies the orientation is fixed initially to the parent's orientation.
    
    # New scale vector in parent's local frame
    s_child_local = np.array([L_s, R_s, R_s])
    
    # Construct covariance
    # Sigma_c = R_parent @ diag(s_child_local**2) @ R_parent.T
    Sigma_c1 = R_parent @ np.diag(s_child_local**2) @ R_parent.T
    Sigma_c2 = Sigma_c1 # Symmetric
    
    child1.cov = Sigma_c1
    child2.cov = Sigma_c2
    
    return [child1, child2]
```

**Edge Cases and Pitfalls:**
*   **Overlap:** The children overlap slightly at the edges [S1]. This is acceptable because rendering weights near the edges are significantly lower than at the centers [S1].
*   **Precision:** Ensure $d \leq 0.5 L_0$ to maintain the geometric constraint [S1].
*   **Degenerate Input:** If the Gaussian is spherical ($L_0 \approx R_0$), the longest axis is arbitrary [G]. The method still applies, but the "longest axis" selection may be unstable [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per split operation, dominated by eigen-decomposition of a $3 \times 3$ matrix [G].
*   **Memory Complexity:** $O(1)$ additional memory per split (two new Gaussians, one removed) [G].
*   **Performance:** LAS introduces smaller splitting error compared to standard 3DGS splitting, leading to faster optimization convergence and higher final rendering quality (PSNR) [S1].
*   **Strengths:** Deterministic, minimizes geometric disturbance, accelerates optimization [S1].
*   **Limitations:** Only applicable to large Gaussians; requires gradient computation for selection [S1].
*   **When to use:** When densification is needed and geometric fidelity is critical [G]. It is used exclusively as the densification operation in the LAS method, replacing the clone/split mix of 3DGS [S1].

## Background
Long-Axis Split was introduced in "Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering" (2025) [S1]. It addresses the geometric perturbations caused by clone and split operations in 3DGS [S1]. The method is part of a broader set of improvements including Recovery-Aware Pruning, Multi-step Update, and Growth Control [S1].

## Sources
[S1] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
