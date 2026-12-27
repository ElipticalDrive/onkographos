# Static Disparity Loss
Also called: Inverse-depth disparity loss, Z-component disparity loss
## Overview
The Static Disparity Loss is a regularization term in differentiable volume rendering that enforces geometric consistency between corresponding points in static scenes [S1]. It constrains the z-component of the camera coordinate for volume-rendered points, prioritizing near-field accuracy by operating in the inverse-depth domain [S1]. Builds on [Depth Consistency Loss](16534-depth-consistency-loss.md) by focusing on the z-direction error rather than full projected depth matching [S1].
## How it works
The method ensures that the rendered depth of corresponding 3D points matches across views or frames, with higher weight given to closer objects [S1].

**Inputs:**
- Two corresponding 3D points in camera coordinates, obtained by volume rendering from different viewpoints [S1].
- The z-component of each point, $z_1$ and $z_2$ [S1].

**Outputs:**
- A scalar loss value $L_{s\_disp}$ [S1].

**Data Structures:**
- Points are represented as 3D vectors $(x, y, z)$ [G].
- Depth is stored as a scalar $z$ [G].

**Steps:**
1. **Volume Rendering:** Render the scene from two different viewpoints to obtain the 3D coordinates of corresponding points [S1].
2. **Extract Z-Component:** Retrieve the z-component of each point in the camera coordinate system [S1].
3. **Inverse-Depth Loss:** Compute the error in the inverse-depth domain to prioritize near points over far points [S1].

**Formulas:**
$$ L_{s\_disp} = \left| \frac{1}{z_1} - \frac{1}{z_2} \right| $$
[G] The inverse-depth transformation is applied to both $z_1$ and $z_2$ before computing the absolute difference.

**Parameters:**
- None explicitly defined in the source [S1]. The inverse-depth transformation acts as an implicit weighting mechanism [S1].

**Edge Cases and Pitfalls:**
- **Zero or Negative Depth:** If $z_1$ or $z_2$ is zero or negative (behind the camera), the inverse depth becomes undefined or infinite [G]. Clamp $z$ to a small positive epsilon (e.g., $10^{-6}$) before inversion [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def static_disparity_loss(z1: float, z2: float, epsilon: float = 1e-6) -> float:
    z1_clamped = max(z1, epsilon)
    z2_clamped = max(z2, epsilon)
    inv_z1 = 1.0 / z1_clamped
    inv_z2 = 1.0 / z2_clamped
    return abs(inv_z1 - inv_z2)
```
## Subtopics

### Dynamic Disparity Loss
Extends the static method to dynamic scenes by incorporating 3D scene flow [S1]. It retrieves corresponding points in 3D space, adds the estimated 3D scene flow to them, and calculates the difference of their z-components in the inverse-depth domain [S1]. It is chosen when scene motion is present, whereas the static variant assumes rigid or static geometry.

## Operating characteristics
- **Time Complexity:** $O(1)$ per point pair [G]. The computation involves basic arithmetic operations [G].
- **Memory Complexity:** $O(1)$ as it only requires storing two depth values [G].
- **Strengths:** Prioritizes near-field accuracy by weighting closer points more heavily in the inverse-depth domain [S1]. Computationally inexpensive [G].
- **Limitations:** Requires accurate correspondence estimation between frames or views [S1]. Does not resolve scale ambiguities on its own [G].
- **When to Use:** Use when near-field depth accuracy is prioritized and accurate 3D correspondences are available [S1].
- **When Not to Use:** Do not rely on it as the sole depth constraint in scenes with significant camera rotation, as additional monocular depth losses are required to prevent incorrect poses [S1].
## Background
The Static Disparity Loss was introduced in Robust Dynamic Radiance Fields [S1]. It is computed in the inverse-depth domain to prioritize near points over far points [S1]. It is used alongside reprojection loss and monocular depth loss within the same training framework [S1].
## Sources
[S1] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
