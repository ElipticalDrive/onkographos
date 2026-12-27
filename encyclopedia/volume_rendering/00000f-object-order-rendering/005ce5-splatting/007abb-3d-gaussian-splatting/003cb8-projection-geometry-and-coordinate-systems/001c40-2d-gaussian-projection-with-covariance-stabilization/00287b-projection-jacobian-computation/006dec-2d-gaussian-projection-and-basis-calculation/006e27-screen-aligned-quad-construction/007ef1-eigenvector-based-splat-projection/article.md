# Eigenvector-Based Splat Projection

## Overview
This method renders 3D Gaussian splats as screen-aligned billboards oriented along the eigenvectors of the projected 2D covariance matrix, scaling the billboard axes by the square roots of the eigenvalues [S1, unofficial]. It differs from axis-aligned quad construction by rotating the splat to match the anisotropy of the projected Gaussian, providing a more accurate geometric representation in screen space [S1, unofficial].

## How it works
**Inputs:**
*   MVP matrix (Model-View-Projection) [S1, unofficial].
*   Gaussian attributes: position (world space), scale, rotation, color, opacity [S1, unofficial].
*   Vertex index within the 6-vertex quad [S1, unofficial].
*   Viewport scaling factor [S1, unofficial].

**Outputs:**
*   Clip-space/NDC position for rasterization [S1, unofficial].
*   Fragment opacity and color [S1, unofficial].

**Data Structures:**
*   `quadOffset`: A 2D vector representing the vertex's position relative to the quad center, derived directly from the vertex index within the 6-vertex quad [S1, unofficial].

**Steps:**

1.  **Project Position:** Transform the world-space position to clip space:
    $$ projectedPosition = MVP \times worldPos $$
    [S1, unofficial]

2.  **Extended Culling:** Discard the splat if it is outside an extended clip volume to avoid artifacts near the frustum boundaries [S1, unofficial]. The condition is:
    $$ |x| > 1.2 \times w \quad \lor \quad |y| > 1.2 \times w \quad \lor \quad |z| > 1.2 \times w $$
    where $x, y, z, w$ are the components of `projectedPosition` [S1, unofficial].

3.  **Normalize to NDC:** Convert to normalized device coordinates:
    $$ projectedPosition = projectedPosition / projectedPosition.w $$
    [S1, unofficial]

4.  **Compute 2D Covariance:** Extract the elements $a, b, c$ from the projected 2D covariance matrix $\Sigma_{2D} = \begin{pmatrix} a & b \\ b & c \end{pmatrix}$ [S1, unofficial].

5.  **Compute Eigenvalues:** Solve for the eigenvalues $\lambda_1, \lambda_2$ of $\Sigma_{2D}$:
    $$ \lambda_{1,2} = \frac{(a+c) \pm \sqrt{(a-c)^2 + 4b^2}}{2} $$
    [S1, unofficial]

6.  **Compute Major Axis Direction:** Calculate the direction of the major eigenvector:
    $$ diagonalVector = \text{normalize}\left( \begin{pmatrix} 1 \\ \frac{-a+b+\lambda_1}{b-c+\lambda_1} \end{pmatrix} \right) $$
    [S1, unofficial] Division by zero occurs if $b-c+\lambda_1 \approx 0$, requiring a fallback direction [G].

7.  **Compute Minor Axis Direction:** The minor axis is orthogonal to the major axis:
    $$ diagonalVectorOther = \begin{pmatrix} diagonalVector.y \\ -diagonalVector.x \end{pmatrix} $$
    [S1, unofficial]

8.  **Compute Axis Vectors:** Scale the axis directions by the square roots of the eigenvalues, clamped to a maximum size:
    $$ majorAxis = \min(3\sqrt{\lambda_1}, 1024) \times diagonalVector $$
    $$ minorAxis = \min(3\sqrt{\lambda_2}, 1024) \times diagonalVectorOther $$
    [S1, unofficial] Eigenvalues must be clamped to $\ge 0$ before the square root to handle numerical precision errors [G].

9.  **Offset Position:** Adjust the projected position based on the vertex's offset in the quad, scaled by the axis vectors and normalized by the viewport:
    $$ projectedPosition.xy += \frac{quadOffset.x \times majorAxis + quadOffset.y \times minorAxis}{viewport} $$
    [S1, unofficial] The division by `viewport` scales the axes to screen coordinates [S1, unofficial].

10. **Fragment Shader - Discard:** In the fragment shader, discard fragments outside the unit circle to create a circular/elliptical mask:
    $$ \text{if } dot(quadOffset, quadOffset) > 1.0 \text{ discard} $$
    [S1, unofficial]

11. **Compute Opacity:** Calculate the final alpha based on the distance from the center ($r = dot(quadOffset, quadOffset)$):
    $$ \alpha = \exp(-0.5 \times r) \times opacity $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def eigenvector_splat_projection(world_pos, mvp_matrix, quad_offset, viewport, cov2d, opacity):
    # 1. Project to clip space
    projected_position = mvp_matrix @ vec4(world_pos, 1.0)

    # 2. Extended Culling
    w = projected_position.w
    if abs(projected_position.x) > 1.2 * w or \
       abs(projected_position.y) > 1.2 * w or \
       abs(projected_position.z) > 1.2 * w:
        return None  # Cull

    # 3. Normalize to NDC
    projected_position /= w

    # 4. Compute 2D Covariance elements a, b, c
    a, b, c = cov2d[0,0], cov2d[0,1], cov2d[1,1]

    # 5. Compute Eigenvalues
    trace = a + c
    discriminant = sqrt((a - c)**2 + 4 * b**2)
    lambda1 = (trace + discriminant) / 2.0
    lambda2 = (trace - discriminant) / 2.0

    # Clamp eigenvalues to handle numerical precision
    lambda1 = max(lambda1, 0.0)
    lambda2 = max(lambda2, 0.0)

    # 6. Major Axis Direction
    denom = b - c + lambda1
    if abs(denom) < 1e-6:
        diagonal_vector = vec2(0.0, 1.0)  # Fallback for degenerate case [G]
    else:
        diagonal_vector = normalize(vec2(1.0, (-a + b + lambda1) / denom))

    # 7. Minor Axis Direction
    diagonal_vector_other = vec2(diagonal_vector.y, -diagonal_vector.x)

    # 8. Axis Vectors
    scale1 = min(3.0 * sqrt(lambda1), 1024.0)
    scale2 = min(3.0 * sqrt(lambda2), 1024.0)
    major_axis = scale1 * diagonal_vector
    minor_axis = scale2 * diagonal_vector_other

    # 9. Offset Position
    offset = (quad_offset.x * major_axis + quad_offset.y * minor_axis) / viewport
    projected_position.xy += offset

    return projected_position

def fragment_shader(quad_offset, opacity):
    # 10. Discard
    if dot(quad_offset, quad_offset) > 1.0:
        return None  # Discard fragment

    # 11. Compute Opacity
    r = dot(quad_offset, quad_offset)
    alpha = exp(-0.5 * r) * opacity
    return alpha
```
*Note: `vec2`, `vec4`, `normalize`, `dot`, `sqrt`, `exp`, `min`, `max` are standard math/vector operations [G].*

**Parameters:**
*   **Culling Factor:** 1.2 [S1, unofficial].
*   **Max Axis Size:** 1024 [S1, unofficial].
*   **Sigma Factor:** 3 (used in $3\sqrt{\lambda}$) [S1, unofficial].

**Edge Cases:**
*   **Degenerate Covariance:** If $b - c + \lambda_1 \approx 0$, the major axis direction calculation involves division by zero, requiring a fallback direction [G].
*   **Negative Eigenvalues:** Due to numerical precision, eigenvalues might be slightly negative, requiring clamping to 0 before the square root [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per splat for the projection and basis calculation [G].
*   **Memory Complexity:** $O(1)$ additional memory per splat for temporary variables [G].
*   **Strengths:** Accurately represents the orientation and anisotropy of the Gaussian in screen space, reducing aliasing and distortion compared to axis-aligned quads [S1, unofficial].
*   **Limitations:** Slightly higher computational cost than axis-aligned projection due to eigenvalue decomposition [G].
*   **When to use:** When high-quality rendering of anisotropic splats is required and the performance cost is acceptable [G].

## Background
This method is implemented in the WebGPU-based renderer for 3D Gaussian Splatting [S1, unofficial]. It is part of the splatting pipeline that constructs screen-aligned quads using eigenvector-based orientation [S1, unofficial].

## Sources
[S1] WebGPU-based renderer for 3D Gaussian Splatting, https://github.com/Scthe/gaussian-splatting-webgpu, fetched 2026-11-06 (unofficial)
