# Point to Camera Transformation
Also called: ptstocam

## Overview
Point to Camera Transformation maps 3D points from world coordinates into the local coordinate system of a camera, defined by its position and orientation [G]. It solves the problem of expressing scene geometry relative to the viewer, which is a prerequisite for ray generation and visibility testing [G]. It differs from [NDC Ray Transformation](905-ndc-ray-transformation.md) by operating on points rather than rays and stopping at camera space without projecting to the image plane, and from [3D Point Projection to 2D](3148-3d-point-projection-to-2d.md) by not performing perspective division or pixel coordinate mapping [G].

## How it works
**Inputs and Outputs:**
*   Input: A set of 3D points $\mathbf{P} = \{p_1, \dots, p_N\}$ in world coordinates, where each $p_i \in \mathbb{R}^3$ [G].
*   Input: The camera-to-world transformation matrix $M_{c2w}$, a $4 \times 4$ affine matrix [G].
*   Output: A set of 3D points $\mathbf{P}' = \{p'_1, \dots, p'_N\}$ in camera coordinates, where each $p'_i \in \mathbb{R}^3$ [G].

**Data Structures:**
*   $M_{c2w}$: A $4 \times 4$ matrix. It is composed of a $3 \times 3$ rotation submatrix $R$ and a $3 \times 1$ translation vector $t$ (the camera origin in world space), such that:
    $$
    M_{c2w} = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}
    $$
    The columns of $R$ represent the camera's local axes (Right, Up, Forward) expressed in world coordinates [G].

**Steps:**
1.  Extract the rotation matrix $R$ (the upper-left $3 \times 3$ block) and the translation vector $t$ (the upper-right $3 \times 1$ column) from $M_{c2w}$ [G].
2.  For each point $p_i$ in world coordinates:
    a. Compute the difference vector between the point and the camera origin: $v_i = p_i - t$ [S1, unofficial].
    b. Multiply by the transpose of the rotation part: $p'_i = R^T v_i$ [S1, unofficial].
    c. Store $p'_i$ as the point in camera coordinates [G].

**Formulas:**
The transformation for a single point $p$ is:
$$
p' = R^T (p - t)
$$
Where:
*   $p$ is the world coordinate point ($3 \times 1$) [G].
*   $t$ is the camera origin in world coordinates ($3 \times 1$), derived from the fourth column of $M_{c2w}$ [G].
*   $R$ is the $3 \times 3$ rotation matrix from $M_{c2w}$ [G].
*   $R^T$ is the transpose of $R$. Since $R$ is orthogonal (assuming a rigid body transformation), $R^T = R^{-1}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_to_camera(points, c2w_matrix):
    # Extract rotation and translation from the 4x4 c2w matrix
    R = c2w_matrix[:3, :3]
    t = c2w_matrix[:3, 3]
    # Compute difference from camera origin
    diff = points - t
    # Apply rotation transpose to transform to camera space
    points_camera = diff @ R.T
    return points_camera
```

**Parameters:**
*   Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Non-Orthogonal Rotation:** If $M_{c2w}$ does not represent a rigid transformation (i.e., $R$ is not orthogonal), $R^T$ is not the inverse [G]. The method assumes a valid camera pose where axes are orthonormal [G].
*   **Homogeneous Coordinates:** The input points are treated as 3D vectors [G]. If using homogeneous coordinates ($w=1$), the translation $t$ must be handled explicitly as shown, rather than multiplying by the full $4 \times 4$ matrix, because the transformation is a change of basis for the point relative to the origin [G]. Multiplying by the inverse world-to-view matrix $M_{w2v}$ yields the same result [G].

## Subtopics

### [World to Clip Space Conversion](2634-world-to-clip-space-conversion.md)
Converts a 3D world position into 2D screen-space pixel coordinates, enabling texture sampling and pixel location determination in camera space. It differs from [3D Point Projection to 2D](3148-3d-point-projection-to-2d.md) by explicitly constructing the view basis from camera orientation vectors and applying a manual perspective division based on field-of-view and aspect ratio, rather than relying on a pre-computed projection matrix. Choose when you need screen-space coordinates for rasterization [G].

### [3D Point Projection to 2D](3148-3d-point-projection-to-2d.md)
Transforms a set of 3D points from world or object coordinates into 2D image coordinates (pixel locations) for one or more camera views. It solves the problem of determining where 3D geometry appears in a specific camera's view, enabling visibility testing, feature retrieval, and depth map generation. Unlike [World to Clip Space Conversion](2634-world-to-clip-space-conversion.md), which prepares points for rasterization by mapping them to normalized device coordinates (NDC) and handling clipping planes, Point Projection typically focuses on the geometric mapping to pixel space and visibility (in-front-of-camera) checks, often without explicit clipping to the view frustum boundaries in the core projection step. Choose when you need to determine if a point is visible in a camera view [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of points [G]. Each point requires a vector subtraction and a matrix-vector multiplication (9 multiplications and 6 additions) [G].
*   **Memory Complexity:** $O(N)$ to store the output points [G]. The transformation matrix is constant size ($4 \times 4$) [G].
*   **Strengths:** Computationally efficient; directly uses the standard camera pose representation [G].
*   **Limitations:** Only transforms positions; does not handle directions (vectors) or rays directly without modification (directions use $R^T d$ without translation) [G].
*   **When to use:** When you need to express geometry in the camera's local frame for further processing (e.g., ray marching, depth calculation) [G].
*   **When not to use:** When you need screen-space coordinates (use [World to Clip Space Conversion](2634-world-to-clip-space-conversion.md)) or when you need to transform rays (use [NDC Ray Transformation](905-ndc-ray-transformation.md) or apply $R^T$ to directions only) [G].

## Background
This method is a fundamental linear algebra operation used in computer graphics and vision to change coordinate frames [G]. It is explicitly used in the NERF implementation to transform points relative to the camera pose [S1, unofficial].

## Sources
[S1] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
