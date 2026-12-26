# Custom Matrix Math Library

Also called: Native JavaScript Matrix Operations

## Overview
A lightweight, dependency-free implementation of 3D linear algebra routines designed to handle camera transformations, projection, and vector arithmetic natively within JavaScript or C++ environments [S1, unofficial][S2, unofficial]. It solves the problem of external library dependencies in constrained rendering pipelines by providing explicit, low-level matrix and vector operations [G]. It distinguishes itself from high-level graphics libraries by focusing on the specific matrix sizes (3x3, 4x4) and symmetry constraints common in camera models and voxel transformations, offering a minimal footprint suitable for native execution [G].

## How it works
**Inputs and Outputs:**
The library operates on 3D vectors (`Vector3d`) and 4x4 matrices (`mat4`) [S2, unofficial][S1, unofficial]. Inputs are typically camera parameters (eye position, target, up vector, field of view) or vector coordinates [G]. Outputs are transformed matrices or vectors ready for GPU upload or further computation [G].

**Data Structures:**
*   **`Vector3d`**: A struct or class containing three floating-point components: `x`, `y`, `z` [S2, unofficial].
*   **`mat4`**: A 16-element array (typically `Float32Array` in JavaScript) [S1, unofficial].

**Numbered Steps and Formulas:**
1.  **Perspective Projection Matrix Construction:**
    Generates a projection matrix for a symmetric frustum [G].
    Let $f = 1.0 / \tan(\text{fov} / 2)$, where $\text{fov}$ is the vertical field of view in radians [S1, unofficial].
    Let $\text{aspect} = \text{width} / \text{height}$ [G].
    Let $\text{near}$ and $\text{far}$ be the clipping plane distances [G].
    The output matrix `out` (16 floats) is initialized to zero, then populated as follows [S1, unofficial]:
    $$
    \begin{aligned}
    \text{out}[0] &= f / \text{aspect} \\
    \text{out}[5] &= f \\
    \text{out}[10] &= (\text{far} + \text{near}) / (\text{near} - \text{far}) \\
    \text{out}[11] &= -1.0 \\
    \text{out}[14] &= (2.0 \times \text{far} \times \text{near}) / (\text{near} - \text{far})
    \end{aligned}
    $$
    All other elements remain 0. This implementation assumes an OpenGL-style clip space convention where $z$ is mapped to $[-1, 1]$ logic but stored in the standard projection matrix layout [S1, unofficial].

2.  **LookAt Matrix Construction:**
    Constructs a view matrix transforming world coordinates to camera coordinates [G].
    Inputs: `eye` (camera position), `center` (look-at target), `up` (up vector).
    Steps [S1, unofficial]:
    1.  Compute forward vector $z$:
        $$
        \begin{aligned}
        z_0 &= \text{eye}_x - \text{center}_x \\
        z_1 &= \text{eye}_y - \text{center}_y \\
        z_2 &= \text{eye}_z - \text{center}_z
        \end{aligned}
        $$
        Normalize $z$: $len = 1 / \sqrt{z_0^2 + z_1^2 + z_2^2}$; $z_0 \*= len, z_1 \*= len, z_2 \*= len$ [S1, unofficial].
    2.  Compute right vector $x$ using cross product of `up` and $z$:
        $$
        \begin{aligned}
        x_0 &= \text{up}_y z_2 - \text{up}_z z_1 \\
        x_1 &= \text{up}_z z_0 - \text{up}_x z_2 \\
        x_2 &= \text{up}_x z_1 - \text{up}_y z_0
        \end{aligned}
        $$
        Normalize $x$: $len = 1 / \sqrt{x_0^2 + x_1^2 + x_2^2}$; $x_0 \*= len, x_1 \*= len, x_2 \*= len$ [S1, unofficial].
    3.  Compute true up vector $y$ using cross product of $z$ and $x$:
        $$
        \begin{aligned}
        y_0 &= z_1 x_2 - z_2 x_1 \\
        y_1 &= z_2 x_0 - z_0 x_2 \\
        y_2 &= z_0 x_1 - z_1 x_0
        \end{aligned}
        $$
        (Note: $y$ is already normalized if $x$ and $z$ are orthonormal) [G].
    4.  Fill the matrix `out` (column-major):
        $$
        \begin{bmatrix}
        x_0 & y_0 & z_0 & 0 \\
        x_1 & y_1 & z_1 & 0 \\
        x_2 & y_2 & z_2 & 0 \\
        -(x \cdot \text{eye}) & -(y \cdot \text{eye}) & -(z \cdot \text{eye}) & 1
        \end{bmatrix}
        $$
        Specifically:
        $$
        \begin{aligned}
        \text{out}[0] &= x_0, \text{out}[1] = y_0, \text{out}[2] = z_0, \text{out}[3] = 0 \\
        \text{out}[4] &= x_1, \text{out}[5] = y_1, \text{out}[6] = z_1, \text{out}[7] = 0 \\
        \text{out}[8] &= x_2, \text{out}[9] = y_2, \text{out}[10] = z_2, \text{out}[11] = 0 \\
        \text{out}[12] &= -(x_0 \text{eye}_x + x_1 \text{eye}_y + x_2 \text{eye}_z) \\
        \text{out}[13] &= -(y_0 \text{eye}_x + y_1 \text{eye}_y + y_2 \text{eye}_z) \\
        \text{out}[14] &= -(z_0 \text{eye}_x + z_1 \text{eye}_y + z_2 \text{eye}_z) \\
        \text{out}[15] &= 1
        \end{aligned}
        $$

3.  **Vector Arithmetic:**
    *   **Component-wise Multiplication:** $v \times w = (v_x w_x, v_y w_y, v_z w_z)$ [S2, unofficial].
    *   **Component-wise Division:** $v / w = (v_x / w_x, v_y / w_y, v_z / w_z)$ [S2, unofficial].
    *   **Dot Product:** $v \cdot w = v_x w_x + v_y w_y + v_z w_z$ [S2, unofficial].
    *   **Rotation (X-axis):** Rotating a vector by angle $\theta$ (converted to radians) around the X-axis [S2, unofficial]:
        $$
        \begin{aligned}
        y' &= \cos(\theta)y - \sin(\theta)z \\
        z' &= \sin(\theta)y + \cos(\theta)z
        \end{aligned}
        $$

**Parameters:**
Typical values for $\text{fov}$, $\text{near}$, and $\text{far}$ are Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Division by Zero:** In `mat4_look_at`, if `eye` equals `center`, the forward vector length is zero. If `up` is parallel to the forward vector, the right vector length is zero. These must be handled or will result in NaNs [G].
*   **Precision:** Using `Float32Array` (JavaScript) or `float` (C++) may introduce precision errors in large-scale transformations. For volume rendering with high-resolution voxel grids, accumulated errors in matrix multiplications can cause misalignment [G].
*   **Matrix Layout:** The implementation uses column-major order, which is standard for OpenGL/WebGL. If integrating with APIs expecting row-major order (e.g., DirectX, some CPU-side math libraries), the matrix must be transposed [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mat4_create():
    """Returns an identity matrix as a list of 16 floats."""
    return [1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0]

def mat4_perspective(out, fov, aspect, near, far):
    """
    Computes a perspective projection matrix.
    out: list of 16 floats (modified in place).
    fov: vertical field of view in radians.
    aspect: width / height.
    near, far: clipping plane distances.
    """
    out[:] = [0.0] * 16
    f = 1.0 / math.tan(fov / 2.0)
    out[0] = f / aspect
    out[5] = f
    out[10] = (far + near) / (near - far)
    out[11] = -1.0
    out[14] = (2.0 * far * near) / (near - far)
    return out

def mat4_look_at(out, eye, center, up):
    """
    Computes a view (look-at) matrix.
    out: list of 16 floats (modified in place, column-major).
    eye, center, up: lists/tuples of 3 floats (x, y, z).
    """
    z0 = eye[0] - center[0]
    z1 = eye[1] - center[1]
    z2 = eye[2] - center[2]
    len_z = math.sqrt(z0*z0 + z1*z1 + z2*z2)
    if len_z == 0:
        raise ValueError("Eye and center are identical")
    inv_len_z = 1.0 / len_z
    z0 *= inv_len_z
    z1 *= inv_len_z
    z2 *= inv_len_z
    
    x0 = up[1]*z2 - up[2]*z1
    x1 = up[2]*z0 - up[0]*z2
    x2 = up[0]*z1 - up[1]*z0
    len_x = math.sqrt(x0*x0 + x1*x1 + x2*x2)
    if len_x == 0:
        raise ValueError("Up vector is parallel to forward vector")
    inv_len_x = 1.0 / len_x
    x0 *= inv_len_x
    x1 *= inv_len_x
    x2 *= inv_len_x
    
    y0 = z1*x2 - z2*x1
    y1 = z2*x0 - z0*x2
    y2 = z0*x1 - z1*x0
    
    out[0] = x0; out[1] = y0; out[2] = z0; out[3] = 0.0
    out[4] = x1; out[5] = y1; out[6] = z1; out[7] = 0.0
    out[8] = x2; out[9] = y2; out[10] = z2; out[11] = 0.0
    out[12] = -(x0*eye[0] + x1*eye[1] + x2*eye[2])
    out[13] = -(y0*eye[0] + y1*eye[1] + y2*eye[2])
    out[14] = -(z0*eye[0] + z1*eye[1] + z2*eye[2])
    out[15] = 1.0
    return out

def vec3_rotate_x(v, theta_deg):
    """
    Rotates a 3D vector around the X-axis.
    v: list of 3 floats.
    theta_deg: rotation angle in degrees.
    Returns new list of 3 floats.
    """
    theta_rad = theta_deg * (math.pi / 180.0)
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    y = v[1]
    z = v[2]
    new_y = cos_t * y - sin_t * z
    new_z = sin_t * y + cos_t * z
    return [v[0], new_y, new_z]
```

## Subtopics

### [Matrix Norms & Utilities](3938-matrix-norms-utilities.md)
Provides fundamental arithmetic operations, data structures, and norm calculations required for 3D transformations in volume rendering [G]. It implements explicit linear algebra routines for 3x3 and 4x4 matrices, including Frobenius norms, off-diagonal norms, and matrix-vector products. It distinguishes itself from high-level graphics libraries by providing lightweight, explicit implementations suitable for native JavaScript or C++ environments without external dependencies, focusing on the specific matrix sizes (3x3, 4x4) and symmetry constraints common in camera models and voxel transformations [G].

### [Scaling Matrix Construction](4126-scaling-matrix-construction.md)
Constructs a 4x4 scaling matrix for a scalar or 4D vector `s`. It solves the problem of applying uniform or anisotropic scaling to 3D geometry within a custom matrix math library [G]. It differs from [Scaling and Rotation Matrix Construction](7986-scaling-and-rotation-matrix-construction.md) by excluding rotation, and from [Transformation Matrix Construction](12879-transformation-matrix-construction.md) by excluding translation [G].

### 3D Vector Math Primitives
Implements component-wise multiplication and division for 3D vectors, as well as axis-specific rotation functions (e.g., `rotate_x`) [S2, unofficial]. These primitives serve as the foundational building blocks for higher-level transformations like the LookAt matrix [G].

## Operating characteristics
*   **Time Complexity:** Matrix construction (Perspective, LookAt) is $O(1)$ with a small constant factor (approx. 20-30 floating-point operations). Vector operations are $O(1)$ [G].
*   **Memory Complexity:** $O(1)$ per matrix/vector instance. The library avoids dynamic allocation by using fixed-size arrays (16 floats for mat4, 3 floats for vec3) [G].
*   **Performance:** The implementation uses a custom math library (absence of external libraries) and utilizes `Float32Array` for packing data [S1, unofficial].
*   **Strengths:** Zero dependencies, minimal memory footprint, easy integration into WebGL 2 pipelines via `gl.drawElementsInstanced` [S1, unofficial].
*   **Limitations:** Lacks advanced features like matrix inversion, decomposition, or quaternion support found in full-featured libraries. Precision is limited to single-precision floats by default in the JavaScript implementation [G].
*   **When to Use:** When embedding 3D math in a browser-based volume renderer or a C++ SDF renderer where external dependencies are undesirable or prohibited [G].
*   **When Not to Use:** For complex scene graphs requiring frequent matrix inversions or when double-precision is required for numerical stability in large-scale simulations [G].

## Background
The custom matrix math library originates from a WebGL 2 application that renders hundreds of thousands of cubes using hardware instancing [S1, unofficial]. It was developed to handle 3D transformations natively in JavaScript without relying on external math libraries, optimizing for performance and bundle size [S1, unofficial]. A similar, independent implementation exists in a C++ SDF renderer project, which provides vector math primitives for SDF rendering [S2, unofficial]. These implementations highlight a trend in niche graphics applications to roll lightweight, specialized math utilities rather than importing heavy general-purpose libraries [G].

## Sources
[S1] evjapont-hash/CubeWorld-Canyon, https://github.com/evjapont-hash/CubeWorld-Canyon, fetched 2026-10-26 (unofficial)
[S2] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
