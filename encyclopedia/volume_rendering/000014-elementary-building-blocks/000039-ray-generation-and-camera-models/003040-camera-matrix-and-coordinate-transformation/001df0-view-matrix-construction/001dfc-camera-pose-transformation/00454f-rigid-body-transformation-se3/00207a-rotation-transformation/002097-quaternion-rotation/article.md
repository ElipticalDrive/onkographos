# Quaternion Rotation

Also called: Quaternion Rotation of Vector, Quaternion-based vector rotation, Ray Rotation via Quaternion

## Overview
Quaternion Rotation computes the rotation of a 3D vector $v$ by a quaternion $q$, producing a rotated 3D vector $v'$ [S1, unofficial][S2, unofficial][S3, unofficial]. It applies rigid body rotations to points or directions in volume rendering pipelines [S3, unofficial][S4, unofficial]. It operates directly in quaternion algebra, avoiding intermediate matrix construction [G].

## How it works
**Inputs and Outputs:**
- Input: A quaternion $q$ of shape `(..., 4)` and a 3D vector $v$ of shape `(..., 3)` [S1, unofficial].
- Output: A 3D vector $v'$ representing the rotated vector [S1, unofficial][S2, unofficial][S3, unofficial].

**Data Structures:**
- Quaternion $q$: 4 floating-point values [S1, unofficial][S2, unofficial].
- Vector $v$: 3 floating-point values [S1, unofficial][S2, unofficial].

**Steps:**
1. **Normalization:** Unconditionally normalize $q$: $q \leftarrow q / \|q\|$ [S3, unofficial].
2. **Decomposition:** Extract the scalar part $s = w$ and the vector part $\mathbf{u} = (x, y, z)$ from $q$ [S2, unofficial].
3. **Compute Term $a$:** Calculate $a = \mathbf{u} \cdot (\text{dot}(\mathbf{u}, v) \times 2.0)$ [S2, unofficial].
4. **Compute Term $b$:** Calculate $b = v \cdot ((s^2) - \text{dot}(\mathbf{u}, \mathbf{u}))$ [S2, unofficial].
5. **Compute Term $c$:** Calculate $c = \text{cross}(\mathbf{u}, v) \times (2.0 \times s)$ [S2, unofficial].
6. **Result:** $v' = a + b + c$ [S2, unofficial].

**Alternative Algebraic Form:**
The rotation can also be viewed as treating $v$ as a pure quaternion $v_q = (0, v_x, v_y, v_z)$ and computing $v'_q = q \otimes v_q \otimes q^*$, then extracting the first three components [S3, unofficial]. The conjugate $q^*$ is $(w, -x, -y, -z)$ [G]. An equivalent cross-product-only expansion is provided in [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quaternion_rotate_vector(q: list[float], v: list[float]) -> list[float]:
    # 1. Normalize q
    norm_sq = q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2
    norm = norm_sq**0.5
    s = q[0] / norm
    ux, uy, uz = q[1] / norm, q[2] / norm, q[3] / norm
    vx, vy, vz = v[0], v[1], v[2]

    # 2. Compute terms per [S2, unofficial]
    dot_uv = ux * vx + uy * vy + uz * vz
    dot_uu = ux * ux + uy * uy + uz * uz

    a_x = ux * (dot_uv * 2.0)
    a_y = uy * (dot_uv * 2.0)
    a_z = uz * (dot_uv * 2.0)

    factor_b = (s * s) - dot_uu
    b_x = vx * factor_b
    b_y = vy * factor_b
    b_z = vz * factor_b

    factor_c = 2.0 * s
    cross_uv_x = uy * vz - uz * vy
    cross_uv_y = uz * vx - ux * vz
    cross_uv_z = ux * vy - uy * vx
    c_x = cross_uv_x * factor_c
    c_y = cross_uv_y * factor_c
    c_z = cross_uv_z * factor_c

    return [a_x + b_x + c_x, a_y + b_y + c_y, a_z + b_z + c_z]
```

**Edge Cases and Pitfalls:**
- **Non-unit Quaternion:** The method unconditionally normalizes $q$ first to prevent incorrect scaling [S3, unofficial].
- **Precision:** For very small rotations, standard floating-point arithmetic is stable. However, repeated rotations should be re-normalized to prevent drift [G].
- **Input Format:** Ensure $q$ is in the format $(w, x, y, z)$ consistently with the implementation [G].

## Subtopics

### [Quaternion to SO3 Conversion](2305-quaternion-to-so3-conversion.md)
This method converts a 4D unit quaternion $q = (w, x, y, z)$ into a $3 \times 3$ rotation matrix $R \in SO(3)$. It solves the problem of representing a 3D rotation in a format compatible with standard linear algebra operations, such as transforming camera poses or rotating 3D points in volume rendering pipelines. It sets itself apart from [Quaternion Operations](3474-quaternion-operations.md) by directly computing the orthogonal matrix elements without intermediate cross products.

### [Quaternion Operations](3474-quaternion-operations.md)
This method implements the quaternion conjugate, quaternion multiplication, and vector rotation operations used to transform coordinates in volume rendering pipelines. It exposes the underlying algebraic steps rather than abstracting them into a single rotation call.

#### Axis Extraction from Quaternion
To extract the local axes of a rotated frame (e.g., for Gaussian Splatting), apply the quaternion rotation to the canonical basis vectors [S4, unofficial]:
- **X-axis:** Apply `quatVec(q, (1, 0, 0))` to get the rotated X-axis [S4, unofficial].
- **Y-axis:** Apply `quatVec(q, (0, 1, 0))` to get the rotated Y-axis [S4, unofficial].
- **Z-axis:** Apply `quatVec(q, (0, 0, 1))` to get the rotated Z-axis [S4, unofficial].
This allows reconstruction of the full rotation matrix columns from the quaternion [S4, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Not given in the sources.

**Measured Performance:**
- Not given in the sources.

**Strengths and Limitations:**
- Not given in the sources.

**When to Use:**
- Not given in the sources.

## Background
Quaternion rotation is used in volume rendering for camera pose transformations and rotating view directions [S3, unofficial][S4, unofficial]. Not given in the sources.

## Sources
[S1] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S2] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S3] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
[S4] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
