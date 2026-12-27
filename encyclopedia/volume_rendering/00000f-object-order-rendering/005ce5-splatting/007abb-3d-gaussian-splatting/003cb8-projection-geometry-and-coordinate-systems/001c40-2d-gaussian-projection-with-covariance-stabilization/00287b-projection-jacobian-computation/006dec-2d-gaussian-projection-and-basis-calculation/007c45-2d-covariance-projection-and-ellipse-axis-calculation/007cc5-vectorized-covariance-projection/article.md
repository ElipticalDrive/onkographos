# Vectorized Covariance Projection

Also called: ARM NEON Vectorized Covariance Projection, SIMD Gaussian Projection, Vectorized Transformation

## Overview
This method accelerates the computation of the projected 2D covariance matrix for 3D Gaussians by utilizing 128-bit SIMD instructions, specifically ARM NEON [S1, unofficial]. It solves the performance bottleneck of scalar matrix multiplications required for splatting, reducing computational latency significantly [S1, unofficial]. It differs from scalar implementations by processing four Gaussians simultaneously in quad-lane `float4` registers, enabling real-time performance on mobile SoCs [S1, unofficial].

## How it works
**Inputs:**
- `SpatialStream`: Array of `GaussianSpatialData` containing `Position` (float3) [S1, unofficial].
- `TransformStream`: Array of `GaussianTransformData` containing `Scale` (float3) and `Rotation` (quaternion) [S1, unofficial].
- `ViewMatrix`: 4x4 view matrix $W$ [S1, unofficial].
- `CameraParams`: Camera intrinsic parameters $f_x, f_y$ [S1, unofficial].
- `OutputCovariance2D`: Output array of `float4` storing `[covXX, covXY, covYY, depth]` [S1, unofficial].

**Data Structures:**
- `GaussianSpatialData`: Contains `Position` (float3) [S1, unofficial].
- `GaussianTransformData`: Contains `Scale` (float3) and `Rotation` [S1, unofficial].
- `float4`: 128-bit register layout holding four 32-bit floats [S1, unofficial]. In the vectorized kernel, lanes 0–3 correspond to Gaussians $i, i+1, i+2, i+3$ [S1, unofficial].

**Steps:**
1. **Vectorized View Transformation**: Transform the position $pos$ of each Gaussian in the batch using the view matrix $W$ to obtain view-space coordinates $t = [t_x, t_y, t_z]^T$ [S1, unofficial].
   $$ t = W \cdot pos $$
2. **Frustum Culling**: Check the depth $t_z$ [S1, unofficial]. If $t_z < 0.1$, the Gaussian is behind the near plane or too close [S1, unofficial]. Output a zero vector `float4(0, 0, 0, 0)` and skip further computation for these Gaussians [S1, unofficial].
3. **Reconstruct 3D Covariance**:
   - Compute scale factors: $s = \exp(\text{Scale})$ [S1, unofficial].
   - Construct scale matrix $S = \text{diag}(s_x, s_y, s_z)$ [S1, unofficial].
   - Construct rotation matrix $R$ from the quaternion data [G].
   - Compute the transformation matrix $M = R S$ [S1, unofficial].
   - Compute the 3D covariance matrix: $\Sigma = M M^T$ [S1, unofficial].
4. **Compute Jacobian**:
   - Calculate inverse depth: $invZ = 1.0 / t_z$ and $invZ2 = invZ^2$ [S1, unofficial].
   - Construct the Jacobian rows $J_0$ and $J_1$ for the projection mapping:
     $$ J_0 = [f_x \cdot invZ, \quad 0, \quad -f_x \cdot t_x \cdot invZ2] $$
     $$ J_1 = [0, \quad f_y \cdot invZ, \quad -f_y \cdot t_y \cdot invZ2] $$
5. **Matrix Multiplication**:
   - Extract the upper-left 3x3 submatrix of the view matrix, denoted $W_{3x3}$ [S1, unofficial].
   - Compute the transformed Jacobian rows:
     $$ JW_0 = J_0 \cdot W_{3x3} $$
     $$ JW_1 = J_1 \cdot W_{3x3} $$
6. **Final Covariance Calculation**:
   - Compute the elements of the projected 2D covariance matrix $\Sigma'$:
     $$ cov_{XX} = JW_0 \cdot (\Sigma \cdot JW_0) $$
     $$ cov_{XY} = JW_0 \cdot (\Sigma \cdot JW_1) $$
     $$ cov_{YY} = JW_1 \cdot (\Sigma \cdot JW_1) $$
   - Note: The formula $\Sigma' = J W \Sigma W^T J^T$ is implemented via these dot products to avoid full matrix multiplication overhead [S1, unofficial].
7. **Anti-aliasing**:
   - Add a blur term of $0.3$ to $cov_{XX}$ and $cov_{YY}$ to account for low-pass filtering (EWA filter blur) [S1, unofficial].
     $$ cov_{XX} \leftarrow cov_{XX} + 0.3 $$
     $$ cov_{YY} \leftarrow cov_{YY} + 0.3 $$
8. **Output**:
   - Pack the results into `OutputCovariance2D[index]` as `float4(covXX, covXY, covYY, t.z)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vectorized_covariance_projection(spatial_stream, transform_stream, view_matrix, camera_params, output_covariance_2d):
    """
    Computes projected 2D covariance matrices for a batch of Gaussians using SIMD logic.
    Assumes batch size is a multiple of 4 for full vectorization.
    """
    fx = camera_params.fx
    fy = camera_params.fy
    
    for i in range(0, len(spatial_stream), 4):
        # 1. Vectorized View Transformation: t = W * pos (affine)
        t_list = []
        for j in range(4):
            pos = spatial_stream[i+j].Position
            t_list.append(transform_view(pos, view_matrix))
            
        # 2. Frustum Culling: if t.z < 0.1, output zero vector and skip
        cull_mask = [t[2] < 0.1 for t in t_list]
        
        # 3. Reconstruct 3D Covariance: Sigma = R S S^T R^T
        sigmas = []
        for j in range(4):
            if not cull_mask[j]:
                s = [math.exp(v) for v in transform_stream[i+j].Scale]
                S = diag(s)
                R = rotation_matrix(transform_stream[i+j].Rotation)
                M = mul_mat(R, S)
                Sigma = mul_mat(M, transpose(M))
                sigmas.append(Sigma)
            else:
                sigmas.append(None)
                
        # 4. Compute Jacobian
        jacobians = []
        for j in range(4):
            if not cull_mask[j]:
                t = t_list[j]
                invZ = 1.0 / t[2]
                invZ2 = invZ * invZ
                J0 = [fx * invZ, 0.0, -fx * t[0] * invZ2]
                J1 = [0.0, fy * invZ, -fy * t[1] * invZ2]
                jacobians.append((J0, J1))
            else:
                jacobians.append(None)
                
        # 5. Matrix Multiplication: J * W
        W3x3 = [row[:3] for row in view_matrix[:3]]
        jw_pairs = []
        for j in range(4):
            if jacobians[j] is not None:
                J0, J1 = jacobians[j]
                JW0 = mul_vec_mat(J0, W3x3)
                JW1 = mul_vec_mat(J1, W3x3)
                jw_pairs.append((JW0, JW1))
            else:
                jw_pairs.append(None)
                
        # 6. Final Covariance & 7. Anti-aliasing
        for j in range(4):
            if not cull_mask[j]:
                JW0, JW1 = jw_pairs[j]
                Sigma = sigmas[j]
                
                covXX = dot(JW0, mul_vec_mat(Sigma, JW0))
                covXY = dot(JW0, mul_vec_mat(Sigma, JW1))
                covYY = dot(JW1, mul_vec_mat(Sigma, JW1))
                
                covXX += 0.3
                covYY += 0.3
                
                # 8. Output
                output_covariance_2d[i+j] = [covXX, covXY, covYY, t_list[j][2]]
            else:
                output_covariance_2d[i+j] = [0.0, 0.0, 0.0, 0.0]

def transform_view(pos, view_matrix):
    # Affine transformation: t = W * pos
    return [
        view_matrix[0][0]*pos[0] + view_matrix[0][1]*pos[1] + view_matrix[0][2]*pos[2] + view_matrix[0][3],
        view_matrix[1][0]*pos[0] + view_matrix[1][1]*pos[1] + view_matrix[1][2]*pos[2] + view_matrix[1][3],
        view_matrix[2][0]*pos[0] + view_matrix[2][1]*pos[1] + view_matrix[2][2]*pos[2] + view_matrix[2][3]
    ]

def rotation_matrix(q):
    # Standard quaternion to 3x3 rotation matrix conversion [G]
    x, y, z, w = q
    return [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ]

def diag(v):
    # Construct diagonal matrix from vector
    return [[v[0] if i==j else 0.0 for j in range(3)] for i in range(3)]

def mul_mat(A, B):
    # Matrix-matrix multiplication
    return [[sum(A[i][k]*B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

def mul_vec_mat(v, M):
    # Row vector (1x3) times matrix (3x3)
    return [sum(v[k]*M[k][j] for k in range(3)) for j in range(3)]

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def transpose(M):
    return [[M[j][i] for j in range(3)] for i in range(3)]
```

**Edge Cases and Pitfalls:**
- **Near Plane Culling**: The threshold $0.1$ is hardcoded [S1, unofficial]. Gaussians with $t_z < 0.1$ are discarded [S1, unofficial]. This prevents division by zero or near-zero in $invZ$ and handles objects behind the camera [S1, unofficial].
- **Degenerate Covariance**: If the Gaussian is extremely thin or aligned with the view ray, the projected covariance may become singular [G]. The anti-aliasing term ($+0.3$) helps stabilize this by adding a minimum blur [S1, unofficial].
- **Precision**: Using `float32` (32-bit) is standard for mobile GPUs [S1, unofficial]. Accumulation errors in matrix multiplications are mitigated by the Burst Compiler's optimization but should be monitored for very large scenes [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of Gaussians [S1, unofficial]. The constant factor is significantly reduced due to SIMD parallelism (4x throughput on ARM NEON) [S1, unofficial].
- **Memory Complexity**: $O(N)$ for storing input and output covariance arrays [S1, unofficial]. The method uses persistent ring buffers to avoid dynamic allocations, achieving an L1 cache hit rate of 98.4% on Cortex-X4 [S1, unofficial].
- **Performance**: On mobile SoCs (e.g., ARMv9-A), this vectorized approach enables real-time 60–120 FPS rendering [S1, unofficial]. Scalar implementations require over 120 FLOPs per entity, while SIMD reduces this via fused multiply-accumulate (`vfmaq_f32`) instructions [S1, unofficial].
- **Strengths**: High throughput on mobile hardware, low memory overhead, cache-friendly data layout (SoA vs AoS) [S1, unofficial].
- **Limitations**: Platform-specific (ARM NEON) [S1, unofficial]. Requires Burst Compiler or equivalent SIMD intrinsics [S1, unofficial]. Not directly portable to non-SIMD architectures without scalar fallback [S1, unofficial].

## Background
This method was introduced in the context of real-time 3D Gaussian Splatting on mobile devices [S1, unofficial]. It leverages ARM NEON 128-bit instructions to accelerate the projection geometry calculations [S1, unofficial]. The technique is part of the "Fast-Splat-Mobile" pipeline, which optimizes 3D Gaussian Splatting for mobile SoCs by decoupling spatial geometry from high-dimensional spherical harmonic coefficients and using zero-allocation memory management [S1, unofficial].

## Sources
[S1] Fast-Splat-Mobile: Real-Time 3D Gaussian Splatting on Mobile SoCs via Hardware-Aware Render Pipelines, https://doi.org/10.5281/zenodo.21600860, fetched 2026-11-04 (unofficial)
