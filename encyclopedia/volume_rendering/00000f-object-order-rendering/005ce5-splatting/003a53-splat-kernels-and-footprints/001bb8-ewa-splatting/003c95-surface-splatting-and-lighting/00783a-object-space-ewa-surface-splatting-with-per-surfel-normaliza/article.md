# Object Space EWA Surface Splatting with Per-Surfel Normalization

Also called: Hardware Accelerated Point-Rendering Pipeline, Object Space EWA Splatting, Object Space EWA Surface Splatting

## Overview
Object Space EWA Surface Splatting is a hardware-accelerated rendering technique for high-quality, anisotropic texture filtering of irregular point-sampled 3D objects (surfels) [S1]. It solves the problem of rendering point clouds with proper antialiasing and normalization by formulating the Elliptical Weighted Average (EWA) resampling filter as a function on a parameterized surface in object space, rather than screen space [S1]. This formulation allows the use of conventional triangle-based graphics hardware to project the surface to screen space, yielding the resampling filter efficiently [S1]. It sets itself apart from screen-space EWA by moving the complex filter computation to the vertex shader stage, enabling interactive performance on hardware contemporary to its publication (DirectX 8.1 era) [S1].

## How it works
The method uses a two-pass rendering algorithm implemented with programmable vertex and pixel shaders [S1]. It relies on pre-computed per-surfel normalization weights to avoid expensive per-pixel normalization in the frame buffer [S1].

### Inputs and Outputs
*   **Input:** A set of surfels $P = \{p_k\}$. Each surfel $k$ has a position $\mathbf{u}_k = (u_s, u_t)$ in local surface parameterization and a pre-computed normalization weight $s_k$ [S1].
*   **Output:** A 2D screen-space image with antialiased, normalized surfel contributions [S1].

### Data Structures
*   **Surfel Attributes:** Position, pre-computed normalization weight $s_k$ [S1].
*   **Texture:** A unit Gaussian texture is mapped to the surfel polygon [S1].
To optimize performance on AGP buses, redundant per-vertex information may be transmitted to reduce vertex shader instruction count, trading memory bandwidth for shader simplicity [S1].

### Parameters
*   **Global Normalization Parameter $\gamma$:** A scalar used to scale the automatic surfel normalization weights. A typical choice is $\gamma = 0.73$ [S1].
*   **Low-pass Filter Variance:** The identity matrix $I$ is the typical choice for the variance of the low-pass filter [S1].
*   **Texture Resolution:** For a typical constant $c=1$, the optimal texture resolution length is 438 pixels [S1].

### Steps

1.  **Pre-processing (Normalization Weight Capture):**
    Compute automatic surfel normalization weights $s'_k$ for each surfel. The final normalization weight is calculated as:
    $$ s_k = s'_k \times \gamma $$
    where $\gamma$ is the global parameter (typically 0.73) [S1].

2.  **Pass 1: Visibility Splatting:**
    Render opaque surfel polygons. The vertex shader shifts the surfel polygons backward along the viewing rays to determine visibility and depth [S1]. This pass establishes the depth buffer for subsequent blending [S1].

3.  **Pass 2: View-dependent EWA Prefiltering:**
    Render the surfels again to apply the EWA filter [S1]. This pass deforms texture-mapped surfel polygons using vertex and pixel shaders [S1].
    
    **A. Compute the Jacobian $J_k$:**
    The local affine approximation of the projective mapping from surface parameterization $\mathbf{u}$ to screen space $\mathbf{x}$ is:
    $$ m_k(\mathbf{u}) = \mathbf{u}_k + J_k \cdot (\mathbf{u} - \mathbf{u}_k) $$
    where $\mathbf{u}_k = m(\mathbf{u}_k)$ and $J_k = \frac{\partial m}{\partial \mathbf{u}}(\mathbf{u}_k) \in \mathbb{R}^{2 \times 2}$ [S1].
    
    The screen coordinates $(x_0, x_1)$ are computed from the object space coordinates $(u_s, u_t)$ and camera parameters $(o_x, o_y, o_z, s_x, s_y, s_z, \eta)$ as [S1]:
    $$ x_0 = \eta \cdot \frac{o_x + u_s \cdot s_x + u_t \cdot t_x}{o_z + u_s \cdot s_z + u_t \cdot t_z} + c_0 $$
    $$ x_1 = -\eta \cdot \frac{o_y + u_s \cdot s_y + u_t \cdot t_y}{o_z + u_s \cdot s_z + u_t \cdot t_z} + c_1 $$
    where $c_0, c_1$ are translation constants [S1].
    
    The Jacobian $J_k$ is the matrix of partial derivatives of these equations evaluated at $(u_s, u_t) = (0, 0)$ [S1].

    **B. Compute the Object Space Covariance Matrix $M_k$:**
    The object space resampling filter is defined as:
    $$ \rho'_k(\mathbf{u}) = G_{M_k}(\mathbf{u}) $$
    where the covariance matrix $M_k$ is:
    $$ M_k = V_k^r + J_k^{-1} J_k^{-1 T} $$
    Here, $V_k^r$ is the variance matrix of the basis function (reconstruction filter) in object space [S1].

    **C. Decompose $M_k$ for Vertex Shader:**
    To implement the filter in the vertex shader, $M_k$ is decomposed into a rotation matrix $\mathbf{Rot}(\theta)$ and a scaling matrix $\Lambda$:
    $$ M_k = \mathbf{Rot}(\theta) \cdot \Lambda \cdot \Lambda \cdot \mathbf{Rot}(\theta)^T = \begin{bmatrix} A & B/2 \\ B/2 & C \end{bmatrix} $$
    
    Define $Sgn(x)$ as:
    $$ Sgn(x) = \begin{cases} -1, & x < 0 \\ +1, & x \geq 0 \end{cases} $$
    
    The scaling matrix $\Lambda$ is:
    $$ \Lambda = \begin{bmatrix} \sqrt{\frac{q+t}{2}} & 0 \\ 0 & \sqrt{\frac{q-t}{2}} \end{bmatrix} $$
    
    The rotation matrix $\mathbf{Rot}(\theta)$ (for $t \neq 0$) is:
    $$ \mathbf{Rot}(\theta) = \begin{bmatrix} \sqrt{\frac{t+p}{2t}} & -Sgn(Bp)\sqrt{\frac{t-p}{2t}} \\ Sgn(Bp)\sqrt{\frac{t-p}{2t}} & \sqrt{\frac{t+p}{2t}} \end{bmatrix} $$
    where $p, q, t$ are derived from the components of $M_k$ [S1].
    
    Square root and division operations are performed using hardware instructions `RSQ` (reciprocal square root) and `RCP` (reciprocal) [S1].

    **D. Rasterization and Blending:**
    The surfel polygon is textured with a unit Gaussian [S1]. The vertex shader applies the transformation defined by $M_k$ (via $\Lambda$ and $\mathbf{Rot}$) to deform the polygon [S1]. The splatting process is facilitated using texture mapping and alpha blending [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_jacobian(camera_params):
    """Compute Jacobian J_k from camera projection parameters at (u_s, u_t) = (0, 0)."""
    denom = camera_params['o_z']
    return [
        [camera_params['eta'] * camera_params['s_x'] / denom, camera_params['eta'] * camera_params['t_x'] / denom],
        [-camera_params['eta'] * camera_params['s_y'] / denom, -camera_params['eta'] * camera_params['t_y'] / denom]
    ]

def decompose_matrix(M_k):
    """Decompose symmetric 2x2 matrix M_k into rotation and scaling matrices."""
    A, B_half, C = M_k[0][0], M_k[0][1], M_k[1][1]
    B = 2 * B_half
    t = A + C
    p = A * C - B_half * B_half
    q = math.sqrt(t * t - 4 * p)
    
    Lambda = [[math.sqrt((q + t) / 2), 0], [0, math.sqrt((q - t) / 2)]]
    
    if t == 0:
        Rot = [[1, 0], [0, 1]]
    else:
        term1 = math.sqrt((t + p) / (2 * t))
        term2 = math.sqrt((t - p) / (2 * t))
        sgn_Bp = 1 if (B * p) >= 0 else -1
        Rot = [[term1, -sgn_Bp * term2], [sgn_Bp * term2, term1]]
    return Rot, Lambda

def render_ewa(surfels, camera_params, frame_buffer):
    for surfel in surfels:
        # 1. Compute Jacobian J_k
        J_k = compute_jacobian(camera_params)
        
        # 2. Compute Object Space Covariance M_k = V_k^r + J_k^{-1} J_k^{-T}
        V_k_r = [[1, 0], [0, 1]]  # Basis function variance
        det_J = J_k[0][0]*J_k[1][1] - J_k[0][1]*J_k[1][0]
        J_inv = [[J_k[1][1]/det_J, -J_k[0][1]/det_J],
                 [-J_k[1][0]/det_J, J_k[0][0]/det_J]]
        J_inv_T = [[J_inv[0][0], J_inv[1][0]], [J_inv[0][1], J_inv[1][1]]]
        M_k = [[V_k_r[0][0] + J_inv[0][0]*J_inv_T[0][0] + J_inv[0][1]*J_inv_T[0][1],
                V_k_r[0][1] + J_inv[0][0]*J_inv_T[1][0] + J_inv[0][1]*J_inv_T[1][1]],
               [V_k_r[1][0] + J_inv[1][0]*J_inv_T[0][0] + J_inv[1][1]*J_inv_T[0][1],
                V_k_r[1][1] + J_inv[1][0]*J_inv_T[1][0] + J_inv[1][1]*J_inv_T[1][1]]]
        
        # 3. Decompose M_k
        Rot, Lambda = decompose_matrix(M_k)
        
        # 4. Transform Quad Vertices
        quad_vertices = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
        transformed_vertices = []
        for v in quad_vertices:
            scaled = [[Lambda[0][0]*v[0], Lambda[1][1]*v[1]]]
            rotated = [[Rot[0][0]*scaled[0][0] + Rot[0][1]*scaled[0][1],
                        Rot[1][0]*scaled[0][0] + Rot[1][1]*scaled[0][1]]]
            screen_x = camera_params['o_x'] + rotated[0][0]*camera_params['s_x'] + rotated[0][1]*camera_params['t_x']
            screen_y = camera_params['o_y'] + rotated[0][0]*camera_params['s_y'] + rotated[0][1]*camera_params['t_y']
            screen_z = camera_params['o_z'] + rotated[0][0]*camera_params['s_z'] + rotated[0][1]*camera_params['t_y']
            transformed_vertices.append((screen_x/screen_z, screen_y/screen_z))
            
        # 5. Rasterize and Blend
        # Draw transformed quad, sample unit Gaussian texture, multiply by surfel.s, alpha blend into frame_buffer
        # (Rasterization details omitted as they are standard graphics pipeline operations)
```

### Edge Cases and Pitfalls
*   **Aliasing:** Without EWA filtering, the basis function consists only of the reconstruction filter in object space, leading to severe aliasing artifacts [S1].
*   **Normalization:** Per-surfel normalization is significantly faster than per-pixel normalization. However, on highly irregularly sampled surfaces, visual differences may appear compared to per-pixel normalization [S1].
*   **Performance Bottlenecks:** For large point models, data transfer of vertex data from AGP memory across the AGP bus becomes a bottleneck. Reducing vertex shader instructions by transmitting redundant per-vertex information increases memory usage, creating a tradeoff between shader simplicity and data transfer bandwidth [S1].
*   **Matrix Decomposition:** If $t=0$, the rotation matrix is the identity matrix [S1].

## Operating characteristics
*   **Performance:** Renders up to 3 million points per second on recent PC graphics hardware (ATI Radeon 8500, NVidia GeForce4 Ti 4400) [S1].
*   **Resolution Sensitivity:** Hardware accelerated object space EWA is less sensitive to output resolution than software screen space EWA. Software performance drops linearly with resolution, while hardware remains stable [S1].
*   **Comparison:** Achieves an order of magnitude more performance than a pure software implementation of screen space EWA surface splatting (which achieves up to 250,000 points per second) [S1].
*   **Specific Benchmarks:**
    *   64k surfel checkerboard plane at 512x512: 16.9/23.8 fps (ATI/NVidia) with per-surfel normalization [S1].
    *   'Wasp' model (273,325 points) at 512x512: 5.1/6.1 fps (ATI/NVidia) [S1].
    *   1.5 million antialiased splats per second at 512 output resolution [S1].
*   **Strengths:** High-quality antialiasing, interactive performance, efficient use of GPU shaders.
*   **Limitations:** Requires pre-processing for normalization weights; performance can be limited by AGP bus bandwidth for very large models; visual artifacts may appear on highly irregular surfaces compared to per-pixel normalization [S1].

## Background
Object Space EWA Surface Splatting was introduced by Markus Gross and colleagues at Mitsubishi Electric Research Laboratories (MERL) in 2002 [S1]. It builds upon the screen-space EWA surface splatting method by Zwicker et al. (SIGGRAPH 2001) [S1]. The method was implemented using DirectX 8.1 under Windows XP on ATI Radeon 8500 and NVidia GeForce4 Ti 4400 GPUs [S1]. It represents a shift towards leveraging programmable graphics hardware for complex filtering operations in point-based rendering [S1].

## Sources
[S1] Object Space EWA Surface Splatting: A Hardware ..., https://www.merl.com/publications/docs/TR2002-31.pdf, fetched 2026-10-29
