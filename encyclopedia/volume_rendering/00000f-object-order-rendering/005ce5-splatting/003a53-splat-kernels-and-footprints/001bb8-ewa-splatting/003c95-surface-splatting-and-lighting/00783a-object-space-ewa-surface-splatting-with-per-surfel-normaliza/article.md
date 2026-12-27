# Object Space EWA Surface Splatting with Per-Surfel Normalization

Also called: Hardware Accelerated Point-Rendering Pipeline, Object Space EWA Splatting, Object Space EWA Surface Splatting

## Overview
Object Space EWA Surface Splatting with Per-Surfel Normalization is a hardware-accelerated rendering technique for high-quality, antialiased display of irregular point-sampled 3D objects (surfels) [S1]. It solves the problem of efficiently computing anisotropic Elliptical Weighted Average (EWA) filters on modern graphics hardware by formulating the resampling filter in object space rather than screen space [S1]. Unlike screen-space EWA methods which compute complex Jacobian transformations per pixel, this method exploits conventional triangle-based graphics hardware by projecting pre-computed elliptical Gaussian footprints from object space to screen space [S1]. It sets itself apart from its siblings by using a two-pass algorithm (visibility splatting and view-dependent EWA prefiltering) combined with pre-computed per-surfel normalization weights to achieve interactive performance on hardware that lacked dedicated screen-space EWA support at the time of its introduction [S1].

## How it works
The method renders point models by projecting elliptical Gaussian resampling filters (surfels) onto the screen using a multi-pass approach that utilizes programmable vertex and pixel shaders [S1].

### Inputs and Outputs
*   **Input:** A set of surfels, where each surfel $k$ is defined by its position $\mathbf{u}_k$ in local surface parameterization, normal $\mathbf{n}_k$, color $\mathbf{c}_k$, and a pre-computed normalization weight $s_k$ [S1].
*   **Output:** A rasterized image with antialiased, anisotropically filtered surfel contributions [S1].

### Data Structures
The surfel data structure includes:
*   $\mathbf{u}_k = (u_s, u_t)$: Local surface parameterization coordinates.
*   $\mathbf{p}_k$: 3D position in object space.
*   $\mathbf{n}_k$: Surface normal.
*   $\mathbf{c}_k$: Color/texture coordinate.
*   $s_k$: Per-surfel normalization weight [S1].

### Formulas
The continuous output function is reformulated as a weighted sum of object space EWA resampling filters [S1]:

$$g_c(\mathbf{x}) = \sum_{k \in N} w_k G_{M_k}(m^{-1}(\mathbf{x}) - \mathbf{u}_k)$$

where $\mathbf{x}$ are screen space coordinates, $w_k$ is the weight, and $G_{M_k}$ is a 2D elliptical Gaussian defined in object space [S1].

The local affine approximation of the projective mapping from the local surface parameterization to screen space is [S1]:

$$m_k(\mathbf{u}) = \mathbf{x}_k + J_k \cdot (\mathbf{u} - \mathbf{u}_k)$$

where $\mathbf{x}_k = m(\mathbf{u}_k)$ and $J_k = \frac{\partial m}{\partial \mathbf{u}}(\mathbf{u}_k) \in \mathbb{R}^{2 \times 2}$ is the Jacobian matrix [S1].

The Jacobian $J_k$ is computed from the partial derivatives of the projection equations evaluated at $(u_s, u_t) = (0, 0)$ [S1]. The screen space coordinates $(x_0, x_1)$ are given by [S1]:

$$
\begin{aligned}
x_0 &= \eta \cdot \frac{o_x + u_s \cdot s_x + u_t \cdot t_x}{o_z + u_s \cdot s_z + u_t \cdot t_z} + c_0 \\
x_1 &= -\eta \cdot \frac{o_y + u_s \cdot s_y + u_t \cdot t_y}{o_z + u_s \cdot s_z + u_t \cdot t_z} + c_1
\end{aligned}
$$

where $(o_x, o_y, o_z)$ is the eye position, $(s_x, s_y, s_z)$ and $(t_x, t_y, t_z)$ are the screen axes vectors, $\eta$ is a scaling factor, and $c_0, c_1$ are translation constants [S1].

The object space resampling filter is defined as [S1]:

$$\rho'_k(\mathbf{u}) = G_{M_k}(\mathbf{u}) \quad \text{where} \quad M_k = V_k^r + J_k^{-1} J_k^{-1 T}$$

Here, $V_k^r$ is the variance matrix of the basis function (reconstruction filter) [S1]. For points with approximately unit spacing, the reconstruction kernel is typically a Gaussian with unit variance [S1].

The 2D elliptical Gaussian is defined as [S1]:

$$G_V(\mathbf{u}) = \frac{1}{2\pi\sqrt{|V|}} e^{-\frac{1}{2} \mathbf{u}^T V^{-1} \mathbf{u}}$$

where $|V|$ is the determinant of $V$ [S1].

### Per-Surfel Normalization
To handle varying point densities, a pre-processing step captures automatic surfel normalization weights [S1]. The final surfel normalization weight is computed as [S1]:

$$s_k = s'_k \times \gamma$$

where $s'_k$ is the raw weight derived from the point distribution and $\gamma$ is a global parameter [S1]. A typical choice for $\gamma$ is 0.73 [S1].

### Symmetric Matrix Decomposition
To implement the Gaussian filter efficiently in vertex shaders, the symmetric matrix $M_k$ is decomposed into a rotation and a scaling matrix [S1]:

$$M_k = \mathbf{Rot}(\theta) \cdot \Lambda \cdot \Lambda \cdot \mathbf{Rot}(\theta)^T = \begin{bmatrix} A & B/2 \\ B/2 & C \end{bmatrix}$$

The scaling matrix $\Lambda$ is computed as [S1]:

$$\Lambda = \begin{bmatrix} \sqrt{\frac{q+t}{2}} & 0 \\ 0 & \sqrt{\frac{q-t}{2}} \end{bmatrix}$$

The rotation matrix $\mathbf{Rot}(\theta)$ is computed as [S1]:

$$\mathbf{Rot}(\theta) = \begin{bmatrix} \sqrt{\frac{t+p}{2t}} & -Sgn(Bp)\sqrt{\frac{t-p}{2t}} \\ Sgn(Bp)\sqrt{\frac{t-p}{2t}} & \sqrt{\frac{t+p}{2t}} \end{bmatrix}$$

if $t \neq 0$, where $p = A-C$ and $Sgn(x)$ is the sign function [S1]. If $t=0$, $\mathbf{Rot}(\theta)$ is the identity matrix [S1].

### Numbered Steps
1.  **Pre-processing:** Compute per-surfel normalization weights $s_k$ for all surfels in the model [S1].
2.  **Pass 1: Visibility Splatting:** Render opaque surfel polygons shifted backward along the viewing rays to determine visibility and depth [S1]. This pass uses vertex shaders to compute the depth offset in camera space [S1].
3.  **Pass 2: View-Dependent EWA Prefiltering:** Deform texture-mapped surfel polygons to apply the EWA filter [S1]. The vertex shader computes the Jacobian $J_k$ and the decomposition matrices $\Lambda$ and $\mathbf{Rot}(\theta)$ to transform the unit Gaussian texture into the correct elliptical footprint [S1].
4.  **Rasterization and Blending:** The transformed polygons are rasterized as deformed quads (elliptical parallelograms) [S1]. Texture mapping and alpha blending are used to accumulate the contributions of overlapping splats in screen space [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pre-processing Step
def compute_normalization_weights(surfels, gamma=0.73):
    for surfel in surfels:
        # s'_k is derived from local point density [G]
        surfel.s_prime = estimate_local_density(surfel.position)
        surfel.s = surfel.s_prime * gamma

# Pass 1: Visibility Splatting
def pass1_visibility_splatting(surfels, camera):
    for surfel in surfels:
        # Compute depth offset along view ray in camera space [G]
        view_dir = normalize(camera.position - surfel.position)
        depth_offset = compute_depth_offset(surfel.normal, view_dir)
        # Shift polygon backward to establish visibility
        surfel.vertex_position = surfel.position - surfel.normal * depth_offset
        # Rasterize opaque surfel polygons [G]
        rasterize_polygon(surfel.vertex_position, surfel.normal, surfel.color)

# Pass 2: View-Dependent EWA Prefiltering
def pass2_ewa_prefiltering(surfels, camera):
    for surfel in surfels:
        # 1. Compute Jacobian J_k from projection equations at (0,0) [G]
        J_k = compute_jacobian(surfel.position, surfel.normal, camera)
        
        # 2. Compute Object Space Variance Matrix M_k
        V_k_r = [[1.0, 0.0], [0.0, 1.0]] # Identity for unit spacing
        J_inv = inverse_2x2(J_k)
        M_k = add_2x2(V_k_r, matmul_2x2(J_inv, transpose_2x2(J_inv)))
        
        # 3. Decompose M_k into Rotation and Scaling
        A = M_k[0][0]
        B = M_k[0][1] * 2
        C = M_k[1][1]
        q = A + C
        t = sqrt((A - C)**2 + B**2)
        p = A - C
        
        # Scaling Matrix Lambda
        lambda_1 = sqrt((q + t) / 2)
        lambda_2 = sqrt((q - t) / 2)
        Lambda = [[lambda_1, 0.0], [0.0, lambda_2]]
        
        # Rotation Matrix Rot(theta)
        if t == 0:
            Rot = [[1.0, 0.0], [0.0, 1.0]]
        else:
            sign_Bp = 1 if B * p >= 0 else -1
            rot_11 = sqrt((t + p) / (2 * t))
            rot_12 = -sign_Bp * sqrt((t - p) / (2 * t))
            rot_21 = sign_Bp * sqrt((t - p) / (2 * t))
            rot_22 = sqrt((t + p) / (2 * t))
            Rot = [[rot_11, rot_12], [rot_21, rot_22]]
            
        # 4. Transform Vertex Positions
        transformed_vertices = []
        for v in surfel.unit_quad_vertices:
            rotated = matmul_2x2(Rot, v)
            scaled = matmul_2x2(Lambda, rotated)
            transformed_vertices.append(scaled)
        
        # 5. Render with Texture Mapping and Alpha Blending [G]
        rasterize_textured_polygon(transformed_vertices, surfel.color, surfel.s, sample_unit_gaussian)

# Helper definitions for standard operations
def estimate_local_density(pos): pass # [G] standard density estimation
def compute_depth_offset(normal, view_dir): pass # [G] standard depth offset
def rasterize_polygon(pos, normal, color): pass # [G] standard rasterization
def compute_jacobian(pos, normal, camera): pass # [G] standard Jacobian computation
def inverse_2x2(M):
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]
def add_2x2(A, B): return [[A[i][j]+B[i][j] for j in range(2)] for i in range(2)]
def matmul_2x2(A, B): return [[sum(A[i][k]*B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
def transpose_2x2(M): return [[M[j][i] for j in range(2)] for i in range(2)]
def normalize(v):
    mag = sqrt(sum(x**2 for x in v))
    return [x/mag for x in v]
def sample_unit_gaussian(u, v):
    # Standard 2D Gaussian texture sampling [G]
    return exp(-0.5 * (u**2 + v**2))
def rasterize_textured_polygon(vertices, color, alpha, texture_func): pass # [G] standard textured rasterization
```

### Edge Cases and Pitfalls
*   **Aliasing:** Without EWA filtering, the basis function consists only of the reconstruction filter in object space, leading to severe aliasing artifacts [S1].
*   **Data Transfer Bottleneck:** For large point models, transferring vertex data from AGP memory across the AGP bus becomes a bottleneck [S1]. Reducing vertex shader instructions by transmitting redundant per-vertex information increases memory usage, creating a tradeoff between shader simplicity and data transfer bandwidth [S1].
*   **Irregular Sampling:** Per-surfel normalization achieves comparable image quality to per-pixel normalization but visual differences may appear on highly irregularly sampled surfaces [S1].
*   **Precision:** Square root and division operations in the matrix decomposition should use efficient hardware instructions like 'RSQ' and 'RCP' to maintain performance [S1].

## Operating characteristics
*   **Performance:** The method renders up to 3 million points per second on recent PC graphics hardware (e.g., ATI Radeon 8500, NVidia GeForce4 Ti 4400) [S1].
*   **Resolution Sensitivity:** Hardware-accelerated object space EWA is less sensitive to output resolution than software screen space EWA [S1]. Software performance drops linearly with resolution, while hardware remains stable [S1].
*   **Comparison to Software:** For 512 output resolution, the algorithm renders approximately 1.5 million antialiased splats per second, compared to 200,000 splats per second for a software-only screen space implementation [S1].
*   **Comparison to Per-Pixel Normalization:** Per-surfel normalization is significantly faster than per-pixel normalization while achieving comparable image quality [S1].
*   **Strengths:** High-quality anisotropic texture filtering, interactive performance, hardware acceleration [S1].
*   **Limitations:** Requires pre-processing for normalization weights; performance can be bottlenecked by AGP bus bandwidth for very large models; visual artifacts may occur on highly irregularly sampled surfaces compared to per-pixel normalization [S1].

## Background
Object Space EWA Surface Splatting was introduced in 2002 [S1]. It builds on the foundation of EWA surface splatting [S1] and Surface Splatting [S1]. The method was implemented using DirectX 8.1 under Windows XP on ATI Radeon 8500 and NVidia GeForce4 Ti 4400 GPUs [S1]. It represents a significant advancement in hardware-accelerated point rendering by leveraging programmable vertex and pixel shaders to perform complex geometric transformations that were previously difficult to accelerate on triangle-based graphics hardware [S1].

## Sources
[S1] Object Space EWA Surface Splatting: A Hardware ..., https://www.merl.com/publications/docs/TR2002-31.pdf, fetched 2026-10-29
