# Quadratic Gaussian Splatting

Also called: Quadratic Gaussian Model

## Overview
Quadratic Gaussian Splatting (QGS) is a surface reconstruction method that replaces static, rigid primitives with deformable quadric surfaces (specifically paraboloids) to capture intricate geometry [S1]. Unlike standard Gaussian Splatting which uses Euclidean distance for density modeling, QGS employs geodesic distance-based density distributions, ensuring that density weights adapt to the primitive's curvature and maintain spatial coherence during deformation [S1]. It generalizes 3D Gaussian primitives and includes 2D Gaussian Splatting as a degenerate case, enabling higher-order surface adaptation while retaining efficient ray-splat intersection for rendering [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- A set of $N$ QGS primitives [S1].
- Camera parameters (intrinsics $\mathbf{K}$, extrinsics $\mathbf{R}, \mathbf{T}$) [S1].
- Training images and sparse point cloud (for initialization) [S1].

**Outputs:**
- Rendered color, depth, normal, and curvature maps [S1].
- Optimized primitive parameters (position, orientation, scale, shape) [S1].
- Reconstructed mesh (via TSDF fusion of depth maps) [S1].

### Data Structures
Each QGS primitive is defined by a symmetric $4 \times 4$ conic matrix $\mathbf{Q}$ in homogeneous coordinates, or equivalently by parameters defining a paraboloid in local space [S1].

**Conic Matrix Representation:**
The quadric surface is defined by $f(\mathbf{x}) = \mathbf{x}^T \mathbf{Q} \mathbf{x} = 0$, where $\mathbf{x} = [x, y, z, 1]^T$ [S1].
$$
\mathbf{Q} = \begin{bmatrix}
A & B & C & D \\
B & E & F & G \\
C & F & H & I \\
D & G & I & J
\end{bmatrix}
$$
The transformation from object space to parameter space is $\mathbf{Q} = \mathbf{T}^{-T} \mathbf{D} \mathbf{T}^{-1}$, where $\mathbf{T}$ is the transformation matrix (position and orientation) and $\mathbf{D}$ defines the shape [S1].

**Paraboloid Parameter Representation (Local Space):**
To enable efficient closed-form geodesic solvers and differentiable transitions, QGS constrains the quadric to paraboloids [S1]. In local coordinates $(\tilde{x}, \tilde{y}, \tilde{z})$, the surface is:
$$
f(\tilde{x}, \tilde{y}, \tilde{z}) = \frac{\text{sign}(s_1)}{s_1^2} \tilde{x}^2 + \frac{\text{sign}(s_2)}{s_2^2} \tilde{y}^2 - \frac{1}{s_3} \tilde{z} = 0
$$
Explicitly:
$$
\tilde{z}(\tilde{x}, \tilde{y}) = s_3 \left( \frac{\text{sign}(s_1)}{s_1^2} \tilde{x}^2 + \frac{\text{sign}(s_2)}{s_2^2} \tilde{y}^2 \right)
$$
Parameters:
- $s_1, s_2$: Scale parameters for the principal axes.
- $s_3$: Scale parameter controlling curvature. The sign of $s_3$ determines the direction of the paraboloid opening [S1].
- $\text{sign}(s_i)$ is derived from a learnable variable $t$ such that $s(x, t) = \tanh(t) \exp(x)$, allowing smooth transitions between elliptic and hyperbolic paraboloids [S1].
- Degenerate case: As $|s_3| \to 0$, the paraboloid becomes a planar disk (equivalent to 2DGS) [S1].

### Numbered Steps

1.  **Initialization**: Initialize primitives from a sparse point cloud. Set initial scales and orientations. Use the adaptive control strategy from 3DGS [S1].

2.  **Ray-Splat Intersection**:
    For each pixel, cast a ray $\mathbf{p}(t) = \mathbf{o} + t\mathbf{d}$ in the primitive's local space, where $\mathbf{o}$ is the camera center and $\mathbf{d}$ is the ray direction [S1].
    Substitute $\mathbf{p}(t)$ into the paraboloid equation (converted to local coordinates). This yields a quadratic equation in $t$. Solve for two intersection points $t_n$ (nearer) and $t_f$ (farther), with $t_n \le t_f$ [S1].
    
    *Intersection Selection*:
    - Calculate the geodesic distance $l$ and standard deviation $\sigma$ for both intersection points $\mathbf{p}_n$ and $\mathbf{p}_f$ in local space [S1].
    - If the geodesic distance of $\mathbf{p}_n$ is within $3\sigma(\theta_n)$, select $\mathbf{p}_n$ [S1].
    - Else, if the geodesic distance of $\mathbf{p}_f$ is within $3\sigma(\theta_f)$, select $\mathbf{p}_f$ [S1].
    - Else, no intersection [S1].

3.  **Geodesic Distance and Gaussian Weight Calculation**:
    Convert the local intersection point $(\tilde{x}_0, \tilde{y}_0)$ to cylindrical coordinates $(\rho_0, \theta_0)$ where $\tilde{x}_0 = \rho_0 \cos \theta_0$ and $\tilde{y}_0 = \rho_0 \sin \theta_0$ [S1].
    
    Compute the coefficient $a(\theta_0)$:
    $$
    a(\theta_0) = s_3 \left( \frac{\text{sign}(s_1) \cos^2 \theta_0}{s_1^2} + \frac{\text{sign}(s_2) \sin^2 \theta_0}{s_2^2} \right)
    $$
    
    Compute the geodesic distance $l(a, \rho_0)$, which is the arc length of the curve $z(\theta_0, \rho)$ from the origin to $\rho_0$:
    $$
    u = 2 a \rho_0
    $$
    $$
    l(a, \rho_0) = \frac{\ln(\sqrt{u^2 + 1} + u) + u\sqrt{u^2 + 1}}{4a}
    $$
    [S1]
    
    Compute the standard deviation $\sigma(\theta_0)$ in direction $\theta_0$:
    $$
    \sigma(\theta_0) = \frac{s_1 s_2}{\sqrt{(s_2 \cos \theta_0)^2 + (s_1 \sin \theta_0)^2}}
    $$
    [S1]
    
    Compute the Gaussian weight $G$:
    $$
    G(\mathbf{p}_0) = \exp\left(-\frac{(l(a(\theta_0), \rho_0))^2}{2(\sigma(\theta_0))^2}\right)
    $$
    [S1]

4.  **Normal and Curvature Computation**:
    Compute the surface normal $\mathbf{n}_0$ at the intersection point $\mathbf{p}_0(\tilde{x}_0, \tilde{y}_0)$ by taking partial derivatives of the implicit function:
    $$
    \mathbf{n}_0 = \left( \frac{2\text{sign}(s_1)}{s_1^2} \tilde{x}_0, \frac{2\text{sign}(s_2)}{s_2^2} \tilde{y}_0, -\frac{1}{s_3} \right)
    $$
    [S1]
    
    Compute the Gaussian curvature $K_0$:
    Let $\lambda_1 = \text{sign}(s_1) \cdot s_3/s_1^2$ and $\lambda_2 = \text{sign}(s_2) \cdot s_3/s_2^2$ [S1].
    $$
    K_0 = \frac{4\lambda_1\lambda_2}{(1 + 4\lambda_1^2\tilde{x}_0^2 + 4\lambda_2^2\tilde{y}_0^2)^2}
    $$
    [S1]

5.  **Rendering (Alpha Blending)**:
    Sort primitives along the ray by depth. Render color, normal, and curvature maps using alpha blending [S1]. For normals $\mathbf{N}$ and curvature $K$:
    $$
    \{\mathbf{N}, K\} = \sum_{i=0}^{N-1} G_i \alpha_i \prod_{j=0}^{i-1} (1 - G_j \alpha_j) \{\mathbf{n}_i, K_i\}
    $$
    where $\alpha_i$ is the opacity of the $i$-th primitive [S1].

6.  **Per-pixel Resorting**:
    To address depth pop-out issues, adopt per-pixel resorting of primitives based on depth, as described in Stopthepop [S1]. This ensures smoother normals and reduces artifacts caused by centroid-only sorting [S1].

7.  **Optimization Losses**:
    The total loss is $\mathcal{L} = \mathcal{L}_c + \lambda_d \mathcal{L}_d + \lambda_n \mathcal{L}_{Kn} + \lambda_{Mv} \mathcal{L}_{Mv}$ [S1].
    
    - **Depth Distortion Loss** ($\mathcal{L}_d$):
      $$
      \mathcal{L}_d = \sum_{i=0}^{N-1} \sum_{j=0}^{i-1} \omega_i \omega_j (t_i - t_j)^2
      $$
      where $\omega_i = \alpha_i T_i$ is the alpha-blending weight and $t_i$ is the depth [S1].
      
    - **Curvature Guided Normal Consistency Loss** ($\mathcal{L}_{Kn}$):
      $$
      \mathcal{L}_{Kn}(u, v) = \lambda_K(K(u, v)) \mathcal{L}_n(u, v)
      $$
      where $\mathcal{L}_n = \sum_i \omega_i (1 - \mathbf{n}_i^T \mathbf{N})$ and $\lambda_K(K) = 1 - \text{sigmoid}(\ln(|K| + \epsilon))$ [S1]. This guides normal supervision using curvature maps, which better correspond to geometric edges than image edges [S1].
      
    - **Multi-view Regularization Loss** ($\mathcal{L}_{Mv}$):
      Enforces multi-view constraints via homography transformations between neighboring views $r$ and $n$:
      $$
      \mathbf{H}_{rn} = \mathbf{K}_n(\mathbf{R}_{rn} + \frac{\mathbf{T}_{rn}\mathbf{n}_r^T}{\mathbf{n}_r^T\mathbf{X}_r})\mathbf{K}_r^{-1}
      $$
      $$
      \mathcal{L}_{Mv} = \frac{1}{V} \sum_{\mathbf{p}_r \in V} \|\mathbf{p}_r - \mathbf{H}_{nr}\mathbf{H}_{rn}\mathbf{p}_r\| + (1 - \text{NCC}(\mathbf{I}_r(\mathbf{p}_r), \mathbf{I}_n(\mathbf{H}_{rn}\mathbf{p}_r)))
      $$
      where $\mathbf{X}_r$ are 3D points projected from depth, $\mathbf{n}_r$ is the normal map, and NCC is normalized cross-correlation [S1].

8.  **Mesh Extraction**:
    Compute median depth $t_{\text{median}} = \max t_i$ where $T_i > 0.5$ [S1]. Fuse depth maps using Truncated Signed Distance Fusion (TSDF) with Open3D [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_geodesic_and_weight(s1, s2, s3, x_local, y_local):
    """
    Computes geodesic distance and Gaussian weight for a point on a QGS primitive.
    Inputs:
        s1, s2, s3: Scale parameters.
        x_local, y_local: Local coordinates of the intersection point.
    Returns:
        l: Geodesic distance.
        G: Gaussian weight.
        sigma: Standard deviation in the direction of the point.
    """
    # Compute theta and rho
    theta = math.atan2(y_local, x_local)
    rho = math.sqrt(x_local**2 + y_local**2)
    
    # Compute a(theta)
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    
    # sign(s) is derived from tanh(t)exp(x) per [S1]
    sign_s1 = 1.0 if s1 >= 0 else -1.0
    sign_s2 = 1.0 if s2 >= 0 else -1.0
    
    term1 = (sign_s1 * cos_theta**2) / (s1**2)
    term2 = (sign_s2 * sin_theta**2) / (s2**2)
    a_theta = s3 * (term1 + term2)
    
    # Compute geodesic distance l
    # Avoid division by zero if a_theta is very small (planar case)
    if abs(a_theta) < 1e-8:
        l = rho
    else:
        u = 2 * a_theta * rho
        sqrt_u2_1 = math.sqrt(u**2 + 1)
        l = (math.log(sqrt_u2_1 + u) + u * sqrt_u2_1) / (4 * a_theta)
        
    # Compute sigma(theta)
    denom = math.sqrt((s2 * cos_theta)**2 + (s1 * sin_theta)**2)
    if denom < 1e-8:
        sigma = 0.0
    else:
        sigma = (s1 * s2) / denom
        
    # Compute Gaussian weight
    if sigma < 1e-8:
        G = 0.0
    else:
        G = math.exp(-(l**2) / (2 * sigma**2))
        
    return l, G, sigma

def ray_splat_intersection(o_local, d_local, s1, s2, s3):
    """
    Solves for intersection of ray with paraboloid in local space.
    Equation: z = s3 * (sign(s1)/s1^2 * x^2 + sign(s2)/s2^2 * y^2)
    Ray: p(t) = o + t*d
    """
    sign_s1 = 1.0 if s1 >= 0 else -1.0
    sign_s2 = 1.0 if s2 >= 0 else -1.0
    
    # Coefficients for quadratic equation At^2 + Bt + C = 0
    # x = ox + tx, y = oy + ty, z = oz + tz
    # oz + tz = s3 * (sign_s1/s1^2 * (ox+tx)^2 + sign_s2/s2^2 * (oy+ty)^2)
    
    # Expand:
    # oz + tz = s3 * [ sign_s1/s1^2 * (ox^2 + 2*ox*tx*t + tx^2*t^2) + sign_s2/s2^2 * (oy^2 + 2*oy*ty*t + ty^2*t^2) ]
    
    # Coeff of t^2
    A = s3 * (sign_s1/s1**2 * d_local[0]**2 + sign_s2/s2**2 * d_local[1]**2)
    # Coeff of t
    B = d_local[2] - s3 * (2 * sign_s1/s1**2 * o_local[0] * d_local[0] + 2 * sign_s2/s2**2 * o_local[1] * d_local[1])
    # Constant
    C = o_local[2] - s3 * (sign_s1/s1**2 * o_local[0]**2 + sign_s2/s2**2 * o_local[1]**2)
    
    if abs(A) < 1e-8:
        # Linear case
        if abs(B) < 1e-8:
            return None # No intersection or ray lies on surface
        t = -C / B
        return [t]
    
    discriminant = B**2 - 4*A*C
    if discriminant < 0:
        return None # No real intersection
    
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-B - sqrt_disc) / (2 * A)
    t2 = (-B + sqrt_disc) / (2 * A)
    
    # Sort tn <= tf
    if t1 <= t2:
        tn, tf = t1, t2
    else:
        tn, tf = t2, t1
        
    return [tn, tf]

def select_intersection(tn, tf, o_local, d_local, s1, s2, s3):
    """
    Selects the valid intersection point based on geodesic distance criteria.
    """
    # Calculate intersection points
    pn = [o_local[i] + tn * d_local[i] for i in range(3)]
    pf = [o_local[i] + tf * d_local[i] for i in range(3)]
    
    # Compute geodesic metrics for pn
    l_n, G_n, sigma_n = compute_geodesic_and_weight(s1, s2, s3, pn[0], pn[1])
    
    # Check pn
    if l_n <= 3 * sigma_n:
        return pn, tn, l_n, sigma_n, G_n
        
    # Compute geodesic metrics for pf
    l_f, G_f, sigma_f = compute_geodesic_and_weight(s1, s2, s3, pf[0], pf[1])
    
    # Check pf
    if l_f <= 3 * sigma_f:
        return pf, tf, l_f, sigma_f, G_f
        
    return None, None, None, None, None

def compute_normal_and_curvature(s1, s2, s3, x_local, y_local):
    """
    Computes normal and Gaussian curvature at a point on the paraboloid.
    """
    sign_s1 = 1.0 if s1 >= 0 else -1.0
    sign_s2 = 1.0 if s2 >= 0 else -1.0
    
    # Normal
    nx = (2 * sign_s1 / s1**2) * x_local
    ny = (2 * sign_s2 / s2**2) * y_local
    nz = -1 / s3
    
    normal = [nx, ny, nz]
    
    # Curvature
    lambda1 = sign_s1 * s3 / s1**2
    lambda2 = sign_s2 * s3 / s2**2
    
    denom_sq = (1 + 4 * lambda1**2 * x_local**2 + 4 * lambda2**2 * y_local**2)**2
    if denom_sq < 1e-8:
        K = 0.0
    else:
        K = (4 * lambda1 * lambda2) / denom_sq
        
    return normal, K
```

### Parameters
- **Q**: The $4 \times 4$ symmetric conic matrix [S1].
- **Scale $s(x, t)$**: Computed as $\tanh(t) \exp(x)$ to introduce a sign, allowing smooth transition between elliptic and hyperbolic paraboloids [S1].
- **Gradient threshold**: 0.3 [S1].
- **Percent dense value**: 0.001 [S1].
- **Voxel size for TSDF**: 0.004 [S1].
- **Truncation threshold for TSDF**: 0.02 [S1].

### Edge Cases and Pitfalls
- **Planar Degeneracy**: As $|s_3| \to 0$, the paraboloid becomes a disk [S1]. The geodesic distance formula involves division by $a(\theta)$, which approaches 0 [S1]. The implementation must handle this limit, where geodesic distance converges to Euclidean distance ($l \to \rho_0$) [S1].
- **Non-convexity**: Quadrics can be non-convex (e.g., hyperboloids). QGS constrains to paraboloids to ensure efficient closed-form solvers, but rectangular truncation and approximations are used for image bounding boxes [S1].
- **Depth Pop-out**: Without per-pixel resorting, centroid-only sorting introduces stripe artifacts. Resorting is necessary for smooth normals [S1].

## Operating characteristics
- **Time Complexity**: Efficient ray-quadric intersection allows for fast splatting. The closed-form geodesic solver avoids iterative numerical methods [S1].
- **Memory Complexity**: Uses deformable primitives which can capture intricate geometry with fewer primitives than planar surfels, potentially reducing memory usage [S1].
- **Performance**: On the DTU dataset, QGS reduces geometric error (chamfer distance) by 33% over 2DGS and 27% over GOF [S1]. Ablation studies show deformable primitives improve geometric fidelity by 33% over 2DGS [S1].
- **Hardware**: Experiments conducted on a single A6000 GPU [S1].
- **Strengths**: Captures high-curvature regions effectively; maintains multi-view consistency; provides surface normals and curvature naturally.
- **Limitations**: Requires more complex optimization losses (curvature-guided, multi-view regularization) compared to standard 3DGS.

## Background
Quadratic Gaussian Splatting (QGS) was proposed by Ziyu Zhang, Binbin Huang, et al. from CASIA, UCAS, The University of Hong Kong, and SenseTime Research [S1]. It was published in 2025 at ICCV [S1]. The method addresses the limitations of rigid primitives (like triangles or spheres) and standard Gaussians, which struggle with high-curvature surfaces and require dense sampling, leading to memory bottlenecks [S1]. QGS generalizes 3D Gaussian primitives and includes 2D Gaussian Splatting as a special case, bridging the gap between geometric precision and visual fidelity for applications like robotics and immersive reality [S1].

## Sources
[S1] Quadratic Gaussian Splatting: High Quality Surface Reconstruction with Second-Order Geometric Primitives, https://doi.org/10.1109/ICCV51701.2025.02624, fetched 2026-10-30
