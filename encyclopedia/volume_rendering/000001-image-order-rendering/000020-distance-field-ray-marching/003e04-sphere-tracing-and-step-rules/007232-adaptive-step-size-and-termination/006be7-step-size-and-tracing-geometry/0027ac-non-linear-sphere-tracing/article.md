# Non-Linear Sphere Tracing

Also called: Non-linear sphere tracing for deformed SDFs, RaymarchNonlinear, Rendering deformed signed distance fields

## Overview
Non-Linear Sphere Tracing (NLST) is a rendering method for directly visualizing Signed Distance Fields (SDFs) that have undergone non-linear spatial deformation, such as Linear Blend Skinning (LBS) or Free-Form Deformations (FFDs) [S1]. It solves the incompatibility between standard sphere tracing—which assumes straight rays in object space—and non-linear deformations that curve these rays in deformed space [S1]. The method avoids computing the global inverse deformation $D^{-1}$ by transitioning to object space at the boundary of a coarse hull mesh, while preserving the infinite resolution and sharp features of SDFs without the lossy nature of meshing [S1].

## How it works
NLST traces rays by integrating the path of a straight ray in deformed space back into the undeformed (object) space, where the SDF is defined [S1]. The core insight is that while the ray is straight in deformed space, it becomes a curve in undeformed space [S1]. This curve is parameterized by arc-length in undeformed space, allowing standard sphere tracing step sizes (based on the SDF value) to be used, provided the direction of travel is corrected by the deformation's Jacobian [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Ray origin $\mathbf{p}$ and normalized direction $\boldsymbol{\omega}$ in deformed (world) space [S1].
    *   Deformation function $D: \mathbb{R}^3 \to \mathbb{R}^3$ mapping undeformed to deformed space [S1].
    *   Signed Distance Field function $S: \mathbb{R}^3 \to \mathbb{R}$ defined in undeformed space [S1].
    *   Parameters: `MAX_STEPS` (int), `MAX_DISTANCE` (float), `THRESHOLD` (float), `NORMAL_DIFFERENTIAL` (float) [S2, unofficial].
*   **Outputs:**
    *   Hit structure containing:
        *   `position`: World-space (deformed) position of the intersection [S2, unofficial].
        *   `normal`: World-space (deformed) surface normal [S2, unofficial].
        *   `distanceTravelled`: Total distance along the ray [S2, unofficial].
        *   `hit`: Boolean flag indicating if a surface was hit [S2, unofficial].

### Data Structures
The implementation uses a `SceneHit` struct to accumulate state during the ray march [S2, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SceneHit:
    position: vec3          # Current deformed-space position
    normal: vec3            # Current deformed-space normal (initialized to 0)
    distanceTravelled: float # Accumulated distance in deformed space
    hit: bool               # Hit flag
```

### Initialization: Hull-Based Start Point
To avoid computing the global inverse deformation $D^{-1}(\mathbf{p})$ (which may not exist or be expensive), NLST uses a coarse hull mesh to find an approximate undeformed start point [S1][S2, unofficial].

1.  **Generate Hull:** Create a triangle mesh enclosing the implicit surface using Marching Cubes at a low resolution (e.g., $32^3$ grid) [S1].
2.  **Deform Hull:** Apply the forward deformation $D$ to the hull vertices [S1].
3.  **Rasterize Hull:** Rasterize the deformed hull [S1].
4.  **Interpolate Start Point:** Retrieve the corresponding undeformed vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$ of the hull triangle [S1]. Compute the approximate undeformed start point $\hat{\mathbf{x}}_0$ via barycentric interpolation:
    $$ \hat{\mathbf{x}}_0 = u \mathbf{v}_0 + v \mathbf{v}_1 + w \mathbf{v}_2 $$
    This $\hat{\mathbf{x}}_0$ serves as the initial condition for the ODE solver [S1][S2, unofficial].

### Step Size and Tracing Geometry
The ray in undeformed space $\hat{\mathbf{x}}(\hat{s})$ is expressed as an integral reparameterized by arc-length $\hat{s}$ [S1]:
$$ \hat{\mathbf{x}}(\hat{s}) = \hat{\mathbf{x}}_0 + \int_0^{\hat{s}} \hat{\boldsymbol{\omega}}(\hat{\mathbf{x}}(t)) \, dt $$
where the unit tangent vector $\hat{\boldsymbol{\omega}}$ in undeformed space is derived from the deformed direction $\boldsymbol{\omega}$ and the Jacobian of the forward deformation $J_D$ [S1]:
$$ \hat{\boldsymbol{\omega}}(\hat{\mathbf{x}}) = \frac{J_D^{-1}(\hat{\mathbf{x}}) \boldsymbol{\omega}}{\|J_D^{-1}(\hat{\mathbf{x}}) \boldsymbol{\omega}\|} $$
Here, $J_D$ is the Jacobian matrix of $D$ evaluated at the current undeformed position $\hat{\mathbf{x}}$ [S2, unofficial]. The step size $\Delta \hat{s}$ is determined by the SDF value $S(\hat{\mathbf{x}})$, ensuring conservative advancement [S1].

### Algorithm Steps
1.  **Initialize:** Set `sceneHit.position` to $\mathbf{p}$ (deformed ray origin), `sceneHit.distanceTravelled` to 0.0, `hit` to false [S2, unofficial]. Compute $\hat{\mathbf{x}}_0$ using the hull method [S1].
2.  **Loop:** For `i` from 0 to `MAX_STEPS - 1`:
    a.  **Evaluate SDF:** Compute `sdfValue` = $S(\hat{\mathbf{x}}_i)$, where $\hat{\mathbf{x}}_i$ is the current undeformed position [S2, unofficial].
    b.  **Check Hit:** If `sdfValue` $\le$ `THRESHOLD`:
        i.  Set `hit` = true.
        ii. Compute the undeformed normal $\mathbf{n}_{undeformed} = \nabla S(\hat{\mathbf{x}}_i)$ using finite differences [S1].
        iii. Compute the Jacobian $J_D$ at $\hat{\mathbf{x}}_i$ [S2, unofficial].
        iv. Compute the inverse transpose of the Jacobian, $(J_D^{-1})^T$ [S1].
        v.  Transform the normal: $\mathbf{n}_{deformed} = \text{normalize}((J_D^{-1})^T \mathbf{n}_{undeformed})$ [S1].
        vi. Set `sceneHit.normal` = $\mathbf{n}_{deformed}$ [S2, unofficial].
        vii. Set `sceneHit.position` = $D(\hat{\mathbf{x}}_i)$ [S1].
        viii. Break loop.
    c.  **Compute Jacobian:** Calculate $J_D$ at $\hat{\mathbf{x}}_i$ using central finite differences [S2, unofficial]:
        $$ J_{ij} = \frac{D_i(\mathbf{x} + h \mathbf{e}_j) - D_i(\mathbf{x} - h \mathbf{e}_j)}{2h} $$
        where $h = \text{NORMAL\_DIFFERENTIAL}$ and $\mathbf{e}_j$ are basis vectors [S2, unofficial].
    d.  **Compute Vector Field:** Calculate the direction vector $\boldsymbol{\omega}(\hat{\mathbf{x}}_i)$:
        $$ \boldsymbol{\omega}(\hat{\mathbf{x}}_i) = \text{normalize}(J_D^{-1}(\hat{\mathbf{x}}_i) \boldsymbol{\omega}_{initial}) $$
        where $\boldsymbol{\omega}_{initial}$ is the original ray direction in deformed space [S2, unofficial].
    e.  **Integrate (Runge-Kutta):** Use the SDF value `sdfValue` as the step size $h_{RK}$ for a 4th-order Runge-Kutta integration to find the next undeformed position $\hat{\mathbf{x}}_{i+1}$ [S2, unofficial]:
        $$ k_1 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i) $$
        $$ k_2 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i + 0.5 \cdot h_{RK} \cdot k_1) $$
        $$ k_3 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i + 0.5 \cdot h_{RK} \cdot k_2) $$
        $$ k_4 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i + h_{RK} \cdot k_3) $$
        $$ \hat{\mathbf{x}}_{i+1} = \hat{\mathbf{x}}_i + \frac{h_{RK}}{6} (k_1 + 2k_2 + 2k_3 + k_4) $$
    f.  **Update Distance:** `sceneHit.distanceTravelled` += $| \text{sdfValue} |$ [S2, unofficial].
    g.  **Check Max Distance:** If `sceneHit.distanceTravelled` $\ge$ `MAX_DISTANCE`, break loop [S2, unofficial].
3.  **Return:** `sceneHit` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_jacobian(deform_func, x, h):
    """Computes the 3x3 Jacobian matrix of D at x using central finite differences."""
    d_plus_x = deform_func((x[0]+h, x[1], x[2]))
    d_minus_x = deform_func((x[0]-h, x[1], x[2]))
    d_plus_y = deform_func((x[0], x[1]+h, x[2]))
    d_minus_y = deform_func((x[0], x[1]-h, x[2]))
    d_plus_z = deform_func((x[0], x[1], x[2]+h))
    d_minus_z = deform_func((x[0], x[1], x[2]-h))
    
    grad_x = ((d_plus_x[0] - d_minus_x[0]) / (2*h),
              (d_plus_y[0] - d_minus_y[0]) / (2*h),
              (d_plus_z[0] - d_minus_z[0]) / (2*h))
    grad_y = ((d_plus_x[1] - d_minus_x[1]) / (2*h),
              (d_plus_y[1] - d_minus_y[1]) / (2*h),
              (d_plus_z[1] - d_minus_z[1]) / (2*h))
    grad_z = ((d_plus_x[2] - d_minus_x[2]) / (2*h),
              (d_plus_y[2] - d_minus_y[2]) / (2*h),
              (d_plus_z[2] - d_minus_z[2]) / (2*h))
              
    return [
        [grad_x[0], grad_y[0], grad_z[0]],
        [grad_x[1], grad_y[1], grad_z[1]],
        [grad_x[2], grad_y[2], grad_z[2]]
    ]

def invert_matrix_3x3(M):
    """Inverts a 3x3 matrix M using cofactors. Returns None if singular."""
    det = (M[0][0] * (M[1][1]*M[2][2] - M[1][2]*M[2][1]) -
           M[0][1] * (M[1][0]*M[2][2] - M[1][2]*M[2][0]) +
           M[0][2] * (M[1][0]*M[2][1] - M[1][1]*M[2][0]))
    if math.isclose(det, 0.0, abs_tol=1e-12):
        return None
    inv_det = 1.0 / det
    return [
        [(M[1][1]*M[2][2] - M[1][2]*M[2][1]) * inv_det, (M[0][2]*M[2][1] - M[0][1]*M[2][2]) * inv_det, (M[0][1]*M[1][2] - M[0][2]*M[1][1]) * inv_det],
        [(M[1][2]*M[2][0] - M[1][0]*M[2][2]) * inv_det, (M[0][0]*M[2][2] - M[0][2]*M[2][0]) * inv_det, (M[0][2]*M[1][0] - M[0][0]*M[1][2]) * inv_det],
        [(M[1][0]*M[2][1] - M[1][1]*M[2][0]) * inv_det, (M[0][1]*M[2][0] - M[0][0]*M[2][1]) * inv_det, (M[0][0]*M[1][1] - M[0][1]*M[1][0]) * inv_det]
    ]

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length == 0: return (0, 0, 0)
    return (v[0]/length, v[1]/length, v[2]/length)

def nlst_ray_march(ray_origin_deformed, ray_direction_deformed, deform_func, sdf_func, 
                   hull_start_point_undeformed, max_steps, max_distance, threshold, normal_diff):
    """Non-Linear Sphere Tracing."""
    hit = SceneHit()
    hit.position = ray_origin_deformed
    hit.normal = (0, 0, 0)
    hit.distanceTravelled = 0.0
    hit.hit = False
    
    x_undeformed = hull_start_point_undeformed
    omega0 = ray_direction_deformed
    
    for i in range(max_steps):
        sdf_val = sdf_func(x_undeformed)
        
        if not math.isfinite(sdf_val):
            break
            
        if sdf_val <= threshold:
            hit.hit = True
            h_sdf = normal_diff
            s_plus_x = sdf_func((x_undeformed[0]+h_sdf, x_undeformed[1], x_undeformed[2]))
            s_minus_x = sdf_func((x_undeformed[0]-h_sdf, x_undeformed[1], x_undeformed[2]))
            s_plus_y = sdf_func((x_undeformed[0], x_undeformed[1]+h_sdf, x_undeformed[2]))
            s_minus_y = sdf_func((x_undeformed[0], x_undeformed[1]-h_sdf, x_undeformed[2]))
            s_plus_z = sdf_func((x_undeformed[0], x_undeformed[1], x_undeformed[2]+h_sdf))
            s_minus_z = sdf_func((x_undeformed[0], x_undeformed[1], x_undeformed[2]-h_sdf))
            
            grad_s = (
                (s_plus_x - s_minus_x) / (2*h_sdf),
                (s_plus_y - s_minus_y) / (2*h_sdf),
                (s_plus_z - s_minus_z) / (2*h_sdf)
            )
            
            J = compute_jacobian(deform_func, x_undeformed, normal_diff)
            J_inv = invert_matrix_3x3(J)
            
            if J_inv is None:
                hit.normal = normalize(grad_s)
            else:
                J_inv_T = [
                    [J_inv[0][0], J_inv[1][0], J_inv[2][0]],
                    [J_inv[0][1], J_inv[1][1], J_inv[2][1]],
                    [J_inv[0][2], J_inv[1][2], J_inv[2][2]]
                ]
                n_deformed = (
                    J_inv_T[0][0]*grad_s[0] + J_inv_T[0][1]*grad_s[1] + J_inv_T[0][2]*grad_s[2],
                    J_inv_T[1][0]*grad_s[0] + J_inv_T[1][1]*grad_s[1] + J_inv_T[1][2]*grad_s[2],
                    J_inv_T[2][0]*grad_s[0] + J_inv_T[2][1]*grad_s[1] + J_inv_T[2][2]*grad_s[2]
                )
                hit.normal = normalize(n_deformed)
            
            hit.position = deform_func(x_undeformed)
            break
            
        J = compute_jacobian(deform_func, x_undeformed, normal_diff)
        J_inv = invert_matrix_3x3(J)
        
        if J_inv is None:
            break
            
        def get_omega(pos):
            J_p = compute_jacobian(deform_func, pos, normal_diff)
            J_inv_p = invert_matrix_3x3(J_p)
            if J_inv_p is None:
                return normalize(omega0)
            raw = (
                J_inv_p[0][0]*omega0[0] + J_inv_p[0][1]*omega0[1] + J_inv_p[0][2]*omega0[2],
                J_inv_p[1][0]*omega0[0] + J_inv_p[1][1]*omega0[1] + J_inv_p[1][2]*omega0[2],
                J_inv_p[2][0]*omega0[0] + J_inv_p[2][1]*omega0[1] + J_inv_p[2][2]*omega0[2]
            )
            return normalize(raw)
            
        h = abs(sdf_val)
        h = max(h, 1e-6)
        
        k1 = get_omega(x_undeformed)
        x_k2 = (x_undeformed[0] + 0.5*h*k1[0], x_undeformed[1] + 0.5*h*k1[1], x_undeformed[2] + 0.5*h*k1[2])
        k2 = get_omega(x_k2)
        x_k3 = (x_undeformed[0] + 0.5*h*k2[0], x_undeformed[1] + 0.5*h*k2[1], x_undeformed[2] + 0.5*h*k2[2])
        k3 = get_omega(x_k3)
        x_k4 = (x_undeformed[0] + h*k3[0], x_undeformed[1] + h*k3[1], x_undeformed[2] + h*k3[2])
        k4 = get_omega(x_k4)
        
        x_undeformed = (
            x_undeformed[0] + (h/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]),
            x_undeformed[1] + (h/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]),
            x_undeformed[2] + (h/6.0)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
        )
        
        hit.distanceTravelled += h
        
        if hit.distanceTravelled >= max_distance:
            break
            
    return hit
```

### Parameters
*   `MAX_STEPS`: Integer limiting iterations. Default: 200 [S2, unofficial].
*   `MAX_DISTANCE`: Float limiting ray length. Default: 400.0 [S2, unofficial].
*   `THRESHOLD`: Float for hit detection. Default: 0.0001 [S2, unofficial].
*   `NORMAL_DIFFERENTIAL`: Step size $h$ for finite differences. Default: 0.0001 [S2, unofficial].
*   `DEFORMATION_PARAMETER`: Scalar $\alpha$ for specific deformations (e.g., twist). Default: 1.0 [S2, unofficial].

### Edge Cases and Pitfalls
*   **Singular Jacobian:** If the deformation causes the Jacobian $J_D$ to be singular (foldover), the inverse $J_D^{-1}$ is undefined [S1]. This leads to numerical instability or crashes [S2, unofficial]. The method requires locally foldover-free deformations [S1].
*   **Inverse Deformation:** The method avoids computing $D^{-1}$ globally, but the hull-based initialization requires an approximate inverse [S1]. If the hull is too coarse, the start point error $E(\mathbf{p})$ can cause the ray to miss the surface or require excessive steps [S1].
*   **Concave Objects:** If `MAX_STEPS` is too low, the ray may exhaust iterations before hitting the surface, causing false misses [S1].
*   **Performance:** Computing the Jacobian and inverting it at every step is expensive. The method is slower than rasterizing explicit surfaces but faster than high-resolution marching cubes [S1].
*   **Gradient Bound:** Sphere tracing requires $\|\nabla S\| \approx 1$ [S1]. If the deformation stretches the space such that the effective gradient bound is violated, step sizes may overshoot [S1].

## Subtopics

### Hull-based initialization for non-linear sphere tracing
This variant addresses the need for an initial undeformed space point $\hat{\mathbf{x}}_0$ without computing the global inverse deformation $D^{-1}$ [S1]. It generates a coarse triangle mesh hull enclosing the implicit surface via Marching Cubes, deforms it with $D$, and rasterizes it [S1]. The deformed space position is transformed back to undeformed space via barycentric interpolation across the corresponding hull face [S1]. This provides a robust starting point for the NLST integration, avoiding the need for analytic inverses which may not exist for complex deformations like Linear Blend Skinning [S1].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot K)$, where $N$ is the number of pixels and $K$ is the average number of ray marching steps [S1]. Each step requires an SDF evaluation, a Jacobian computation (9 deformation evaluations), and a matrix inversion [S1][S2, unofficial].
*   **Memory Complexity:** Low. Requires storage for the hull mesh (compute buffer) and per-pixel hit state [S1]. No large volumetric grids for the deformation field are strictly required if $D$ is analytic, though tabulated weights may use a 3D grid [S1].
*   **Performance:** Frame times on an NVIDIA Titan RTX at 1080p for the Dinosaur, Head, and Elephant scenes are 10–13 ms [S1]. This compares to 6 ms for Marching Cubes at $32^3$, but is significantly faster than higher resolutions (e.g., $1024^3$ takes >9 s) [S1].
*   **Strengths:** Preserves infinite resolution and sharp features; handles non-linear deformations (LBS, FFDs) without meshing; avoids inverse deformation computation [S1].
*   **Limitations:** Slower than explicit mesh rendering; sensitive to Jacobian singularity; requires SDF gradient bound $\|\nabla S\| \approx 1$; performance degrades at grazing angles [S1].
*   **When to Use:** Real-time rendering of deformed SDFs where meshing is too costly or lossy, and inverse deformations are unavailable [S1].
*   **When Not to Use:** When high-performance explicit mesh rendering is sufficient, or when deformations cause severe foldovers (singular Jacobians) [S1].

## Background
NLST was introduced by Dario Seyb, Alec Jacobson, Derek Nowrouzezahrai, and Wojciech Jarosz in their 2020 paper "Non-linear sphere tracing for rendering deformed signed distance fields" [S1]. It builds on Barr's [1984] formulation for deforming parametric curves/surfaces by phrasing sphere tracing in object space as an initial value problem (IVP) [S1]. The method was implemented in a prototype modeling application using the Unity3D engine to demonstrate interactive rendering of deformed SDFs, including Linear Blend Skinning and sculpting brushes [S1].

## Sources
[S1] Non-linear sphere tracing for rendering deformed signed distance fields, https://doi.org/10.1145/3355089.3356502, fetched 2026-10-29
[S2] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
