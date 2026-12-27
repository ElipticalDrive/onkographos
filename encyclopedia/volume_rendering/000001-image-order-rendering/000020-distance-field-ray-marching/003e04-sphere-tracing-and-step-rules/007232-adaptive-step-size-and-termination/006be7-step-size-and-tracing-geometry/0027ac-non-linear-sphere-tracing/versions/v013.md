# Non-Linear Sphere Tracing

Also called: Non-linear sphere tracing for deformed SDFs, RaymarchNonlinear, Rendering deformed signed distance fields

## Overview
Non-Linear Sphere Tracing (NLST) is a rendering technique for directly rendering deformed solids, volumes, and surfaces defined as Signed Distance Fields (SDFs) [S1]. It solves the problem that standard SDFs are incompatible with popular direct deformation techniques (like Linear Blend Skinning) because non-linear deformation invalidates the SDF's distance metric and inverse deformations are often unknown or non-existent [S1]. Unlike standard sphere tracing which assumes straight rays, NLST traces rays in undeformed (object) space to avoid computing the deformation inverse $D^{-1}$ along the ray, while maintaining the large step sizes of sphere tracing [S1]. It sets itself apart from meshing approaches (e.g., Marching Cubes) by maintaining infinite resolution and continuous representation, and from methods requiring inverse deformations by working with general forward deformations [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{p}$ and direction $\boldsymbol{\omega}$ in deformed (world) space; deformation function $D: \mathbb{R}^3 \to \mathbb{R}^3$; SDF function $S: \mathbb{R}^3 \to \mathbb{R}$; initial object-space point $\hat{\mathbf{x}}_0$; maximum distance $t_{max}$; maximum steps $N_{max}$; threshold $\epsilon$ [S1][S2, unofficial].
*   **Outputs:** Hit distance $t$, hit position $\mathbf{x}'$ in deformed space, and corrected normal $\mathbf{n}'$ in deformed space [S1][S2, unofficial].

**Data Structures:**
*   `SceneHit`: Struct containing `position` (float3), `normal` (float3), `distanceTravelled` (float), `hit` (bool) [S2, unofficial].

**Method:**
The core insight is to phrase sphere tracing in object space as an initial value problem (IVP) [S1]. Under non-linear deformation, a straight ray in deformed space becomes a curve in undeformed space [S1]. Theoretically, the ray in undeformed space $\hat{\mathbf{x}}(s)$ is expressed using the inverse deformation start point and the Jacobian of the inverse deformation $J_{D^{-1}}$ [S1]:

$$ \hat{\mathbf{x}}(s) = D^{-1}(\mathbf{p}) + \int_0^s J_{D^{-1}}(\mathbf{x}(t)) \boldsymbol{\omega} \, dt $$

To avoid computing $D^{-1}$ inside the integral and to reparameterize by arc-length in undeformed space, the final object-space ray integral is:

$$ \hat{\mathbf{x}}(\hat{s}) = D^{-1}(\mathbf{p}) + \int_0^{\hat{s}} \hat{\boldsymbol{\omega}}(\hat{\mathbf{x}}(t)) dt $$

where the tangent vector is:

$$ \hat{\boldsymbol{\omega}}(\hat{\mathbf{x}}) = \frac{J_D^{-1}(\hat{\mathbf{x}}) \boldsymbol{\omega}}{\|J_D^{-1}(\hat{\mathbf{x}}) \boldsymbol{\omega}\|} $$

Here, $J_D$ is the Jacobian of the forward deformation $D$ [S1]. The naive Euler integration step is $\hat{\mathbf{x}}_{i+1} = \hat{\mathbf{x}}_i + |S(\hat{\mathbf{x}}_i)| \hat{\boldsymbol{\omega}}(\hat{\mathbf{x}}_i)$, but this accumulates error in highly curved regions [S1]. NLST uses sub-steps within each sphere tracing step to integrate the ODE $y'(\hat{\mathbf{x}}) = \hat{\boldsymbol{\omega}}(\hat{\mathbf{x}})$ without requiring additional SDF evaluations [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize `SceneHit` with `position` = $\hat{\mathbf{x}}_0$, `normal` = $(0,0,0)$, `distanceTravelled` = $0.0$, `hit` = false [S2, unofficial].
2.  **Hull-Based Initialization (Optional but Recommended):** To avoid computing $D^{-1}(\mathbf{p})$ which may not exist or be unique, generate a coarse hull mesh enclosing the implicit surface using Marching Cubes at low resolution (e.g., $32^3$) [S1]. Deform this hull with $D$ and rasterize it [S1]. Retrieve the deformed space position and transform it back to undeformed space via barycentric interpolation across the corresponding hull face to get an approximate start point $\hat{\mathbf{x}}_0$ [S1]. If no hull is used, $D^{-1}(\mathbf{p})$ must be computed [S1].
3.  **Ray Marching Loop:** For $i$ from $0$ to $N_{max} - 1$:
    a. Evaluate the SDF at the current undeformed position: $h = |S(\hat{\mathbf{x}}_i)|$ [S2, unofficial].
    b. **Termination Check:** If $h < \epsilon$, set `hit` = true, compute the standard normal $\mathbf{n} = \nabla S(\hat{\mathbf{x}}_i)$, compute the Jacobian $J$ at $\hat{\mathbf{x}}_i$, compute its inverse $J^{-1}$, and set `SceneHit.normal` = normalize($(J^{-1})^T \mathbf{n}$). Break the loop [S2, unofficial].
    c. **Escape Check:** If `distanceTravelled` $\ge t_{max}$, break the loop [S2, unofficial].
    d. **Step Integration:** Compute the next position using a 4th-order Runge-Kutta integrator with step size $h$:
       $$ \boldsymbol{\omega}(x, \boldsymbol{\omega}_0) = \frac{J^{-1}(x) \boldsymbol{\omega}_0}{\|J^{-1}(x) \boldsymbol{\omega}_0\|} $$
       $$ k_1 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i, \boldsymbol{\omega}_0) $$
       $$ k_2 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i + 0.5h k_1, \boldsymbol{\omega}_0) $$
       $$ k_3 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i + 0.5h k_2, \boldsymbol{\omega}_0) $$
       $$ k_4 = \boldsymbol{\omega}(\hat{\mathbf{x}}_i + h k_3, \boldsymbol{\omega}_0) $$
       $$ \hat{\mathbf{x}}_{i+1} = \hat{\mathbf{x}}_i + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4) $$
       [S2, unofficial]
    e. Update distance: `distanceTravelled` += $h$ [S2, unofficial].
4.  **Final Transform:** If `hit` is true, transform the hit position $\hat{\mathbf{x}}_{hit}$ to deformed space using $D$: $\mathbf{x}' = D(\hat{\mathbf{x}}_{hit})$ [S1]. Recompute the camera space depth of the deformed intersection point for depth testing to combine with explicit geometry [S1].

**Pseudocode:**
```python
def compute_jacobian(deform_func, x, h=0.0001):
    """Compute Jacobian of deformation D at x using central finite differences."""
    def perturb(v, axis, delta):
        p = list(v)
        p[axis] += delta
        return tuple(p)
    dx = deform_func(perturb(x, 0, h)) - deform_func(perturb(x, 0, -h))
    dy = deform_func(perturb(x, 1, h)) - deform_func(perturb(x, 1, -h))
    dz = deform_func(perturb(x, 2, h)) - deform_func(perturb(x, 2, -h))
    # J_ij = df_i / dx_j. S2 constructs J as transpose of gradients.
    return [
        (dx[0]/(2*h), dy[0]/(2*h), dz[0]/(2*h)),
        (dx[1]/(2*h), dy[1]/(2*h), dz[1]/(2*h)),
        (dx[2]/(2*h), dy[2]/(2*h), dz[2]/(2*h))
    ]

def inverse_jacobian(J):
    """Compute inverse of 3x3 matrix J."""
    inv_det = 1.0 / (J[0][0]*(J[1][1]*J[2][2] - J[1][2]*J[2][1]) - 
                     J[0][1]*(J[1][0]*J[2][2] - J[1][2]*J[2][0]) + 
                     J[0][2]*(J[1][0]*J[2][1] - J[1][1]*J[2][0]))
    return [
        ((J[1][1]*J[2][2] - J[1][2]*J[2][1])*inv_det, (J[0][2]*J[2][1] - J[0][1]*J[2][2])*inv_det, (J[0][1]*J[1][2] - J[0][2]*J[1][1])*inv_det),
        ((J[1][2]*J[2][0] - J[1][0]*J[2][2])*inv_det, (J[0][0]*J[2][2] - J[0][2]*J[2][0])*inv_det, (J[0][2]*J[1][0] - J[0][0]*J[1][2])*inv_det),
        ((J[1][0]*J[2][1] - J[1][1]*J[2][0])*inv_det, (J[0][1]*J[2][0] - J[0][0]*J[2][1])*inv_det, (J[0][0]*J[1][1] - J[0][1]*J[1][0])*inv_det)
    ]

def vec_add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def vec_scale(v, s):
    return (v[0]*s, v[1]*s, v[2]*s)

def vec_norm(v):
    l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if l == 0: return (0,0,0)
    return (v[0]/l, v[1]/l, v[2]/l)

def mat_vec_mul(M, v):
    return (M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
            M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
            M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2])

def compute_sdf_gradient(sdf_func, x, h=0.0001):
    """Compute SDF gradient at x using central finite differences."""
    def perturb(v, axis, delta):
        p = list(v); p[axis] += delta; return tuple(p)
    dx = sdf_func(perturb(x, 0, h)) - sdf_func(perturb(x, 0, -h))
    dy = sdf_func(perturb(x, 1, h)) - sdf_func(perturb(x, 1, -h))
    dz = sdf_func(perturb(x, 2, h)) - sdf_func(perturb(x, 2, -h))
    return (dx/(2*h), dy/(2*h), dz/(2*h))

def nlst_ray_march(ray_origin, ray_direction, deform_func, sdf_func, x_hat_0, max_dist, max_steps, epsilon, h_diff=0.0001):
    """
    Non-Linear Sphere Tracing.
    ray_origin: deformed space origin.
    x_hat_0: object space start point (computed via hull or D^-1).
    """
    x_hat = x_hat_0
    distance_travelled = 0.0
    hit = False
    normal = (0,0,0)
    omega0 = ray_direction

    for _ in range(max_steps):
        if distance_travelled >= max_dist:
            break
            
        sdf_val = sdf_func(x_hat)
        h = abs(sdf_val)
        
        # Termination: Surface Hit
        if h < epsilon:
            hit = True
            n = compute_sdf_gradient(sdf_func, x_hat, h_diff)
            J = compute_jacobian(deform_func, x_hat, h_diff)
            J_inv = inverse_jacobian(J)
            # n_corrected = normalize((J^-1)^T n)
            Mt_n = (J_inv[0][0]*n[0] + J_inv[1][0]*n[1] + J_inv[2][0]*n[2],
                    J_inv[0][1]*n[0] + J_inv[1][1]*n[1] + J_inv[2][1]*n[2],
                    J_inv[0][2]*n[0] + J_inv[1][2]*n[1] + J_inv[2][2]*n[2])
            normal = vec_norm(Mt_n)
            break
            
        # Compute Omega function: omega(x, omega0) = normalize(J^-1(x) * omega0)
        def get_omega(x, omega0):
            J_x = compute_jacobian(deform_func, x, h_diff)
            J_inv_x = inverse_jacobian(J_x)
            prod = mat_vec_mul(J_inv_x, omega0)
            return vec_norm(prod)

        # Runge-Kutta 4th Order
        k1 = get_omega(x_hat, omega0)
        k2 = get_omega(vec_add(x_hat, vec_scale(k1, 0.5*h)), omega0)
        k3 = get_omega(vec_add(x_hat, vec_scale(k2, 0.5*h)), omega0)
        k4 = get_omega(vec_add(x_hat, vec_scale(k3, h)), omega0)
        
        x_hat = vec_add(x_hat, vec_scale(vec_add(vec_add(vec_scale(k1, 2), vec_scale(k2, 2)), vec_add(k3, k4)), h/6.0))
        distance_travelled += h
        
    return hit, x_hat, normal
```

**Parameters:**
*   `NORMAL_DIFFERENTIAL` ($h$): Step size for finite differences. Default: $0.0001$ [S2, unofficial].
*   `MAX_STEPS`: Maximum iterations. Default: $200$ [S2, unofficial].
*   `THRESHOLD` ($\epsilon$): Hit detection threshold. Default: $0.0001$ [S2, unofficial].
*   `MAX_DISTANCE`: Maximum ray distance. Default: $400.0$ [S2, unofficial].
*   `DEFORMATION_PARAMETER` ($\alpha$): Scalar for deformation functions (e.g., rotation frequency). Default: $1.0$ [S2, unofficial].
*   Grid resolution for hull: Typically low, rarely higher than $32^3$ [S1].

**Edge Cases and Pitfalls:**
*   **Jacobian Singularity:** The Jacobian $J$ must be invertible. If the deformation causes folding or singularities, the inverse is unstable [S1][S2, unofficial]. Deformations must be locally foldover-free [S1].
*   **Inverse Deformation:** The method avoids computing $D^{-1}$ along the ray, but standard NLST requires $D^{-1}(\mathbf{p})$ for the initial seed [S1]. Hull-based initialization avoids this entirely [S1].
*   **Concave Objects:** Limited max steps may cause rays to miss concave surfaces [S1].
*   **Grazing Angles:** Intersections are expensive to evaluate at grazing angles [S1].
*   **Gradient Bound:** Sphere tracing requires $\|\nabla S\| \approx 1$. Performance degrades if the gradient is not bounded by 1 [S1].

## Subtopics

### Hull-based initialization for non-linear sphere tracing
A variant that avoids computing the inverse deformation $D^{-1}$ by generating a coarse hull mesh enclosing the implicit surface via Marching Cubes at low resolution (e.g., $32^3$) [S1]. The hull is deformed with the forward mapping $D$ and rasterized [S1]. The deformed space position is retrieved and transformed back to undeformed space via barycentric interpolation across the corresponding hull face to obtain an approximate undeformed space start point [S1]. This start point is then used to initiate the non-linear sphere tracing procedure [S1]. This is critical for deformations like smooth skinning where a unique inverse does not exist [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   Time complexity depends on the number of SDF evaluations and Jacobian computations per ray. The sub-stepping method adds ODE integration cost but does not increase SDF evaluations [S1].
*   The hull geometry is stored in a compute buffer to avoid CPU-GPU transfers [S1].

**Measured Performance:**
On NVIDIA Titan RTX at 1080p:
*   Dinosaur scene: NLST 10ms, Marching Cubes S=32 6ms, S=64 8ms, S=128 26ms, S=256 150ms [S1].
*   Head scene: NLST 13ms, Marching Cubes S=32 6ms, S=64 9ms, S=128 34ms, S=256 193ms [S1].
*   Elephant scene: NLST 10ms, Marching Cubes S=32 6ms, S=64 8ms, S=128 26ms, S=256 150ms [S1].
NLST is more than twice as fast as Marching Cubes at the lowest resolution and maintains performance as deformation complexity increases, whereas Marching Cubes scales with the cube of the grid resolution [S1].

**Strengths and Limitations:**
*   **Strengths:** Preserves thin and sharp features; handles non-linear deformations (LBS, FFDs, Kelvinlets) without inverse deformations; maintains infinite resolution; supports composition of deformation techniques [S1].
*   **Limitations:** Cannot evaluate the implicit function at arbitrary points in deformed space (limiting collision detection); requires locally foldover-free deformations; performance degrades at grazing angles; limited by max steps for concave objects [S1].

**When to Use:**
Use for interactive rendering of deformed SDFs, especially with complex deformations like Linear Blend Skinning or Free-Form Deformations where meshing is too slow or lossy [S1].

**When Not to Use:**
Do not use if the deformation causes folding/singularities, or if the SDF gradient is not bounded by 1 [S1].

## Background
NLST was proposed by Dario Seyb, Alec Jacobson, Derek Nowrouzezahrai, and Wojciech Jarosz [S1]. It builds on Barr's [1984] formulation for deforming parametric curves/surfaces [S1]. The method addresses the limitation of meshing implicit surfaces (like Marching Cubes) which is lossy and requires recomputation [S1]. It enables real-time rendering of deformed SDFs using popular deformation techniques previously limited to explicit surfaces [S1].

## Sources
[S1] Non-linear sphere tracing for rendering deformed signed distance fields, https://doi.org/10.1145/3355089.3356502, fetched 2026-10-29
[S2] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
