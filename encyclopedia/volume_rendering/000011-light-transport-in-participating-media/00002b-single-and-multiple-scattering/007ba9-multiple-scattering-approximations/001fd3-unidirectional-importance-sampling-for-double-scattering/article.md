# Unidirectional Importance Sampling for Double-Scattering

Also called: Analytic unidirectional PDF sampling, Joint importance sampling of low-order volumetric scattering (unidirectional)

## Overview
A fully analytic method to importance sample the geometry terms along 3-segment paths (double-scattering) in isotropic participating media [S1]. It provides a closed-form joint PDF for the double-scattering path without requiring precomputed tables or numerical integration, contrasting with methods like [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) or [Tabulated Importance Sampling for Anisotropic Scattering](4542-tabulated-importance-sampling-for-anisotropic-scattering.md) [S1]. The method generalizes and complements Kulla and Fajardo's [2012] equiangular sampling for 2-segment paths by sampling the intermediate vertex and propagation distance proportionally to the inverse distance to the light source, whereas single-scattering methods sample proportionally to the inverse squared distance [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position $\mathbf{d}$, camera ray direction $\omega_{dc}$, light source position $\mathbf{a}$, uniform random numbers $\xi_1, \xi_2, \xi, \xi_3 \in [0, 1)$, and maximum sampling distance $t_{dc}^{\max}$ along the ray $(\mathbf{d}, \omega_{dc})$ [S1].
*   **Outputs:** Double-scattering vertex position $\mathbf{b}$, distance $t_{dc}$ along the camera ray to the second scattering event, and the joint PDF value $p(\mathbf{b}, t_{dc} | \Xi)$ [S1].

**Data Structures:**
The method relies on standard geometric primitives: points ($\mathbb{R}^3$), vectors ($\mathbb{R}^3$), and scalars [S1].

**Geometric Definitions:**
Let $\mathbf{c}$ be the point on the camera ray $(\mathbf{d}, \omega_{dc})$ at distance $t_{dc}$ [S1].
*   $h_{da}^{\perp}$: The perpendicular distance between $\mathbf{a}$ and the camera ray $(\mathbf{d}, \omega_{dc})$, calculated as $\|\mathbf{a} - (\mathbf{d} + t_{da}^{\perp} \omega_{dc})\|$ [S1].
*   $t_{da}^{\perp}$: The signed distance from $\mathbf{d}$ to the projection of $\mathbf{a}$ onto the camera ray, calculated as $(\mathbf{a} - \mathbf{d}) \cdot \omega_{dc}$ [S1].
*   $h_{ca}^{\perp}$: The perpendicular distance between $\mathbf{a}$ and the ray $(\mathbf{c}, \omega_{cb})$, calculated as $\|\mathbf{a} - (\mathbf{c} + t_{ca}^{\perp} \omega_{cb})\|$ [S1].
*   $t_{ca}^{\perp}$: The signed distance from $\mathbf{c}$ to the projection of $\mathbf{a}$ onto the ray $(\mathbf{c}, \omega_{cb})$, calculated as $(\mathbf{a} - \mathbf{c}) \cdot \omega_{cb}$ [S1].

**Numbered Steps:**

1.  **Sample Distance $t_{dc}$:**
    Calculate $h_{da}^{\perp}$ and $t_{da}^{\perp}$ for the camera ray and light $\mathbf{a}$ [S1].
    Compute the normalization constant $C_{t_{dc}}^{\max}$ using the inverse hyperbolic sine (asinh):
    $$ C_{t_{dc}}^{\max} = \text{asinh}\left(\frac{t_{dc}^{\max} - t_{da}^{\perp}}{h_{da}^{\perp}}\right) - \text{asinh}\left(\frac{-t_{da}^{\perp}}{h_{da}^{\perp}}\right) $$
    Generate $\xi_3 \in [0, 1)$ and compute the inverse CDF:
    $$ t_{dc} = t_{da}^{\perp} + h_{da}^{\perp} \sinh\left( \xi_3 \left[ \text{asinh}\left(\frac{t_{dc}^{\max} - t_{da}^{\perp}}{h_{da}^{\perp}}\right) - \text{asinh}\left(\frac{-t_{da}^{\perp}}{h_{da}^{\perp}}\right) \right] + \text{asinh}\left(\frac{-t_{da}^{\perp}}{h_{da}^{\perp}}\right) \right) $$
    The first scattering vertex is $\mathbf{c} = \mathbf{d} + t_{dc} \omega_{dc}$ [S1].

2.  **Sample Direction $\omega_{cb}$:**
    Define a local coordinate system at $\mathbf{c}$ where the z-axis points from $\mathbf{c}$ to $\mathbf{a}$ ($\mathbf{a} - \mathbf{c}$) [S1].
    Generate $\xi_1, \xi_2 \in [0, 1)$ and compute spherical coordinates:
    $$ \theta_{cb} = \pi(1 - \sqrt{\xi_1}), \quad \phi_{cb} = 2\pi\xi_2 $$
    Convert $(\theta_{cb}, \phi_{cb})$ to a direction vector in the local frame, then rotate to world coordinates to obtain $\omega_{cb}$ [S1].
    *Note: The conditional PDF is $p(\omega_{cb} | t_{dc}, \Xi) = \frac{\pi - \theta_{cb}}{\pi^3 \sin \theta_{cb}}$, which diverges as $\theta_{cb} \to 0$ but is effectively cancelled by the sampling strategy [S1].*

3.  **Sample Distance $t_{cb}$:**
    Calculate $h_{ca}^{\perp}$ and $t_{ca}^{\perp}$ for the ray $(\mathbf{c}, \omega_{cb})$ and light $\mathbf{a}$ [S1].
    Generate $\xi \in [0, 1)$ and compute the inverse CDF of the equiangular PDF:
    $$ t_{cb} = t_{ca}^{\perp} + h_{ca}^{\perp} \tan\left(\xi(\pi - \theta_{cb}) + \theta_{cb} - \frac{\pi}{2}\right) $$
    The second scattering vertex is $\mathbf{b} = \mathbf{c} + t_{cb} \omega_{cb}$ [S1].

4.  **Compute Joint PDF:**
    Calculate the geometry terms $G(\mathbf{a}, \mathbf{b}) = \frac{1}{\|\mathbf{a} - \mathbf{b}\|^2}$ and $G(\mathbf{b}, \mathbf{c}) = \frac{1}{\|\mathbf{b} - \mathbf{c}\|^2} = \frac{1}{t_{cb}^2}$ [S1].
    The joint PDF is:
    $$ p(\mathbf{b}, t_{dc} | \Xi) = \frac{G(\mathbf{a}, \mathbf{b}) G(\mathbf{b}, \mathbf{c})}{\pi^3 C_{t_{dc}}^{\max}} $$
    The constant $C_{t_{dc}}^{\max}$ incorporates the product of the three isotropic phase functions $(4\pi)^{-3}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def sub(v1, v2):
    return (v1[0]-v2[0], v1[1]-v2[1], v1[2]-v2[2])

def add(v1, v2):
    return (v1[0]+v2[0], v1[1]+v2[1], v1[2]+v2[2])

def scale(v, s):
    return (v[0]*s, v[1]*s, v[2]*s)

def norm(v):
    return math.sqrt(dot(v, v))

def normalize(v):
    n = norm(v)
    if n < 1e-8: return (0, 0, 1)
    return (v[0]/n, v[1]/n, v[2]/n)

def cross(v1, v2):
    return (v1[1]*v2[2] - v1[2]*v2[1],
            v1[2]*v2[0] - v1[0]*v2[2],
            v1[0]*v2[1] - v1[1]*v2[0])

def sample_double_scattering_unidirectional(d, omega_dc, a, xi1, xi2, xi_cb, xi_dc, t_dc_max):
    # 1. Sample t_dc
    da = sub(a, d)
    t_da_perp = dot(da, omega_dc)
    proj_a_cam = add(d, scale(omega_dc, t_da_perp))
    h_da_perp = norm(sub(a, proj_a_cam))
    
    if h_da_perp < 1e-8:
        h_da_perp = 1e-8
        
    u_max = (t_dc_max - t_da_perp) / h_da_perp
    u_min = (0.0 - t_da_perp) / h_da_perp
    
    asinh_u_max = math.asinh(u_max)
    asinh_u_min = math.asinh(u_min)
    
    C_t_dc_max = asinh_u_max - asinh_u_min
    
    u = asinh_u_min + xi_dc * (asinh_u_max - asinh_u_min)
    t_dc = t_da_perp + h_da_perp * math.sinh(u)
    
    c = add(d, scale(omega_dc, t_dc))
    
    # 2. Sample omega_cb
    z_axis = normalize(sub(a, c))
    up = (0, 1, 0)
    if abs(dot(z_axis, up)) > 0.999:
        up = (1, 0, 0)
    x_axis = normalize(cross(z_axis, up))
    y_axis = cross(x_axis, z_axis)
    
    theta_cb = math.pi * (1.0 - math.sqrt(xi1))
    phi_cb = 2.0 * math.pi * xi2
    
    sin_theta = math.sin(theta_cb)
    cos_theta = math.cos(theta_cb)
    cos_phi = math.cos(phi_cb)
    sin_phi = math.sin(phi_cb)
    
    local_dir = (sin_theta * cos_phi, sin_theta * sin_phi, cos_theta)
    omega_cb = (local_dir[0]*x_axis[0] + local_dir[1]*y_axis[0] + local_dir[2]*z_axis[0],
                local_dir[0]*x_axis[1] + local_dir[1]*y_axis[1] + local_dir[2]*z_axis[1],
                local_dir[0]*x_axis[2] + local_dir[1]*y_axis[2] + local_dir[2]*z_axis[2])
    omega_cb = normalize(omega_cb)
    
    # 3. Sample t_cb
    ca = sub(a, c)
    t_ca_perp = dot(ca, omega_cb)
    proj_a_cb = add(c, scale(omega_cb, t_ca_perp))
    h_ca_perp = norm(sub(a, proj_a_cb))
    
    if h_ca_perp < 1e-8:
        h_ca_perp = 1e-8
        
    angle = xi_cb * (math.pi - theta_cb) + theta_cb - math.pi / 2.0
    t_cb = t_ca_perp + h_ca_perp * math.tan(angle)
    
    b = add(c, scale(omega_cb, t_cb))
    
    # 4. Compute Joint PDF
    dist_ab = norm(sub(a, b))
    if dist_ab < 1e-8: dist_ab = 1e-8
    G_ab = 1.0 / (dist_ab ** 2)
    
    if t_cb < 1e-8: t_cb = 1e-8
    G_bc = 1.0 / (t_cb ** 2)
    
    pdf = (G_ab * G_bc) / (math.pi ** 3 * C_t_dc_max)
    
    return b, t_dc, pdf
```

## Subtopics

### [Tabulated Importance Sampling for Anisotropic Scattering](4542-tabulated-importance-sampling-for-anisotropic-scattering.md)
A method to efficiently tabulate target probability density functions (PDFs) for unidirectional and bidirectional factorizations to handle anisotropic scattering in participating media. It solves the problem of analytically unavailable conditional PDFs for double-scattering paths by precomputing accurate approximations in a compact 2D table, avoiding the limited accuracy and overhead of on-the-fly tabulation. Unlike [Unidirectional Importance Sampling for Double-Scattering](2151-unidirectional-importance-sampling-for-double-scattering.md) which relies on analytic formulations for isotropic media, this method supports general anisotropic phase functions by exploiting symmetries to reduce dimensionality.

## Operating characteristics
**Time and Memory Complexity:**
The method computes in constant time per sample and requires constant memory, as it involves only basic arithmetic operations and trigonometric functions without precomputation or table lookups [S1].

**Measured Performance:**
Not given in the sources.

**Scaling:**
The computational cost per sample is independent of scene size or complexity, as it samples directly from the analytic PDF [S1].

**Strengths and Limitations:**
*   **Strengths:** Fully analytic closed-form solution, zero precomputation overhead, low memory footprint, and reduces variance by analytically cancelling singularities in the geometry terms [S1].
*   **Limitations:** Restricted to isotropic participating media. The directional PDF diverges as $\theta_{cb} \to 0$, though the sampling strategy mitigates this [S1]. Requires a user-defined maximum sampling distance $t_{dc}^{\max}$ to bound the integral, which diverges at infinity [S1].

**When to Use:**
Use when rendering isotropic participating media where double-scattering contributions are significant and analytic sampling is preferred over numerical or tabulated approaches [S1].

**When Not to Use:**
Avoid for anisotropic scattering media; use [Tabulated Importance Sampling for Anisotropic Scattering](4542-tabulated-importance-sampling-for-anisotropic-scattering.md) instead [S1].

## Background
The method was introduced in the paper "Joint importance sampling of low-order volumetric scattering" [S1]. It generalizes and complements Kulla and Fajardo's [2012] equiangular sampling for 2-segment paths [S1]. The approach subsumes Kalos' [1963] OCF estimator by sampling two distances and a direction to construct two intermediate vertices between the camera and light [S1].

## Sources
[S1] Joint importance sampling of low-order volumetric scattering, https://doi.org/10.1145/2508363.2508411, fetched 2026-10-28
