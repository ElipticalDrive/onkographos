# Single Scatter Volume Rendering (Point/Spot Lights)

Also called: Houdini ray marcher algorithm, Wren volume rendering

## Overview
Single scatter volume rendering for point and spot lights is a restricted version of the general single scatter algorithm [19-direct-volume-ray-casting.md] that simplifies the Direct Source Model (DSM) for point sources [S1, unofficial]. It computes the light scattered once from a point or spot light into the volume and then to the camera [S1, unofficial].

## How it works
**Inputs:** Camera position $\mathbf{x}$, view direction $\hat{\mathbf{n}}$, light position $\mathbf{x}_L$, light intensity term $F(\hat{\mathbf{N}})$, volume density/scattering fields, phase function $P(\hat{\mathbf{n}}, \hat{\mathbf{N}})$, and transmittance function $T$ [S1, unofficial].
**Outputs:** Radiance $L_1(\mathbf{x}, \hat{\mathbf{n}})$ for the pixel [S1, unofficial].
**Data Structures:** The volume is represented as a 3D grid or texture storing density $\rho$ and scattering coefficient $b$ [S1, unofficial]. Transmittance $T$ is computed on the fly or via precomputed depth maps (DSM) [S1, unofficial].

**Formula:**
The radiance $L_1(\mathbf{x}, \hat{\mathbf{n}})$ is computed by integrating along the view ray [S1, unofficial]:
$$
L_1(\mathbf{x}, \hat{\mathbf{n}}) = \int_0^\infty ds \, T(0, s, \mathbf{x}, \hat{\mathbf{n}}) \times b(\mathbf{x} - \hat{\mathbf{n}}s) P(\hat{\mathbf{n}}, \hat{\mathbf{N}}) \times T(0, |\mathbf{x} - \hat{\mathbf{n}}s - \mathbf{x}_L|, \mathbf{x} - \hat{\mathbf{n}}s, \hat{\mathbf{N}}) F(\hat{\mathbf{N}}) \quad (32)
$$
where the unit vector $\hat{\mathbf{N}}$ from the scattering point to the light is [S1, unofficial]:
$$
\hat{\mathbf{N}} = \frac{\mathbf{x} - \mathbf{x}_L - \hat{\mathbf{n}}s}{|\mathbf{x} - \mathbf{x}_L - \hat{\mathbf{n}}s|} \quad (33)
$$
Variables: $\mathbf{x}$ is the camera position, $\hat{\mathbf{n}}$ is the view direction, $s$ is the path length along the view ray, $\mathbf{x}_L$ is the light position, $b(\mathbf{x})$ is the scattering coefficient, $P(\hat{\mathbf{n}}, \hat{\mathbf{N}})$ is the phase function, $T(s_1, s_2, \mathbf{x}, \hat{\mathbf{d}})$ is the transmittance from $s_1$ to $s_2$ along direction $\hat{\mathbf{d}}$ starting at $\mathbf{x}$, and $F(\hat{\mathbf{N}})$ is the light intensity term [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def single_scatter_point_light(ray_origin, ray_dir, light_pos, light_intensity_func, scattering_coeff_field, phase_func, transmittance_func, step_size, max_distance):
    L = 0.0
    s = 0.0
    while s < max_distance:
        p = ray_origin - ray_dir * s
        N_vec = ray_origin - light_pos - ray_dir * s
        N_hat = N_vec / (N_vec[0]**2 + N_vec[1]**2 + N_vec[2]**2)**0.5
        b_val = scattering_coeff_field.sample(p)
        P_val = phase_func(ray_dir, N_hat)
        T_cam = transmittance_func(0, s, ray_origin, ray_dir)
        dist_to_light = (p[0] - light_pos[0])**2 + (p[1] - light_pos[1])**2 + (p[2] - light_pos[2])**2
        T_light = transmittance_func(0, dist_to_light**0.5, p, N_hat)
        L += T_cam * b_val * P_val * T_light * light_intensity_func(N_hat) * step_size
        s += step_size
    return L
```

**Pitfalls:**
*   **Missing Density Modulation:** Implementations such as the Wren `evalVolume()` routine and the Houdini ray marcher often omit the scattering coefficient factor $b$ (and phase function $P$), effectively setting $bP=1$ [S1, unofficial]. This assumes isotropic scattering and ignores density modulation [S1, unofficial].
*   **Void Contribution:** In the correct formulation, a hole inside a cloud with $\rho=0$ and $b=0$ should yield zero scattered light contribution [S1, unofficial]. Incorrect implementations generate non-zero contributions from these voids, giving them the same strength as high-density regions [S1, unofficial].
*   **Mitigation:** To fix the void issue, the color definition may need to include a factor proportional to density $\rho$, distinct from the quantity often called "density" in some software (which may represent $1-T$) [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This algorithm is a restricted version of the general single scatter algorithm for lighting that does not include volumetric lights [S1, unofficial]. It is specifically used for point sources, such as point lights and spot lights, where the Direct Source Model (DSM) reduces further [S1, unofficial]. The algorithm is used in the Wren renderer and the Houdini ray marcher [S1, unofficial].

## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
