# Single Scatter Volume Rendering (Point/Spot Lights)

Also called: Houdini ray marcher algorithm, Wren volume rendering

## Overview
Single scatter volume rendering for point and spot lights is a restricted version of the general single scatter algorithm [19-direct-volume-ray-casting.md] that simplifies the Direct Source Model (DSM) for point sources. It computes the light scattered once from a point or spot light into the volume and then to the camera. It differs from standard Direct Volume Ray Casting (DVR) by explicitly modeling the light transport term for single scattering events rather than just accumulating density, and it differs from path tracing methods by ignoring multiple scattering and indirect illumination [S1, unofficial].

## How it works
**Inputs:**
*   Camera position $\mathbf{x}$ and view direction $\hat{\mathbf{n}}$.
*   Light position $\mathbf{x}_L$ and intensity term $F(\hat{\mathbf{N}})$.
*   Volume density field $\rho(\mathbf{x})$ and scattering coefficient field $b(\mathbf{x})$.
*   Phase function $P(\hat{\mathbf{n}}, \hat{\mathbf{N}})$.
*   Optical depth calculation function $T(s_1, s_2, \mathbf{x}, \hat{\mathbf{d}})$, representing transmittance from $s_1$ to $s_2$ along direction $\hat{\mathbf{d}}$ starting at $\mathbf{x}$.

**Outputs:**
*   Radiance $L_1(\mathbf{x}, \hat{\mathbf{n}})$ for the pixel.

**Data Structures:**
*   The volume is typically represented as a 3D grid or texture storing density $\rho$ and scattering coefficient $b$.
*   Transmittance $T$ is computed on the fly or via precomputed depth maps (DSM) depending on implementation. In the general integral form, it is computed via numerical integration.

**Steps:**
1.  For each pixel, define the ray origin $\mathbf{x}$ and direction $\hat{\mathbf{n}}$.
2.  Initialize accumulated radiance $L = 0$.
3.  Discretize the integration path $s$ from $0$ to $s_{max}$ (where $s_{max}$ is the distance to the volume boundary or far plane).
4.  For each step $s_i$:
    a. Calculate the current position in the volume: $\mathbf{p} = \mathbf{x} - \hat{\mathbf{n}}s_i$.
    b. Calculate the direction to the light: $\hat{\mathbf{N}} = \frac{\mathbf{x} - \mathbf{x}_L - \hat{\mathbf{n}}s_i}{|\mathbf{x} - \mathbf{x}_L - \hat{\mathbf{n}}s_i|}$.
    c. Sample the scattering coefficient $b(\mathbf{p})$ and phase function $P(\hat{\mathbf{n}}, \hat{\mathbf{N}})$.
    d. Calculate transmittance from camera to $\mathbf{p}$: $T_{cam} = T(0, s_i, \mathbf{x}, \hat{\mathbf{n}})$.
    e. Calculate transmittance from $\mathbf{p}$ to light: $T_{light} = T(0, |\mathbf{p} - \mathbf{x}_L|, \mathbf{p}, \hat{\mathbf{N}})$.
    f. Accumulate contribution: $L += T_{cam} \times b(\mathbf{p}) \times P(\hat{\mathbf{n}}, \hat{\mathbf{N}}) \times T_{light} \times F(\hat{\mathbf{N}}) \times \Delta s$.
5.  Return $L$.

**Formula:**
The radiance $L_1(\mathbf{x}, \hat{\mathbf{n}})$ is given by:

$$
L_1(\mathbf{x}, \hat{\mathbf{n}}) = \int_0^\infty ds \, T(0, s, \mathbf{x}, \hat{\mathbf{n}}) \times b(\mathbf{x} - \hat{\mathbf{n}}s) P(\hat{\mathbf{n}}, \hat{\mathbf{N}}) \times T(0, |\mathbf{x} - \hat{\mathbf{n}}s - \mathbf{x}_L|, \mathbf{x} - \hat{\mathbf{n}}s, \hat{\mathbf{N}}) F(\hat{\mathbf{N}})
$$

where:
*   $\mathbf{x}$ is the camera position.
*   $\hat{\mathbf{n}}$ is the view direction.
*   $s$ is the path length along the view ray.
*   $\mathbf{x}_L$ is the light position.
*   $\hat{\mathbf{N}}$ is the unit vector from the scattering point to the light:
    $$
    \hat{\mathbf{N}} = \frac{\mathbf{x} - \mathbf{x}_L - \hat{\mathbf{n}}s}{|\mathbf{x} - \mathbf{x}_L - \hat{\mathbf{n}}s|}
    $$
*   $b(\mathbf{x})$ is the scattering coefficient at position $\mathbf{x}$.
*   $P(\hat{\mathbf{n}}, \hat{\mathbf{N}})$ is the phase function.
*   $T(s_1, s_2, \mathbf{x}, \hat{\mathbf{d}})$ is the transmittance from $s_1$ to $s_2$ along direction $\hat{\mathbf{d}}$ starting at $\mathbf{x}$.
*   $F(\hat{\mathbf{N}})$ is the light intensity term.

**Pitfalls:**
*   **Missing Density Modulation:** Implementations such as the Wren `evalVolume()` routine and the Houdini ray marcher often omit the scattering coefficient factor $b$ (setting it to 1) [S1, unofficial]. This effectively assumes isotropic scattering and ignores density modulation. Consequently, low-density regions or holes (where $\rho=0$ and $b=0$) contribute scattered light with the same strength as high-density regions, which is physically incorrect [S1, unofficial].
*   **Void Contribution:** In the correct formulation, a hole inside a cloud with $\rho=0$ and $b=0$ should yield zero scattered light contribution. Incorrect implementations generate non-zero contributions from these voids [S1, unofficial].
*   **Mitigation:** To fix the void issue, the color definition may need to include a factor proportional to density $\rho$, distinct from the quantity often called "density" in some software (which may represent $1-T$) [S1, unofficial].

## Operating characteristics
*   **Complexity:** Linear with respect to the number of samples along the ray.
*   **Strengths:** Physically plausible single scattering for point lights; computationally cheaper than full path tracing.
*   **Limitations:** Ignores multiple scattering; sensitive to implementation errors regarding density modulation (as seen in Wren/Houdini); requires accurate light-to-volume transmittance calculation.
*   **When to use:** When single scattering effects from point/spot lights are desired and performance is a constraint, but physical accuracy regarding density modulation is maintained.

## Background
This algorithm is a restricted version of the general single scatter algorithm for lighting that does not include volumetric lights. It is specifically used for point sources, such as point lights and spot lights, where the Direct Source Model (DSM) reduces further [S1, unofficial]. The algorithm is used in the Wren renderer and the Houdini ray marcher [S1, unofficial].

## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
