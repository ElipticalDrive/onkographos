# Surface Rendering Equation

Also called: Reflectance Equation, Kajiya's Rendering Equation, Rendering Equation (Kajiya)

## Overview
The Surface Rendering Equation is an integral equation that defines the outgoing radiance $L_o$ at a point on a surface as the sum of emitted radiance and reflected incoming radiance [S1][S2, S4, S5, unofficial]. It serves as the fundamental boundary condition for the Volume Rendering Equation, specifying the radiation field at surface boundaries [S3, S5, unofficial]. Unlike the Volume Rendering Equation which models light transport within a participating medium, the Surface Rendering Equation models light interaction at the interface of a surface, assuming vacuum conditions where no absorption, emission, or scattering occurs in the volume immediately adjacent to the surface [S3, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Surface position $\mathbf{x}$, surface normal $\mathbf{n}$, outgoing direction $\boldsymbol{\omega}_o$, incoming direction $\boldsymbol{\omega}_i$, emitted radiance $L_e$, incoming radiance $L_i$, and the surface scattering function (BRDF $f_r$ or BSDF $f_s$) [S1][S4, unofficial].
*   **Output:** Outgoing radiance $L_o(\mathbf{x}, \boldsymbol{\omega}_o)$ [S1][S4, unofficial].

**Data Structures**
The method relies on the geometric definition of the hemisphere $\Omega$ centered around the surface normal $\mathbf{n}$, containing all directions $\boldsymbol{\omega}_i$ such that $\boldsymbol{\omega}_i \cdot \mathbf{n} > 0$ [S1][S4, unofficial]. The BRDF $f_r(\mathbf{x}, \boldsymbol{\omega}_i, \boldsymbol{\omega}_o)$ is a function mapping two directions and a position to a scalar value representing the ratio of reflected radiance to incident irradiance [S1][S4, unofficial].

**Formulas**
The general form of the Surface Rendering Equation is [S2, S4, S5, unofficial]:

$$ L_o(\mathbf{x}, \boldsymbol{\omega}_o) = L_e(\mathbf{x}, \boldsymbol{\omega}_o) + \int_{\Omega} f_r(\mathbf{x}, \boldsymbol{\omega}_i, \boldsymbol{\omega}_o) L_i(\mathbf{x}, \boldsymbol{\omega}_i) (\boldsymbol{\omega}_i \cdot \mathbf{n}) \, d\boldsymbol{\omega}_i $$

Where:
*   $L_o(\mathbf{x}, \boldsymbol{\omega}_o)$ is the outgoing spectral radiance at position $\mathbf{x}$ in direction $\boldsymbol{\omega}_o$ [S1][S4, unofficial].
*   $L_e(\mathbf{x}, \boldsymbol{\omega}_o)$ is the emitted spectral radiance from the surface at $\mathbf{x}$ in direction $\boldsymbol{\omega}_o$ [S1][S4, unofficial].
*   $f_r(\mathbf{x}, \boldsymbol{\omega}_i, \boldsymbol{\omega}_o)$ is the Bidirectional Reflectance Distribution Function (BRDF), describing how light is reflected from direction $\boldsymbol{\omega}_i$ to $\boldsymbol{\omega}_o$ [S1][S4, unofficial].
*   $L_i(\mathbf{x}, \boldsymbol{\omega}_i)$ is the incoming spectral radiance at $\mathbf{x}$ from direction $\boldsymbol{\omega}_i$ [S1][S4, unofficial].
*   $\Omega$ is the unit hemisphere centered around $\mathbf{n}$ containing all possible incoming directions where $\boldsymbol{\omega}_i \cdot \mathbf{n} > 0$ [S1][S4, unofficial].
*   $\boldsymbol{\omega}_i \cdot \mathbf{n}$ (or $\cos \theta_i$) is the cosine of the angle between the incoming direction and the surface normal, accounting for Lambert's cosine law [S2, S4, unofficial]. This term scales the incident light by the projected area [S1][S4, unofficial].
*   $d\boldsymbol{\omega}_i$ is the differential solid angle element [G].

For transparent surfaces, the boundary condition combines explicit emission and implicit scattering using a surface scattering kernel $k$ [S3, unofficial]:

$$ I(\mathbf{x}, \mathbf{n}, \nu) = E(\mathbf{x}, \mathbf{n}, \nu) + \iint_{\Omega^-} k(\mathbf{x}, \mathbf{n}', \mathbf{n}, \nu', \nu) I^{(\text{in})}(\mathbf{x}, \mathbf{n}', \nu') \, d\Omega' \, d\nu' $$

Where $I^{(\text{in})}$ is the incoming intensity defined by evaluating the intensity at a position shifted slightly along the negative surface normal [S3, unofficial].

**Steps**
1.  **Determine Outgoing Direction:** Identify the viewing direction $\boldsymbol{\omega}_o$ for which the radiance is being computed [S1][S4, unofficial].
2.  **Retrieve Emission:** Get the emitted radiance $L_e(\mathbf{x}, \boldsymbol{\omega}_o)$ from the material properties [S1][S4, unofficial].
3.  **Sample Incoming Radiance:** For each direction $\boldsymbol{\omega}_i$ in the hemisphere $\Omega$, determine the incoming radiance $L_i(\mathbf{x}, \boldsymbol{\omega}_i)$ [S1][S4, unofficial]. In practice, $L_i$ is often found by ray casting from $\mathbf{x}$ in direction $\boldsymbol{\omega}_i$ to find the next surface intersection [S1][S5, unofficial].
4.  **Evaluate BRDF:** Compute $f_r(\mathbf{x}, \boldsymbol{\omega}_i, \boldsymbol{\omega}_o)$ using the material's BRDF model [S1][S4, unofficial].
5.  **Compute Geometry Term:** Calculate the dot product $\cos \theta_i = \max(0, \boldsymbol{\omega}_i \cdot \mathbf{n})$ [S4, unofficial].
6.  **Integrate:** Sum the product $f_r \cdot L_i \cdot \cos \theta_i$ over the hemisphere $\Omega$ [S1][S4, unofficial].
7.  **Sum:** Add the emission term $L_e$ to the integral result to obtain $L_o$ [S1][S4, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def normalize(v):
    l = math.sqrt(dot(v, v))
    return (v[0]/l, v[1]/l, v[2]/l)
def vec3(x, y, z): return (x, y, z)

def surface_rendering_equation(x, n, omega_o, material, scene, num_samples=16):
    """
    Computes the outgoing radiance at surface point x using Monte Carlo integration.
    scene and material provide standard interface methods [G].
    """
    # 1. Get emitted radiance
    L_e = material.emitted_radiance(x, omega_o)
    
    # 2. Initialize integral sum
    L_reflected = 0.0
    
    # 3. Monte Carlo Integration over the hemisphere
    for _ in range(num_samples):
        # Sample a direction uniformly over the hemisphere centered at n
        omega_i, pdf = sample_uniform_hemisphere(n)
        
        # 4. Get incoming radiance by ray casting
        hit_point, hit_normal = scene.ray_cast(x, omega_i)
        
        if hit_point is not None:
            # Recursively compute L_i from the next surface intersection
            L_i = surface_rendering_equation(hit_point, hit_normal, -omega_i, scene.material_at(hit_point), scene, num_samples)
        else:
            # If no surface is hit, L_i comes from the environment map or sky
            L_i = scene.environment_radiance(omega_i)
            
        # 5. Evaluate BRDF
        f_r = material.brdf(x, omega_i, omega_o)
        
        # 6. Geometry term (Lambert's cosine law)
        cos_theta_i = max(0.0, dot(omega_i, n))
        
        # 7. Accumulate contribution divided by PDF for unbiased estimation
        if pdf > 0.0:
            L_reflected += (f_r * L_i * cos_theta_i) / pdf
    
    # 8. Average samples and add emission
    return L_e + L_reflected / num_samples

def sample_uniform_hemisphere(n):
    """
    Samples a direction uniformly over the hemisphere centered around normal n.
    Returns (direction, pdf). Uses standard math functions [G].
    """
    u1 = random.random()
    u2 = random.random()
    theta = 2.0 * math.pi * u1
    phi = math.acos(math.sqrt(u2))
    
    # Construct direction in local space
    local_dir = vec3(math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi))
    
    # Rotate to world space aligned with n
    if abs(n[2]) < 0.999:
        up = vec3(0.0, 0.0, 1.0)
    else:
        up = vec3(1.0, 0.0, 0.0)
    tangent = normalize(cross(up, n))
    bitangent = cross(n, tangent)
    world_dir = vec3(tangent[0]*local_dir[0] + bitangent[0]*local_dir[1] + n[0]*local_dir[2],
                     tangent[1]*local_dir[0] + bitangent[1]*local_dir[1] + n[1]*local_dir[2],
                     tangent[2]*local_dir[0] + bitangent[2]*local_dir[1] + n[2]*local_dir[2])
    
    # PDF for uniform hemisphere sampling is 1 / (2 * pi)
    pdf = 1.0 / (2.0 * math.pi)
    return world_dir, pdf
```

**Parameters**
*   $\mathbf{x}$: Location in space [S1].
*   $\boldsymbol{\omega}_o$: Direction of outgoing light [S1].
*   $\boldsymbol{\omega}_i$: Direction of incoming light (negative direction of the ray coming toward $\mathbf{x}$) [S1].
*   $\mathbf{n}$: Surface normal at $\mathbf{x}$ [S1].
*   $\lambda$: Wavelength of light (optional, for spectral rendering) [S1].
*   $t$: Time (optional, for transient rendering) [S1].

**Edge Cases and Pitfalls**
*   **Transmission/Subsurface Scattering:** The basic equation does not capture transmission, subsurface scattering, polarization, phosphorescence, interference, fluorescence, or non-linear effects [S1]. These require extensions like the BSDF or volume rendering equations [S1][S3, unofficial].
*   **Recursive Nature:** The equation is recursive because $L_i$ depends on $L_o$ from other points [S1]. This makes analytic solutions impossible for general cases, requiring numerical methods like Monte Carlo integration [S2, S4, unofficial].
*   **Vacuum Assumption:** The equation assumes vacuum conditions between surfaces [S3, unofficial]. For participating media, it serves only as a boundary condition [S3, unofficial].
*   **Time Dependence:** For scenes where light travel time is significant, the equation must be generalized to the transient rendering equation [S1].

## Subtopics

### [Bidirectional Reflectance Distribution Function (BRDF)](14809-bidirectional-reflectance-distribution-function-brdf.md)
Defines the ratio of reflected radiance to incident irradiance, serving as the core scattering function $f_r$ in the Surface Rendering Equation. It is the optical model for surface rendering and provides the boundary condition for the Volume Rendering Equation. Choose this when modeling opaque surface reflections.

## Operating characteristics
*   **Complexity:** The equation is a Fredholm integral equation of the second kind [S1]. Solving it exactly is computationally intensive because it requires integrating over the hemisphere $\Omega$ for every surface point, and $L_i$ itself requires ray casting to other surfaces [S2, S4, unofficial].
*   **Performance:** Direct evaluation is infeasible for complex scenes [S2, S4, unofficial]. Algorithms like Radiosity solve a discrete approximation [S1], while Path Tracing and Distributed Ray Tracing use Monte Carlo integration to estimate the integral [S1][S2, unofficial]. Path tracing improves upon distributed ray tracing by simplifying the sampling strategy [S1].
*   **Strengths:** It provides a unified theoretical framework for global illumination, accurately describing light transport and surface interaction [S4, unofficial]. It is linear and spatially homogeneous, allowing for various factorings and rearrangements [S1].
*   **Limitations:** It does not account for transmission, subsurface scattering, polarization, or time-dependent effects without modification [S1]. It is not suitable for scenes with participating media without coupling with the Volume Rendering Equation [S1][S3, unofficial].

## Background
The Surface Rendering Equation was independently introduced into computer graphics by David Immel, Michael Cohen, and Donald Greenberg, and by James Kajiya in 1986 [S1][S2, unofficial]. It was developed as a unified theoretical framework to describe light transport and surface interaction, serving as the basis for global illumination algorithms such as radiosity, path tracing, and photon mapping [S1][S4, unofficial]. The equation is fundamental to physically based rendering, describing the relationships between the BRDF and radiometric quantities [S1]. It is a special case of the radiative transfer equation for vacuum conditions [S3, unofficial].

## Sources
[S1] Rendering equation, https://en.wikipedia.org/wiki/Rendering_equation, fetched 2026-10-26
[S2] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S3] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S4] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S5] ボリュームレンダリング方程式(Volume Rendering Equation) 2, https://rayspace.xyz/notes/VLTE2/, fetched 2026-10-30 (unofficial)
