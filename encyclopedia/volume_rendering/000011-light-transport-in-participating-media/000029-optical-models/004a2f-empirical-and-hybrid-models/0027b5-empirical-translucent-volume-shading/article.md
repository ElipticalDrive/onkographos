# Empirical Translucent Volume Shading

Also called: Empirical volume shading model, Interactive Translucent Volume Shading, Volumetric light attenuation model

## Overview
Empirical Translucent Volume Shading is an interactive optical model for volume rendering that captures the qualitative appearance of translucency and volumetric shadows by adding a blurred indirect light contribution to the direct light term [S1]. It solves the problem of rendering semi-transparent volumetric data with realistic light transport effects at interactive rates, avoiding the computational cost of full multiple scattering simulations [S1]. Unlike physically accurate methods, it prioritizes visual fidelity (color bleeding, diffusion) over quantitative accuracy, and unlike analytical approximations, it imposes no restrictions on external illumination or optical properties [S1].

## How it works
The method computes the final eye radiance by integrating along the view ray, modulating the volume's reflectance with a composite shading term that blends direct attenuation and surface shading, and illuminating the volume with a light field that includes both direct attenuation and a blurred indirect component [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Scalar volume data field $V$ [S1].
    *   Optical properties: extinction coefficient $\tau(x)$, indirect extinction coefficient $\tau_i(x)$ [S1].
    *   Geometric properties: Normalized gradient of the scalar field $\nabla V / |\nabla V|$ used for surface shading [S1].
    *   Lighting: Light intensity $I_l(0)$, light direction/source position [S1].
    *   Parameters: Scattering factor $S(s)$, blur kernel parameter $\theta$ [S1].
*   **Outputs:**
    *   Final eye radiance $I_{eye}$ for each pixel [S1].

### Data Structures
*   **Volume Data:** A 3D grid of scalar values [S1].
*   **Extinction Coefficients:** 3D grids for $\tau(x)$ and $\tau_i(x)$ [S1]. These may be derived from the scalar data or provided as separate textures [G].
*   **Gradient Field:** Precomputed or on-the-fly normalized gradients of the scalar data for surface shading evaluation [S1].

### Formulas and Definitions
The final radiance $I_{eye}$ is calculated as [S1]:

$$
I_{eye} = I_0 * T_e(0) + \int_0^{eye} T_e(s) * C(s) * I_l(s) ds \quad (5)
$$

Where:
*   $I_0$ is the background light intensity [S1].
*   $T_e(0)$ is the transmittance from the eye to the start of the volume [S1].
*   $s$ is the distance along the view ray from the eye [S1].
*   $T_e(s)$ is the transmittance from sample $s$ to the eye:
    $$
    T_e(s) = \exp\left(-\int_s^{eye} \tau(x)dx\right) \quad (2)
    $$
    where $\tau(x)$ is the extinction coefficient at sample $x$ [S1].
*   $C(s)$ is the composite shading term:
    $$
    C(s) = g(s) ((1 - S(s)) + f_s(s)S(s)) \quad (6)
    $$
    where:
    *   $g(s)$ is the emission/reflective term (often derived from the scalar data value or a transfer function) [S1].
    *   $S(s)$ is the scattering factor parameter controlling the blend between direct attenuation and surface shading [S1].
    *   $f_s(s)$ is the Blinn-Phong shading model evaluated using the normalized gradient of the scalar data field at $s$ [S1].
*   $I_l(s)$ is the total light intensity at sample $s$, consisting of direct and blurred indirect contributions:
    $$
    I_l(s) = I_l(0) * \exp\left(-\int_s^{light} \tau(x)dx\right) + I_l(0) * \exp\left(-\int_s^{light} \tau_i(x)dx\right) \text{Blur}(\theta) \quad (7)
    $$
    where:
    *   $I_l(0)$ is the initial light intensity [S1].
    *   $\tau(x)$ is the extinction coefficient [S1].
    *   $\tau_i(x)$ is the indirect extinction coefficient [S1].
    *   $\text{Blur}(\theta)$ is a blur operation applied to the indirect light term, parameterized by $\theta$ [S1].

### Parameters
*   **$S(s)$**: Scattering factor. Controls the weight of the surface shading term $f_s(s)$ versus the direct attenuation term $(1-S(s))$ [S1]. No specific value or computation method is provided in the sources [S1].
*   **$\theta$**: Parameter for the blur operation $\text{Blur}(\theta)$. No specific value or kernel definition is provided in the sources [S1].
*   **$\tau(x)$**: Extinction coefficient. Used in transmittance and direct light attenuation integrals [S1].
*   **$\tau_i(x)$**: Indirect extinction coefficient. Used in the indirect light attenuation term [S1].

### Pseudocode
The following pseudocode implements the discrete integration step for a single view ray [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_volume_ray(ray_origin, ray_direction, volume_data, tau_grid, tau_i_grid, 
                      light_intensity, light_direction, scattering_factor_func, 
                      blur_param, background_light, dt, num_steps, num_light_steps):
    """
    Renders a single ray using Empirical Translucent Volume Shading.
    """
    tau_integral = 0.0
    accumulated_radiance = 0.0

    for i in range(num_steps):
        s = ray_origin + ray_direction * (i * dt)

        # Sample optical and geometric properties
        tau = interpolate_3d(tau_grid, s)
        tau_i = interpolate_3d(tau_i_grid, s)
        g_s = interpolate_3d(volume_data, s)

        # Transmittance from eye to current sample s
        T_e_s = math.exp(-tau_integral)

        # Light transmittance towards light (direct)
        tau_light_integral = 0.0
        for j in range(num_light_steps):
            s_light = s + light_direction * (j * dt)
            tau_light_integral += interpolate_3d(tau_grid, s_light) * dt

        # Light transmittance towards light (indirect)
        tau_i_light_integral = 0.0
        for j in range(num_light_steps):
            s_light = s + light_direction * (j * dt)
            tau_i_light_integral += interpolate_3d(tau_i_grid, s_light) * dt

        # Total light intensity at s
        direct_atten = math.exp(-tau_light_integral)
        indirect_atten = math.exp(-tau_i_light_integral)
        blur_factor = blur_kernel(blur_param)
        I_l_s = light_intensity * direct_atten + light_intensity * indirect_atten * blur_factor

        # Composite shading C(s)
        S_s = scattering_factor_func(s)
        normal = normalize(get_gradient_3d(volume_data, s))
        view_dir = normalize(-ray_direction)
        half_vec = normalize(light_direction + view_dir)
        f_s_s = blinn_phong_shading(normal, light_direction, half_vec)
        C_s = g_s * ((1.0 - S_s) + f_s_s * S_s)

        # Accumulate radiance contribution
        accumulated_radiance += T_e_s * C_s * I_l_s * dt

        # Update transmittance integral for next step
        tau_integral += tau * dt

    # Background contribution: I_0 * T_e(0)
    final_radiance = background_light * math.exp(-tau_integral) + accumulated_radiance
    return final_radiance

# Standard helper functions [G]
def interpolate_3d(grid, pos):
    # Trilinear interpolation from 3D grid at position pos
    x, y, z = pos
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    # Clamp coordinates to grid bounds to avoid out-of-bounds access
    def clamp(v, min_v, max_v):
        return min_v if v < min_v else (max_v if v > max_v else v)
    def sample(x, y, z):
        return grid[int(clamp(x, 0, grid.width-1))][int(clamp(y, 0, grid.height-1))][int(clamp(z, 0, grid.depth-1))]
    c000 = sample(ix, iy, iz)
    c100 = sample(ix+1, iy, iz)
    c010 = sample(ix, iy+1, iz)
    c110 = sample(ix+1, iy+1, iz)
    c001 = sample(ix, iy, iz+1)
    c101 = sample(ix+1, iy, iz+1)
    c011 = sample(ix, iy+1, iz+1)
    c111 = sample(ix+1, iy+1, iz+1)
    c00 = c000 * (1-fx) + c100 * fx
    c10 = c010 * (1-fx) + c110 * fx
    c01 = c001 * (1-fx) + c101 * fx
    c11 = c011 * (1-fx) + c111 * fx
    c0 = c00 * (1-fy) + c10 * fy
    c1 = c01 * (1-fy) + c11 * fy
    return c0 * (1-fz) + c1 * fz

def get_gradient_3d(grid, pos):
    # Central difference approximation of gradient at pos
    dx, dy, dz = 0.001, 0.001, 0.001
    gx = interpolate_3d(grid, (pos[0]+dx, pos[1], pos[2])) - interpolate_3d(grid, (pos[0]-dx, pos[1], pos[2]))
    gy = interpolate_3d(grid, (pos[0], pos[1]+dy, pos[2])) - interpolate_3d(grid, (pos[0], pos[1]-dy, pos[2]))
    gz = interpolate_3d(grid, (pos[0], pos[1], pos[2]+dz)) - interpolate_3d(grid, (pos[0], pos[1], pos[2]-dz))
    return (gx, gy, gz)

def blinn_phong_shading(normal, light_dir, half_vec):
    # Standard Blinn-Phong: diffuse + specular
    diffuse = dot(normal, light_dir)
    diffuse = diffuse if diffuse > 0.0 else 0.0
    specular = dot(normal, half_vec)
    specular = specular if specular > 0.0 else 0.0
    return diffuse + (specular ** 32)

def blur_kernel(theta):
    # Simple exponential decay approximation for Blur(theta) [G]
    return math.exp(-theta)

def normalize(v):
    mag = sqrt(dot(v, v))
    inv_mag = 1.0 / (mag if mag > 1e-8 else 1e-8)
    return (v[0]*inv_mag, v[1]*inv_mag, v[2]*inv_mag)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def sqrt(x):
    return math.sqrt(x)
```

### Edge Cases and Pitfalls
*   **No Full Global Illumination:** The model does not include full global illumination, backward scattering, or volumetric light sources (emission) [S1].
*   **Blur Operation:** The definition of $\text{Blur}(\theta)$ is not provided in the sources, which may lead to implementation ambiguity [S1].
*   **Scattering Factor:** The computation of $S(s)$ is not specified, only its usage in the blending equation [S1].
*   **Light Transmittance:** Computing the integral from sample to light requires additional ray marching or precomputation, which is not detailed in the source [S1].

## Operating characteristics
*   **Time Complexity:** Interactive. The model avoids the high cost of full multiple scattering simulations by using empirical approximations [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Captures qualitative appearance of translucency, color bleeding, and volumetric shadows at interactive rates [S1]. Works with arbitrary volumes and scanned data without restrictions on optical properties or external illumination [S1].
*   **Limitations:** Not quantitatively accurate. Does not model full global illumination, backward scattering, or volumetric emission [S1]. Relies on empirical parameters ($S(s)$, $\theta$) that may require tuning [S1].

## Background
The model was presented by Kniss et al. in 2002 as an interactive shading model for volume rendering [S1]. It is based on empirical observations of the appearance of volumetric materials and some theoretical results [S1]. The goal was to realistically visualize arbitrary volumetric materials at interactive rates without restrictions on external illumination or optical properties [S1].

## Sources
[S1] Interactive Translucent Volume Rendering and Procedural Modeling, https://courses.cs.duke.edu/spring03/cps296.8/papers/kniss_volumeshading02.pdf, fetched 2026-10-26
