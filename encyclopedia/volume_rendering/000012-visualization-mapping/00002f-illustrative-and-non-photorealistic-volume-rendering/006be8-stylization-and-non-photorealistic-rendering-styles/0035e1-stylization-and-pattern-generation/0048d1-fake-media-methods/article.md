# Fake Media Methods
Also called: Appearance-based methods, Non-physically based methods

## Overview
Fake media methods are rendering techniques that do not simulate physical light transport phenomena but instead generate visually pleasant, realistic appearances suitable for applications where physical accuracy is not required [S1]. Unlike physically based volume rendering, these methods prioritize aesthetic results and computational efficiency over radiometric correctness [S1]. They are distinct from sibling methods like [Stipple Volume Rendering](6321-stipple-volume-rendering.md) or [Hatching and Stroke-based Rendering](14156-hatching-and-stroke-based-rendering.md) by relying on analytical functions, texture synthesis, or simplified empirical models rather than procedural pattern generation or stroke-based abstraction [S1]. See [Stylization and Non-Photorealistic Rendering Styles](20977-stylization-and-non-photorealistic-rendering-styles.md) for shared family principles [G].

## How it works
**Inputs and Outputs:**
Inputs vary by specific technique but generally include scene geometry (e.g., a sphere for planets, a volume for fog), viewing parameters (camera position, direction), and material parameters (extinction coefficients, diffuse attenuation) [S1]. The output is a 2D image with realistic appearance of media such as clouds, water, or fog [S1].

**Data Structures:**
The sources do not specify a single unified data structure [S1]. Techniques rely on 2D sky planes or mathematical functions for cloud generation [S1], noise and turbulence functions for procedural textures [S1], particle systems mapped to polygonal spheres [S1], and analytical functions for extinction coefficients allowing real-time computation [S1].

**Steps and Formulas:**
The family encompasses several distinct approaches:

1.  **Gardner’s Cloud Model:** Uses a 2D model with a sky plane positioned far from the viewer for distant clouds, and a 3D model using ellipsoids and mathematical functions to generate textures for synthetic clouds [S1].
2.  **Perlin’s Procedural Media:** Uses a Pixel Stream Editing language to create representations of clouds, fire, water, and marble using noise and turbulence functions [S1].
3.  **Yaeger et al.’s Atmospheric Model:** Mixes physical fluid dynamics simulation for atmospheric flow fields with visual simulation using a 2D particle model [S1]. Textures generated are mapped onto a polygonalized sphere representing a planet (e.g., Jupiter) [S1].
4.  **Premoze and Ashikmin’s Water Model:** Solves a one-dimensional equation where radiance depends only on depth $z$ [S1]. It assumes a uniform water body and uses empirical equations for diffuse field radiance [S1]. The apparent radiance $L(0)$ just below the air-water interface is calculated as:
    $$ L(0) = e^{-\kappa_t R} L(z) + (1 - e^{-(\kappa_t + \kappa_d \cos \theta)R}) L_{df}(0) $$
    Where:
    - $L(0)$ is the apparent radiance just below the air-water interface [S1].
    - $L(z)$ is the radiance of the target at depth $z$ [S1].
    - $R = -z / \cos \theta$ is the total path length, with $\theta$ counted from the vertical direction (positive z-axis) [S1].
    - $\kappa_t$ is the extinction coefficient [S1].
    - $\kappa_d$ is the apparent water diffuse attenuation coefficient [S1].
    - $L_{df}(0)$ is the diffused radiance just below the sea surface, estimated using empirical equations relating it to downwelling irradiance from sun and skylight [S1].
5.  **Biri et al.’s Fog Model:** Uses well-chosen functions for the extinction coefficient $\kappa_t$ that allow analytical integration for real-time animation [S1]. It assumes a constant source radiance within the fog $J_{fog}$ [S1]. The radiance $L(x)$ at position $x$ is computed as:
    $$ L(x) = \tau(x_0, x) L(x_0) + (1 - \tau(x_0, x)) J_{fog} $$
    Where:
    - $\tau(x_0, x)$ is the transmittance from $x_0$ to $x$, efficiently computed due to the definition of $\kappa_t$ [S1].
    - $L(x_0)$ is the radiance at the entry point $x_0$ [S1].
    - $J_{fog}$ is the constant source radiance within the fog [S1].

**Parameters:**
- $\kappa_t$: Extinction coefficient. In Biri’s method, it is defined by functions allowing analytical integration [S1].
- $\kappa_d$: Apparent water diffuse attenuation coefficient [S1].
- $\theta$: Angle from the vertical direction [S1].
- $J_{fog}$: Constant source radiance [S1].

**Edge Cases and Pitfalls:**
- **Atmospheric Opacity:** Yaeger et al.’s method assumes the atmosphere is opaque because the observer is restricted to being far away from the planet; thus, there is no participating media treatment [S1].
- **Lambertian Assumption:** Blinn notes that the cloudy surface of Jupiter follows the ideal Lambert law very closely, which simplifies the rendering but ignores complex scattering [S1].
- **Shadowing:** Fake media methods are not suited to proper consideration of self-shadowing or shadows cast by the medium [S1]. Texture-based methods (Gardner, Perlin, Yaeger) focus on modeling the medium but not its interaction with the scene [S1]. Premoze and Ashikmin’s method and Biri’s method do not consider shadows because they use color blending without integrating the fog or water in a global illumination scheme [S1].

**Pseudocode:**
The following pseudocode illustrates the Premoze and Ashikmin water model, as it provides a concrete formulaic implementation [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_water_pixel(depth_z, view_angle_theta, target_radiance_Lz, 
                       extinction_kappa_t, diffuse_attenuation_kappa_d, 
                       diffuse_field_radiance_Ldf_0):
    """
    Computes apparent radiance just below the air-water interface.
    
    Parameters:
    - depth_z: Depth of the target point (negative value for depth below surface).
    - view_angle_theta: Angle from the vertical direction (positive z-axis).
    - target_radiance_Lz: Radiance of the target at depth z.
    - extinction_kappa_t: Extinction coefficient.
    - diffuse_attenuation_kappa_d: Apparent water diffuse attenuation coefficient.
    - diffuse_field_radiance_Ldf_0: Diffused radiance just below the sea surface.
    
    Returns:
    - L_0: Apparent radiance just below the air-water interface.
    """
    # Calculate total path length R
    # R = -z / cos(theta)
    # Note: cos(theta) must not be zero to avoid division by zero.
    cos_theta = math.cos(view_angle_theta)
    if abs(cos_theta) < 1e-9:
        # Handle grazing angle case; not specified in source, assume limit or error
        return 0.0 
        
    R = -depth_z / cos_theta
    
    # Calculate transmittance term 1: e^(-kappa_t * R)
    term1_exp = -extinction_kappa_t * R
    term1 = math.exp(term1_exp)
    
    # Calculate transmittance term 2: e^(-(kappa_t + kappa_d * cos(theta)) * R)
    combined_coeff = extinction_kappa_t + (diffuse_attenuation_kappa_d * cos_theta)
    term2_exp = -combined_coeff * R
    term2 = math.exp(term2_exp)
    
    # Calculate L(0)
    # L(0) = e^(-kappa_t * R) * L(z) + (1 - e^(-(kappa_t + kappa_d * cos(theta)) * R)) * Ldf(0)
    L_0 = (term1 * target_radiance_Lz) + ((1 - term2) * diffuse_field_radiance_Ldf_0)
    
    return L_0
```

## Subtopics

### Procedural Clouds (Gardner, Perlin)
Generates synthetic clouds and media using mathematical functions, ellipsoids, or noise and turbulence functions [S1]. Sets itself apart by focusing on economical visual simulation rather than physical light transport [S1]. Choose for static or simple animated clouds where physical accuracy is not needed [S1]. See [Stylization and Pattern Generation](7612-stylization-and-pattern-generation.md) for shared family principles [G].

### Planetary Atmospheres (Yaeger et al.)
Simulates planetary atmospheres by mixing physical fluid dynamics for flow fields with a 2D particle model for textures mapped to a polygonalized sphere [S1]. Sets itself apart by treating the atmosphere as an opaque surface without participating media treatment due to the distant observer perspective [S1]. Choose for distant planetary views where the atmosphere is treated as an opaque surface [S1].

### Underwater Appearance (Premoze and Ashikmin)
Computes water appearance by solving a one-dimensional equation where radiance depends only on depth [S1]. Sets itself apart by using empirical equations for diffuse field radiance instead of simulating full scattering [S1]. Choose for visualizing water color and attenuation without full scattering simulation [S1].

### Real-time Fog (Biri et al.)
Renders fog using well-chosen extinction coefficient functions that allow analytical integration [S1]. Sets itself apart by relying on color blending without integrating the medium into a global illumination scheme [S1]. Choose for interactive applications requiring efficient fog rendering [S1].

## Operating characteristics
- **Time Complexity:** Biri’s method achieves real-time animation using graphics hardware due to efficient transmittance computation [S1]. Gardner’s and Perlin’s methods rely on mathematical functions and noise or turbulence for texture generation [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Biri’s method is explicitly noted for achieving real-time animation [S1].
- **Strengths:** Visually pleasant results; computationally efficient; suitable for applications where physical accuracy is not required [S1].
- **Limitations:** Cannot handle self-shadowing or shadows cast by the medium; texture-based methods do not model interaction with the scene; no global illumination integration [S1].
- **When to use:** When visual appeal is prioritized over physical correctness, such as in stylized rendering, real-time fog, or distant planetary views [S1].
- **When not to use:** When accurate light transport, shadowing, or participating media interactions are required [S1].

## Background
Fake media methods have been developed since the early days of computer graphics to provide realistic appearances without the computational cost of physical simulation [S1]. Key contributions include Gardner’s cloud model [S1], Perlin’s procedural noise techniques [S1], Yaeger et al.’s atmospheric simulation for the film *2010* [S1], Premoze and Ashikmin’s water appearance model [S1], and Biri et al.’s real-time fog model [S1].

## Sources
[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
