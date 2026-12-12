# Vector Field Polar Coordinate Mapping

Also called: Magnitude-Azimuth-Elevation mapping, Spherical coordinate mapping for vector fields

## Overview
Vector Field Polar Coordinate Mapping is a transfer function technique that visualizes vector fields by decomposing each vector into magnitude, azimuth, and elevation relative to a reference axis, then mapping these components to opacity, hue, and saturation respectively [S1, unofficial]. It distinguishes itself from scalar-only transfer functions by explicitly encoding directional deviation from a free-stream flow into color properties, allowing the visualization of perturbation structures and shock waves in fluid dynamics [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D vector field $\mathbf{V}(x,y,z)$ and a reference "free stream" direction vector $\mathbf{V}_{ref}$ [S1, unofficial].
*   **Output:** A volume rendering where each voxel's color is defined by an RGB value and an opacity $\alpha$ [S1, unofficial].

**Data Structures**
The method operates on the vector field values directly [G]. It requires storing the reference axis vector $\mathbf{V}_{ref}$ as auxiliary data alongside the standard voxel grid storing the vector components $(V_x, V_y, V_z)$ [S1, unofficial].

**Steps**
1.  **Define Reference Axis:** Designate the free stream velocity direction as the zero direction vector $\mathbf{V}_{ref}$ [S1, unofficial]. This vector serves as the polar axis [S1, unofficial].
2.  **Calculate Azimuth:** Compute the azimuth angle $\phi$ of the local vector $\mathbf{V}$ around the axis $\mathbf{V}_{ref}$ [S1, unofficial]. The alignment of the zero azimuth is arbitrary; implementations may use a specific axis (e.g., the y-axis) as the zero reference [S1, unofficial]. Formula: $\phi = \text{atan2}(\text{component perpendicular to } \mathbf{V}_{ref}, \text{component parallel to } \mathbf{V}_{ref})$ [G].
3.  **Map Azimuth to Hue:** Map the azimuth angle $\phi$ to the Hue component of the color space [S1, unofficial]. Since hue is circular, the 360-degree range of $\phi$ maps naturally to the hue circle [S1, unofficial].
4.  **Calculate Elevation:** Compute the elevation angle $\theta$ between the local vector $\mathbf{V}$ and the reference vector $\mathbf{V}_{ref}$ [S1, unofficial]. Formula: $\theta = \arccos\left(\frac{\mathbf{V} \cdot \mathbf{V}_{ref}}{\|\mathbf{V}\| \|\mathbf{V}_{ref}\|}\right)$ [G].
5.  **Map Elevation to Saturation:** Map the elevation angle $\theta$ to the Saturation component [S1, unofficial]. Vectors parallel to the free stream ($\theta \approx 0^\circ$) are mapped to low saturation (nearly gray) [S1, unofficial]. Vectors anti-parallel to the free stream ($\theta \approx 180^\circ$) are mapped to maximum saturation [S1, unofficial].
6.  **Map Magnitude to Opacity:** Calculate the magnitude $\|\mathbf{V}\|$ of the vector [S1, unofficial]. Map the magnitude to the opacity $\alpha$ [S1, unofficial]. If $\mathbf{V}$ represents perturbation velocity, mapping magnitude directly to opacity renders the bulk irrelevant free stream flow invisible, highlighting boundaries and disturbances [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vector_field_polar_mapping(V_local, V_ref, hue_zero_axis):
    """
    Maps a local vector V_local to color (H, S, L) and opacity alpha
    based on polar coordinates relative to V_ref.
    """
    epsilon = 1e-8  # Small constant to prevent division by zero [G]
    
    # Normalize reference vector
    V_ref_norm = V_ref / (length(V_ref) + epsilon)
    
    # Calculate magnitude
    magnitude = length(V_local)
    
    # Calculate elevation angle (theta) between V_local and V_ref
    cos_theta = dot(V_local, V_ref_norm) / (magnitude + epsilon)
    cos_theta = max(-1.0, min(1.0, cos_theta))  # Clamp to [-1, 1]
    theta = acos(cos_theta)
    
    # Calculate azimuth angle (phi) around V_ref
    # Project V_local onto the plane perpendicular to V_ref
    parallel_component = dot(V_local, V_ref_norm) * V_ref_norm
    perp_component = V_local - parallel_component
    
    # Define a basis vector for the perpendicular plane to calculate angle
    zero_axis_proj = hue_zero_axis - dot(hue_zero_axis, V_ref_norm) * V_ref_norm
    zero_axis_proj = zero_axis_proj / (length(zero_axis_proj) + epsilon)
    
    # Calculate azimuth using atan2
    second_axis = cross(V_ref_norm, zero_axis_proj)
    
    x_coord = dot(perp_component, zero_axis_proj)
    y_coord = dot(perp_component, second_axis)
    
    phi = atan2(y_coord, x_coord)
    
    # Map to HSV
    hue = (phi + pi) / (2 * pi)  # Shift [-pi, pi] to [0, 1]
    saturation = theta / pi       # Map [0, pi] to [0, 1]
    lightness = 0.5               # Constant lightness; source maps magnitude to opacity [S1, unofficial]
    
    # Opacity: Mapped from magnitude
    opacity = magnitude_to_opacity(magnitude)
    
    return hsv_to_rgb(hue, saturation, lightness), opacity

def magnitude_to_opacity(mag):
    """Simple linear mapping from magnitude to opacity [G]."""
    return clamp(mag / 1.0, 0.0, 1.0)  # Assumes normalized magnitude; adjust divisor as needed

def hsv_to_rgb(h, s, v):
    """Standard HSV to RGB conversion [G]."""
    c = v * s
    x = c * (1 - abs((h * 6) % 2 - 1))
    m = v - c
    if h < 1/6: r, g, b = c, x, 0
    elif h < 2/6: r, g, b = x, c, 0
    elif h < 3/6: r, g, b = 0, c, x
    elif h < 4/6: r, g, b = 0, x, c
    elif h < 5/6: r, g, b = x, 0, c
    else: r, g, b = c, 0, x
    return (r + m, g + m, b + m)
```

**Parameters**
*   **Free Stream Vector ($\mathbf{V}_{ref}$):** The direction of undisturbed flow [S1, unofficial].
*   **Hue Zero Axis:** An arbitrary axis used to define the zero point for azimuth (e.g., y-axis) [S1, unofficial].

**Edge Cases**
*   **Zero Magnitude:** If $\|\mathbf{V}\| = 0$, the direction is undefined [G]. The elevation and azimuth calculations involve division by zero or undefined cross products, requiring a guard clause [G].
*   **Parallel Reference:** If the local vector is parallel to the reference vector, the perpendicular component is zero, making azimuth undefined [G]. The elevation is $0^\circ$, so saturation will be $0$ (gray) regardless of azimuth [S1, unofficial].

## Subtopics

### Vector Field Color Map
A bivariate palette that visualizes both the direction and magnitude (scalar velocity) of a vector field simultaneously [S2, unofficial]. It associates luminance with the vector field direction and chrominance with scalar velocity [S2, unofficial]. This mapping is used to identify principal isoclines (lines where a directional derivative vanishes) and critical points (determined by the crossing of isoclines) [S2, unofficial].

## Operating characteristics
*   **Strengths:** Effectively visualizes perturbation structures in fluid dynamics by suppressing the dominant free-stream flow [S1, unofficial]. The use of polar coordinates provides a natural mapping to color space dimensions (hue for rotation, saturation for deviation) [S1, unofficial].
*   **Requirements:** Requires a well-defined free-stream direction to establish the polar axis [S1, unofficial].
*   **Complexity:** The computational cost per voxel is dominated by vector normalization, dot products, and trigonometric functions (atan2, acos) [G].

## Background
The method was introduced in the context of volume rendering for computational fluid dynamics (CFD) [S1, unofficial]. It was developed to address the challenge of visualizing velocity fields where the bulk flow obscures interesting perturbations and boundary effects [S1, unofficial]. The technique leverages the spherical coordinate system to create a more natural mapping into a multidimensional color space [S1, unofficial].

## Sources
[S1] Volume Rendering for Computational Fluid Dynamics: Initial Results, https://www.nas.nasa.gov/assets/nas/pdf/techreports/1991/rnr-91-026.pdf, fetched 2026-10-26 (unofficial)
[S2] Nuevos resultados en la visualización de campos vectoriales, http://sedici.unlp.edu.ar/handle/10915/21371, fetched 2026-10-26 (unofficial)
