# Displacement General Setup

Also called: Discontinuous Displacement Mapping, Generalized Displacement Mapping, Inverse Displacement Mapping

## Overview
Displacement General Setup is a rendering-time technique for adding geometric detail to volumetric simulations by shifting fluid points or surface vertices based on sampled texture maps [S1]. It distinguishes itself by supporting specialized directional modes like Surface-driven and Vector displacement, which control how texture values translate into spatial shifts [S1].

## How it works
The method applies a displacement map to a volumetric object during the rendering phase [S1]. The core logic involves sampling a texture at the location of a fluid point or surface vertex and shifting that point along a specific direction vector by a distance determined by the texture [S1].

### Inputs and Outputs
*   **Inputs**:
    *   Volumetric data representing the fluid surface or volume grid [S1].
    *   Displacement map (texture), which can be monochrome or colored [S1].
    *   Parameters: `displacement` (enables effect), `displmul` (multiplier), `Type` (`displ2d`), and `Map` (`displ2`) [S1].
*   **Outputs**:
    *   Rendered image with displaced geometry [S1].
    *   Mesh preview showing the deformed surface when the Mesh Preview option is enabled [S1].

### Data Structures
The implementation relies on the following parameters, typically stored in the renderer's material or simulation context:
*   `displacement`: Boolean flag. Enables the displacement effect and the use of a multiplier value [S1].
*   `displmul`: Float multiplier. Specifies the displacement amount [S1].
*   `Type`: Enum or string identifying the displacement technique. Common values are `Gradient driven`, `Surface driven`, and `Vector` [S1].
*   `Map`: Reference to the texture object [S1].

### Steps
1.  **Enable Check**: The `displacement` parameter enables the effect [S1].
2.  **Mode Detection**: Determine the rendering mode [S1]. If Mode is `Mesh`, `Ocean Mesh`, or `Cap Mesh`, the `Type` parameter is ignored [S1]. In these modes, Phoenix automatically recognizes whether the texture map is monochrome or colored and uses respectively Surface-driven or Vector displacement [S1]. If Mode is not one of the above, use the explicit `Type` parameter to select the algorithm [S1].
3.  **Texture Sampling**: For each point $P$ on the fluid surface or volume, sample the displacement map at $P$'s texture coordinates to obtain the texture value $T$ [S1].
4.  **Direction Calculation**: Determine the displacement direction vector $\vec{D}$ based on the active algorithm [S1].
    *   **Gradient driven**: Requires a monochrome texture map. Each point of the fluid is shifted along the gradient of the Surface channel, meaning each point in space could have a different displacement direction [S1].
    *   **Surface driven**: Requires a monochrome texture map. Each point of the fluid is shifted along the normal of the point's projection on the isosurface of the fluid's Surface channel [S1].
    *   **Vector**: Uses the sampled color vector from $T$ as the direction [S1].
5.  **Magnitude Calculation**: The displacement amount is the texture's brightness at each point for monochrome maps [S1]. For colored maps, the strength of the displacement is determined by the total intensity of the color [S1]. The multiplier `displmul` scales the overall displacement effect [S1].
6.  **Displacement Application**: Shift the point $P$ in direction $\vec{D}$ by a distance determined by the texture [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_displacement(point_p, texture_map, mode, type_param, displmul, displacement_enabled):
    if not displacement_enabled:
        return point_p

    if mode in ['Mesh', 'Ocean Mesh', 'Cap Mesh']:
        is_colored = texture_map.is_colored()
        active_type = 'Vector' if is_colored else 'Surface driven'
    else:
        active_type = type_param

    sampled = texture_map.sample(point_p)

    if active_type == 'Gradient driven':
        direction = normalize(compute_gradient_of_surface_channel(point_p))
        base_magnitude = sampled.brightness
    elif active_type == 'Surface driven':
        point_proj = project_to_isosurface(point_p)
        direction = compute_surface_normal(point_proj)
        base_magnitude = sampled.brightness
    elif active_type == 'Vector':
        vec = sampled.rgb
        direction = normalize(vec)
        base_magnitude = length(vec)
    else:
        raise ValueError(f"Unknown displacement type: {active_type}")

    final_magnitude = base_magnitude * displmul
    new_point = point_p + direction * final_magnitude
    return new_point

def compute_gradient_of_surface_channel(point):
    # Standard volumetric operation: compute gradient of the fluid's Surface channel at point [G]
    return [0.0, 0.0, 0.0]

def project_to_isosurface(point):
    # Standard volumetric operation: find projection of point onto the isosurface [G]
    return [0.0, 0.0, 0.0]

def compute_surface_normal(point):
    # Standard volumetric operation: compute surface normal at point [G]
    return [0.0, 0.0, 0.0]
```

### Parameters
*   `displacement`: Boolean. Enables the effect [S1].
*   `displmul`: Float. Multiplier for displacement amount [S1].
*   `Type`: Enum. `Gradient driven`, `Surface driven`, `Vector` [S1].
*   `Map`: Texture reference [S1].

### Pitfalls
*   **Mode/Type Conflict**: The `Type` parameter is ignored in `Mesh`, `Ocean Mesh`, and `Cap Mesh` modes [S1].
*   **Map Mismatch**: Using a colored map in a monochrome mode results in displacement strength based on color intensity, which may be unintended [S1].
*   **Map Mismatch**: Using a monochrome map in a vector mode results in uniform direction displacement [S1].

## Subtopics

### [Vector Displacement](11532-vector-displacement.md)
Uses a colored vector texture to shift points, enabling asymmetric geometries like waves with convex backs and concave fronts. Choose when directional control of displacement magnitude and orientation is required.

### [Surface Driven Displacement](11547-surface-driven-displacement.md)
Uses a monochrome texture to shift points along the surface normal of the projected isosurface. Choose when consistent displacement direction relative to the surface is needed, avoiding the varying directions of gradient-driven methods.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Measured Performance**: Not given in the sources.
*   **Strengths**: Adds detail to the simulation during rendering; supports complex geometries via Vector displacement; integrates with existing texture workflows [S1].
*   **Limitations**: Rendering-time only; potential for visual artifacts if map mismatch occurs [S1].
*   **When to Use**: When visual detail is needed for smoke, fire, or fluid surfaces [S1].
*   **When Not to Use**: Not given in the sources.

## Background
Displacement mapping in volumetric rendering, specifically within the Phoenix FD context, was introduced as a method to enhance visual fidelity by shifting fluid points during rendering [S1]. The technique draws inspiration from standard geometry displacement but adapts it for volumetric data structures [S1]. It is used in Phoenix for 3ds Max to allow artists to add detail to explosions, smoke, and fire simulations interactively [S1].

## Sources
[S1] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
