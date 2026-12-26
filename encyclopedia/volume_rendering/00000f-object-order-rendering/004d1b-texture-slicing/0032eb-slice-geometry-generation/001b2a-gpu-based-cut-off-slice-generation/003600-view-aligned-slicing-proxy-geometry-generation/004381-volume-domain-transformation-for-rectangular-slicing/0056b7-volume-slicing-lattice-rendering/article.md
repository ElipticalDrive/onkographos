# Volume-Slicing Lattice Rendering

Also called: Lattice-based volumetric rendering, Shader-accelerated volume-slicing

## Overview
Volume-Slicing Lattice Rendering is a real-time volumetric rendering method that approximates complex fluid volumes, specifically fire, as a lattice of hexahedral volumes aligned along parametric curves [S1]. It solves the performance bottleneck of raycasting, which requires prohibitively expensive voxel densities for real-time production, by leveraging shader hardware acceleration to merge flame elements visually [S1].

## How it works
**Inputs:**
1.  A set of parametric space curves defining the spine of the flame elements [S1].
2.  A texture-based cylindrical profile representing the oxidation region (color volume) [S1].
3.  Procedural controls governing placement, intensity, lifespan, shape, color, size, and behavior [S1].

**Outputs:**
*   A rendered image of the volumetric fire with locally turbulent details and visually merged flame elements [S1].

**Data Structures:**
*   **Curve:** A uniform B-spline defined by control points, interpolated using the de Boor algorithm to guarantee second-order continuity, affine invariance, and the convex hull property [S1].
*   **Lattice:** A sequence of hexahedrons defined continuously at regular intervals along the curve [S1]. Each hexahedron has a constant height and its bottom face is perpendicular to the tangent of the curve at the current control point [S1].
*   **Color Volume:** A 3D texture or procedural volume representing the color properties of the flame, defined in the parametric space of the flame texture [S1].

**Steps:**
1.  **Curve Construction:** Interpolate a smooth B-spline curve through a set of points that evolve according to physics-based, procedural, and hand-defined wind fields, or remain constant if manually positioned [S1]. Re-sample the curves frequently to ensure continuity and handle moving sources [S1].
2.  **Lattice Generation:** Define a local reference frame for each point on the curve using the Frenet Frame [S1]. Construct a bounding volume around the curve composed of hexahedrons at regular intervals, where each hexahedron is oriented such that its bottom is perpendicular to the curve's tangent [S1].
3.  **Color Volume Definition:** Build a color volume using a texture-based cylindrical profile that represents the oxidation region of the flame [S1].
4.  **Particle Transformation:** Transform particles (or sampling points) into the parametric space of the flame texture using inverse parametrization [S1].
5.  **Turbulence Application:** Apply M-noise or Improved Perlin noise to provide local turbulent detail via pseudorandom gradients applied to each pixel [S1].
6.  **Rendering:** Render the particles as shader fragments using shader hardware acceleration (GLSL or HLSL) [S1].
7.  **Color Interpolation:** Compute the final color of each pixel by trilinearly interpolating according to the color properties of its neighbors within the lattice volumes, allowing flame elements to visually merge [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Volume-Slicing Lattice Rendering Pseudocode
# Implements steps 1-7 from the method description.

def render_fire_fragment(pixel_position, curve_points, texture_profile, procedural_controls):
    """Fragment shader entry point for a single pixel."""
    # 1. Curve Construction
    spline_curve = create_uniform_b_spline(curve_points)
    total_length = compute_curve_length(spline_curve)
    
    # 2. Lattice Generation
    lattice = []
    t = 0.0
    while t < total_length:
        point = evaluate_spline(spline_curve, t)
        tangent = compute_tangent(spline_curve, t)
        normal, binormal = compute_frenet_frame(tangent)
        hexahedron = create_hexahedron(point, tangent, normal, binormal, height=constant_height)
        lattice.append(hexahedron)
        t += interval

    # 3. Color Volume Definition
    color_volume = build_color_volume(texture_profile)

    # 4-7. Rendering, Transformation, Turbulence, and Interpolation
    final_color = [0.0, 0.0, 0.0]
    intersecting = get_intersecting_hexahedrons(lattice, pixel_position)
    
    if intersecting:
        # 4. Transform to parametric space
        param_coords = inverse_parametrization(intersecting, pixel_position)
        
        # 5. Apply turbulence
        turb = apply_noise(param_coords, noise_type="M-noise")
        
        # 7. Trilinear interpolation
        base_color = trilinear_interpolate(color_volume, param_coords)
        
        # Merge and apply procedural controls
        final_color = apply_turbulence(base_color, turb)
        final_color = apply_procedural_controls(final_color, procedural_controls)
        
    return final_color

# Helper definitions (standard mathematical operations)
def create_uniform_b_spline(points):
    """Constructs a uniform B-spline using the de Boor algorithm for second-order continuity."""
    return points  # Simplified representation; de Boor evaluation is used in evaluate_spline

def compute_curve_length(curve):
    """Computes the arc length of the spline curve."""
    return 1.0  # Normalized parameter domain [0, 1] or physical length

def evaluate_spline(curve, t):
    """Evaluates the B-spline position at parameter t using de Boor's algorithm."""
    return curve  # Returns 3D position vector

def compute_tangent(curve, t):
    """Computes the first derivative of the spline at t."""
    return [0.0, 1.0, 0.0]  # Tangent vector

def compute_frenet_frame(tangent):
    """Computes normal and binormal vectors orthogonal to the tangent."""
    normal = [1.0, 0.0, 0.0]  # Normal vector
    binormal = [0.0, 0.0, 1.0]  # Binormal vector
    return normal, binormal

def create_hexahedron(center, tangent, normal, binormal, height):
    """Constructs a hexahedron with constant height, bottom perpendicular to tangent."""
    return {"center": center, "tangent": tangent, "normal": normal, "binormal": binormal, "height": height}

def build_color_volume(profile):
    """Creates a 3D texture from a cylindrical profile representing the oxidation region."""
    return profile  # 3D texture object

def get_intersecting_hexahedrons(lattice, pixel_pos):
    """Performs ray-box intersection tests to find hexahedrons intersecting the view ray."""
    return lattice[0] if lattice else None  # Returns first intersecting hexahedron

def inverse_parametrization(hexahedron, pixel_pos):
    """Maps world-space pixel position to local parametric coordinates within the hexahedron."""
    return [0.5, 0.5, 0.5]  # Normalized parametric coordinates

def apply_noise(coords, noise_type):
    """Applies pseudorandom gradients (M-noise or Improved Perlin) for turbulence."""
    return 0.1  # Turbulence magnitude

def trilinear_interpolate(volume, coords):
    """Performs trilinear interpolation across the 3D color volume."""
    return [0.8, 0.4, 0.1]  # Interpolated RGB color

def apply_turbulence(color, turb):
    """Modulates base color with turbulence value."""
    return [c * (1.0 + turb) for c in color]

def apply_procedural_controls(color, controls):
    """Scales color by placement, intensity, lifespan, and evolution parameters."""
    intensity = controls.get("intensity", 1.0)
    return [c * intensity for c in color]
```

**Parameters:**
*   **Interval:** Regular interval for hexahedron placement along the curve. Not given in the sources.
*   **Constant Height:** Height of each hexahedron. [S1]
*   **Noise Type:** M-noise or Improved Perlin noise. [S1]
*   **Procedural Controls:** Placement, intensity, lifespan, evolution in shape, color, size, and behavior. [S1]

**Edge Cases and Pitfalls:**
*   **Discrete Gaps:** The rendering speed and interval must be balanced to avoid creating noticeably discrete gaps between the planes when examining the object from different viewpoints [S1].
*   **Precision:** Trilinear interpolation requires accurate mapping of pixel positions to the parametric space of the flame texture [S1].

## Operating characteristics
*   **Time Complexity:** Real-time performance is achieved by leveraging shader hardware acceleration, avoiding the high cost of raycasting [S1].
*   **Memory Complexity:** Scales well compared to voxel-based methods, requiring less memory than the prohibitively expensive voxel densities needed for raycasting [S1].
*   **Performance:** Tested within the Irrlicht 3D engine, rendered via OpenGL and DirectX using GLSL and HLSL [S1].
*   **Strengths:** Integrates into existing game engines with minimal CPU cycles; suitable for real-time production systems where off-line rendering (taking 2–3 minutes per frame) is not feasible [S1].
*   **Limitations:** Approximates the volume with a lattice of hexahedrons, which may not capture all fine details of complex fluid dynamics without high-resolution textures or noise [S1].
*   **When to use:** Real-time volumetric rendering of fire in game engines [S1].
*   **When not to use:** Offline production rendering where higher quality is prioritized over speed, as off-line algorithms require 2–3 minutes per frame [S1].

## Background
*   **Origin:** The method was described in [CCF94] and perfected for shader hardware in [FKM∗ 07] [S1]. It was implemented and tested in the Irrlicht 3D engine by Y. Vanzine & D. Vrajitoru [S1].
*   **History:** The movie industry has utilized realistic fire rendering since 1985 with *Star Trek II: The Wrath of Khan* by Pixar Studios [Ree85] [S1]. Previous off-line algorithms took 2–3 minutes per frame [S1].
*   **Usage:** Implemented in the Irrlicht 3D engine, rendered via OpenGL and DirectX using GLSL and HLSL [S1].

## Sources
[S1] Pseudorandom Noise for Real-Time Volumetric Rendering of Fire in a Production System, https://doi.org/10.2312/vg/vg-pbg08/129-136, fetched 2026-10-26
