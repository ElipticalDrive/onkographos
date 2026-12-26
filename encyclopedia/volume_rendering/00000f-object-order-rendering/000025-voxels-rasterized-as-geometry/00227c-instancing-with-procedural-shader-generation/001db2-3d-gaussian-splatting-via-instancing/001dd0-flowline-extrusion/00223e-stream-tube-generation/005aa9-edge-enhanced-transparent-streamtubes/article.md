# Edge Enhanced Transparent Streamtubes

Also called: Reflection map transparency, Semi-transparent tubes with emphasised silhouettes

## Overview
Edge Enhanced Transparent Streamtubes is a hardware-accelerated rendering technique that represents fibre tracts as semi-transparent tubes with emphasised silhouettes [S1]. It improves the identification of individual fibre tracts and their 3D arrangement by revealing inner structures and softening silhouette edges, approximating the apparent change in transparency at real-object silhouette edges to reduce visual cluttering and aliasing [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Streamlines defining the path of fibre tracts [S1].
*   **Output:** Rasterized images of semi-transparent streamtubes with enhanced silhouette edges [S1].

**Data Structures:**
*   **Streamtube Geometry:** A thin cylinder fitted around each streamline, shaded using Gouraud shading [S1].
*   **Precomputed Transparency Texture:** A texture encoding transparency as a function of the incidence angle, where the gradient shape is adjustable to strengthen silhouette edges or increase overall opacity [S1].

**Steps:**
1.  Fit a thin Gouraud-shaded cylinder around each streamline [S1].
2.  Precompute a texture that encodes the transparencies as functions of the incidence angle [S1].
3.  Enable hardware texture coordinate generation using the `GL_REFLECTION_MAP` mode [S1].
4.  The hardware computes the reflection vector $R$ in eye coordinates for each fragment [S1].
5.  Use the $x$ and $y$ components of $R$ to generate texture coordinates [S1].
6.  Apply a scale and translate in the texture matrix to convert the reflection vector coordinate range $[-1, 1]$ to the texture coordinate range $[0, 1]$ [S1].
7.  Sample the precomputed texture to determine the fragment's transparency and render using standard alpha blending [S1].

**Formulas and Parameters:**
*   **Incidence Angle ($\theta$):** The angle between the normal vector $N$ at a point on the streamtube and the view ray $V$ from that point to the eye [S1].
*   **Reflection Vector ($R$):** Computed in eye coordinates by the hardware based on the normal and view direction [S1].
*   **Coordinate Mapping:** The reflection vector components $R_x, R_y$ range from $-1$ to $1$ [S1]. The value $0$ corresponds to face-on points, $\pm 1$ corresponds to points with a normal near $45^\circ$, and $0$ corresponds to points on the silhouette [S1]. The texture coordinate $T$ is derived from $R$ via:
    $$ T = \frac{R + 1}{2} $$
    This mapping is implemented via a texture matrix transformation [S1].
*   **Transparency Function:** Let $T_{trans}(\alpha)$ be the transparency value sampled from the texture, where $\alpha$ is the incidence angle proxy provided by the reflection vector coordinates [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_reflection_vector(normal, view_dir):
    # Standard reflection formula: R = N - 2(N·V)V
    dot = sum(n * v for n, v in zip(normal, view_dir))
    return [n - 2.0 * dot * v for n, v in zip(normal, view_dir)]

def map_to_texture_coord(r_val):
    # Scale and translate [-1, 1] to [0, 1]
    return (r_val + 1.0) / 2.0

def build_gouraud_cylinder(streamline, radius=0.01, segments=8):
    # [G] Standard geometric construction: extrude a polygonal cross-section along the polyline
    mesh = []
    for i in range(len(streamline) - 1):
        p0, p1 = streamline[i], streamline[i+1]
        tangent = [p1[j] - p0[j] for j in range(3)]
        # Compute orthogonal basis for cross-section
        mesh.append((p0, tangent))
    return mesh

def setup_streamtube_rendering(streamlines, transparency_function):
    # 1. Generate streamtube geometry
    mesh = build_gouraud_cylinder(streamlines)
    # 2. Precompute transparency texture
    tex_data = [transparency_function(angle) for angle in range(256)]
    return mesh, tex_data

def render_streamtubes(mesh, tex_data, camera_pos):
    for fragment in mesh.fragments:
        # Compute reflection vector in eye coordinates
        R = compute_reflection_vector(fragment.normal, fragment.eye_view_dir)
        # Generate texture coordinates from x and y components
        u = map_to_texture_coord(R[0])
        v = map_to_texture_coord(R[1])
        # Sample transparency from precomputed texture
        alpha = tex_data[round(u * 255)]
        # Render with alpha blending
        draw_fragment(fragment.position, alpha)
```

**Edge Cases and Pitfalls:**
*   **Visual Cluttering:** Densely packed streamtubes can result in aliasing and visual cluttering [S1]. Making them semi-transparent with enhanced silhouettes reduces these problems without requiring user interaction or density changes [S1].
*   **Standard Transparency Limitations:** Standard polygon transparency lacks real-world effects like attenuation and reflection at small incidence angles, and can reduce the impact of shading [S1]. This method approximates the apparent change in transparency that happens towards the silhouette edges of real objects such as glasses [S1].
*   **Parameter Tuning:** The shape of the gradient in the precomputed texture must be carefully adjusted to control edge strength and overall opacity [S1].

## Operating characteristics
*   **Performance:** Hardware accelerated via `GL_REFLECTION_MAP` texture coordinate generation, avoiding per-fragment incidence angle calculations in the shader [S1].
*   **Memory:** Requires storage for the precomputed transparency texture [S1].
*   **Strengths:** Reveals inner structures without user interaction; improves identification of individual fibre tracts and 3D arrangement; reduces aliasing and visual cluttering in dense scenes [S1].
*   **Limitations:** Approximates physical transparency rather than simulating it exactly; relies on hardware support for reflection map texture coordinate generation [S1].
*   **When to use:** When visualizing densely packed fibre tracts (e.g., in DTI brain imaging) where individual tract identification and 3D arrangement perception are critical [S1].
*   **When not to use:** When physically accurate light transport (attenuation, reflection) is required, or when hardware support for reflection map texture coordinate generation is unavailable [S1].

## Background
The method was presented by W. L. Wu, H. Linden, and T. Holmberg in the paper "DTI Volume Rendering Techniques for Visualising the Brain Anatomy" (CARS 2005) [S1]. It was developed to improve the perception of 3D arrangements of fibre tracts in Diffusion Tensor Imaging (DTI) data [S1]. The authors noted that standard streamline visualization suffers from aliasing and cluttering, and that simply reducing density loses information [S1]. This method was introduced alongside a second method using direct volume rendering with multiple colour and transparency look-up tables [S1].

## Sources
[S1] DTI Volume Rendering Techniques for Visualising the Brain Anatomy, https://www.cs.auckland.ac.nz/~burkhard/Publications/CARS05_WuenscheLindenHolmberg.pdf, fetched 2026-10-29
