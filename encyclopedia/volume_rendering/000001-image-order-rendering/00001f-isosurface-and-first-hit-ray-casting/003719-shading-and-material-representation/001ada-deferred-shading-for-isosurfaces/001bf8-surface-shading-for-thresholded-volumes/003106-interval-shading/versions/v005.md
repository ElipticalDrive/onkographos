# Interval Shading

Also called: ISV method, Interval Shaders, Interval Shading with Tetrahedra, Tetrahedral Mesh Shading

## Overview
Interval Shading is a rasterization-based volume rendering technique that uses tetrahedra as primitives to compute physically based shading for participating media [S1][S2, unofficial]. It solves the hardware limitation where a fragment shader receives only a single depth value by coercing the rasterizer to compute two depth values (front and back faces) per fragment [S1]. Unlike voxel-based methods that require intermediate structures like froxels and suffer from aliasing or ghosting during animation, Interval Shading operates directly on tetrahedral meshes without acceleration structures, allowing for order-independent rendering and free deformation of the medium [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of tetrahedra defined by 4 vertices in world space. Material properties (absorption $\sigma_a$, scattering $\sigma_s$, phase function $p$) are stored per-tetrahedron, not per-vertex [S1][S2, unofficial].
*   **Output:** A color buffer with volume-shaded fragments.

**Data Structures:**
*   **Tetrahedron:** Defined by 4 vertices $t_0, t_1, t_2, t_3$.
*   **Proxy Vertex:** A vertex for the rasterizer with attributes:
    *   `xy`: Screen-space position (normalized device coordinates, NDC).
    *   `z`: Set to 0 to force screen-space barycentric interpolation.
    *   `w`: Set to 1.
    *   `Z`: A pair of values representing the inverse depths of the two bases of the prismoid, calculated as $(v_i \cdot w) / (v_i \cdot z)$ for the respective vertices [S1][S2, unofficial].

**Numbered Steps:**

1.  **Mesh Shader Processing (Per Tetrahedron):**
    Each mesh shading work group processes one tetrahedron [S1].
    1.1. **Clipping:** Clip the tetrahedron against the near plane [S1]. If any vertex has $z < \text{near\_plane}$, clip the tetrahedron [S1]. If the result is a prism-like shape (two triangles, three parallelograms), decompose it into three tetrahedra using indices $\{0, 1, 2, 3\}$, $\{1, 2, 3, 5\}$, $\{1, 3, 4, 5\}$ [S1].
    1.2. **Screen Space Projection:** Project the tetrahedron vertices to screen space [S1]. For each vertex $t_i$, compute:
        $$ p_i = \frac{t_i.xy}{t_i.w} $$
        $$ z_i = \frac{t_i.z}{t_i.w} $$
        [S1]
    1.3. **Decomposition Case Selection:** Determine if the tetrahedron projects to a single triangle or a quad in screen space [S1].
        *   **Case 1 (Single Triangle):** The silhouette forms a triangle [S1]. Define silhouette points $p_0, p_1, p_2$ and internal point $p_3$ [S1].
        *   **Case 2 (Quad):** The silhouette forms a quad [S1]. Define silhouette points $p_0, p_1, p_2, p_3$ and internal point $p_4$ [S1].

    1.4. **Proxy Generation (Case 1):**
        *   Compute screen-space barycentric coordinates $\lambda_0, \lambda_1, \lambda_2$ for $p_3$ on triangle $p_0, p_1, p_2$ using the edge function [S1].
        *   Compute depth $z_1$ for $p_3$:
            $$ z_1 = \frac{t_a.z}{t_a.w} \lambda_0 + \frac{t_b.z}{t_b.w} \lambda_1 + \frac{t_c.z}{t_c.w} \lambda_2 $$
            [S1]
        *   For silhouette vertices $p_0, p_1, p_2$, set $z_{min} = z_{max} = \frac{t_{a:c}.z}{t_{a:c}.w}$ [S1].
        *   Emit three triangle proxies: $\{p_0, p_1, p_3\}$, $\{p_1, p_2, p_3\}$, $\{p_2, p_0, p_3\}$ [S1].
        *   For each proxy vertex, set `Z` attribute to the pair of inverse depths corresponding to the front and back bases of the prismoid [S1].

    1.5. **Proxy Generation (Case 2):**
        *   Find internal point $p_4$ by solving the intersection of segments $p_0p_2$ and $p_1p_3$:
            $$ p_4 = p_0 + (p_2 - p_0) t = p_1 + (p_3 - p_1) s $$
            [S1]
        *   Compute depths $z_0$ and $z_1$ for $p_4$:
            $$ z_1 = \frac{t_a.z}{t_a.w} (1 - t) + \frac{t_c.z}{t_c.w} t $$
            $$ z_0 = \frac{t_b.z}{t_b.w} (1 - s) + \frac{t_d.z}{t_d.w} s $$
            [S1]
        *   Set $z_{min4} = \min(z_0, z_1)$ and $z_{max4} = \max(z_0, z_1)$ [S1].
        *   Emit four triangle proxies: $\{p_0, p_1, p_4\}$, $\{p_1, p_2, p_4\}$, $\{p_2, p_3, p_4\}$, $\{p_3, p_0, p_4\}$ [S1].
        *   Assign `Z` attributes to proxy vertices as pairs of inverse depths for the respective bases [S1].

2.  **Rasterization:**
    *   Rasterize the triangle proxies.
    *   Setting vertex `z` to 0 forces the rasterizer to use screen-space barycentric coordinates $\lambda_0, \lambda_1, \lambda_2$ to interpolate the `Z` vertex attributes [S1].

3.  **Interval Shader (Fragment Shader):**
    *   For each fragment, the interpolated `Z` attributes provide two values: $1/p.z_0$ and $1/p.z_1$ [S2, unofficial].
    *   Compute the depths:
        $$ p.z_0 = \frac{1}{\text{interpolated } Z_0} $$
        $$ p.z_1 = \frac{1}{\text{interpolated } Z_1} $$
    *   Determine the depth interval:
        $$ z_{min} = \min(p.z_0, p.z_1) $$
        $$ z_{max} = \max(p.z_0, p.z_1) $$
        [S1]
    *   **Shading Calculation:**
        *   Compute the optical thickness $\tau_V(z_1, z_2)$ along the view ray:
            $$ \tau_V(z_1, z_2) = \int_{z_1}^{z_2} \sigma_t(x) dx $$
            [S2, unofficial]
        *   Compute view transmittance:
            $$ T_V(z_1, z_2) = \exp(-\tau_V(z_1, z_2)) $$
            [S2, unofficial]
        *   Apply the single scattering lighting model [S2, unofficial]:
            $$ C_o = C T_V(z_{min}, z_{max}) + \int_{z_{min}}^{z_{max}} R \rho T_L(z) T_V(z_{min}, z) \text{Vis}(z) p(L, V) \sigma_t(z) dz $$
            Where $C$ is incoming radiance, $R$ is light radiance, $\rho$ is albedo, $T_L$ is light transmittance, $\text{Vis}$ is visibility, and $p(L, V)$ is the phase function [S2, unofficial].
    *   **Optical Depth Mode (Order-Independent):**
        *   Compute the position of front and back faces in world space [S1].
        *   Output the norm of the difference between front and back face positions as the interval length [S1].
        *   Use the pipeline's blending phase with the add blend function and blending parameter equal to one to sum the interval lengths for each pixel [S1].
        *   Apply the Beer-Lambert law as a post-process: $T = \exp(-\sum \text{lengths})$ [S1].
    *   **Ray Marching Mode:**
        *   Use $[z_{min}, z_{max}]$ as bounds for a marching algorithm (e.g., sphere tracing) [S1].
        *   Each fragment computes the ray-SDF intersection for only one bounding tetrahedron [S1]. The depth buffer determines visibility. This distributes the computation of ray-SDF intersections across multiple fragments per ray [S1].

**Parameters:**
*   $\sigma_a$: Absorption coefficient [S2, unofficial].
*   $\sigma_s$: Scattering coefficient [S2, unofficial].
*   $\sigma_t = \sigma_a + \sigma_s$: Extinction coefficient [S2, unofficial].
*   $p(L, V)$: Phase function [S2, unofficial].
*   Resolution: 4K (3840 x 2160) [S1].
*   Hardware: NVIDIA GeForce RTX 4080 [S1].
*   API: Vulkan 1.3.242 [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** If $z$ gets too close to zero (tetrahedron too close to camera), depth computation becomes unstable [S1].
*   **Null Area Faces:** Handled by Case 1 with a numerically stable implementation [S1].
*   **Vertex Attributes:** The method cannot render tetrahedra with per-vertex attributes (e.g., per-vertex color) because screen-space proxies force screen-space barycentric interpolation, which does not correctly interpolate vertex attributes [S1].
*   **Work Group Limit:** The method can only handle one tetrahedron per mesh shading work group [S1].
*   **Order Dependence:** The original method is order-independent [S1].

## Operating characteristics
*   **Time Complexity:** Real-time performance [S1]. Rendering a Stanford bunny (61,042 tetrahedra) takes 3.30 ms (303 FPS) [S1]. Armadillo (959,042 tetrahedra) takes 3.88 ms (far camera) to 12.7 ms (inside) [S1]. Jet Engine (2,379,700 tetrahedra) takes 8.6 ms (116 FPS) [S1].
*   **Memory Complexity:** Low. No intermediate structures like froxels or BVHs are required [S1]. Memory usage is proportional to the number of tetrahedra and proxy vertices generated [S1][S2, unofficial].
*   **Strengths:** Order-independent rendering (in original form), no acceleration structure reconstruction needed for deformation/animation, real-time performance, simple implementation [S1][S2, unofficial].
*   **Limitations:** Cannot use per-vertex attributes, limited to one tetrahedron per mesh shader work group, original form is order-independent (requires sorting for order-dependent) [S1][S2, unofficial].
*   **When to use:** Real-time animation of particle systems of participating media, transparent materials, scenes with frequent deformation [S1][S2, unofficial].
*   **When not to use:** Scenes requiring per-vertex attribute interpolation, order-dependent volume rendering without sorting overhead [S1][S2, unofficial].

## Background
Interval Shading was proposed by Tricard in 2024, leveraging the mesh shading pipeline introduced by Kubisch in 2018 [S2, unofficial]. The underlying physics is based on Chandrasekhar's Radiative Transfer (1960) and Hillaire's volume scattering equation (2015) [S2, unofficial]. It is used in Vulkan 1.3.242 with the LavaCake framework [S1]. Mesh conversion is performed using the Geogram library [S1]. Sphere tracing is based on Hart (1996) and procedural SDFs use Hypertextures (Perlin and Hoffert, 1989) [S1].

## Sources
[S1] Interval Shading: using Mesh Shaders to generate shading intervals for volume rendering, https://doi.org/10.1145/3675380, fetched 2026-10-28
[S2] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
