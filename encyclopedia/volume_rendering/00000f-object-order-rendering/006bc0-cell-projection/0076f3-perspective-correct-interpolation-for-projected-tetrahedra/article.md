# Perspective-Correct Interpolation for Projected Tetrahedra

Also called: Correct perspective interpolation for PT, Corrected PT interpolation, Front/Back vertex decomposition, Perspective interpolation for PT

## Overview
This method corrects the rendering artifacts caused by standard hardware linear interpolation in screen space when rendering Projected Tetrahedra (PT) [S1]. While the parent [Projected Tetrahedra](877-projected-tetrahedra.md) decomposes the projected tetrahedron into triangles in normalized device coordinates (NDC), this approach decomposes the tetrahedron in object space into smaller sub-tetrahedra, duplicating vertices into "front" and "back" pairs to enable manual perspective correction in the fragment shader [S1]. It is chosen when high-fidelity volume rendering requires accurate interpolation of scalar data, colors, and attenuation coefficients across perspective-projected volumes, avoiding the depth-dependent distortions inherent in standard rasterization [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   A tetrahedron defined by four object-space vertices $\mathbf{v}_o^{(1)}, \mathbf{v}_o^{(2)}, \mathbf{v}_o^{(3)}, \mathbf{v}_o^{(4)}$ [S1].
*   Scalar data values $s_i$ associated with each vertex [S1].
*   Model-View Matrix $M$ and Projection Matrix $P$ [S1].
*   Constraint: The fourth row of $M$ must be $(0, 0, 0, 1)^T$ to ensure eye-space coordinates are linear functions of object coordinates [S1].
*   Assumption: Object-space homogeneous coordinates $w_o = 1$ for all vertices [S1].

**Outputs:**
*   Correctly interpolated scalar values $s^{(f)}$ (front) and $s^{(b)}$ (back) for each fragment [S1].
*   Eye-space positions $\mathbf{v}_e^{(f)}$ and $\mathbf{v}_e^{(b)}$ for depth/thickness calculation [S1].
*   Fragment thickness $l$ for opacity integration [S1].

### Data Structures
The method requires decomposing the original tetrahedron into three or four smaller tetrahedra in object space [S1]. For each sub-tetrahedron, six vertices are defined:
*   Front vertices: $\mathbf{v}_o^{(1f)}, \mathbf{v}_o^{(2f)}, \mathbf{v}_o^{(3f)}$ [S1].
*   Back vertices: $\mathbf{v}_o^{(1b)}, \mathbf{v}_o^{(2b)}, \mathbf{v}_o^{(3b)}$ [S1].

For a given sub-tetrahedron, one pair of vertices (e.g., index 1) is projected to the same 2D screen point [S1]. The other two vertices are duplicated to create front/back pairs [S1]. Specifically:
*   $\mathbf{v}_o^{(1f)}$ and $\mathbf{v}_o^{(1b)}$ are distinct object-space points that project to the same screen coordinate [S1].
*   $\mathbf{v}_o^{(2f)}$ and $\mathbf{v}_o^{(2b)}$ are identical copies of the same object-space vertex [S1].
*   $\mathbf{v}_o^{(3f)}$ and $\mathbf{v}_o^{(3b)}$ are identical copies of the same object-space vertex [S1].

Each vertex $i$ carries:
*   Object-space position $\mathbf{v}_o^{(if)}$ (for the rasterized front triangle) [S1].
*   Object-space position $\mathbf{v}_o^{(ib)}$ (the corresponding back vertex) [S1].
*   Scalar value for front $s^{(if)}$ [S1].
*   Scalar value for back $s^{(ib)}$ [S1].

### Numbered Steps

1.  **Decomposition:** Decompose the original tetrahedron into three or four smaller tetrahedra in object coordinates [S1]. For each sub-tetrahedron, identify the front/back vertex pairs as described in Data Structures [S1].
2.  **Vertex Program (Pre-rasterization):** For each vertex $i$ of the front-facing triangle ($\mathbf{v}_o^{(if)}$):
    a. Compute clip coordinates: $\mathbf{v}_c^{(if)} = P M \mathbf{v}_o^{(if)}$ [S1].
    b. Extract clip-space $w$: $w_c^{(if)} = \mathbf{v}_c^{(if)}.w$ [S1].
    c. Compute eye-space position: $\mathbf{v}_e^{(if)} = M \mathbf{v}_o^{(if)}$ (first 3 components) [S1].
    d. Compute eye-space $z$: $z_e^{(if)} = \mathbf{v}_e^{(if)}.z$ [S1].
    e. Compute clip coordinates for the back vertex: $\mathbf{v}_c^{(ib)} = P M \mathbf{v}_o^{(ib)}$ [S1].
    f. Extract back clip-space $w$: $w_c^{(ib)} = \mathbf{v}_c^{(ib)}.w$ [S1].
    g. Compute eye-space position for back: $\mathbf{v}_e^{(ib)} = M \mathbf{v}_o^{(ib)}$ [S1].
    h. Compute eye-space $z$ for back: $z_e^{(ib)} = \mathbf{v}_e^{(ib)}.z$ [S1].
    i. Output the following attributes for linear interpolation in NDC:
       - Position: $\mathbf{v}_d^{(if)} = \mathbf{v}_c^{(if)} / w_c^{(if)}$ (Normalized Device Coordinates). Setting $w_c=1$ in the pipeline forces linear interpolation [S1].
       - Weight inverse: $1/w_c^{(if)}$ [S1].
       - Weighted scalar: $s^{(if)}/w_c^{(if)}$ [S1].
       - Weighted eye position: $\mathbf{v}_e^{(if)}/w_c^{(if)}$ [S1].
       - Back weight inverse: $1/w_c^{(ib)}$ [S1].
       - Back weighted scalar: $s^{(ib)}/w_c^{(ib)}$ [S1].
       - Back weighted eye z: $z_e^{(ib)}/w_c^{(ib)}$ [S1].
3.  **Rasterization:** Rasterize the front-facing triangle spanned by $\mathbf{v}_o^{(1f)}, \mathbf{v}_o^{(2f)}, \mathbf{v}_o^{(3f)}$. The back-facing triangle covers the same pixels but is not rasterized [S1].
4.  **Fragment Program (Interpolation and Correction):** For each fragment, linearly interpolate the vertex attributes across the triangle. Let the interpolated values be denoted with superscript $(f)$ for front and $(b)$ for back quantities derived from the back vertex attributes:
    *   $1/w_c^{(f)}$
    *   $s^{(f)}/w_c^{(f)}$
    *   $\mathbf{v}_e^{(f)}/w_c^{(f)}$
    *   $1/w_c^{(b)}$
    *   $s^{(b)}/w_c^{(b)}$
    *   $z_e^{(b)}/w_c^{(b)}$ [S1].
5.  **Perspective Correction:** Reconstruct the perspective-correct values by dividing the interpolated weighted values by the interpolated weight [S1]:
    $$ s^{(f)} = \frac{s^{(f)}/w_c^{(f)}}{1/w_c^{(f)}} $$
    $$ \mathbf{v}_e^{(f)} = \frac{\mathbf{v}_e^{(f)}/w_c^{(f)}}{1/w_c^{(f)}} $$
    $$ s^{(b)} = \frac{s^{(b)}/w_c^{(b)}}{1/w_c^{(b)}} $$
    $$ z_e^{(b)} = \frac{z_e^{(b)}/w_c^{(b)}}{1/w_c^{(b)}} $$
6.  **Thickness Calculation:** Compute the thickness $l$ of the tetrahedron along the viewing ray for the fragment. Using the corrected eye-space positions:
    $$ l = \left| \mathbf{v}_e^{(b)} - \mathbf{v}_e^{(f)} \right| $$
    Since the points are collinear with the origin and $w_e=1$, this simplifies to [S1]:
    $$ l = \left| \mathbf{v}_e^{(f)} \right| \left| \frac{z_e^{(b)} - z_e^{(f)}}{z_e^{(f)}} \right| $$
    An approximation often used to avoid division is $l \approx |z_e^{(b)} - z_e^{(f)}|$ [S1].
7.  **Compositing:** Use the corrected scalar values $s^{(f)}$ and $s^{(b)}$ and thickness $l$ to compute opacity and color according to the parent [Projected Tetrahedra](877-projected-tetrahedra.md) principles [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def perspective_correct_interpolation(inv_w_c_f, s_f_w_c_f, v_e_f_w_c_f, inv_w_c_b, s_b_w_c_b, z_e_b_w_c_b):
    """
    Simulates the fragment shader step for perspective-correct interpolation.
    Inputs are the linearly interpolated attributes across the triangle in NDC.
    """
    # Reconstruct perspective-correct front scalar and eye position
    s_f = s_f_w_c_f / inv_w_c_f
    v_e_f = v_e_f_w_c_f / inv_w_c_f
    
    # Reconstruct perspective-correct back scalar and eye z
    s_b = s_b_w_c_b / inv_w_c_b
    z_e_b = z_e_b_w_c_b / inv_w_c_b
    
    # Extract z from corrected front eye position
    z_e_f = v_e_f[2]
    
    # Compute thickness using the simplified collinear formula
    # l = |v_e^(f)| * |(z_e^(b) - z_e^(f)) / z_e^(f)|
    norm_v_e_f = math.sqrt(v_e_f[0]**2 + v_e_f[1]**2 + v_e_f[2]**2)
    l = norm_v_e_f * abs((z_e_b - z_e_f) / z_e_f)
    
    return s_f, s_b, l
```

### Parameters and Edge Cases
*   **Model-View Matrix:** The fourth row must be $(0, 0, 0, 1)^T$. If this is violated, $\mathbf{v}_e/w_e$ is not linear in object coordinates, and the interpolation method fails [S1].
*   **$w_o$:** Assumed to be 1 for all vertices [S1].
*   **Precision:** The method relies on dividing by $1/w_c$. Floating-point color buffers and high-resolution textures are recommended to minimize quantization artifacts during compositing [S1].

## Subtopics

### [Interpolating Fragment Attributes for Perspective Projection](23652-interpolating-fragment-attributes-for-perspective-projection.md)
This method corrects the interpolation of barycentric coordinates and intersection lengths for facets generated by the Projected Tetrahedra (PT) algorithm under perspective projection. Standard graphics hardware performs linear interpolation of vertex attributes in screen space, which introduces artifacts when attributes vary non-linearly in 3D space relative to the viewer. This technique leverages the linear interpolation of modified vertex attributes on the front side of a facet to recover correct perspective-correct values for the back side, avoiding discontinuities at facet boundaries. It sets itself apart from its predecessor by using continuous attribute values, allowing the tetrahedron to be rendered as a triangle fan rather than independent triangles, thereby improving vertex-cache coherence.

## Operating characteristics
*   **Time Complexity:** The decomposition adds a constant factor overhead (3-4 sub-tetrahedra per cell) [G]. The vertex program performs additional matrix multiplications and divisions per vertex [G]. The fragment program performs a few divisions per fragment [G].
*   **Memory Complexity:** Requires storing additional vertex attributes (back vertex positions, front/back scalars) in the vertex buffer [S1].
*   **Strengths:** Eliminates perspective interpolation artifacts for scalar data, colors, and attenuation. Enables accurate pre-integrated classification and compositing on GPU hardware [S1].
*   **Limitations:** Requires programmable graphics hardware (vertex/fragment shaders). Sensitive to model-view matrix constraints [S1].
*   **When to use:** High-quality volume rendering where perspective correctness is critical, especially for accurate interpolation of scalar data, colors, and attenuation coefficients [S1].
*   **When not to use:** Real-time applications with strict performance constraints where artifacts are acceptable, or when using orthographic projection (where perspective correction is unnecessary) [S1].

## Background
The method was introduced by Kraus and Ertl in 2004 in "Projecting Tetrahedra without Rendering Artifacts" [S1]. It addresses the fundamental limitation of the original Projected Tetrahedra algorithm, which decomposes the projection in NDC space, making correct perspective interpolation impossible with standard hardware rasterization [S1]. The technique builds on the mathematical insight by Heckbert and Moreton, and Blinn, that $f(\mathbf{v}_o)w_o/w_c$ is linear in NDC if $f$ is linear in object-space homogeneous coordinates [S1].

## Sources
[S1] Projecting Tetrahedra without Rendering Artifacts, http://vis.computer.org/vis2004/dvd/vis/papers/kraus.pdf, fetched 2026-10-27
