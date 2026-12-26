# General Perspective Transformation

Also called: Eye-to-screen transformation, Perspective Transformation with Eye and Projection Plane Off-Origin

## Overview
A perspective transformation where both the camera eye and the projection plane are positioned away from the world origin to maintain correct Jacobian scaling during volume rendering [S1]. It solves the problem of misaligning the visibility bounding box (Vbb) center with the projection plane when a user-specified translation is applied, setting itself apart from standard perspective models by keeping the Jacobian as the identity at the Vbb center [S1].

## How it works
**Inputs:**
*   $e_o$: The initial distance from the world origin to the eye along the viewing axis [S1].
*   $z_t$: The user-specified translation amount in the viewing direction (z-axis) [S1].
*   Vbb center: The center of the visibility bounding box, initially positioned at $(0, 0, -e_o)$ before translation [S1].

**Outputs:**
*   Eye position in view space: $(0, 0, e_o - z_t)$ [S1].
*   Projection plane position: $z = -z_t$ [S1].
*   Transformation parameters defining the off-origin geometric basis [S1].

**Data Structures:**
*   The transformation is defined by the scalar parameters $e_o$ and $z_t$, which determine the eye and projection plane coordinates in a right-handed view space [S1].

**Steps:**
1.  **Initialize Geometry:** Place the eye at $(0, 0, e_o)$ and the projection plane at $z = 0$, with the Vbb centered at $(0, 0, -e_o)$ [S1].
2.  **Apply Translation:** The user specifies a translation $z_t$ along the viewing axis [S1].
3.  **Update Eye Position:** Move the eye point to $(0, 0, e_o - z_t)$ [S1].
4.  **Update Projection Plane:** Move the projection plane to $z = -z_t$ [S1].
5.  **Verify Jacobian:** Confirm that the Jacobian of the transformation evaluates to the identity matrix at the center of the Vbb, ensuring correct measure preservation despite the translation separating the Vbb center from the projection plane [S1].

**Formulas:**
*   Eye Position: $\mathbf{e} = (0, 0, e_o - z_t)$ [S1].
*   Projection Plane: $z_{\text{proj}} = -z_t$ [S1].
*   Jacobian Condition: $J(\mathbf{x}_{\text{center}}) = I$ at the center of the Vbb [S1].

**Parameters:**
*   $e_o$: Initial eye distance. Not given in the sources.
*   $z_t$: User translation. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Vbb Alignment:** If the translation $z_t$ is not chosen to account for the Vbb center's initial position, the Jacobian will not be identity at the center, causing incorrect measure scaling during compositing [S1].

## Subtopics

### [Numerically Stable Perspective Transformation](2008-numerically-stable-perspective-transformation.md)
A variant that specifically positions the camera eye away from the world origin to prevent floating-point errors in screen-z values when translating vertices, which otherwise cause ordering inconsistencies during compositing of thousands of closely spaced triangles. It sets apart from standard perspective (eye at origin) by establishing a geometric basis where the eye is offset, ensuring numerical stability for large-scale volume rendering without resorting to double precision.

### [Custom Perspective Projection Matrix Construction](2175-custom-perspective-projection-matrix-construction.md)
This method constructs the perspective projection matrix that maps 3D view-space coordinates to clip space, establishing the field of view, aspect ratio, and depth range for volume rendering and 3D Gaussian Splatting. It solves the problem of defining the camera's optical properties to introduce perspective distortion, distinguishing itself from orthographic models by adjusting for an opening view angle. It differs from simpler camera models by explicitly deriving the projection matrix from focal lengths or field-of-view parameters and combining it with the view matrix for GPU consumption.

### Film Shift
A technique used in multi-view rendering where the film position is constrained by the refraction of the ray connecting the lens to the pivot [S3]. It evaluates the shifted film interaction position $x'_{\text{film}}$ using the shifted lens position $x'_{\text{lens}}$ and pivot position $x'_{\text{pivot}}$ [S3]. The change of measure is accounted for by the Jacobian:
$$|S'_{i \rightarrow j}(x_{\text{film}})| = \frac{g(x_{\text{lens}}, x_{\text{pivot}})}{g(x_{\text{lens}}, x_{\text{film}})} \cdot \frac{g(x'_{\text{lens}}, x'_{\text{pivot}})}{g(x'_{\text{lens}}, x'_{\text{film}})}$$
where $g(a,b) = D(a,b) / |b-a|^2$ and $D(a,b) = |\tilde{\boldsymbol{u}}_{ab} \times \tilde{\boldsymbol{n}}_b|$ if $b$ is on a surface, else $D(a,b) = 1$ [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Maintains identity Jacobian at the Vbb center; ensures correct measure scaling during compositing; provides a geometric basis for off-origin eye and projection plane placement [S1].
*   **Limitations:** Requires careful selection of translation parameters to align with the Vbb center [S1].
*   **When to use:** Large-scale volume rendering where numerical stability and correct Jacobian scaling are critical [S1].

## Background
The method originates from hierarchical and parallelizable direct volume rendering for irregular and multiple grids [S1]. It was developed to address the limitations of standard perspective transformations in large-scale volume rendering, where traditional eye-at-origin models fail to maintain correct Jacobian scaling when user translations are applied [S1]. The technique is used in volume rendering systems that require high numerical stability for compositing large numbers of primitives [S1].

## Sources
[S1] Hierarchical and parallelizable direct volume rendering for irregular and multiple grids, https://doi.org/10.1109/visual.1996.567606, fetched 2026-10-24
[S2] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S3] Volumetric Multi‐View Rendering, https://doi.org/10.1111/cgf.14481, fetched 2026-10-26
