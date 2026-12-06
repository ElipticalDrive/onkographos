# ABR Glyph-Volume Hybrid Visualization

Also called: Artifact-Based Rendering (ABR) for Brain Microstructure, Magic Lens Glyph-Volume Rendering

## Overview
Artifact-Based Rendering (ABR) is a hybrid visualization technique for Diffusion-Tensor MRI (DT-MRI) data that combines volume rendering for anatomical context with sparsely sampled, texture-encoded glyphs and oriented ellipsoids to represent crossing fibers and microstructural parameters [S1]. It builds on [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md) by intermixing polygonal geometry and volumetric data in depth-sorted order [S1]. It solves the problem of occlusion in 3D representations of complex white matter by using a "magic lens" design: volume rendering and sparse glyphs provide global context, while high-resolution glyph data is presented in an interactively defined small volume [S1]. It differs from prior slice-based approaches by encoding fiber orientation via glyph texture variations instead of color, freeing the color channel to encode a derived variable (similarity between primary and secondary directions) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D Diffusion-Tensor MRI volume data; user-defined interaction region (magic lens); parameters for axonal density and axonal radius [S1].
*   **Output:** Composite image containing volume-rendered anatomical context, sparse oriented glyphs for crossing fibers, and oriented ellipsoids for leftover diffusion [S1].

**Data Structures:**
*   **Voxel Data:** Each voxel contains diffusion tensor information, from which primary and secondary fiber orientations are derived [S1].
*   **Glyph Profile:** A 2D texture or geometry profile shared by all glyphs. The profile has a linear texture whose density varies along its length [S1].
*   **Ellipsoid Geometry:** An oriented ellipsoid geometry per voxel, scaled and rotated to depict leftover diffusion [S1].

**Steps:**

1.  **Filter Voxels:** Identify voxels containing crossing fibers. Glyphs are rendered only for these filtered voxels [S1].
2.  **Compute Orientations:** For each selected voxel, compute the primary and secondary fiber orientations from the diffusion tensor data [S1].
3.  **Compute Derived Variable:** Calculate the similarity between the primary and secondary directions [S1].
4.  **Configure Glyphs:**
    *   Scale the glyph size based on the **axonal radius parameter** [S1].
    *   Adjust the linear texture density along the glyph length based on the **axonal density variable** [S1].
    *   Orient the glyph to align with the primary and secondary fiber orientations [S1].
    *   Map the derived similarity variable to color, using a red color range to highlight nearly perpendicular crossings [S1].
5.  **Configure Ellipsoids:** For each selected voxel, generate an oriented ellipsoid that depicts the "leftover" diffusion after accounting for the two primary fiber orientations [S1].
6.  **Render Context:** Render the full volume using standard volume rendering techniques to provide anatomical context [G].
7.  **Render Magic Lens:**
    *   Define an interactively specified small volume (the magic lens) [S1].
    *   Within this region, render the configured glyphs and ellipsoids at high resolution [S1].
    *   Outside this region, render only the sparse glyphs for context [S1].
8.  **Composite:** Combine the volume-rendered context, the sparse context glyphs, and the high-resolution magic lens content into the final image [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Dict, Tuple

def render_abr_glyph_volume(volume_data: List[Dict], camera: Dict, magic_lens_region: Dict, axonal_density_var: float, axonal_radius_param: float) -> List[List[float]]:
    # 1. Render Volume Context
    context_image = render_volume_context(volume_data, camera)

    # 2. Identify Crossing Fiber Voxels
    crossing_voxels = []
    for voxel in volume_data:
        if is_crossing_fiber(voxel['tensor']):
            crossing_voxels.append(voxel)

    # 3. Prepare Glyphs and Ellipsoids
    glyphs = []
    ellipsoids = []
    for voxel in crossing_voxels:
        primary_dir, secondary_dir = compute_primary_secondary_orientations(voxel['tensor'])
        similarity = compute_similarity(primary_dir, secondary_dir)

        glyph = create_glyph(
            profile=get_shared_glyph_profile(),
            size=axonal_radius_param,
            texture_density=axonal_density_var,
            orientation=primary_dir,
            color=map_similarity_to_color(similarity)
        )
        glyphs.append(glyph)

        ellipsoid = create_oriented_ellipsoid(voxel['tensor'], primary_dir, secondary_dir)
        ellipsoids.append(ellipsoid)

    # 4. Render Magic Lens (High-Res)
    lens_image = initialize_image(camera['width'], camera['height'])
    for glyph in glyphs:
        if is_inside(glyph['position'], magic_lens_region):
            rasterize_glyph(lens_image, glyph)
    for ellipsoid in ellipsoids:
        if is_inside(ellipsoid['position'], magic_lens_region):
            rasterize_ellipsoid(lens_image, ellipsoid)

    # 5. Render Sparse Context Glyphs (Outside Magic Lens)
    context_glyphs_image = initialize_image(camera['width'], camera['height'])
    for glyph in glyphs:
        if not is_inside(glyph['position'], magic_lens_region):
            rasterize_glyph(context_glyphs_image, glyph)

    # 6. Composite
    final_image = alpha_composite(context_image, context_glyphs_image)
    final_image = alpha_composite(final_image, lens_image)
    return final_image

# [G] Standard volume rendering: front-to-back ray casting with transfer function classification
def render_volume_context(volume_data: List[Dict], camera: Dict) -> List[List[float]]:
    return initialize_image(camera['width'], camera['height'])

# [G] Standard DT-MRI crossing detection: check eigenvalue spread or angular separation
def is_crossing_fiber(tensor: Dict) -> bool:
    return True

# [G] Standard tensor decomposition: extract dominant eigenvectors
def compute_primary_secondary_orientations(tensor: Dict) -> Tuple[List[float], List[float]]:
    return [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]

# [G] Standard similarity: angular difference or dot product
def compute_similarity(v1: List[float], v2: List[float]) -> float:
    return 0.5

# [G] Standard color mapping: red for perpendicular (low dot product)
def map_similarity_to_color(sim: float) -> List[float]:
    return [1.0, 0.0, 0.0]

# [G] Standard shared profile: linear texture geometry
def get_shared_glyph_profile() -> Dict:
    return {"type": "linear_texture"}

# [G] Standard glyph creation: scale, orient, apply texture density and color
def create_glyph(profile: Dict, size: float, density: float, orientation: List[float], color: List[float]) -> Dict:
    return {"profile": profile, "size": size, "density": density, "orientation": orientation, "color": color, "position": [0.0, 0.0, 0.0]}

# [G] Standard ellipsoid creation: fit to residual diffusion tensor
def create_oriented_ellipsoid(tensor: Dict, primary: List[float], secondary: List[float]) -> Dict:
    return {"position": [0.0, 0.0, 0.0], "orientation": primary}

# [G] Standard point-in-region test
def is_inside(pos: List[float], region: Dict) -> bool:
    return True

# [G] Standard rasterization: project 3D glyph to 2D screen coordinates
def rasterize_glyph(image: List[List[float]], glyph: Dict) -> None:
    pass

# [G] Standard rasterization: project 3D ellipsoid to 2D screen coordinates
def rasterize_ellipsoid(image: List[List[float]], ellipsoid: Dict) -> None:
    pass

# [G] Standard alpha compositing: front-to-back over operator
def alpha_composite(img1: List[List[float]], img2: List[List[float]]) -> List[List[float]]:
    return img2

# [G] Standard image initialization
def initialize_image(width: int, height: int) -> List[List[float]]:
    return [[0.0] * width for _ in range(height)]
```

**Parameters:**
*   **axonal density variable:** Controls the density of the linear texture along the length of each glyph [S1].
*   **axonal radius parameter:** Controls the size of each glyph [S1].
*   **similarity between primary and secondary directions:** Derived variable encoded via color mapping to highlight nearly perpendicular crossings (red color range) [S1].

**Edge Cases and Pitfalls:**
*   **Occlusion:** Severe occlusion degrades 3D representations of complex white matter. Mitigated by using the magic lens design to isolate high-resolution data in an interactively defined small volume while glyphs provide surrounding context [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Strengths:**
    *   Provides a natural, organic visual language [S1].
    *   Allows visualization of structure not possible in 2D slice-based visualizations, particularly in VR [S1].
    *   Frees the color channel by encoding fiber orientation in texture, allowing color to encode a new derived variable (direction similarity) [S1].
*   **Limitations:**
    *   Occlusion is a major factor in 3D representation design [S1].
    *   Relies on user interaction (magic lens) to manage complexity [S1].
*   **When to use:**
    *   Visualizing brain microstructure (Diffusion-Tensor MRI) in VR, specifically regions with high fiber crossings like the centrum semiovale [S1].
*   **When not to use:**
    *   Not given in the sources [S1].

## Background
*   **Origin:** Artifact-Based Rendering (ABR) was introduced in the paper "Artifact-Based Rendering: Harnessing Natural and Traditional Visual Media for More Expressive and Engaging 3D Visualizations" [S1].
*   **History and Development:** Prior to ABR, DT-MRI data had only been visualized using slice-based approaches [S1]. A straightforward translation of slice-based visualizations to 3D failed due to occlusion [S1]. ABR was developed to address this by combining volume rendering with sparsely sampled glyphs and oriented ellipsoids [S1]. The technique was applied to the centrum semiovale region, a region with high fiber crossings [S1]. The collaborating domain scientist confirmed expected brain structure and noted that the 3D VR visualization revealed structure not visible in 2D slice-based visualizations [S1].
*   **Usage:** Applied to brain microstructure imaging (Diffusion-Tensor MRI) in VR [S1].

## Sources
[S1] Artifact-Based Rendering: Harnessing Natural and Traditional Visual Media for More Expressive and Engaging 3D Visualizations, https://doi.org/10.1109/tvcg.2019.2934260, fetched 2026-10-26
