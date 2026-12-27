# GaussianHair

Also called: Gaussian Hair Scattering Model
## Overview
GaussianHair is a strand-aware hair rendering method that combines explicit strand data with 3D Gaussian Splatting (GS) primitives to capture complex hair geometry and appearance [S1, unofficial]. It enables fast rasterization and volumetric rendering while supporting applications such as editing and relighting [S2, unofficial]. It is distinguished from its siblings by its integration of the Marschner Hair Model with real-time rendering pipelines, whereas variants like NeuralHDHair focus on occupancy-based growth from single images [S1, unofficial][S2, unofficial][S3].
## How it works
**Inputs and Outputs:**
*   **Input:** Hair strand geometry, appearance parameters, and a rendering target [S2, unofficial].
*   **Output:** Rasterized image or volumetric representation [S2, unofficial].

**Data Structures:**
The method utilizes a hybrid representation combining explicit strand data with Gaussian primitives [S1, unofficial]. The exact field sizes and bit-packing for the GaussianHair-specific extensions are Not given in the sources [S2, unofficial].

**Steps:**
1.  Combine the Marschner Hair Model with UE4’s real-time hair rendering to create the Gaussian Hair Scattering Model [S2, unofficial].
2.  Capture complex hair geometry and appearance using the combined model [S2, unofficial].
3.  Perform fast rasterization and volumetric rendering [S2, unofficial].

**Formulas:**
No explicit mathematical formulas for the Gaussian Hair Scattering Model are provided in the sources [S2, unofficial]. The method relies on the Marschner Hair Model, but its specific equations are not detailed in the provided text [S2, unofficial].

**Parameters:**
Typical values for parameters are Not given in the sources [S2, unofficial].

**Edge Cases and Pitfalls:**
Pitfalls related to precision, boundaries, or degenerate input are Not given in the sources [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_gaussian_hair(strands, gaussians, camera, lights):
    # Step 1-2: Initialize Gaussian primitives from strand geometry
    gaussians = [strand.to_gaussian() for strand in strands]
    # Step 3: Compute appearance via Gaussian Hair Scattering Model
    # Combines Marschner Hair Model with UE4 real-time rendering [S2, unofficial].
    # Exact scattering equations are not provided in the sources [S2, unofficial].
    colors = []
    for g in gaussians:
        direction = g.tangent
        view_dir = (camera.position - g.center) / norm(camera.position - g.center)
        light_dir = (lights[0].position - g.center) / norm(lights[0].position - g.center)
        color = [0.0, 0.0, 0.0]  # Scattering computation not detailed in sources [S2, unofficial].
        colors.append(color)
    # Step 4: Fast rasterization and volumetric rendering
    image = [[0.0, 0.0, 0.0] for _ in range(camera.width * camera.height)]
    sorted_primitives = sorted(zip(gaussians, colors), key=lambda x: x[0].depth)
    for g, c in sorted_primitives:
        screen_pos = camera.project(g.center)
        image = alpha_blend(image, screen_pos, g.scale, c)
    return image
```
## Subtopics

### NeuralHDHair
NeuralHDHair is an occupancy-based hair growth model that recovers 3D hairstyles from a single image [S3]. It assigns occupancy and orientation to 3D points, where occupancy indicates whether hair is growing at a point and orientation determines the growth direction [S3]. For the occupancy field, it adopts a voxel-aligned approach mapping 2D pixels to 3D voxels [S3]. For the orientation field, it estimates 3D orientation from the 2D orientation map of the input image as a rough growth direction, then enriches orientation details using a high-precision illumination map [S3].

## Operating characteristics
**Time and Memory Complexity:**
The method enables fast rasterization and volumetric rendering [S2, unofficial], implying efficiency suitable for real-time applications, but specific complexity metrics are Not given in the sources [S2, unofficial].

**Measured Performance:**
Performance details regarding hardware, resolution, and scene are Not given in the sources [S2, unofficial].

**Scaling:**
Scaling characteristics are Not given in the sources [S2, unofficial].

**Strengths and Limitations:**
Strengths include the ability to capture complex hair geometry and appearance for fast rendering and support for editing and relighting [S2, unofficial]. Limitations are Not given in the sources [S2, unofficial].

**When to Use:**
Use GaussianHair when strand-aware hair rendering with relighting capabilities is needed [S1, unofficial][S2, unofficial].
## Background
GaussianHair was introduced as part of the broader adoption of 3D Gaussian Splatting for detailed geometry and appearance capture [S2, unofficial]. It combines the Marschner Hair Model with UE4’s real-time hair rendering [S2, unofficial]. It is used for applications including editing and relighting of hair [S2, unofficial].
## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S3] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
