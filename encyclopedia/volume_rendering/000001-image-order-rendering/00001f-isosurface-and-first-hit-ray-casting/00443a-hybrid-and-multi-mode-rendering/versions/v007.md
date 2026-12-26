# Hybrid and multi-mode rendering


## Overview
Hybrid and multi-mode rendering combines explicit surface geometry (isosurfaces or meshes) with implicit volumetric data to optimize computational cost and representation fidelity [G]. It solves the problem of efficiently rendering scenes containing both discrete surfaces and continuous volumetric fields by using surface intersections to limit or guide volume integration [G]. This approach sets itself apart from pure volume rendering by prioritizing surface geometry intersection to limit volume integration, and from pure mesh rendering by retaining the ability to render internal volumetric structures up to the surface boundary [G]. It builds on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G].

## Shared principles
All methods in this family share the fundamental mechanism of using surface geometry to define integration bounds or sampling regions for volume data [G].
1. **Surface Detection:** For a given camera ray $r(t) = o + t \cdot d$, the nearest intersection with a surface (mesh or isosurface) is determined. This provides a distance $t_{surf}$ [G].
2. **Integration Limiting:** Volume ray marching is restricted to the interval $[t_{min}, t_{end}]$, where $t_{min}$ is the near clipping plane and $t_{end} = \min(t_{max\_clip}, t_{surf})$ [G].
3. **Compositing:** The final color is a blend of the volume contribution (accumulated up to $t_{end}$) and the surface contribution (at $t_{surf}$) using front-to-back alpha compositing [G].

## Subtopics

### [Mesh-based Neural Rendering](11555-mesh-based-neural-rendering.md)
Mesh-based Neural Rendering determines the final color of a pixel by evaluating a neural network at the intersection point between a camera ray and a mesh surface, rather than integrating along a ray through a volume. It reformulates the volume rendering integral into a discrete sum where the object is assumed solid and opaque, meaning the final color is determined solely by the first intersection point. This approach differs from [Hybrid Isosurface Ray Tracing](11176-hybrid-implicit-isosurface-ray-tracing.md) by explicitly maintaining a triangular mesh topology for intersection, and from [Multi-Mode Rendering with Iso-surfaces and Meshes](2165-multi-mode-rendering-with-iso-surfaces-and-meshes.md) by using a neural network to predict color and features directly from mesh attributes instead of relying on traditional shading or volume compositing for the surface component.

### [Sur2f](13145-sur2f.md)
Sur$$^{2}$$f is a hybrid representation for multi-view surface reconstruction that learns two parallel streams: an implicit signed distance field (SDF) and an explicit surrogate surface mesh. It solves the problem of balancing the robustness of implicit volume rendering with the efficiency of explicit surface rendering by unifying them through a shared neural shader. Unlike pure implicit methods, it maintains an explicit mesh to guide sampling, and unlike pure explicit methods, it uses an implicit field to ensure topological consistency and synchronization. It builds on the image-order rendering and isosurface detection principles of [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G].

### [Multiple Volume Rendering with Surface Models](14924-multiple-volume-rendering-with-surface-models.md)
This method overlays multiple volumetric data sets on a 3D surface model by computing each volume's contribution individually and combining them. It solves the problem of efficiently visualizing internal volume structures within bounded exterior geometry while optimizing memory access patterns for graphics hardware. Unlike standard ray casting, it classifies shader methods into penetrating and terminating groups, and restricts integration of bounded volumes to the nearest surface boundary.

### [Combined Volume and Surface Rendering with Global Illumination Caching](16392-combined-volume-and-surface-rendering-with-global-illuminati.md)
This method combines volume and surface rendering to enhance the display of isosurfaces within participating media while preserving physically realistic illumination. It solves the problem that modern null-collision-based volume rendering techniques efficiently handle participating media but lack the capability to efficiently render isosurfaces due to large discontinuities in density. The technique distinguishes itself by using volumetric path tracing to compute a global illumination volume, which is then blended with local shading models for the isosurface. Unlike full volumetric path tracing, it emphasizes surfaces within volumes better, and unlike the non-caching baseline, the caching variant is camera-view-independent.

### [Offline Parallel Hybrid Rendering](17453-offline-parallel-hybrid-rendering.md)
Offline Parallel Hybrid Rendering is a parallel image-order method designed to produce high-resolution fly-through movies of huge time-varying volume datasets by merging volume ray-casting and on-the-fly isocontouring. It minimizes data communication overhead between processors, addressing the bottleneck of transferring large volume datasets across networked nodes during rendering. Builds on the image-order rendering and isosurface detection principles of [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G]. Unlike sibling methods that may pre-compute polygon sets or rely on specific hardware pipes, this approach dynamically balances load across a processor pool while extracting isosurfaces on-the-fly without storing large intermediate polygon meshes.

### [Volume-Surface Hybridization](17463-volume-surface-hybridization.md)
Volume-Surface Hybridization is a rendering strategy that combines explicit surface geometry (meshes or isosurfaces) with implicit volumetric data to optimize computational cost and representation fidelity [G]. It solves the problem of efficiently rendering scenes containing both discrete surfaces and continuous volumetric fields by using surface intersections to limit or guide volume integration [G]. It sets itself apart from pure volume rendering by prioritizing surface geometry intersection to limit volume integration, and from pure mesh rendering by retaining the ability to render internal volumetric structures up to the surface boundary [G]. It builds on [Hybrid and multi-mode rendering](11199-hybrid-and-multi-mode-rendering.md) [G].

### Interactive Mode with Deferred Rendering
#### definition
- [S1] A rendering mode that prioritizes interaction speed by skipping expensive visibility and suggestive contour calculations during user manipulation.
#### step
- [S1] During camera movement or isosurface sweeping, draw only contours (no suggestive contours, no hidden surface removal).
- [S1] When motion stops, render the full drawing including suggestive contours and hidden surface removal.
#### comparison
- [S1] This mode is necessary because computing suggestive contours and visibility takes significantly more time than contour extraction alone.

### Surface-Only Rendering
#### definition
- [S2, unofficial] A rendering mode that synthesizes an image by querying the generator only at the surface point found along each ray, bypassing volumetric integration.
#### step
- [S2, unofficial] For each pixel, perform root-finding on predicted alpha/occupancy values to locate the surface point.
- [S2, unofficial] Query the generator exactly once at that point to obtain color.
- [S2, unofficial] Assemble pixels into the final image without accumulation.
#### pitfall
- [S2, unofficial] Can cause stripe artifacts due to the FiLMed-SIREN backbone; makes furry objects over-smooth and less realistic.
#### number
- [S2, unofficial] Rendering speed on Intel Xeon CPU: pi-GAN 78s/image, GOF surface-only 56s/image at 256×256 resolution.
#### comparison
- [S2, unofficial] Reduces generator queries significantly compared to cumulative rendering, cutting rendering time by ~28% (56s vs 78s per 256×256 image on Intel Xeon CPU).

### Final Surface Composition
#### step
- [S3] Apply the initial iso-surface algorithm to previously identified fluid areas to define a continuous colon wall.
- [S3] Traverse every individual ray from the current sampling position after passing the partial volume layer.
- [S3] Find the boundary between high intensity fluid values and medium intensity soft tissue range using a second threshold.
- [S3] Invert threshold comparison and calculated gradient for the fluid-to-soft tissue transition.
- [S3] Combine the secondary iso-surface (fluid/soft tissue) with direct volume rendering results via interpolation using final opacity values for every ray after s steps.
- [S3] Combine the result with the rendered color and position values of the initial iso-surface detection by interpolating with the estimated fluid probability.
- [S3] Store surface positions generated through reconstruction in a 2D mask to allow individual coloration of these areas as part of surface shading, handling potential visual artifacts.

### Mixing Isosurfaces with Projected Volumes
#### definition
- [S4] A method to mix opaque polygons (isosurfaces) and volumetric data (projected tetrahedra) by controlling the rendering order to handle partial occlusion.
- [S4] This order ensures the projected volume is completely occluded where the front face is opaque (isosurface in front of volume) and unaffected where the front face is transparent (isosurface behind volume).
#### step
- [S4] Render the projected tetrahedra (volume) after the back face triangle of the isosurface and before the front face triangle.

## Background
Not given in the sources.

## Sources
[S1] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
[S2] Generative Occupancy Fields for 3D Surface-Aware Image Synthesis, https://doi.org/10.48550/arxiv.2111.00969, fetched 2026-10-29 (unofficial)
[S3] Real-time Surface Analysis and Tagged Material Cleansing for Virtual Colonoscopy, https://doi.org/10.2312/vg/vg10/029-036, fetched 2026-10-30
[S4] PDF Hardware-Accelerated Volume And Isosurface Rendering Based On Cell ..., https://www.sci.utah.edu/~jmk/papers/hardware-accelerated-volume-and.pdf, fetched 2026-10-27
