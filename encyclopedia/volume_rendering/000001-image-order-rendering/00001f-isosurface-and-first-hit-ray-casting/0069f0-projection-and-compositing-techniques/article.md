# Projection and Compositing Techniques
## Overview
This family extends first-hit ray casting by handling multiple surface intersections or volumetric statistics along a single ray, rather than terminating at the first isosurface crossing [G]. It solves the ambiguity of sparse sampling where traversal order does not match spatial depth order, or where volumetric density averaging is required alongside surface detail [G]. It differs from pure projection methods by preserving exact surface geometry for lighting, and from standard first-hit casting by accumulating statistics or sorting multiple hits [G].

## Shared principles
All methods in this family share the fundamental mechanism of image-order rendering: for each pixel, a ray is defined in world space, intersected with the volume domain, and sampled along its path to detect intersections with isosurfaces or to accumulate volumetric data [G]. The ray is parameterized as $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the origin and $\mathbf{d}$ is the direction [G]. The traversal order is determined by the pixel's position in the image plane [G].

The core detection logic relies on the isosurface condition [G]. For a scalar field $f(\mathbf{p})$, the surface is defined by $f(\mathbf{p}) = \tau$ [G]. In discrete voxel data, this is typically detected by a sign change or threshold crossing between consecutive samples: $f(\mathbf{p}_1) \cdot f(\mathbf{p}_2) < 0$ relative to $\tau$, or $f(\mathbf{p}) \ge \tau$ [G]. Upon detection, the intersection position is often refined (e.g., via linear interpolation or binary search) to reduce discretization artifacts [G]. The surface normal is computed from the gradient $\nabla f$ at the hit point, usually via finite differences or tri-cubic filtering, to enable Phong-like shading [G]. The final color is computed using local lighting models (ambient, diffuse, specular) and potentially ambient occlusion or shadows, with no contribution from voxels behind the surface [G].

## Subtopics

### [Average Intensity Projection with IsoSurface Detection](1337-average-intensity-projection-with-isosurface-detection.md)
A technique that computes the mean density of all valid voxels along a ray while detecting and incorporating exact isosurface crossings for surface detail. It combines volumetric density averaging with precise boundary detection, differing from pure projection methods by preserving exact surface geometry for lighting and from first-hit casting by accumulating statistics across the entire ray. Choose this when both volumetric density statistics and sharp surface boundaries are required.

### [Exact Projection First Contact](1897-exact-projection-first-contact.md)
Terminates ray marching at the first voxel whose value exceeds a specified density threshold, rendering only the visible surface intersection. Unlike standard volume rendering which composites all samples along the ray, this method isolates specific anatomical or material structures by discarding all data behind the first hit. It distinguishes itself from siblings like [Average Intensity Projection with IsoSurface Detection](1337-average-intensity-projection-with-isosurface-detection.md) by providing a hard occlusion boundary rather than an intensity-weighted average, and from [Isosurface Depth Sorting and Compositing](18568-isosurface-depth-sorting-and-compositing.md) by avoiding the computational overhead of sorting multiple surfaces. Choose this for hard-surface isolation where occlusion is strict.

### [Isosurface Depth Sorting and Compositing](18568-isosurface-depth-sorting-and-compositing.md)
Ensures correct visual representation in volume rendering by detecting multiple isosurfaces along a ray, sorting them by depth, and compositing them in that specific order rather than the order of detection. It solves the occlusion ambiguity inherent in sparse sampling where the traversal order of samples does not match the spatial depth order of the resulting surfaces. Choose this when multiple distinct isosurfaces intersect a single ray and correct occlusion is critical.

## Background
Originating from the need to handle complex volumetric data where single-surface assumptions fail, these techniques evolved to support multi-layered structures and statistical visualization [G]. They are used in medical imaging for multi-tissue visualization and in scientific visualization for radiation dose or composite material analysis [G].

## Sources
Not given in the sources.
