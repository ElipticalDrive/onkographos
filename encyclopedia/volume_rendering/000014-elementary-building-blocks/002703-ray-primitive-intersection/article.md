# Ray-primitive intersection
## Overview
Ray-primitive intersection determines the geometric relationship between a parametric ray and scene primitives, returning intersection parameters (distance $t$, barycentric coordinates, normals) or boolean hit status [S2, unofficial]. It solves the problem of determining the optical path length or surface interaction point in volume rendering and ray tracing [G]. It is distinguished from [Intersection using Rasterization](8072-intersection-using-rasterization.md) by performing explicit analytic or numerical geometric tests rather than leveraging GPU rasterization hardware, and from [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) by typically relying on closed-form algebraic solutions for analytic primitives rather than iterative root-finding for implicit fields [G].

## Shared principles
Builds on [Elementary building blocks](768-elementary-building-blocks.md) [G]. The shared principles of this family are the geometric definition of rays and the parallel execution model [G].

## Subtopics

### [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md)
Uses numerical root-finding or hierarchical traversal to solve $f(\mathbf{o} + t\mathbf{d}) = 0$. Choose for complex organic shapes or SDF-based rendering.

### [LinPrim Gradient Computation](3038-linprim-gradient-computation.md)
Computes gradients of intersection depths w.r.t. ray-space triangle corners for differentiable rendering. Choose for differentiable linear primitive optimization.

### [Ray ID Caching](3110-ray-id-caching.md)
Prevents redundant intersection tests for rays spanning multiple voxels by caching ray IDs per object. Choose for grid traversal with overlapping objects.

### [Ray Occlusion Test](5670-ray-occlusion-test.md)
Fast binary visibility check for 8 rays simultaneously. Choose for shadow rays or early-out visibility tests.

### [Point-Plane Reflection](5920-point-plane-reflection.md)
Computes mirror image of a point across a plane. Choose for specular reflection calculations or spatial symmetry.

### [Ray Cursor](7019-ray-cursor.md)
3D selection technique emitting a ray from user input. Choose for VR/AR interaction or manual object selection.

### [Ray-Splat/Gaussian Intersection](7916-ray-splat-gaussian-intersection.md)
Computes precise intersection with 3D Gaussian splats. Choose for high-fidelity Gaussian Splatting rendering.

### [Intersection using Rasterization](8072-intersection-using-rasterization.md)
Uses GPU rasterization to find ray entry/exit points. Choose for efficient volume boundary intersection without explicit geometric tests.

### [Ray-Volume and Bounding Box Intersection](10057-ray-volume-and-bounding-box-intersection.md)
Analytic slab tests for AABBs. Choose for efficient culling and acceleration structure traversal.

### [Ray-Point Distance Test](11003-ray-point-distance-test.md)
Tests if a ray passes within a radius of discrete points. Choose for proximity highlighting or selection of sparse points.

### [Ray-Primitive Intersection (Analytic/Geometric)](12732-ray-primitive-intersection-analytic-geometric.md)
Closed-form solutions for spheres, boxes, etc. Choose for exact intersection with simple analytic primitives.

### [Topological/Inside Tests](15868-topological-inside-tests.md)
Boolean inside/outside tests for static points. Choose for preprocessing, sculpting, or boolean operations.

### [Ray-Mesh Intersection Sampling with Priority Material Assignment](21200-ray-mesh-intersection-sampling-with-priority-material-assign.md)
Assigns materials to ray segments based on mesh priority. Choose for multi-material volume rendering with smooth boundaries.

### Medium Stack Update
Updates the ray's medium stack when crossing a surface, pushing a new medium if entering and popping if exiting [S4, unofficial]. It checks transmission using $(wo \cdot n < 0) \neq (wi \cdot n < 0)$ and entry using $wi \cdot n < 0$ [S4, unofficial].

### Surface Interaction Construction
Constructs a `SurfaceInteraction3f` structure from a ray and intersection time, computing normal, frame, and other interaction properties without SDF autodiff support [S5, unofficial]. It sets `si.t = t`, `si.p = ray(t)`, `si.sh_frame.n = normalize(gradient(si.p))`, `si.n = si.sh_frame.n`, `si.wi = to_local(-ray.d)`, `si.wavelengths = ray.wavelengths`, `si.dp_du = sh_frame.s`, `si.dp_dv = sh_frame.t` [S5, unofficial].

### API-Dependent Intersection Method Selection
No single intersection method is globally superior; optimal choice depends on the target parallel API [S6]. Ray/box intersection test yields better performance with compute shader and OpenCL implementations, while raster intersection test yields better performance with CUDA implementations [S6]. Best overall results are achieved by combining compute shader with ray/box intersection test [S6].

### Primitive Object Filter
Sets basic primitive objects such as spheres or cubes [S7]. Positions, rotation, and scale can be handled via transformations [S7].

### Positive T Check
Checks if a ray parameter $t$ is positive ($t > -\epsilon$) [S8, unofficial]. Uses a tolerance $\epsilon = 10^{-6}$ for the positive $t$ check [S8, unofficial].

### Weight computation for a cell
Computes the weight $w_i$ of a ray intersecting a voxel cell $i$ for volume rendering, based on the ratio of the ray's intersection volume within the cell to the total cell volume [S9]. It defines a pyramid for a pixel using its four corners and intersects it with the near plane to obtain the intersection area $A_n$ and the distance to the near plane $d_n$ [S9]. It shoots $N$ rays through the pixel. For a given ray, it determines the distance $d_e$ from the camera to the entry point of the ray into cell $i$, and the length $l$ from the entry to the exit point of the ray within the cell [S9]. It assigns an area $A_s$ to the ray at the near plane, calculated as $A_s = A_n / N$ [S9]. It computes the area $A'_s$ of the slice of the pyramid corresponding to the ray at the entry distance $d_e$ using similar triangles: $A'_s / d_n^2 = A_s / d_e^2$, which simplifies to $A'_s = A_s (d_e^2 / d_n^2)$ [S9]. It estimates the volume $V$ of the ray/cell intersection as the product of the ray length in the cell $l$ and the slice area $A'_s$: $V = l A'_s$ [S9]. It computes the weight $w_i$ of the ray as the ratio of the intersection volume $V$ to the volume of the cell $V_c$: $w_i = V / V_c$ [S9].

### Naive Hittable List Traversal
Iterates through a list of objects to find the closest intersection along a ray, implementing a composite design pattern where a list acts as a single hittable [S10, unofficial]. Time complexity is $O(N)$ where $N$ is the number of objects in the list, as every object is checked sequentially [S10, unofficial].

### Ray Bumping for Pathologic Cases
A fallback algorithm triggered when a ray intersects exactly one cell, treating it as a nearly parallel ray/surface case to prevent path length shortages [S11, unofficial]. It detects if a ray tallies exactly one intersection with a cell, then triggers the ray 'bumping' algorithm which slightly shifts both ray endpoints [S11, unofficial]. It shifts endpoints in up to 8 different directions, continuing until at least two intersections are tallied or all eight directions are exhausted without achieving two or more intersections [S11, unofficial].

## Background
Ray-primitive intersection is a foundational technique in computer graphics, originating with the development of ray tracing in the 1960s and 1970s [G]. The classification of ray-object intersections into five classes based on intersection type, data type, and early termination capability was formalized in volumetric ray tracing research [S3, unofficial]. Analytic geometric intersections for primitives like spheres and triangles have been standard since the early days of ray tracing [G]. Performance comparisons show that raster intersection tests yield better performance with CUDA implementations, while ray/box tests are better for compute shader and OpenCL [S6].

## Sources
[S1] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S2] whu-lyh/flod, https://github.com/whu-lyh/flod, fetched 2026-10-27 (unofficial)
[S3] Volumetric Ray Tracing, https://www.cs.drexel.edu/~david/Classes/Papers/p11-sobierajski.pdf, fetched 2026-10-28 (unofficial)
[S4] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S5] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S6] (PDF) A Comparison between GPU-based Volume Ray Casting ..., https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S7] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29
[S8] cvg/NoPoSplat, https://github.com/cvg/NoPoSplat, fetched 2026-10-27 (unofficial)
[S9] Volumetric reconstruction and interactive rendering of trees from photographs, https://doi.org/10.1145/1015706.1015785, fetched 2026-10-26
[S10] OWMarko/CPP_RayTracer_to_Medical_Application, https://github.com/OWMarko/CPP_RayTracer_to_Medical_Application, fetched 2026-10-26 (unofficial)
[S11] Ray tracing through a hexahedral mesh in HADES, https://digital.library.unt.edu/ark:/67531/metadc1413331/?q=segment tracing, fetched 2026-10-29 (unofficial)
