# Shading and Material Representation


## Overview
This family defines how the color and appearance of an isosurface intersection point $\mathbf{p}$ are computed after the ray-casting phase has determined the hit location [G]. It solves the problem of translating geometric intersection data into photorealistic or stylized pixel colors by applying lighting models, material properties, and visual enhancements [G]. It sets itself apart from direct volume rendering by operating on a reconstructed 2.5D surface geometry rather than integrating opacity along the ray, and from object-space mesh rendering by deriving normals and attributes from the underlying scalar field or ray-cast intersection data rather than pre-defined triangle buffers [G]. It differs from [Algebraic Surface Raycasting](1601-algebraic-surface-raycasting.md) and [Direct Surface Rendering with Intersection Buffer](2211-direct-surface-rendering-with-intersection-buffer.md) by focusing on post-intersection shading rather than intersection detection.

## Shared principles
All methods in this family operate on the intersection point $\mathbf{p}$ found by the parent method [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G]. The core mechanism involves computing surface normals, evaluating lighting models, and applying material properties to generate the final pixel color [G]. Methods differ in how they compute the normal (finite differences vs. analytic derivatives), how they handle material assignment (hierarchy vs. texture lookup), and whether they enhance the base color with neighborhood density information [S1][S2, S3, unofficial][S4].

## Subtopics

### [Deferred Shading for Isosurfaces](867-deferred-shading-for-isosurfaces.md)
A multi-pass image-space technique that decouples surface property computation from lighting evaluation. It computes high-order differential properties (normals, Hessian, principal curvatures) in separate rendering passes using tri-cubic B-spline filtering, then applies lighting in a final pass. It is chosen when complex visual effects based on curvature (e.g., flow advection, non-photorealistic rendering) are required, avoiding the cost of per-ray gradient computation.

### [Shading and Frame Buffer Filling](1808-shading-and-frame-buffer-filling.md)
A fast, single-pass method using simple Lambertian shading with no shadows. It avoids deferred normal computation to prevent prohibitive memory costs, instead computing normals on-the-fly via central differences during the shading phase. It is chosen for real-time performance where high-fidelity differential properties are not needed.

### [Isosurface Color Enhancement](7670-isosurface-color-enhancement.md)
A shading technique that approximates accumulated alpha in a semi-transparent neighborhood behind the surface to reveal internal structures. It uses the scalar changing rate (speed) as a proxy for neighborhood thickness to lookup colors from a pre-computed map. It is chosen when the goal is to visualize density variations behind the isosurface without increasing ray-traversal cost.

### [Material Override Hierarchy](12744-material-override-hierarchy.md)
Defines precedence rules for assigning surface materials to geometry in voxel-based systems. It establishes a strict chain: VoxelTerrain > VoxelBlockyModel > Mesh. It is chosen in engine architectures where material assignment must be resolved dynamically based on the context of the intersected primitive.

### [Raycast Material Retrieval](21543-raycast-material-retrieval.md)
Extracts surface attributes (normal, albedo, emissivity, alpha) at a ray-surface intersection point from explicit triangle geometry and BVH structures. It maps geometric data to the intersection location via barycentric interpolation. It is chosen when rendering explicit meshes via ray tracing rather than scalar fields.

### Opaque Isosurface Rendering with FBM Noise
- **Definition**: Rendering opaque isosurfaces using Fractal Brownian Motion (FBM) fields of various noise functions (Perlin, Cos, Worley, Turbulent) with Signed Distance Function (SDF) operators [S1].
- **Steps**: Use FBM of Perlin noise (2nd order Lipschitz) with improved quadratic bounds and enhancements for basic scenes [S1]. For non-2nd-order-Lipschitz noise (e.g., Perlin with abs, Worley, Turbulent), use only enhancements applicable to linear bounds [S1]. For Hypertextures, use FBM field of Perlin noise with quadratic bounds and varying SDF thresholds, leveraging BVH and Early Stop to avoid manual bounding spheres [S1]. For height fields, use FBM with many octaves (e.g., 1000) in shaders, allowing free animation [S1].
- **Performance**: Speedups observed include ×4.2 (Sponge far scene), ×5.7 (Clouds-like objects), ×10.6 (Animated Hypertextured sphere), ×4.0 (Animated Amplified wall), ×12.2 (Low β 0.4 FBM lacunarity), and ×4.7 (High β FBM lacunarity) [S1].

### Matcap Texturing
- **Definition**: Texturing technique using a material capture image (matcap) based on the view direction and surface normal, referencing Takikawa et al. 2021 [S2, unofficial].
- **Steps**: If the pixel is not collided, set color to white (255, 255, 255) [S2, unofficial]. For collided pixels, create `ray_d_sc` by negating the Z component of the ray direction: `ray_d_sc = (ray_d.x, ray_d.y, -ray_d.z)` [S2, unofficial]. Compute dot product `ray_d_n_dot = nrms.dot(ray_d_sc)` [S2, unofficial]. Compute reflection vector `r = ray_d_sc - nrms * ray_d_n_dot * 2.0` [S2, unofficial]. Compute magnitude `m = 2 * r.norm()` [S2, unofficial]. Compute UV coordinates: `x = r.x / m + 0.5`, `y = r.y / m + 0.5` [S2, unofficial]. Invert UVs: `x = 1 - x`, `y = 1 - y` [S2, unofficial]. Clamp X and Y to [0, 1] [S2, unofficial]. Map to texture coordinates: `x_ = round(x * matcap_img.cols)`, `y_ = round(y * matcap_img.rows)` [S2, unofficial]. Sample the matcap image at `(y_, x_)` and assign RGB values to the output image [S2, unofficial].

### Local Illumination Model
- **Definition**: A simplified illumination model that evaluates only direct illumination from point lights, discarding shadow casting and indirect light [S3, unofficial].
- **Steps**: 1. Replace hemispherical integral with a summation over $n$ point lights [S3, unofficial]. 2. For each light, compute irradiance using inverse-square law $\Phi / (4\pi |x - x_s|^2)$ [S3, unofficial]. 3. Multiply by BRDF $f_r$ and cosine term $\cos \theta_s$ [S3, unofficial]. 4. Sum contributions and add emitted radiance $L_e$ [S3, unofficial].
- **Formula**: $L_0(x, \vec{\omega}) = L_e(x, \vec{\omega}) + \sum_{s=0}^n \frac{\Phi}{4\pi |x - x_s|^2} f_r(\vec{\omega}, \vec{\omega}_s, x) * \cos \theta_s$ where $\Phi$ is light flux, $n$ is number of point lights, $x_s$ is light position, and $\theta_s$ is angle between light direction and surface normal [S3, unofficial].

### Surface-Based Rendering Limitations
- **Parameter**: The method assumes materials are dielectric (non-conducting) and fixes the $F_0$ in the fresnel term of the simplified Disney BRDF to 0.04 [S4].
- **Pitfall**: The method cannot handle complex materials not well modeled by the surface-based rendering model, such as translucent water with strong reflection and refraction [S4]. The method cannot handle transparent glass [S4]. The fixed $F_0$ assumption means the method cannot well model non-dielectric materials like metals [S4].
- **Comparison**: Replacing the pure physically-based BRDF with a learning-based neural BRDF that has learned data prior about materials from training data can help overcome the metal modeling limitation [S4].

## Background
The concept of shading isosurfaces extracted from volume data originated with the development of ray-casting techniques for medical imaging and scientific visualization in the late 1980s and early 1990s [G]. The integration of procedural noise (FBM) with sphere tracing for opaque isosurfaces has seen significant performance optimizations in recent years [S1]. Modern approaches also explore inverse rendering and neural BRDFs to overcome the limitations of traditional surface-based models [S4]. Real-time matcap texturing techniques have been implemented for function-based rendering [S2, unofficial]. Local illumination models simplify the rendering equation to direct point lights for real-time performance [S3, unofficial].

## Sources
[S1] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
[S2] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S3] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
[S4] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
