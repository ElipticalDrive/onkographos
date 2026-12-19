# Hatching and Stroke-based Rendering

Also called: Volume Illustration (Hatching), Pen-and-Ink Volume Rendering, Engraving-style Volume Rendering

## Overview
Hatching and Stroke-based Rendering is a family of non-photorealistic volume rendering techniques that convey 3D shape, spatial relationships, and surface characteristics using line primitives (hatches, strokes) rather than photorealistic shading or stippling [S4]. It solves the problem of interpreting continuous volumetric data, which lacks well-defined polygonal surfaces, by mapping data attributes (such as curvature, lighting, and depth) to stroke direction, density, and thickness [G]. It is distinguished from sibling methods like [Stipple Volume Rendering](6321-stipple-volume-rendering.md) by its use of continuous line geometry rather than discrete point distributions, and from [Example-Based Volume Illustration](6614-example-based-volume-illustration.md) by its procedural generation of strokes based on geometric fields rather than texture synthesis [G].

## Shared principles
The family shares the core mechanism of mapping volumetric or surface-derived scalar/vector fields to the geometric parameters of line primitives [G].

1.  **Stroke Representation**: Strokes are represented as line-strip primitives or polylines in object space, or as textured quads/patches in image space [S2, unofficial][S4]. Each stroke is defined by a center position, orientation, length, and width [G].
2.  **Data Mapping**:
    *   **Orientation**: Determined by principal curvature directions, surface normals, or user-defined direction fields. Curvature-based orientation is the most common method for indicating surface shape [S4].
    *   **Density/Weight**: Controlled by lighting conditions (dot product of normal and light direction), depth, or opacity thresholds [S4]. Denser or thicker lines indicate darker or more prominent features [G].
    *   **Length/Extent**: Determined by surface continuity, curvature robustness, or user-defined limits [G].
3.  **Rendering Pipeline**: Typically involves a two-phase approach:
    *   **Generation**: Computing stroke parameters (position, direction, length) from volume data, often via ray-marching, surface extraction, or direct volume sampling [G].
    *   **Rasterization**: Rendering the generated strokes as line primitives, textured quads, or SVG paths, often combined with a base volume rendering pass for context [G].
4.  **Visual Style**: Aims to mimic traditional artistic techniques such as engraving, etching, pen-and-ink, or hatching, providing an illustrative aesthetic that emphasizes structure over photorealism [S2, unofficial][S4].

## Subtopics

### [Interactive Volume Illustration (Hatching)](5272-interactive-volume-illustration-hatching.md)
An object-space technique for illustrating volumetric data by simulating free-hand line art using hardware-assisted volume and line rendering. It computes silhouettes and curvature directions per-fragment for volumetric data using normal maps and view vectors, differing from surface-based NPR methods that extract edges from polygonal meshes. It differs from [Texture and Stamp-Based Rendering](22463-texture-and-stamp-based-rendering.md) by explicitly generating line primitives aligned with principal curvature directions rather than stamping textures.
*   **When to choose**: When real-time or interactive performance is required for volumetric data, and the goal is to convey 3D shape through curvature-aligned hatching.
*   **Link**: [Interactive Volume Illustration (Hatching)](5272-interactive-volume-illustration-hatching.md)

#### Algorithm
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_hatches(volume_data, seed_points, view_vector, light_direction, fixed_direction, smoothing_weight, epsilon):
    strokes = []
    # Sources do not specify the exact seed selection algorithm [G]
    # Curvature estimation: reconstruct partial derivatives using fast cubic B-spline filtering [S1]
    # Compute kappa1, kappa2, shape index s, and reliability rho at each point [S1]
    curvature_field = estimate_curvature(volume_data, epsilon)
    
    for seed in seed_points:
        current_pos = seed
        hatch_vertices = [current_pos]
        
        # Trace along smoothed curvature direction
        for segment in range(num_segments):
            k1, rho = get_curvature_at(current_pos, curvature_field)
            # Smooth direction using neighbors on GPU [S1]
            smoothed_dir = get_smoothed_direction(current_pos, k1, rho, fixed_direction, smoothing_weight, curvature_field)
            # Project to tangent plane and step
            normal = get_normal_at(current_pos, volume_data)
            tangent_dir = project_to_tangent_plane(smoothed_dir, normal)
            next_pos = current_pos + tangent_dir * step_size
            hatch_vertices.append(next_pos)
            current_pos = next_pos
        strokes.append(LineStrip(hatch_vertices))
        
        # Cross-hatch generation
        normal = get_normal_at(seed, volume_data)
        dot_product = dot(normal, light_direction)
        if dot_product < threshold_angle:
            k_min = get_minimal_curvature_direction(seed, curvature_field)
            cross_hatch_vertices = [seed]
            for segment in range(shorter_num_segments):
                next_pos = cross_hatch_vertices[-1] + k_min * step_size
                cross_hatch_vertices.append(next_pos)
            strokes.append(LineStrip(cross_hatch_vertices))
    return strokes

def render_hatches_and_volume(strokes, volume_data, view_vector, light_direction):
    # Pass 1: Render Hatching
    enable_depth_test()
    clear_depth_buffer()
    for stroke in strokes:
        # Anisotropic shading for lines [S2, unofficial]
        is_front_facing = dot(stroke.normal, view_vector) > 0
        color = compute_anisotropic_line_color(stroke, light_direction, is_front_facing)
        draw_line_strip(stroke.vertices, color)
        
    # Opaque iso-surface handling: write white to frame buffer to mask hatches behind volume [S2, unofficial]
    write_white_to_framebuffer()
    
    # Pass 2: Render Volume
    # Render transparent volume structures back-to-front [S2, unofficial]
    render_volume_dvr(volume_data, view_vector, light_direction)
```

### [Texture and Stamp-Based Rendering](22463-texture-and-stamp-based-rendering.md)
Uses pre-computed or procedural stroke textures (stamp textures) that are mapped onto the volume or extracted surfaces. Strokes are placed based on tone matching or difference images, often using multi-texturing hardware for real-time performance.
*   **When to choose**: When a specific artistic style (e.g., pen-and-ink, mezzotint) is desired and can be approximated by texture tiling, or when hardware acceleration for texture mapping is preferred over geometric line generation.
*   **Link**: [Texture and Stamp-Based Rendering](22463-texture-and-stamp-based-rendering.md)

### Curved Strokes
A method to render strokes as Bézier curves with control points positioned based on data attribute orientations [S1].
*   **Definition**: Strokes are rendered as cubic Bézier curves with four control points A, B, C, and D [S1].
*   **Step**: Query data attribute values at three sample points $s_0, s_1, s_2$. Compute associated orientations $\theta_0, \theta_1, \theta_2$ to position the control points [S1]. Place control points so that segment BC has orientation $\theta_0$, AB has orientation $\theta_1$, and CD has orientation $\theta_2$ [S1]. If $\max(d_1, d_2)$ is large, draw the stroke as a curve; otherwise, draw as linear segments [S1].
*   **When to choose**: When data attribute orientations vary significantly, requiring smooth Bézier curves instead of linear segments [S1].

### Variegation
A technique to simulate paint variation by drawing strokes as three quadrilaterals with varying colors and widths [S1].
*   **Definition**: Simulates the effect of residual paint on a brush by varying the color and width of the stroke flanks [S1].
*   **Step**: Sample center color $C=(R,G,B)$ and length $l$, width $w$. Vary $C$ to $C_1, C_2$ in a small interval. Vary $w$ to $w_1, w_2$ such that $0 \le w_1, w_2 < w/8$ [S1]. Draw $q$ centered on the sample with length $l$, width $w-(w_1+w_2)$, color $C$. Draw $q_1$ next to $q$ with length $l$, width $w_1$, color $C_1$. Draw $q_2$ opposite $q_1$ with length $l$, width $w_2$, color $C_2$ [S1].
*   **When to choose**: When a hand-painted, organic aesthetic is desired, adding color variation and texture to the strokes [S1].

### HatchForge Rendering Pipeline
A raymarching renderer that produces SVG files with hatching lines, where strokes follow surface tangent directions and density is controlled by lighting to produce an engraving or etching aesthetic [S2, unofficial].
*   **Definition**: A pipeline that raymarches SDF scenes and outputs SVGs with hatching lines inspired by engraving aesthetics [S2, unofficial].
*   **Step**: Pass 1: A Rust backend raymarches the SDF scene per-pixel using rayon parallelism, producing hit, brightness, and hatch angle buffers [S2, unofficial]. Pass 2: A flow field line tracer connects polylines through the 2D angle field, enforcing minimum spacing that varies with brightness to create light and shadow [S2, unofficial]. Pass 3: The polylines are written out as SVG [S2, unofficial].
*   **Parameter**: RenderConfig parameters: width (int), height (int), buf_scale (int, default 18), light_dir (tuple of 3 floats), shadows (bool, default True) [S2, unofficial]. TraceConfig parameters: step_size (float), min_space (float), max_space (float) [S2, unofficial]. stroke_width (float) defines the width of output strokes [S2, unofficial].
*   **Layout**: Scene definition uses a tree of SDF nodes (spheres, boxes, tori, boolean operations, transforms) evaluated natively in Rust via PyO3 [S2, unofficial].
*   **Comparison**: Native Rust evaluation via PyO3 provides roughly 150x speedup over pure Python execution of the scene graph [S2, unofficial].
*   **When to choose**: When high-quality, scalable vector output (SVG) is required for engraving-style illustrations of SDF-based scenes, and offline rendering is acceptable [S2, unofficial].

### Halftones and Hatching for Stream Surfaces
A technique to help distinguish faces of wound stream surfaces using halftones and hatching, in addition to feature/boundary lines and cut-aways [S3, unofficial].
*   **Definition**: Uses halftones and hatching to distinguish the sides of wound stream surfaces in time-varying data visualization [S3, unofficial].
*   **Step**: 1. Render stream surfaces. 2. Apply halftones and hatching to distinguish faces of wound surfaces [S3, unofficial].
*   **When to choose**: When visualizing complex, winding stream surfaces in time-varying data, and clarity of surface orientation is critical [S3, unofficial].

### Ray-Traced Parallel Hatching
A method by Leister using uniformly-spaced parallel hatching lines and ray-tracing to render copper plate style images with varying line thickness [S4].
*   **Definition**: Uses uniformly-spaced parallel hatching lines and ray-tracing to render copper plate style images [S4].
*   **Step**: Use uniformly-spaced parallel hatching lines. Render using ray-tracing. Render copper plate style images. Use lines of varying thickness. Produce hatched images exhibiting effects including refraction, reflection and shadows [S4].
*   **When to choose**: When photorealistic lighting effects (refraction, reflection, shadows) are desired in conjunction with a traditional hatching aesthetic [S4].

### Interactive Direction Field Pen-and-Ink
A method by Salisbury et al. using stroke textures and half-toning to interactively generate pen-and-ink illustrations [S4].
*   **Definition**: Uses interactive direction fields based on normal maps and example stroke textures to create pen-and-ink illustrations [S4].
*   **Step**: Define a stroke texture as an arrangement of multiple strokes in a particular pattern. Use a half-toning approach. Use a reference image to select a stroke texture with a matching tone. Use interactive direction fields based on normal maps and example stroke textures. Use the notion of a difference image to place strokes in a final render. Create a blurred copy of the original image. Subtract the blurred copy from the original each time strokes are placed. Ensure correct tone through the subtraction [S4].
*   **When to choose**: When interactive, real-time pen-and-ink illustration of surfaces is required, with user control over stroke placement and tone [S4].

### Dither Screen Patch Hatching
A method by Ostromoukhov using patches constructed from multiple layers of dither screens to produce hatching patterns, warped in image space [S4].
*   **Definition**: Constructs patches from multiple layers of dither screens to produce a variety of hatching patterns including mezzotint and various etching styles [S4].
*   **Step**: Construct patches from multiple layers of dither screens. Produce a variety of hatching patterns including mezzotint and various etching styles. Use user interaction to warp patches in image space. Recreate facial engravings [S4].
*   **When to choose**: When complex, multi-layered hatching patterns (e.g., mezzotint) are desired, and user interaction for warping is needed [S4].

### Treavett and Chen Pen-and-Ink Rendering
A two-phase pen-and-ink rendering procedure for volume datasets [S4].
*   **Definition**: A two-phase procedure for generating hatched illustrations from volume data [S4].
*   **Step**: Phase 1: Extract image buffers including shade, depth, and curvature, along with underlying sample points. Phase 2: Filter the extracted buffers and sample points to achieve hatched illustrations [S4].
*   **When to choose**: When a simplified, two-phase pipeline is preferred for generating pen-and-ink style illustrations from volume data [S4].

### Interior Hatching
A method that uses interior data for hatching stroke contributions, specifically for medical datasets and muscle fibres [S4].
*   **Definition**: Generates surface hatching strokes and renders visible interior voxels at a particular depth below the surface with strokes [S4].
*   **Step**: Generate surface hatching strokes by fitting a smooth isosurface patch. Orient strokes according to principal curvature directions. Render visible interior voxels at a particular depth below the surface with strokes [S4].
*   **Parameter**: Depth: Controls the appearance of internal details by varying how far below the surface interior voxels are rendered [S4].
*   **When to choose**: When internal structures (e.g., muscle fibers) need to be visualized alongside surface hatching in medical or scientific datasets [S4].

## Background
The integration of non-photorealistic rendering (NPR) with volume rendering, termed "volume illustration," was introduced by Ebert and Rheingans in 2000 [S4]. Early work by Salisbury et al. introduced stroke textures and half-toning for interactive pen-and-ink illustration, while Leister demonstrated ray-traced parallel hatching for copper plate styles [S4]. The use of principal curvature for stroke orientation, citing psychological and geometric invariance, became a standard approach [S4]. Treavett and Chen developed a two-phase pen-and-ink procedure for volume datasets, and Dong et al. introduced interior hatching for medical data [S4]. More recently, HatchForge [S2, unofficial] has provided a modern, Rust-based pipeline for SVG output of hatched SDF scenes.

## Sources
[S1] Engaging viewers through nonphotorealistic visualizations, https://doi.org/10.1145/1274871.1274886, fetched 2026-10-28
[S2] HatchForge - Hugo Cisneros, https://hugocisneros.com/projects/svg_sdf_renderer/, fetched 2026-10-30 (unofficial)
[S3] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)
[S4] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
