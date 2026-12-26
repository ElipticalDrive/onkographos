# Anisotropic Line/Streamtube Shading

Also called: Anisotropic shading for lines and streamtubes

## Overview
Anisotropic Line/Streamtube Shading illuminates one-dimensional fiber representations to provide depth cues and shape perception that unshaded lines lack, while avoiding the polygonal overhead of explicit tube geometry [S1, unofficial][S2]. Builds on [Illumination and Tone Shading Models](3857-illumination-and-tone-shading-models.md), the method encompasses two approaches: applying an anisotropic parameter (sheen) to illuminate lines and streamtubes for better shape and coherent structure cues [S1, unofficial], and using a Phong illumination model on streamlines to replace missing surface normals with orthogonal planes for finer 3D details [S2].

## How it works
**Inputs:** Fiber geometry defined as a sequence of points for the streamline or line segment [G]. Illumination requires view direction and light direction [S2]. Base color can be a plain gray, interpolated from local fiber direction, or derived from transfer functions [S1, unofficial][S2].

**Data Structures:** The streamline is represented as a polyline or parametric curve [G]. Hardware implementations precompute a texture encoding illumination results for varying view points, light directions, and streamline tangents [S2]. PBR engines apply an anisotropic sheen parameter directly to the line geometry [S1, unofficial].

**Steps:**
1. **Tangent Estimation:** Compute the local tangent vector of the streamline at each fragment [S2].
2. **Normal Approximation:** Replace the missing unique surface normal with a plane of possible normals orthogonal to the streamline tangent [S2].
3. **Illumination Calculation:** Apply a Phong illumination model using the orthogonal normal plane to generate shading [S2], or apply an anisotropic sheen parameter in a PBR engine to provide depth cues without changing opacity [S1, unofficial]. Hardware variants sample the precomputed illumination texture [S2].
4. **Color Composition:** Combine the base color with the computed illumination and ambient terms [G].

**Formulas:** Exact mathematical formulas for the anisotropic BRDF or Phong model are not provided in the sources [S1, unofficial][S2]. The Phong variant computes illumination by evaluating the orthogonal normal plane against the view and light directions [S2]. The anisotropic variant uses a sheen parameter to retain depth information without altering opacity, alongside a sheen tint that controls the color of the specular reflections [S1, unofficial].

**Parameters:** The anisotropic approach specifies a sheen parameter and a sheen tint for specular reflections [S1, unofficial]. Specific numerical values for roughness or sharpness are not given in the sources.

**Edge Cases:** At endpoints or singularities, the tangent may be undefined, requiring interpolation or a fallback normal [G]. When fibers are densely packed, explicit streamtubes cause visual cluttering and aliasing, but illuminated streamlines avoid this by preserving overlay depth cues [S2]. Laymen may misinterpret explicit streamtubes as actual nerves, a risk reduced by using illuminated streamlines [S2].

## Subtopics

### Phong Illuminated Streamlines
This technique illuminates streamlines using a Phong illumination model to provide depth cues missing in simple streamlines [S2]. It replaces missing surface normals with planes of possible normals orthogonal to the streamline [S2]. The method is implemented efficiently in hardware by precomputing a texture that encodes illumination for different view points, light directions, and streamline tangents [S2]. It provides finer 3D details and better depth cues than simple non-illuminated streamlines, which perform poorly when examining complex fiber tract arrangements closely [S2].

## Operating characteristics
*   **Performance:** Rendering is significantly faster than creating high-quality polygonal tubes, which require many polygons to avoid aliasing and visual clutter [S1, unofficial][S2]. Hardware acceleration is achieved via precomputed textures or efficient shader calculations [S2].
*   **Visual Quality:** The method provides better shape and depth cues than unshaded lines [S1, unofficial]. It avoids the visual cluttering and aliasing issues associated with dense explicit streamtubes [S2].
*   **Limitations:** Simple non-illuminated streamlines perform poorly when examining complex fiber tract arrangements closely, but the illuminated variant resolves this by providing finer 3D details [S2]. Laymen may misinterpret explicit streamtubes as actual nerves, though illuminated streamlines mitigate this misinterpretation [S2].

## Background
The method originated in the context of medical imaging visualization, particularly for fiber tractography such as diffusion tensor imaging (DTI) [S1, unofficial][S2]. It draws inspiration from human hair rendering techniques, which similarly handle many polyline-like objects with specific shapes and coherencies [S1, unofficial]. The technique is implemented in tools like Horizon to compare plain gray coloring, anisotropic lighting, and interpolated colors [S1, unofficial]. Earlier foundational work by Stalling et al. (1997) and Mallo et al. (2005) explored illuminated lines for visualizing fiber bundles [S1, unofficial].

## Sources
[S1] Horizon, closing the gap between cinematic visualization and medical imaging, https://doi.org/10.1101/2023.07.11.23292519, fetched 2026-10-26 (unofficial)
[S2] PDF DTI Volume Rendering Techniques for Visualising the Brain Anatomy, https://www.cs.auckland.ac.nz/~burkhard/Publications/CARS05_WuenscheLindenHolmberg.pdf, fetched 2026-10-29
