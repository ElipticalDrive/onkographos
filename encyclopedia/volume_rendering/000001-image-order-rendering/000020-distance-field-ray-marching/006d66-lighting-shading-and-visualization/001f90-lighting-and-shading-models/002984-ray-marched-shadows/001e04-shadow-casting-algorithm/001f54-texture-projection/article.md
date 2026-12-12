# Texture Projection

Also called: Texture Projection for Volumetric Objects

## Overview
Texture projection is a texturing method that projects textures through space onto volumetrically defined objects by extending the shadow-casting algorithm, thereby avoiding the difficulty of knowing where defining surfaces lie [S1, unofficial][S2, unofficial]. It solves the problem of wrapping textures around volumetric objects, which is hard because it requires explicit knowledge of the object's boundary surfaces [S1, unofficial][S2, unofficial]. Unlike methods that require explicit surface extraction, this approach treats the volume as a medium through which texture information is cast, similar to how light casts shadows [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A volumetric dataset, a 2D texture map, and a projection direction or source configuration [S1, unofficial][S2, unofficial].
*   **Outputs:** A rendered image where the volumetric data is textured according to the projection [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Volumetric Dataset:** A 3D grid of scalar or vector values representing density, opacity, or color [G].
*   **Texture Map:** A 2D array of color values [G].
*   **Projection Geometry:** Defined by a direction vector or a set of light sources, analogous to the light sources in shadow casting [S1, unofficial][S2, unofficial].

**Steps:**
1.  **Extend the Shadow-Casting Algorithm:** Adapt the shadow casting algorithm used for geometric objects to operate within the volumetric domain [S1, unofficial][S2, unofficial].
2.  **Project Textures Through Space:** Cast the 2D texture map through the 3D volume along the defined projection direction(s) [S1, unofficial][S2, unofficial].
3.  **Map Textures onto Surfaces:** Map textures onto polygons embedded in volumetric datasets or surfaces encountered by the projection rays [S2, unofficial].

**Formulas:**
Not given in the sources. The method is described as a straightforward extension of shadow casting [S1, unofficial][S2, unofficial], but no specific ray-texture intersection or compositing formulas are provided.

**Parameters:**
*   **Projection Direction:** The direction from which the texture is projected [S1, unofficial][S2, unofficial].
*   **Texture Resolution:** The resolution of the 2D texture map [G].

**Edge Cases and Pitfalls:**
*   **Spectral Mismatch:** Geometric, volumetric, and texture data exhibit different spectra, requiring care when mixing them [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_projection(volume, texture_map, projection_origin, projection_direction, texture_plane_normal, texture_plane_point, basis_u, basis_v, texture_scale):
    # Initialize output volume with volume data
    textured_volume = [row[:] for row in volume]

    for x in range(len(volume)):
        for y in range(len(volume[0])):
            for z in range(len(volume[0][0])):
                # Convert voxel index to world position
                pos = [
                    projection_origin[0] + x * volume.spacing[0],
                    projection_origin[1] + y * volume.spacing[1],
                    projection_origin[2] + z * volume.spacing[2]
                ]

                # Project position onto texture plane
                t = dot(pos, texture_plane_normal) - dot(texture_plane_point, texture_plane_normal)
                u = [pos[i] - texture_plane_point[i] - t * texture_plane_normal[i] for i in range(3)]
                u_coord = dot(u, basis_u) / texture_scale
                v_coord = dot(u, basis_v) / texture_scale

                # Sample texture with clamping at boundaries
                u_idx = max(0, min(int(u_coord), texture_map.width - 1))
                v_idx = max(0, min(int(v_coord), texture_map.height - 1))
                tex_color = texture_map[u_idx, v_idx]

                # Blend texture color with volume color
                textured_volume[x][y][z] = blend(volume[x][y][z], tex_color)

    return textured_volume

def dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

def blend(vol_val, tex_color):
    # Standard alpha compositing or direct replacement; exact method depends on implementation [G]
    return tex_color
```

## Subtopics

### [Triplanar Texture Projection](2303-triplanar-texture-projection.md)
Triplanar texture projection maps 2D textures onto 3D surfaces by sampling along three orthogonal planes (XY, XZ, YZ) and blending the results based on the surface normal. It solves the problem of texture stretching that occurs with simple planar mapping on complex or steep surfaces, such as terrain with large altitude differences. Unlike its sibling [Planar Projection Texture Mapping](3740-planar-projection-texture-mapping.md), which uses a single axis-aligned projection, triplanar mapping blends three projections to maintain consistent texture scale and avoid distortion regardless of surface orientation.

### Wood Texture Projection
Wood texture projection involves computing the single scattering albedo $\alpha$ by numerically inverting the dipole BRDF approximation [Jensen et al. 2001] for each pixel of the diffuse color texture [S3]. The diffuse color and fiber direction textures are then projected into a slab filled with a flake medium, choosing a distribution that simulates scattering from rough fibers ($D = \sin^{20} \theta$) [S3]. This allows the flake medium to reproduce shifting anisotropic reflections and account for multiple scattering, eliminating the need for an ad-hoc diffuse component [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** The method avoids the need for explicit surface extraction, which is difficult for volumetric data [S1, unofficial][S2, unofficial]. It is a straightforward extension of existing shadow-casting algorithms [S1, unofficial][S2, unofficial].
*   **Limitations:** The method requires careful handling of spectral mismatches between geometric, volumetric, and texture data [S1, unofficial][S2, unofficial].
*   **When to Use:** The method is suitable when rendering mixtures of geometric and volumetric data where explicit surface extraction is difficult or undesirable [S1, unofficial][S2, unofficial].

## Background
Texture projection for volumetric objects was introduced by Marc Levoy in the late 1980s as part of his work on hybrid ray tracing for medical visualization [S1, unofficial][S2, unofficial]. The method was described in technical reports from 1988 and presented in papers on rendering mixtures of geometric and volumetric data [S1, unofficial][S2, unofficial]. It builds on earlier work in texture mapping by Heckbert [1986] and Feibush, Levoy, and Cook [1980] [S1, unofficial][S2, unofficial]. The technique has been applied to interactive visualization of 3D medical data, allowing for the addition of polygonally defined objects with textures onto volumetric datasets [S1, unofficial].

## Sources
[S1] DTIC ADA208091: Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA208085: Rendering Mixtures of Geometric and Volumetric Data, https://archive.org/details/DTIC_ADA208085, fetched 2026-10-26 (unofficial)
[S3] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
