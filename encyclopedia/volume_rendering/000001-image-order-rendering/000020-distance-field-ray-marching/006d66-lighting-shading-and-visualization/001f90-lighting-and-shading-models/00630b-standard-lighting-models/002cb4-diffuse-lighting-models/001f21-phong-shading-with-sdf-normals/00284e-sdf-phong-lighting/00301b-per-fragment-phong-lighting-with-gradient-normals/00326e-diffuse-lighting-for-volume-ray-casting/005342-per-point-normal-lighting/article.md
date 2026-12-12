# Per-Point Normal Lighting

Also called: Gradient Normal Lighting, Normal-vector-based lighting model

## Overview
Per-Point Normal Lighting is a volume rendering technique that calculates the surface normal vector at each individual resampling point and substitutes it directly into the lighting model [S1]. This approach solves the problem of visual flatness and loss of microstructural detail inherent in methods that interpolate lighting results without computing per-sample normals [S1]. By computing normals at the sampling points, the method accurately represents diffuse and specular reflections, preserving the three-dimensional sense and concavity/convexity of the data field [S1].

## How it works
Inputs and outputs: Not given in the sources.
Data structures: Not given in the sources.
Steps:
1. Calculate the normal vector for each resampling point [S1].
2. Substitute the normal vector into the lighting model [S1].
3. Render with a slightly fuzzy contour line to avoid jaggedness [S1].
Formulas: The specific lighting model equations are not given in the sources [S1].
Parameters: Not given in the sources.
Edge cases and pitfalls: Without the fuzzy contour step, discrete sampling can cause jagged edges [S1]. If normals are not calculated per point but interpolated, surfaces appear flat and lose concavity/convexity [S1].

## Subtopics

### Mesh Lighting
A shading technique for mesh displays that varies brightness based on the angle between the surface normal and the line of sight, making the inside of the volume dimmer than the outside [S2]. Brightness is maximal when the outward-facing normal is parallel to the line of sight and pointing at the user [S2]. The definition of "outward" depends on the `flipNormals` setting and the threshold sign: if `flipNormals` is true, the side toward larger values is outside for negative thresholds, and the side toward smaller values is outside for positive thresholds [S2].

## Operating characteristics
The method maintains high rendering accuracy for microstructures and preserves the three-dimensional sense better than methods that interpolate lighting results [S1]. It avoids the loss of concavity/convexity and the "flat surface" appearance associated with current interpolation methods [S1]. The rendering retains a slightly fuzzy contour line to avoid possible jaggedness and distortion [S1].

## Background
The method was introduced to address the limitations of existing volume rendering techniques that interpolate lighting model results, which fail to accurately represent diffuse and specular reflections at sampling points [S1]. It was evaluated on explosion field features, including projectile penetration into reinforced concrete and aerial explosions, demonstrating superior preservation of microstructural details [S1].

## Sources
[S1] A volume rendering visualization method oriented to explosion field features, https://doi.org/10.1063/5.0226283, fetched 2026-10-26
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
