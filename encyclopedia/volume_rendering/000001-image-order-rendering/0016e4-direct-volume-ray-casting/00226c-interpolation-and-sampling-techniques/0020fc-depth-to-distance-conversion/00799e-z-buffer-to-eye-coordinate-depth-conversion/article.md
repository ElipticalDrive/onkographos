# Z-Buffer to Eye Coordinate Depth Conversion

Also called: Depth decoding, Z-Buuffer interpretation

## Overview
This method converts the normalized depth value stored in a Z-buffer ($Z$) back to the eye-coordinate depth ($z_e$) to allow GigaVoxels to access data based on camera distance [S1, unofficial]. It interprets depth buffers generated from triangle rendering for voxel-based rendering, operating directly on the Z-buffer output rather than NDC points, and provides the initial depth value $z_e$ required by [Depth to Distance Conversion](2428-depth-to-distance-conversion.md) [S1, unofficial].

## How it works
**Inputs:**
- $Z$: Normalized depth value from the Z-buffer [S1, unofficial].
- $n$: Near plane distance [S1, unofficial].
- $f$: Far plane distance [S1, unofficial].
- $v_e$: View direction vector in eye coordinates [S1, unofficial].
- $v_m$: View direction vector in model coordinates [S1, unofficial].

**Outputs:**
- $z_e$: Eye-coordinate depth (distance to the view plane) [S1, unofficial].
- $t_m$: Distance to the camera in model coordinates [S1, unofficial].

**Steps:**
1. Compute normalized device coordinate depth $z_c = 2Z - 1$ [G].
2. Compute projection constants $C = \frac{f+n}{f-n}$ and $D = \frac{2fn}{f-n}$ [S1, unofficial].
3. Solve for eye-coordinate depth $z_e = \frac{D}{z_c - C}$ [S1, unofficial].
4. Compute model-coordinate distance $t_m = z_e \frac{|v_m|}{|v_e|}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def z_buffer_to_eye_depth(Z, n, f):
    C = (f + n) / (f - n)
    D = (2 * f * n) / (f - n)
    z_c = 2 * Z - 1
    if z_c == C:
        raise ValueError("Division by zero: depth at infinity or invalid projection")
    z_e = D / (z_c - C)
    return z_e

def eye_to_model_distance(z_e, v_e, v_m):
    norm_v_e = sqrt(dot(v_e, v_e))
    norm_v_m = sqrt(dot(v_m, v_m))
    if norm_v_e == 0:
        raise ValueError("View vector in eye coordinates has zero length")
    t_m = z_e * (norm_v_m / norm_v_e)
    return t_m
```

**Parameters:**
- $n$: Near plane distance. Typical values depend on scene scale [S1, unofficial].
- $f$: Far plane distance. Typical values depend on scene scale [S1, unofficial].
- $v_e$: View direction in eye coordinates [S1, unofficial].
- $v_m$: View direction in model coordinates [S1, unofficial].

**Edge Cases:**
- $z_c = C$: Corresponds to $z_e \to \infty$ (far plane). Division by zero must be handled [S1, unofficial].
- Degenerate view vectors: If $|v_e| = 0$, the conversion is undefined [G].

## Subtopics

### Eye to Model Distance Conversion
Calculates the distance to the camera in model coordinates ($t_m$) from the eye-coordinate depth ($z_e$), which GigaVoxels requires for rendering decisions [S1, unofficial]. It bridges the coordinate systems from eye to model, ensuring the ray direction is normalized for GigaVoxels access [S1, unofficial]. Choose this when integrating triangle-rendered depth buffers with GigaVoxels voxel access [S1, unofficial]. Parameters: $v_e$ (View direction vector in eye coordinates), $v_m$ (View direction vector in model coordinates) [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per pixel [G].
- Memory: $O(1)$ auxiliary space [G].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Scales linearly with the number of pixels, as it is a per-pixel operation [G].

**Strengths and Limitations:**
- Strengths: Directly integrates with standard OpenGL Z-buffers and provides necessary coordinate transformation for GigaVoxels [S1, unofficial].
- Limitations: Restricted to perspective projections [S1, unofficial]. Requires knowledge of $n$, $f$, and view vectors [S1, unofficial]. Precision issues may arise near the far plane or if $z_c \approx C$ [S1, unofficial].

**When to use it and when not:**
Use when rendering with GigaVoxels and needing to convert triangle-rendered depth buffers to eye/model coordinates [S1, unofficial]. Not suitable for orthographic projections without modification, as the source explicitly restricts the method to perspective projections [S1, unofficial].

## Background
Origin: This method is described in the context of the GigaVoxels rendering engine, specifically in the work by O. Sorkine-Hornung et al. or related GigaVoxels tooling papers [S1, unofficial]. The source [S1, unofficial] is a thesis/report on tools for generating data for the GigaVoxels rendering engine. It was developed to allow hybrid rendering where triangle-based depth buffers are used to guide voxel-based rendering, ensuring correct occlusion and distance calculations in model space [S1, unofficial].

## Sources
[S1] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
