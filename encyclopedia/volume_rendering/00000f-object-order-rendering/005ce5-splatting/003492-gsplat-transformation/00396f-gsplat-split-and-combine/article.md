# Gsplat Split and Combine

Also called: CombineGsplat, Gsplat field extraction, Gsplat field merging, SplitGsplat

## Overview

The Gsplat Split and Combine method decomposes a composite `Gsplat` struct into individual scalar and vector fields, and reconstructs it from partial or full inputs [S1, unofficial]. It operates on the explicit memory layout of the splat struct rather than implicit geometric primitives [G].

## How it works

### Inputs and Outputs
The splitting operation takes a source `Gsplat` struct as input and outputs a decomposed set of fields [S1, unofficial]. The combining operation takes an optional `Gsplat` struct and optional field values as input, and outputs a reconstructed `Gsplat` struct [S1, unofficial].

### Data Structures
The `Gsplat` struct contains the fields `flags` (uint), `index` (int), `center` (vec3), `scales` (vec3), `quaternion` (vec4), and `rgba` (vec4) [S1, unofficial]. The `SplitGsplat` operation decomposes this structure into the individual fields `active` (bool), `rgb` (vec3), `opacity` (float), `x`/`y`/`z` (float), and `r`/`g`/`b` (float) [S1, unofficial].

### Splitting Algorithm
1. If the input `gsplat` is null, initialize all fields to default values: `flags=0u`, `index=0`, `center=vec3(0)`, `scales=vec3(0)`, `quaternion=vec4(0,0,0,1)`, `rgba=vec4(0)`, `rgb=vec3(0)`, `opacity=0`, `x/y/z=0`, `r/g/b=0` [S1, unofficial].
2. Compute `active` using `isGsplatActive(flags)` [S1, unofficial].
3. Extract `rgb` as `rgba.rgb` and `opacity` as `rgba.a` [S1, unofficial].
4. Extract `x`, `y`, `z` as `center.x`, `center.y`, `center.z` [S1, unofficial].
5. Extract `r`, `g`, `b` as `rgba.r`, `rgba.g`, `rgba.b` [S1, unofficial].
6. Return the decomposed fields.

### Combining Algorithm
1. Initialize the output `gsplat` with default values (`flags=0u`, `index=0`, `center=vec3(0)`, `scales=vec3(0)`, `quaternion=vec4(0,0,0,1)`, `rgba=vec4(0)`) if not provided [S1, unofficial].
2. For each top-level field (`flags`, `index`, `center`, `scales`, `quaternion`, `rgba`), if the corresponding input parameter is provided, use it; otherwise, copy from the input `gsplat` if present, or use the default value [S1, unofficial].
3. For sub-fields (`rgba.rgb`, `rgba.a`, `center.x/y/z`, `rgba.r/g/b`), if a specific sub-input (`rgb`, `opacity`, `x`, `y`, `z`, `r`, `g`, `b`) is provided, update only that part of the `rgba` or `center` vector [S1, unofficial].
4. Return the constructed `gsplat`.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_gsplat_active(flags: int) -> bool:
    """[G] Checks if the active bit is set in the flags bitmask."""
    return (flags & 1) != 0

def split_gsplat(gsplat: dict) -> dict:
    """Decomposes a Gsplat struct into individual fields."""
    if gsplat is None:
        flags, index, center, scales, quaternion, rgba = 0, 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0)
    else:
        flags = gsplat.get('flags', 0)
        index = gsplat.get('index', 0)
        center = gsplat.get('center', (0.0, 0.0, 0.0))
        scales = gsplat.get('scales', (0.0, 0.0, 0.0))
        quaternion = gsplat.get('quaternion', (0.0, 0.0, 0.0, 1.0))
        rgba = gsplat.get('rgba', (0.0, 0.0, 0.0, 0.0))

    active = is_gsplat_active(flags)
    rgb = (rgba[0], rgba[1], rgba[2])
    opacity = rgba[3]
    r, g, b = rgba[0], rgba[1], rgba[2]
    x, y, z = center[0], center[1], center[2]

    return {
        'active': active, 'rgb': rgb, 'opacity': opacity,
        'x': x, 'y': y, 'z': z, 'r': r, 'g': g, 'b': b,
        'flags': flags, 'index': index, 'scales': scales, 'quaternion': quaternion
    }

def combine_gsplat(
    gsplat: dict = None,
    flags: int = None, index: int = None,
    center: tuple = None, scales: tuple = None,
    quaternion: tuple = None, rgba: tuple = None,
    rgb: tuple = None, opacity: float = None,
    x: float = None, y: float = None, z: float = None,
    r: float = None, g: float = None, b: float = None
) -> dict:
    """Constructs a Gsplat struct from provided fields."""
    if gsplat is None:
        out_flags, out_index, out_center, out_scales, out_quaternion, out_rgba = 0, 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0)
    else:
        out_flags = gsplat.get('flags', 0)
        out_index = gsplat.get('index', 0)
        out_center = gsplat.get('center', (0.0, 0.0, 0.0))
        out_scales = gsplat.get('scales', (0.0, 0.0, 0.0))
        out_quaternion = gsplat.get('quaternion', (0.0, 0.0, 0.0, 1.0))
        out_rgba = gsplat.get('rgba', (0.0, 0.0, 0.0, 0.0))

    if flags is not None: out_flags = flags
    if index is not None: out_index = index
    if center is not None: out_center = center
    if scales is not None: out_scales = scales
    if quaternion is not None: out_quaternion = quaternion
    if rgba is not None: out_rgba = rgba

    current_rgba = list(out_rgba)
    if rgb is not None: current_rgba[0:3] = rgb
    if r is not None: current_rgba[0] = r
    if g is not None: current_rgba[1] = g
    if b is not None: current_rgba[2] = b
    if opacity is not None: current_rgba[3] = opacity
    out_rgba = tuple(current_rgba)

    current_center = list(out_center)
    if x is not None: current_center[0] = x
    if y is not None: current_center[1] = y
    if z is not None: current_center[2] = z
    out_center = tuple(current_center)

    return {
        'flags': out_flags, 'index': out_index, 'center': out_center,
        'scales': out_scales, 'quaternion': out_quaternion, 'rgba': out_rgba
    }
```

### Parameters and Edge Cases
*   **Null Input**: If the input `gsplat` is null during splitting, all fields default to zero or identity values as specified in the splitting algorithm [S1, unofficial].
*   **Partial Updates**: During combining, providing only sub-fields (e.g., `r` but not `rgb`) updates only that specific component, leaving others from the source or defaults [S1, unofficial].
*   **Precision**: Not given in the sources.

## Subtopics

### Ellipsoid Splitting
A variant used in deformation contexts where deformed ellipsoids are subdivided along their principal axes to preserve deformation fidelity when the angle formed by the axis endpoints at the center falls below a threshold [S2, unofficial]. It is chosen when high-fidelity deformation of anisotropic Gaussians is required, particularly in cage-based deformation pipelines [S2, unofficial]. It differs from standard splitting by operating on the geometric properties of the deformed ellipsoid rather than just the struct fields [S2, unofficial].

**Definition**: Subdivides deformed ellipsoids along their principal axes when the angle formed by the axis endpoints at the center falls below a threshold, preserving deformation fidelity by creating two smaller ellipsoids [S2, unofficial].

**Steps**:
1. Iterate over each axis $a \in \{x, y, z\}$ and each deformed ellipsoid $d_i$ in the deformed point set $A_P^d$ [S2, unofficial].
2. Identify the center $c$ of $d_i$, find the endpoints $l$ and $r$ of $d_i$'s axis $a$, and compute the angle $\alpha$ formed by the vectors $l-c$ and $r-c$ [S2, unofficial].
3. If $\alpha < t$ (split threshold), create a left split ellipsoid $d_l$ by copying $d_i$, setting its center to the mean of $c$ and $l$, shifting its points from $c$ to the new center, and making $c-l$ its new axis $a$ [S2, unofficial].
4. Create a right split ellipsoid $d_r$ by copying $d_i$, setting its center to the mean of $c$ and $r$, shifting its points from $c$ to the new center, and making $c-r$ its new axis $a$ [S2, unofficial].
5. Replace $d_i$ in $A_P^d$ with $d_l$ and $d_r$, and duplicate $d_i$'s corresponding source ellipsoid in $A_P^s$ to maintain the pre/post transform pair structure [S2, unofficial].

**Parameters**:
*   $t$: Split threshold angle; ellipsoids are split when the axis endpoint angle $\alpha$ falls below this value [S2, unofficial].

## Operating characteristics

*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Not given in the sources.
*   **Strengths**: Not given in the sources.
*   **Limitations**: Not given in the sources.
*   **When to Use**: Not given in the sources.
*   **When Not to Use**: Not given in the sources.

## Background

The Gsplat Split and Combine method is used in 3D Gaussian Splatting processing pipelines [S1, unofficial]. The Ellipsoid Splitting variant is part of the GSDeformer algorithm, which performs direct cage-based deformation for 3D Gaussian Splatting [S2, unofficial]. GSDeformer was introduced to address the challenges of deforming 3DGS scenes while maintaining visual fidelity, using a splitting mechanism to handle extreme deformations [S2, unofficial].

## Sources

[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
[S2] GSDeformer: Direct Cage-based Deformation for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2405.15491, fetched 2026-10-30 (unofficial)
