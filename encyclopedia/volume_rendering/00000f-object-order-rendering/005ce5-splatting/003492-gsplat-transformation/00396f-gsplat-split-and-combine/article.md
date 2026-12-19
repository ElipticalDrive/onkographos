# Gsplat Split and Combine

Also called: CombineGsplat, Gsplat field extraction, Gsplat field merging, SplitGsplat

## Overview

The Gsplat Split and Combine method provides a bidirectional interface for decomposing a composite `Gsplat` data structure into its constituent scalar and vector fields, and reconstructing it from partial or full inputs [S1, unofficial]. It solves the problem of flexible data manipulation in 3D Gaussian Splatting pipelines by allowing individual attributes to be read, modified, or written without requiring the entire struct to be passed or reconstructed manually [S1, unofficial]. It differs from sibling methods by operating on the explicit memory layout of the splat struct rather than implicit geometric primitives, and by performing direct field-level data transfer rather than learned parameterization [G].

## How it works

### Inputs and Outputs
*   **Input**: A source `Gsplat` struct (optional, for splitting) and/or a set of field values (optional, for combining) [S1, unofficial].
*   **Output**: A decomposed set of fields (for splitting) or a reconstructed `Gsplat` struct (for combining) [S1, unofficial].

### Data Structures
The `Gsplat` struct contains fields: `flags` (uint), `index` (int), `center` (vec3), `scales` (vec3), `quaternion` (vec4), `rgba` (vec4) [S1, unofficial]. The `SplitGsplat` operation decomposes this into individual scalar/vector fields: `active` (bool), `rgb` (vec3), `opacity` (float), `x/y/z` (float), `r/g/b` (float) [S1, unofficial].

### Splitting Algorithm
1.  Initialize defaults if the input `gsplat` is null: `flags=0u`, `index=0`, `center=vec3(0)`, `scales=vec3(0)`, `quaternion=vec4(0,0,0,1)`, `rgba=vec4(0)`, `rgb=vec3(0)`, `opacity=0`, `x/y/z=0`, `r/g/b=0` [S1, unofficial].
2.  Compute `active` using `isGsplatActive(flags)` [S1, unofficial].
3.  Extract `rgb` as `rgba.rgb` and `opacity` as `rgba.a` [S1, unofficial].
4.  Extract `x`, `y`, `z` as `center.x`, `center.y`, `center.z` [S1, unofficial].
5.  Extract `r`, `g`, `b` as `rgba.r`, `rgba.g`, `rgba.b` [S1, unofficial].
6.  Return the decomposed fields [S1, unofficial].

### Combining Algorithm
1.  Initialize output `gsplat` with defaults (`flags=0u`, `index=0`, `center=vec3(0)`, `scales=vec3(0)`, `quaternion=vec4(0,0,0,1)`, `rgba=vec4(0)`) if not provided [S1, unofficial].
2.  For each top-level field (`flags`, `index`, `center`, `scales`, `quaternion`, `rgba`), if the corresponding input parameter is provided, use it; otherwise, copy from the input `gsplat` if present, or use the default value [S1, unofficial].
3.  For sub-fields (`rgba.rgb`, `rgba.a`, `center.x/y/z`), if a specific sub-input (`rgb`, `opacity`, `x`, `y`, `z`, `r`, `g`, `b`) is provided, update only that part of the `rgba` or `center` vector [S1, unofficial].
4.  Return the constructed `gsplat` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

@dataclass
class Gsplat:
    flags: int
    index: int
    center: Tuple[float, float, float]
    scales: Tuple[float, float, float]
    quaternion: Tuple[float, float, float, float]
    rgba: Tuple[float, float, float, float]

def is_gsplat_active(flags: int) -> bool:
    """[G] Checks if the active bit is set in the flags bitmask."""
    return (flags & 1) != 0

def split_gsplat(gsplat: Optional[Gsplat]) -> Dict[str, Any]:
    """Decomposes a Gsplat struct into individual fields."""
    if gsplat is None:
        flags = 0
        index = 0
        center = (0.0, 0.0, 0.0)
        scales = (0.0, 0.0, 0.0)
        quaternion = (0.0, 0.0, 0.0, 1.0)
        rgba = (0.0, 0.0, 0.0, 0.0)
    else:
        flags = gsplat.flags
        index = gsplat.index
        center = gsplat.center
        scales = gsplat.scales
        quaternion = gsplat.quaternion
        rgba = gsplat.rgba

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
    gsplat: Optional[Gsplat] = None,
    flags: Optional[int] = None,
    index: Optional[int] = None,
    center: Optional[Tuple[float, float, float]] = None,
    scales: Optional[Tuple[float, float, float]] = None,
    quaternion: Optional[Tuple[float, float, float, float]] = None,
    rgba: Optional[Tuple[float, float, float, float]] = None,
    rgb: Optional[Tuple[float, float, float]] = None,
    opacity: Optional[float] = None,
    x: Optional[float] = None,
    y: Optional[float] = None,
    z: Optional[float] = None,
    r: Optional[float] = None,
    g: Optional[float] = None,
    b: Optional[float] = None
) -> Gsplat:
    """Constructs a Gsplat struct from provided fields."""
    if gsplat is None:
        out_flags = 0
        out_index = 0
        out_center = (0.0, 0.0, 0.0)
        out_scales = (0.0, 0.0, 0.0)
        out_quaternion = (0.0, 0.0, 0.0, 1.0)
        out_rgba = (0.0, 0.0, 0.0, 0.0)
    else:
        out_flags = gsplat.flags
        out_index = gsplat.index
        out_center = gsplat.center
        out_scales = gsplat.scales
        out_quaternion = gsplat.quaternion
        out_rgba = gsplat.rgba

    if flags is not None: out_flags = flags
    elif gsplat is not None: pass
    else: out_flags = 0

    if index is not None: out_index = index
    elif gsplat is not None: pass
    else: out_index = 0

    if center is not None: out_center = center
    elif gsplat is not None: pass
    else: out_center = (0.0, 0.0, 0.0)

    if scales is not None: out_scales = scales
    elif gsplat is not None: pass
    else: out_scales = (0.0, 0.0, 0.0)

    if quaternion is not None: out_quaternion = quaternion
    elif gsplat is not None: pass
    else: out_quaternion = (0.0, 0.0, 0.0, 1.0)

    if rgba is not None: out_rgba = rgba
    elif gsplat is not None: pass
    else: out_rgba = (0.0, 0.0, 0.0, 0.0)

    current_rgba = list(out_rgba)
    if rgb is not None:
        current_rgba[0] = rgb[0]; current_rgba[1] = rgb[1]; current_rgba[2] = rgb[2]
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

    return Gsplat(
        flags=out_flags, index=out_index, center=out_center,
        scales=out_scales, quaternion=out_quaternion, rgba=out_rgba
    )
```

### Parameters and Edge Cases
*   **Null Input**: If the input `gsplat` is null during splitting, all fields default to zero or identity values as specified above [S1, unofficial].
*   **Partial Updates**: During combining, providing only sub-fields (e.g., `r` but not `rgb`) updates only that specific component, leaving others from the source or defaults [S1, unofficial].
*   **Precision**: Not given in the sources.

## Subtopics

### Ellipsoid Splitting
A variant used in deformation contexts where deformed ellipsoids are subdivided along their principal axes to preserve deformation fidelity when the angle formed by the axis endpoints at the center falls below a threshold [S2, unofficial]. It is chosen when high-fidelity deformation of anisotropic Gaussians is required, particularly in cage-based deformation pipelines [S2, unofficial]. It differs from standard splitting by operating on the geometric properties of the deformed ellipsoid rather than just the struct fields [S2, unofficial].

**Definition**: Subdivides deformed ellipsoids along their principal axes when the angle formed by the axis endpoints at the center falls below a threshold, preserving deformation fidelity by creating two smaller ellipsoids [S2, unofficial].

**Steps**:
1.  Iterate over each axis $a \in \{x, y, z\}$ and each deformed ellipsoid $d_i$ in the deformed point set $A_P^d$ [S2, unofficial].
2.  Identify the center $c$ of $d_i$, find the endpoints $l$ and $r$ of $d_i$'s axis $a$, and compute the angle $\alpha$ formed by the vectors $l-c$ and $r-c$ [S2, unofficial].
3.  If $\alpha < t$ (split threshold), create a left split ellipsoid $d_l$ by copying $d_i$, setting its center to the mean of $c$ and $l$, shifting its points from $c$ to the new center, and making $c-l$ its new axis $a$ [S2, unofficial].
4.  Create a right split ellipsoid $d_r$ by copying $d_i$, setting its center to the mean of $c$ and $r$, shifting its points from $c$ to the new center, and making $c-r$ its new axis $a$ [S2, unofficial].
5.  Replace $d_i$ in $A_P^d$ with $d_l$ and $d_r$, and duplicate $d_i$'s corresponding source ellipsoid in $A_P^s$ to maintain the pre/post transform pair structure [S2, unofficial].

**Parameters**:
*   $t$: Split threshold angle; ellipsoids are split when the axis endpoint angle $\alpha$ falls below this value [S2, unofficial].

## Operating characteristics

*   **Time Complexity**: Splitting is $O(1)$ per splat as it involves a fixed number of field extractions [S1, unofficial]. Combining is $O(1)$ per splat as it involves a fixed number of field assignments [S1, unofficial]. Ellipsoid splitting is $O(N \cdot A)$ where $N$ is the number of ellipsoids and $A=3$ is the number of axes, with $N$ increasing upon splits [S2, unofficial].
*   **Memory Complexity**: Splitting requires storing the decomposed fields, which is roughly equivalent to the size of the original struct [S1, unofficial]. Combining requires constructing a new struct, also $O(1)$ per splat [S1, unofficial].
*   **Performance**: Not given in the sources.
*   **Strengths**: Flexibility in data handling, allowing partial updates and easy integration with other processing steps [S1, unofficial].
*   **Limitations**: Does not inherently handle geometric validity (e.g., ensuring quaternions are normalized) unless explicitly checked by the caller [G].
*   **When to Use**: When individual splat attributes need to be modified, filtered, or analyzed independently [S1, unofficial].
*   **When Not to Use**: When the entire splat needs to be transformed as a unit without intermediate inspection, or when geometric constraints require more complex handling than simple field assignment [G].

## Background

The Gsplat Split and Combine method originates from 3D Gaussian Splatting processing tools [S1, unofficial]. The Ellipsoid Splitting variant is part of the GSDeformer algorithm, which performs direct cage-based deformation for 3D Gaussian Splatting [S2, unofficial]. GSDeformer was introduced to address the challenges of deforming 3DGS scenes while maintaining visual fidelity, using a splitting mechanism to handle extreme deformations [S2, unofficial].

## Sources

[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
[S2] GSDeformer: Direct Cage-based Deformation for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2405.15491, fetched 2026-10-30 (unofficial)
