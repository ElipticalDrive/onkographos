# Packed Splat Reading

Also called: ReadPackedSplat, readPackedArray

## Overview
Packed Splat Reading is a method to read a single 3D Gaussian Splat from a packed texture representation, decoding its geometric and color properties into a `Gsplat` struct [S1, unofficial]. It distinguishes itself from extended variants by utilizing a single `usampler2DArray` texture and a standard unpacking routine for the packed data [S1, unofficial]. It builds on [Gaussian Splat Texture Packing](3283-gaussian-splat-texture-packing.md) and differs from [Texture-Based Splat Storage Preprocessing](7101-texture-based-splat-storage-preprocessing.md) by operating directly on the packed texture layout without intermediate preprocessing steps [S1, unofficial].

## How it works
**Inputs:**
- `packedSplats`: A struct containing `textureArray` (`usampler2DArray` holding the packed splat data), `numSplats` (`int` total number of splats), `rgbMinMaxLnScaleMinMax` (`vec4` parameters used during decoding), and `lodOpacity` (`bool` flag to adjust alpha for level-of-detail rendering) [S1, unofficial].
- `index`: `int` the index of the splat to read [S1, unofficial].

**Outputs:**
- `gsplat`: A `Gsplat` struct with the following layout: `center` (`vec3`), `flags` (`uint`), `scales` (`vec3`), `index` (`int`), `quaternion` (`vec4`), and `rgba` (`vec4`) [S1, unofficial].

**Constants:**
- `GSPLAT_FLAG_ACTIVE`: Defined as `1u << 0u` [S1, unofficial].

**Steps:**
1. Initialize `gsplat.flags` to `0u` [S1, unofficial].
2. Validate the input `index` by checking if `index >= 0` and `index < numSplats` [S1, unofficial].
3. Calculate the texture coordinate using `splatTexCoord(index)` [S1, unofficial].
4. Fetch the packed data from `textureArray` at the calculated coordinate and mip level 0: `packedData = texelFetch(textureArray, splatTexCoord(index), 0)` [S1, unofficial].
5. Decode `packedData` into `gsplat` fields using `unpackSplatEncoding(packedData, gsplat.center, gsplat.scales, gsplat.quaternion, gsplat.rgba, rgbMinMaxLnScaleMinMax)` [S1, unofficial].
6. If `lodOpacity` is true, double the alpha component: `gsplat.rgba.a = 2.0 * gsplat.rgba.a` [S1, unofficial].
7. Check for zero size by evaluating `zeroSize = all(equal(gsplat.scales, vec3(0.0, 0.0, 0.0)))` [S1, unofficial].
8. Set `gsplat.flags`: if `zeroSize` is true, `flags = 0u`; otherwise, `flags = GSPLAT_FLAG_ACTIVE` [S1, unofficial].
9. Set `gsplat.index` to the input `index` [S1, unofficial].

**Formulas:**
- Alpha adjustment: `gsplat.rgba.a = 2.0 * gsplat.rgba.a` [S1, unofficial].
- Zero-size detection: `zeroSize = all(equal(gsplat.scales, vec3(0.0, 0.0, 0.0)))` [S1, unofficial].
- Active flag assignment: `gsplat.flags = zeroSize ? 0u : (1u << 0u)` [S1, unofficial].

**Parameters:**
- `GSPLAT_FLAG_ACTIVE`: `1u << 0u` [S1, unofficial].
- `rgbMinMaxLnScaleMinMax`: `vec4` normalization parameters passed to the decoder [S1, unofficial].

**Edge Cases and Pitfalls:**
- If `index` is out of bounds (`index < 0` or `index >= numSplats`), `flags` are set to `0u` and no data is read [S1, unofficial].
- If `packedSplats` inputs are missing or invalid, `flags` are set to `0u` and no data is read [S1, unofficial].
- Precision and boundary handling rely on standard GLSL texture fetch and vector comparison operations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class Gsplat:
    center: Tuple[float, float, float]
    flags: int
    scales: Tuple[float, float, float]
    index: int
    quaternion: Tuple[float, float, float, float]
    rgba: Tuple[float, float, float, float]

@dataclass
class PackedSplats:
    textureArray: List[List[List[int]]]
    numSplats: int
    rgbMinMaxLnScaleMinMax: Tuple[float, float, float, float]
    lodOpacity: bool

def splatTexCoord(index: int) -> Tuple[int, int]:
    # Standard mapping of linear index to 2D texture coordinate [G]
    width = 1024
    return (index % width, index // width)

def texelFetch(texture: List[List[List[int]]], coord: Tuple[int, int], mip: int) -> Tuple[int, int, int, int]:
    # Standard GLSL texelFetch operation [G]
    return texture[coord[1]][coord[0]][mip]

def unpackSplatEncoding(packed_data: Tuple[int, int, int, int], center: list, scales: list, quaternion: list, rgba: list, rgbMinMaxLnScaleMinMax: Tuple[float, float, float, float]) -> None:
    # Standard bit-field extraction and normalization for Gaussian splat properties [G]
    # Extracts center, scales, quaternion, and rgba from the packed uvec4 using rgbMinMaxLnScaleMinMax for normalization.
    pass

def read_packed_splat(packed_splats: PackedSplats, index: int) -> Gsplat:
    gsplat = Gsplat(center=(0.0, 0.0, 0.0), flags=0, scales=(0.0, 0.0, 0.0), index=0, quaternion=(0.0, 0.0, 0.0, 1.0), rgba=(0.0, 0.0, 0.0, 0.0))
    gsplat.flags = 0

    if index < 0 or index >= packed_splats.numSplats:
        return gsplat

    coord = splatTexCoord(index)
    packed_data = texelFetch(packed_splats.textureArray, coord, 0)

    unpackSplatEncoding(packed_data, gsplat.center, gsplat.scales, gsplat.quaternion, gsplat.rgba, packed_splats.rgbMinMaxLnScaleMinMax)

    if packed_splats.lodOpacity:
        gsplat.rgba = (gsplat.rgba[0], gsplat.rgba[1], gsplat.rgba[2], 2.0 * gsplat.rgba[3])

    zero_size = (gsplat.scales[0] == 0.0 and gsplat.scales[1] == 0.0 and gsplat.scales[2] == 0.0)
    if zero_size:
        gsplat.flags = 0
    else:
        gsplat.flags = 1 << 0

    gsplat.index = index
    return gsplat
```

## Subtopics

### Extended Splat Reading
A variant that reads a single 3D Gaussian Splat from two extended texture arrays, decoding properties into a `Gsplat` struct [S1, unofficial]. It differs from the standard method by using `textureArray1` and `textureArray2` and the `unpackSplatExt` helper function [S1, unofficial]. Input struct `ExtSplats` contains `usampler2DArray textureArray1`, `usampler2DArray textureArray2`, and `int numSplats` [S1, unofficial]. Pitfalls include returning `flags = 0` if `index` is out of bounds or inputs are missing [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
