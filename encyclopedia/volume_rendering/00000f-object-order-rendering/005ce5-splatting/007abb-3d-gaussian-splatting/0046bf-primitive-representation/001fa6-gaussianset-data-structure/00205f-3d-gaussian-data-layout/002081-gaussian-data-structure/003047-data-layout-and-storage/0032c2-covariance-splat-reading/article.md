# Covariance Splat Reading

Also called: CovSplat Data Layout and Reading, CovSplat struct, ReadCovSplat, gsplat texture storage, readCovArrays

## Overview
Covariance Splat Reading decodes a single 3D Gaussian Splat from two `usampler2DArray` textures into a `CovSplat` struct [S1, unofficial]. It differs from raw buffer layouts by packing covariance matrix components (derived from scale and quaternion rotation) into texture texels, requiring a specific unpacking routine to reconstruct the diagonal and off-diagonal elements [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes an integer `index`, the total number of splats `numSplats`, and two `usampler2DArray` textures (`texture1`, `texture2`) as inputs [S1, unofficial]. It outputs a `CovSplat` struct containing the decoded properties [S1, unofficial].

**Data Structures:**
The `CovSplat` struct contains the following fields: `center` (`vec3`), `flags` (`uint`), `rgba` (`vec4`), `xxyyzz` (`vec3`), `xyxzyz` (`vec3`), and `index` (`int`) [S1, unofficial]. The `xxyyzz` and `xyxzyz` fields store the diagonal and off-diagonal elements of the 3x3 covariance matrix, respectively, derived from a scale-quaternion representation [S1, unofficial]. Covariance data is stored in two `usampler2DArray` textures, with each splat accessed via a coordinate derived from its linear index [S1, unofficial].

**Steps:**
1. Initialize `covsplat.flags` to `0u` [S1, unofficial].
2. Validate the index by checking if `index >= 0` and `index < numSplats` [S1, unofficial].
3. Calculate the texture coordinate using `coord = splatTexCoord(index)`, which returns an `ivec3` [S1, unofficial].
4. Fetch packed data via `packed1 = texelFetch(texture1, coord, 0)` and `packed2 = texelFetch(texture2, coord, 0)` [S1, unofficial].
5. Unpack the data by calling `unpackSplatExtCov(packed1, packed2, covsplat.center, covsplat.rgba, covsplat.xxyyzz, covsplat.xyxzyz)` [S1, unofficial].
6. Set `covsplat.flags` to `GSPLAT_FLAG_ACTIVE` if `xxyyzz` and `xyxzyz` are not all zero; otherwise set it to `0u` [S1, unofficial].
7. Assign `covsplat.index = index` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class CovSplat:
    def __init__(self):
        self.center = [0.0, 0.0, 0.0]
        self.flags = 0
        self.rgba = [0.0, 0.0, 0.0, 0.0]
        self.xxyyzz = [0.0, 0.0, 0.0]
        self.xyxzyz = [0.0, 0.0, 0.0]
        self.index = 0

def texelFetch(texture, coord, mip):
    # Standard GLSL texture fetch; returns uvec4 [S1, unofficial].
    return texture[coord]

def splatTexCoord(index: int) -> tuple:
    # Implementation not given in the sources [S1, unofficial].
    return (0, 0, 0)

def unpackSplatExtCov(packed1, packed2, center, rgba, xxyyzz, xyxzyz):
    # Implementation not given in the sources [S1, unofficial].
    pass

def read_cov_splat(index: int, num_splats: int, texture1, texture2) -> CovSplat:
    covsplat = CovSplat()
    covsplat.flags = 0  # Step 1
    if index < 0 or index >= num_splats:  # Step 2
        return covsplat  # Returns inactive struct with flags=0
    coord = splatTexCoord(index)  # Step 3
    packed1 = texelFetch(texture1, coord, 0)  # Step 4
    packed2 = texelFetch(texture2, coord, 0)  # Step 4
    unpackSplatExtCov(packed1, packed2, covsplat.center, covsplat.rgba, covsplat.xxyyzz, covsplat.xyxzyz)  # Step 5
    if any(v != 0 for v in covsplat.xxyyzz) or any(v != 0 for v in covsplat.xyxzyz):  # Step 6
        covsplat.flags = 1  # GSPLAT_FLAG_ACTIVE value not specified [S1, unofficial]
    else:
        covsplat.flags = 0
    covsplat.index = index  # Step 7
    return covsplat
```

**Parameters:**
`GSPLAT_FLAG_ACTIVE` is a constant indicating an active splat; its exact numeric value is not given in the sources [S1, unofficial]. `splatTexCoord(index)` maps a linear index to a 3D texture coordinate; its implementation is not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
If `index` is out of bounds, the function returns an inactive `CovSplat` with `flags` set to `0u` [S1, unofficial]. If inputs are missing or null in a JS wrapper, `covsplat.flags` is explicitly set to `0u` [S1, unofficial]. The source excerpt ends after fetching `packed2`, implying the decoding step is missing from that specific snippet [S1, unofficial].

## Operating characteristics
Time complexity, memory complexity, strengths, limitations, and usage criteria are not given in the sources [S1, unofficial].

## Background
The method originates from the `sparkjsdev/spark` project, which provides tools for Gaussian Splatting visualization and processing [S1, unofficial].

## Sources
[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
