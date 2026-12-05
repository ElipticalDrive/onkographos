# Covariance Splat Reading

Also called: CovSplat Data Layout and Reading, CovSplat struct, ReadCovSplat, gsplat texture storage, readCovArrays

## Overview
Covariance Splat Reading decodes a single 3D Gaussian Splat from two `usampler2DArray` textures into a `CovSplat` struct [S1, unofficial]. It differs from raw buffer layouts by packing covariance matrix components (derived from scale and quaternion rotation) into texture texels, requiring a specific unpacking routine to reconstruct the diagonal and off-diagonal elements [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** An integer `index` identifying the splat, the total number of splats `numSplats`, and two texture arrays `texture1` and `texture2` of type `usampler2DArray` [S1, unofficial].
- **Output:** A `CovSplat` struct containing the decoded properties [S1, unofficial].

**Data Structures:**
The `CovSplat` struct layout is defined as follows [S1, unofficial]:
- `center`: `vec3` (position) [S1, unofficial].
- `flags`: `uint` (status flags) [S1, unofficial].
- `rgba`: `vec4` (opacity and color) [S1, unofficial].
- `xxyyzz`: `vec3` (diagonal covariance elements) [S1, unofficial].
- `xyxzyz`: `vec3` (off-diagonal covariance elements) [S1, unofficial].
- `index`: `int` (original splat index) [S1, unofficial].

The covariance data is stored in two `usampler2DArray` textures, with each splat's data accessed via a coordinate derived from its index [S1, unofficial].

**Steps:**
1. Initialize `covsplat.flags` to `0u` [S1, unofficial].
2. Validate the index: check if `index >= 0` and `index < numSplats` [S1, unofficial].
3. Calculate the texture coordinate: `coord = splatTexCoord(index)`, which returns an `ivec3` [S1, unofficial].
4. Fetch packed data: `packed1 = texelFetch(texture1, coord, 0)` and `packed2 = texelFetch(texture2, coord, 0)` [S1, unofficial].
5. Unpack data: call `unpackSplatExtCov(packed1, packed2, covsplat.center, covsplat.rgba, covsplat.xxyyzz, covsplat.xyxzyz)` [S1, unofficial].
6. Set flags: assign `covsplat.flags` to `GSPLAT_FLAG_ACTIVE` if `xxyyzz` and `xyxzyz` are not all zero; otherwise assign `0u` [S1, unofficial].
7. Assign index: set `covsplat.index = index` [S1, unofficial].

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

GSPLAT_FLAG_ACTIVE = 1  # Exact value not given in the sources.

def read_cov_splat(index: int, num_splats: int, texture1: Texture2DArray, texture2: Texture2DArray) -> CovSplat:
    covsplat = CovSplat()
    covsplat.flags = 0

    if index < 0 or index >= num_splats:
        return covsplat

    # splatTexCoord(index) implementation not given in the sources.
    coord = splatTexCoord(index)

    packed1 = texture1.fetch(coord, 0)
    packed2 = texture2.fetch(coord, 0)

    # unpackSplatExtCov implementation not given in the sources.
    unpackSplatExtCov(packed1, packed2, covsplat.center, covsplat.rgba, covsplat.xxyyzz, covsplat.xyxzyz)

    if any(v != 0 for v in covsplat.xxyyzz) or any(v != 0 for v in covsplat.xyxzyz):
        covsplat.flags = GSPLAT_FLAG_ACTIVE
    else:
        covsplat.flags = 0

    covsplat.index = index
    return covsplat
```

**Parameters:**
- `GSPLAT_FLAG_ACTIVE`: Constant indicating an active splat. Value not given in the sources.
- `splatTexCoord(index)`: Helper mapping a linear index to a 3D texture coordinate. Implementation details not given in the sources.

**Edge Cases and Pitfalls:**
- If `index` is out of bounds, the function returns an inactive `CovSplat` with `flags = 0u` [S1, unofficial].
- If `covSplats` or `index` inputs are missing or null in a JS wrapper, `covsplat.flags` is explicitly set to `0u` [S1, unofficial].
- The source code excerpt ends abruptly after fetching `packed2`, implying the decoding step (`unpackSplatExtCov`) is missing from the provided snippet [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method originates from the `sparkjsdev/spark` project, which provides tools for Gaussian Splatting visualization and processing [S1, unofficial].

## Sources
[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
