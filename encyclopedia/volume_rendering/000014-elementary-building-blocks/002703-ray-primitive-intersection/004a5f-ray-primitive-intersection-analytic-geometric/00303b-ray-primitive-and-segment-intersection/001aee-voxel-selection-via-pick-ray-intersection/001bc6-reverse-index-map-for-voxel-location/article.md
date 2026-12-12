# Reverse Index Map for Voxel Location
Also called: P->V Mapping
## Overview
A technique to determine the voxel location in volume coordinates ($V$) from the fragment location in the framebuffer plus current slice z-offset, using a reverse index map (P->V) [S1, unofficial].

## How it works
**Inputs:** Fragment location in framebuffer ($P$), current slice z-offset [S1, unofficial].
**Outputs:** Voxel location in volume coordinates ($V$) [S1, unofficial].

**Data Structures:**
*   **Reverse Index Texture:** Maps packed coordinates ($P$) to volume coordinates ($V$) [S1, unofficial]. The layout stores $V$ values indexed by $P$ [S1, unofficial].

**Steps:**
1. Get fragment location in framebuffer ($P$) and current slice z-offset [S1, unofficial].
2. Use the reverse index map (P->V) to determine voxel location in volume coordinates ($V$) by sampling the Reverse Index Texture at index $P$ [S1, unofficial].

**Formulas:**
No explicit mathematical formula is provided in the sources; the mapping is implemented as a direct texture lookup $V = \text{ReverseIndexTexture}(P)$ [S1, unofficial].

**Parameters:**
*   **Reverse Index Texture:** Maps packed coordinates ($P$) to volume coordinates ($V$) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Not given in the sources. [S1, unofficial]
*   **Boundaries:** Not given in the sources. [S1, unofficial]
*   **Degenerate Input:** Not given in the sources. [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_voxel_from_fragment(fragment_uv, slice_z_offset, reverse_index_texture):
    # Step 1: Form packed coordinates P from fragment location and slice z-offset
    # The exact packing scheme is not specified in the sources.
    packed_coords = (fragment_uv, slice_z_offset)
    
    # Step 2: Use reverse index map (P->V) to determine voxel location in volume coordinates
    volume_coords = reverse_index_texture[packed_coords]
    
    return volume_coords
```

## Subtopics

### Forward Index Map for Texture Indirection
A technique used during ray integration to map volume coordinates to packed texture coordinates via a forward mapping index texture (V->P) [S1, unofficial]. The Forward Index Texture maps volume coordinates ($V$) to packed texture coordinates ($P$) [S1, unofficial]. It is used in conjunction with the Reverse Index Map to retrieve scalar data during ray integration [S1, unofficial]. Choose this when performing ray integration that requires texture indirection from volume coordinates to packed texture coordinates [S1, unofficial].

### MIP Depth Buffer Lookup
A method to map 2D mouse clicks on a MIP image to 3D voxel coordinates by maintaining a depth buffer of the current projection [S2, unofficial]. It maintains a 2D buffer $Z(i, j) = (x, y, z)$ that records the voxel position for each projected MIP value or surface color [S2, unofficial]. When user selects point $[i, j]$ in MIP, look up the appropriate voxel address $(x, y, z)$ from the buffer [S2, unofficial]. Use the looked-up voxel address to redefine slice positions in the orthogonal viewer or provide initial points for analysis [S2, unofficial]. To prevent depth ambiguity, use a limited MIP where only voxels lying between two planes $z_{min}$ and $z_{max}$ parallel to the view plane are projected [S2, unofficial]. The depth range ($z_{max} - z_{min}$) should be reduced to about the size of the voxel dimensionality (e.g., 1mm) to generate oblique slices [S2, unofficial]. Pitfall: Depth ambiguity: The projected value in a MIP may come from brighter values either in front of or behind the vessel of interest [S2, unofficial].

### Screen-Space Raycasting for Voxel Selection
Finds the frontmost voxel at a 2D screen-space position by iterating projected faces front-to-back [S3, unofficial]. Iterate through projected faces in front-to-back order [S3, unofficial]. For each face, check if the 2D screen coordinate $[px, py]$ lies within the projected face bounds [S3, unofficial]. Return the first hit as $\{ \text{voxel}, \text{face} \}$ where voxel is the hit voxel object and face contains type, style, etc. [S3, unofficial]. Return null if no face contains the position [S3, unofficial]. Pitfall: Mouse coordinates from DOM events are in viewport space. Must be converted to SVG coordinate space using `svgEl.createSVGPoint()` and `matrixTransform(svgEl.getScreenCTM().inverse())` [S3, unofficial]. If mouse coordinates are relative to the SVG element, pass offset: $[bounds.x, bounds.y]$ to `findByPosition` to account for viewBox padding [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources. [S1, unofficial]
**Measured Performance:** Not given in the sources. [S1, unofficial]
**Scaling:** Not given in the sources. [S1, unofficial]
**Strengths and Limitations:** Not given in the sources. [S1, unofficial]
**When to use it and when not:** Not given in the sources. [S1, unofficial]

## Background
Origin: The Reverse Index Map technique is described in "Local Ambient Occlusion in Direct Volume Rendering" by Hernell et al. [S1, unofficial]. It is used in direct volume rendering to evaluate local ambient occlusion for a voxel, where rays are generated to sample the volume around the voxel, and the reverse index texture gives locations in the packed volume to retrieve scalar data [S1, unofficial].

## Sources
[S1] Local Ambient Occlusion in Direct Volume Rendering, https://www.researchgate.net/publication/44596498_Local_Ambient_Occlusion_in_Direct_Volume_Rendering, fetched 2026-10-28 (unofficial)
[S2] Angiotool : a tool for interactive visualization of MRI vector and tensor fields, https://doi.org/10.82444/warw.33642268, fetched 2026-10-26 (unofficial)
[S3] meodai/heerich, https://github.com/meodai/heerich, fetched 2026-10-26 (unofficial)
