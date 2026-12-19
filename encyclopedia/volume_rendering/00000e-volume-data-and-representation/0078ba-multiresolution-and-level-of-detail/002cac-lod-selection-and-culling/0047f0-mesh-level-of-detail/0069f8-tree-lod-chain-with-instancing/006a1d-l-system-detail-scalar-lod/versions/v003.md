# L-System Detail Scalar LOD

Also called: Detail scalar, Ramp LOD

## Overview
L-System Detail Scalar LOD replaces hand-built, discrete LOD stages with a continuous detail scalar parameter that maps a value in $[0, 1]$ to raster resolution, grammar depth, leaf cluster count, and porosity [S1, unofficial]. This approach ensures smooth visual transitions via crossfading between band samples, eliminating popping artifacts [S1, unofficial]. It is distinct from sibling methods by unifying LOD selection into a single scalar function of camera distance, applied consistently to both window trees and horizon instances [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** Camera distance to the tree or chunk center ($d$), which is the sole determinant of detail [S1, unofficial]. L-system skeleton and grammar rules [S1, unofficial]. Preset variant seed for horizon instances [S1, unofficial]. Configuration parameter `DWARF_EYE_LEAF_PIXELS` for leaf pixel size, tested at 2 and 1.5 [S1, unofficial].
*   **Outputs:** A cached mesh per tree (window) or per preset variant (horizon) [S1, unofficial].

### Data Structures
The system maintains a set of cached meshes corresponding to discrete samples along the detail scalar ramp [S1, unofficial].
*   **Band Samples:** Four resolution samples: Near (4 voxels/tile), Close (3), Mid (2), Far (1) [S1, unofficial]. The bottom sample at 1 voxel/tile is a greedy-merged box crown [S1, unofficial].
*   **Crossfade Bands:** Defined by gaps between adjacent samples [S1, unofficial]. Crossfades are log-spaced across 45% of each gap, with transition widths of 28 tiles at the first hand-off and 80 tiles at the last [S1, unofficial].
*   **Layout Details:** Exact data structure layouts, fields, sizes, and bit packing are Not given in the sources [S1, unofficial].

### Steps
1.  **Calculate Detail Scalar:** Compute $s \in [0, 1]$ from camera distance $d$ [S1, unofficial].
2.  **Select Bands:** Identify adjacent band samples $b_i$ and $b_{i+1}$ bracketing $s$ [S1, unofficial].
3.  **Compute Blend Factor:** Calculate crossfade weight $\alpha$ via log-spaced interpolation across 45% of the gap between $b_i$ and $b_{i+1}$ [S1, unofficial].
4.  **Manage Residency:** Lazily build a band's mesh when the camera enters its range plus a margin [S1, unofficial]. Evict the mesh when the camera leaves (hysteresis) [S1, unofficial]. Regenerate from the cached skeleton upon return [S1, unofficial].
5.  **Apply Porosity Compensation:** Adjust leaf cluster count and porosity during generation so mean colour and see-through fraction hold along the ramp [S1, unofficial]. Keep wood at the near band's width for coarser cuts to prevent darkening (bark share ranges from 1.4% to 13%) [S1, unofficial].
6.  **Render:** Draw the blended mesh [S1, unofficial]. Horizon instances use the same 4/3/2/1 chain with identical edges and crossfades, using per-preset seeded variants at each stage, rendered via instancing [S1, unofficial].

### Formulas
*   **Detail Scalar Mapping:** $s = f(d)$ maps distance to $[0, 1]$, controlling resolution $R \in \{4, 3, 2, 1\}$ voxels/tile [S1, unofficial].
*   **Crossfade Weight:** $\alpha = \text{log\_interp}(s, b_i, b_{i+1})$ across 45% of the gap [S1, unofficial].
*   **Triangle Counts:** Near band: ~5k triangles/tree [S1, unofficial]. Half band: ~1k triangles/tree [S1, unofficial]. Far band: few hundred triangles/tree [S1, unofficial]. Far band is 18% fewer triangles than previous coarse implementations [S1, unofficial]. Held triangles increase ~40% for the extra band [S1, unofficial].

### Parameters
*   `DWARF_EYE_LEAF_PIXELS`: Leaf pixel size, tested at 2 and 1.5 [S1, unofficial].
*   Crossfade width: 45% of the gap between bands [S1, unofficial].
*   Transition tile counts: 28 tiles (first hand-off), 80 tiles (last hand-off) [S1, unofficial].

### Edge Cases and Pitfalls
*   **VRAM Usage:** A finer ramp increases resident meshes per band [S1, unofficial]. Mitigation uses distance-based residency (lazy build, hysteresis eviction) rather than reducing samples [S1, unofficial].
*   **Visual Artifacts:** The window boundary must not be visible in tree detail [S1, unofficial]. This is enforced by applying the identical LOD chain and crossfades to horizon instances as to window trees [S1, unofficial].
*   **Color Consistency:** Coarse crowns appear darker due to increased bark share [S1, unofficial]. Mitigation keeps wood width from the near band in coarser cuts, matching mean colour within lighting [S1, unofficial].
*   **Performance Bound:** Per-entity CPU work (visibility ranges, transform propagation, extraction) can become a bottleneck [S1, unofficial]. 88k horizon entities yielded 5 fps at 4.5M triangles and 16 fps at 240k triangles [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Mesh generation is cached or lazily built, introducing variable latency on first access [S1, unofficial]. Rendering cost is per triangle and pixel, with instancing saving worker CPU, upload, and VRAM at full detail rather than frame time [S1, unofficial].
*   **Memory Complexity:** VRAM usage scales with the number of active LOD bands per tree [S1, unofficial]. The near band (~5k triangles) dominates memory for close trees, while far chunks hold only coarse bands, providing most of the saving [S1, unofficial].
*   **Measured Performance:** Near band: ~5k triangles/tree [S1, unofficial]. Half band: ~1k triangles/tree [S1, unofficial]. Far band: few hundred triangles/tree [S1, unofficial]. 88k horizon entities: 5 fps at 4.5M triangles, 16 fps at 240k triangles [S1, unofficial].
*   **Strengths:** Smooth transitions without popping; consistent visual quality between window and horizon trees; reduced CPU overhead via instancing for distant trees [S1, unofficial].
*   **Limitations:** Higher VRAM usage due to multiple cached meshes; potential CPU bottleneck for large numbers of horizon entities; complexity in managing residency and hysteresis [S1, unofficial].
*   **When to Use:** Suitable for scenes with many trees where smooth LOD transitions are critical and VRAM is sufficient to cache multiple LOD levels [S1, unofficial].
*   **When Not to Use:** Not suitable for memory-constrained environments where caching multiple LOD levels is prohibitive [S1, unofficial].

## Background
L-System Detail Scalar LOD was developed for the Dwarf Eye project to replace hand-built LOD stages in tree rendering [S1, unofficial]. The design was proposed and implemented by aaronsb in September 2026, documented in GitHub issue #10 [S1, unofficial]. The method evolved from discrete stages to a continuous scalar ramp, removing the manual box builder (crown.rs) as a fallback and eliminating GROWN_REACH [S1, unofficial].

## Sources
[S1] Simplify cached fine chunks far from the camera into a mid-detail surface, https://github.com/aaronsb/dwarf-eye/issues/10, fetched 2026-10-26 (unofficial)
