# Image-Aligned Sheet-Buffer Compositing


## Overview
Image-Aligned Sheet-Buffer Compositing is a volume rendering method that eliminates color popping and discontinuity artifacts by aligning compositing sheet buffers with the image plane rather than the volume grid axes [S1, unofficial]. It solves the view-dependent aliasing inherent in axis-aligned sheet-buffer splatting by advancing a slab across the volume and projecting only the kernel slices intersecting that slab [G]. Unlike its sibling [Image-Parallel Sheet Buffer Splatting](21326-image-parallel-sheet-buffer-splatting.md), which fixes sheet orientation to the volume, this method adapts to the view, providing the most accurate reconstruction of the voxel field prior to compositing among splatting methods [G].

## How it works
The method processes the volume by slicing slabs that are aligned with the image plane [G]. For each slab, the algorithm identifies the portion of the splatting kernels intersecting that slab, rasterizes these sections into image-aligned sheet buffers, and then composites them [G].

**Inputs:**
- Volume data (density/opacity) [G].
- Camera parameters (view direction, projection) [G].
- Splatting kernel definition [G].
- Image resolution [G].

**Outputs:**
- Final composited image (color and opacity) [G].

**Data Structures:**
- **Sheet Buffer:** A 2D array aligned with the image plane [G]. Stores accumulated color and opacity contributions for pixels covered by the current slab's kernel sections [G].
- **Compositing Buffer:** Accumulates the final result from the sheet buffers [G].

**Steps:**
1. **Slab Selection:** Define a slab of volume data bounded by two planes parallel to the image plane [G]. The thickness of the slab determines the granularity of the approximation [G].
2. **Footprint Mapping:** For each voxel or point within the current slab, compute its 2D footprint on the image plane [G]. This requires multiple footprint rasterizations per point [S1, unofficial].
3. **Kernel Section Extraction:** Extract the section of the splatting kernel that lies within the current slab [G]. This section is a 2D slice of the 3D kernel, weighted by the slab intersection [G].
4. **Rasterization into Sheet Buffer:** Rasterize the extracted kernel sections into the image-aligned sheet buffer [G]. Each pixel in the sheet buffer accumulates the contribution of the kernel section using standard alpha compositing rules (over operator) [G].
5. **Advance Slab:** Move the slab along the viewing axis to cover the next portion of the volume [G].
6. **Composite Sheet Buffers:** After all slabs are processed, composite the results from the sheet buffers into the final image [S1, unofficial].

**Formulas:**
The contribution of a voxel $i$ to a pixel $p$ in the sheet buffer is given by:
$$ C_{p} = C_{p} \cdot (1 - \alpha_{i}) + c_{i} \cdot \alpha_{i} $$
$$ \alpha_{p} = \alpha_{p} + \alpha_{i} \cdot (1 - \alpha_{p}) $$
where $C_{p}$ and $\alpha_{p}$ are the color and opacity in the sheet buffer, and $c_{i}$ and $\alpha_{i}$ are the color and opacity contribution from the kernel section of voxel $i$ [G].

**Parameters:**
- Slab thickness: Not specified in sources. Smaller slabs reduce popping but increase overhead [G].
- Kernel width: Standard splatting kernel width [G].

**Edge Cases:**
- **Popping:** Occurs when the compositing axis switches abruptly, e.g., at 45° view angles [S1, unofficial]. This method avoids it by maintaining image alignment [G].
- **Multiple Rasterizations:** Requires multiple footprint rasterizations per point, which can be computationally expensive [S1, unofficial].

## Subtopics

### [Image-aligned Splatting](13640-image-aligned-splatting.md)
Eliminates popping by aligning compositing sheets with the image plane [G]. Solves discontinuity issues by advancing a slab and projecting intersecting kernel slices [G]. More accurate than image-parallel methods [G].

### [Image-Parallel Sheet Buffer Splatting](21326-image-parallel-sheet-buffer-splatting.md)
Maintains sheet buffers parallel to the image plane but accumulates pre-integrated kernel sections within fixed-width slicing slabs [G]. Approximates the discrete volume rendering integral more closely by compositing kernel parts along the viewing axis [G].

## Operating characteristics
- **Time Complexity:** Higher than axis-aligned methods due to multiple footprint rasterizations per point and the overhead of managing image-aligned buffers [G].
- **Memory Complexity:** Requires storage for sheet buffers aligned with the image plane [G].
- **Strengths:** Eliminates popping artifacts; provides accurate reconstruction [G].
- **Limitations:** Computational cost of multiple rasterizations; complexity in implementation [G].
- **When to use:** When visual quality is critical and popping artifacts are unacceptable [G].
- **When not to use:** When performance is paramount and slight artifacts are tolerable [G].

## Background
Originated from work by Mueller in 1998, as indicated by the reference to "Mueller '98" in the sources [S1, unofficial]. It is part of the evolution of splatting methods to address view-dependent artifacts [G].

## Sources
[S1] Volumetric Points - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/volPts.pdf, fetched 2026-10-29 (unofficial)
