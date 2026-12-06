# View-Oriented Planes Technique
Also called: Planos orientados a la visión
## Overview
The View-Oriented Planes Technique is a volume rendering method that covers the entire data volume with a fixed number of oriented planes [S1, unofficial]. It differs from its parent [Plane Slicing](845-plane-slicing.md) by using view-oriented planes instead of axis-aligned ones, and from [MC Slicing](15782-mc-slicing.md) by relying on a fixed plane count rather than isosurface extraction [S1, unofficial].
## How it works
**Inputs and outputs:**
- Input: Volume dimensions $W, H, D$ in voxels [S1, unofficial].
- Output: A set of planes covering the volume [S1, unofficial].

**Data structures:**
- A list of $N$ planes. The exact geometric definition of the plane parameters (normal, distance) is not given in the sources.

**Steps:**
1. Calculate the minimum number of planes required to intercept all possible voxels when the volume is rotated to its maximum plane size [S1, unofficial]. The formula is:
   $$ N_{min} = \sqrt{W^2 + H^2 + D^2} $$
   [S1, unofficial]
2. Determine the actual number of planes $N$ [S1, unofficial]. The sources indicate that $N$ must be at least $N_{min}$ to ensure all voxels are intercepted [S1, unofficial]. In the test configuration, $N=400$ was used for a volume of $181 \times 217 \times 181$ [S1, unofficial].
3. Generate the planes to cover the volume. The planes are oriented to the view. The exact algorithm for distributing these planes in 3D space is not given in the sources.
4. Render the planes using standard rasterization techniques, including texture mapping and blending [S1, unofficial].

**Parameters:**
- Number of planes $N$: Must be $\ge \sqrt{W^2 + H^2 + D^2}$ [S1, unofficial]. Typical value in tests: 400 for a $181 \times 217 \times 181$ volume [S1, unofficial].

**Edge cases and pitfalls:**
- Insufficient optimizations lead to low performance [S1, unofficial].
- High number of memory accesses makes alpha testing gains negligible [S1, unofficial].
- Increasing the number of planes improves image quality but significantly reduces speed due to increased fragments, memory accesses, and blending operations [S1, unofficial].
- Zoom level affects performance: higher zoom decreases frames per second [S1, unofficial].
- Interpolation choice impacts memory access: trilinear interpolation requires eight texture accesses per sample, while bilinear requires four [S1, unofficial].
## Subtopics

### [Multi-plane images (MPI)](21796-multi-plane-images-mpi.md)
Multi-plane images (MPI) approximate the plenoptic function by dividing it into successive planes that store color and transparency information. This representation enables fast and photorealistic novel view synthesis. It builds on [View-Oriented Planes Technique](1781-view-oriented-planes-technique.md) by organizing the scene into a fixed set of successive planes.

## Operating characteristics
**Time and memory complexity:**
- Not given in the sources.

**Measured performance:**
- The technique offers the lowest performance among compared methods due to insufficient optimizations [S1, unofficial].
- Using 400 planes for a $181 \times 217 \times 181$ volume significantly reduces speed [S1, unofficial].
- Performance decreases notably with higher zoom levels [S1, unofficial].

**Strengths and limitations:**
- Strength: Can achieve acceptable image quality with sufficient planes [S1, unofficial].
- Limitation: Low performance due to high memory access and blending overhead [S1, unofficial].

**When to use it and when not:**
- Not given in the sources.
## Background
The technique is documented in a thesis titled "Texture Mapping Based Volume Rendering" [S1, unofficial]. It is presented as one of several volume rendering techniques, compared against others in terms of performance and image quality [S1, unofficial].
## Sources
[S1] Texture Mapping Based Volume Rendering, https://www.ciroduran.com/files/Tesis.pdf, fetched 2026-10-29 (unofficial)
