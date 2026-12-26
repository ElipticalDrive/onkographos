# HKTex Chunking and Tiling
Also called: HKTex Rendering Efficiency
## Overview
This method optimizes the evaluation of Heat Kernel Textures (HKTex) during the rendering pipeline by processing surface queries in fixed-size batches and optionally tiling the image plane [S1]. It addresses GPU memory constraints inherent in evaluating texture fields for high-resolution meshes [S1]. It builds on [Texture Slicing Pipeline](13410-texture-slicing-pipeline.md).
## How it works
The method operates on the output of the HKTex generation phase, where texture parameters are defined by a set of kernel centers and eigenmodes on a mesh surface [S1].

**Inputs:**
- A set of $B$ surface points (or ray-surface intersections) requiring texture evaluation [S1].
- HKTex parameters: Kernel centers, eigenmode coefficients, and learnable scale $\tau$ [S1].

**Outputs:**
- Rendered pixel colors for the current batch or tile [S1].

**Data Structures:**
- Not given in the sources.

**Steps:**
1. **Chunking:** Divide the total set of $B$ surface points into chunks of size $N_{\text{chunk}} = 1024$ [S1].
2. **Evaluation:** For each chunk, evaluate the heat-kernel texture queries [S1].
3. **Tiling (Optional):** For final high-quality renderings, subdivide the image plane into crops of $32 \times 32$ pixels [S1].
4. **Denoising:** Apply the OptiX denoiser to the displayed renderings [S1]. This step is excluded from the ray-based training loss calculation [S1].

**Parameters:**
- Chunk size: 1024 surface points [S1].
- Tile size: $32 \times 32$ pixels [S1].
- Eigenmodes $K$: Empirically sufficient value is 256 [S1].

**Pitfalls:**
- **Lighting Baking:** When training against real photographs, ensure the PBR pipeline disentangles lighting, shadows, and view-dependent reflections [S1]. Optimizing only the albedo component against real images causes the model to incorrectly bake scene lighting into the diffuse color [S1].
- **Vertex Count Misconception:** The method is not constrained by the mesh vertex count [S1]. It can represent textures at resolutions higher than the mesh geometry, as demonstrated by fitting an image on a two-triangle rectangle with $K=3$ [S1].
## Subtopics

### HKTex Kernel Distribution and Scalability
HKTex kernels are distributed adaptively based on texture complexity rather than uniform mesh density [S1]. In test meshes with an average of $N \approx (9.6 \pm 19)$k vertices, the method uses an average of $S \approx (4.3 \pm 0.6)$k kernels [S1]. Approximately 49.8% of faces have no kernels, and 13.2% have only one [S1]. The average number of kernel centers per face is $4.8 \pm 7.1$, with a maximum of $70 \pm 123$ [S1]. This distribution proves that kernels move to locations that benefit texture quality most, allowing the method to outperform alternatives despite using fewer kernels than vertices [S1].

## Operating characteristics
- **Memory:** Memory usage is limited by chunking texture queries to 1024 points and tiling the final rendering buffer to $32 \times 32$ pixel crops [S1].
- **Performance:** Performance remains efficient for high-vertex meshes using a sparse kernel set, with $K=256$ eigenmodes providing sufficient control without excessive overhead [S1].
- **Limitations:** Direct editing of HKTex parameters is non-trivial due to the geodesic basis complexity, requiring baking to a dense point cloud, painting, and re-optimization [S1].
## Background
The chunking and tiling strategies are part of the Heat Kernel Textures (HKTex) method [S1]. The method was introduced in the paper "Heat Kernel Textures the Geodesic Gaussians That Do Not Splat" [S1].
## Sources
[S1] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29
