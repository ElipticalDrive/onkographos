# Multi-texture Mapping Splatting

Also called: Accelerating splatting algorithm based on multi-texture mapping, Hardware Compositing Splatting, SGI VGX Splatting, Texture Mapped Splatting, Texture-mapped Splatting (Crawfis and Max, Yagel et al.)

## Overview
Multi-texture mapping splatting accelerates footprint-based volume rendering by dividing the volume data into texture slices along the primary viewing direction, projecting voxels to these slices, and blending them using hardware-assisted multi-texture mapping to reduce depth sorting complexity [S1]. It sets itself apart from standard splatting by offloading the per-voxel footprint evaluation and compositing to graphics hardware via texture mapping, and from octree-based splatting by providing smoother reconstruction and lower overhead when many small splats are used [S3, unofficial].

## How it works
**Inputs:** A regular 3D volume dataset (scalar or vector field), a volume reconstruction kernel $h_v$, and a number of texture slices $n$.
**Outputs:** A 2D image composed of blended texture slices.

**Data Structures:**
1.  **Footprint Lookup Table:** A 2D table storing the pre-computed footprint function values. The footprint is defined as the integral of the volume reconstruction kernel $h_v$ over the z-axis:
    $$ \text{footprint}(x, y) = \int_{-\infty}^{\infty} h_v(x, y, z) \, dz $$
    This reduces the 3D kernel evaluation to a 2D lookup [S1].
2.  **Texture Slices:** $n$ parallel planes aligned with the view plane. Each texture point is in RGBA mode. The original alpha value of every point is zero. The number of points in the x and y directions is equivalent across all slices [S1].
3.  **Kernel Texture Map:** Stores the 2-D splat, which is the line integral of the 3-D reconstruction kernel along rays perpendicular to the projection plane. For scalar fields, this is an intensity/opacity texture map [S3, unofficial]. The kernel used is a $C^1$ piecewise cubic function of 3-D radius, which optimally reconstructs a flat field from constant data values at the 3-D integer lattice [S3, unofficial].
4.  **Vector Texture Map (Optional):** For vector fields, an anisotropic texture indicating vector direction is stored. This texture is windowed (multiplied by a window function similar to the scalar reconstruction filter) so that adjacent samples blend together. Since hardware could not multiply two separate textures before compositing, the windowed version is stored directly in the texture map [S3, unofficial].

**Steps:**

1.  **Preprocessing:**
    *   Compute the footprint function $\text{footprint}(x, y)$ by integrating the volume reconstruction kernel $h_v$ over the z-axis and store it in a lookup table [S1].
    *   If rendering vector fields, create the windowed anisotropic texture map [S3, unofficial].
    *   For animation, store windowed versions of the texture in sixteen different translations and cycle between them [S3, unofficial].

2.  **Dividing Volume Data:**
    *   Divide the volume data into $n$ texture slices along the primary viewing direction (z-axis). Let $z'_{max}$ and $z'_{min}$ be the maximum and minimum z-values respectively. The slices are indexed $i$ from $0$ to $n-1$ [S1].
    *   Voxels with the same z-coordinate belong to the same layer [S1].

3.  **Projecting Voxels:**
    *   Traverse voxels in front-to-back order within each segmented region based on depth z [S1].
    *   Project each voxel $i$ onto the texture slice plane. The contribution of a voxel $i$ to a point $(x, y)$ in the texture slice is calculated by integrating the kernel over z, which reduces to a footprint lookup:
        $$ \text{Contribution}_i(x, y) = \rho(i) \int_{-\infty}^{\infty} h_v(i_x - x, i_y - y, z) \, dz $$
        where $\rho(i)$ is the density/value of voxel $i$ [S1].
    *   To avoid popping and splatting overlay artifacts, voxels are projected directly onto the texture slice plane rather than the screen plane [S1].
    *   For each sample data point, composite in hardware a polygon which accesses the kernel texture map. Arrange for the polygon to always face the viewer so that the texture is not foreshortened [S3, unofficial].
    *   For vector fields, rotate the texture direction by changing the orientation of the polygon accessing the texture map [S3, unofficial].

4.  **Blending Texture Slices:**
    *   All texture slices compose the final image by blending.
    *   Corresponding points in different slices are blended one by one using the over operator (front-to-back compositing) consistent with the voxel projection order:
        $$ C_{out} = C_{in} \alpha_{in} + C_{now} \alpha_{now} (1 - \alpha_{in}) $$
        $$ \alpha_{out} = \alpha_{in} + \alpha_{now} (1 - \alpha_{in}) $$
        where $C$ is color and $\alpha$ is opacity [S1].

**Parameters:**
*   $n$: The number of texture slices used to segment the volume data. It determines the granularity of the division and the number of blending passes [S1].

**Edge Cases and Pitfalls:**
*   **Popping/Overlay Artifacts:** Avoided by projecting voxels directly onto the texture slice plane rather than the screen plane, and ensuring blending is performed in front-to-back order consistent with the voxel projection order [S1].
*   **Hardware Limitations:** Early hardware could not multiply two separate textures before compositing, necessitating the pre-multiplication of the window function into the texture map for vector fields [S3, unofficial].

## Operating characteristics
**Time Complexity:**
The time complexity of depth sorting for the divided dataset is $O(A) = \sum_{k=1}^{n} n_k \log n_k$, where $n_k$ is the number of samples in slice $k$. This is strictly less than the complexity of sorting the whole dataset $O(B) = n \log n$, because $\sum n_k \log n_k < \sum n_k \log n = n \log n$ [S1].

**Memory Complexity:**
Requires storage for $n$ texture slices, each with RGBA components, plus the footprint lookup table and kernel textures [S1][S3, unofficial].

**Performance:**
*   Faster than octree splats using piecewise linear approximations when many small splats are used, because the per-polygon overhead outweighs the texturing cost [S3, unofficial].
*   Provides smoother reconstruction compared to octree splats [S3, unofficial].
*   SGI VGX hardware implementation rendered cloud data at HDTV resolution (1920 x 1035) in approximately 30-60 seconds on an SGI Personal Iris 4D/35 [S3, unofficial].

**Strengths:**
*   Accelerates footprint-based splatting using hardware texture mapping and compositing [S1].
*   Reduces depth sorting complexity by segmenting the volume [S1].
*   Smooth reconstruction for scalar and vector fields [S3, unofficial].

**Limitations:**
*   Requires hardware support for texture mapping and compositing [S1][S3, unofficial].
*   Limited by the inability of some hardware to multiply separate textures during compositing, requiring pre-computation of windowed textures [S3, unofficial].

## Background
This technique was developed to accelerate volume rendering by exploiting hardware texture mapping and compositing capabilities. It builds on the footprint splatting method [S1]. Specific implementations were developed for the SGI VGX graphics rendering system, where researchers stored intensity/opacity texture maps of reconstruction kernels and windowed directional vector textures to composite polygons in hardware [S3, unofficial]. It is also associated with the work of Crawfis and Max, and Yagel et al., who used texture mapping hardware to quickly render splats represented as textures mapped to polygons [S2, unofficial].

## Sources
[S1] An accelerating splatting algorithm based on multi-texture mapping for volume rendering, https://doi.org/10.1145/1174429.1174464, fetched 2026-11-05
[S2] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
[S3] New techniques in 3D scalar and vector field visualization, https://digital.library.unt.edu/ark:/67531/metadc1384657/?q=volume splatting, fetched 2026-10-28 (unofficial)
