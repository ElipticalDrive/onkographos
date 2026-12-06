# Cone-beam Backprojection

Also called: Direct Backprojection, direct reconstruction of 3D volume from 2D projections

## Overview
Cone-beam backprojection is an algorithm for the direct reconstruction of a 3D volume model from a set of 2D projections (e.g., X-ray projections) without requiring axial movement of the scanned sample [S2]. It differs from parallel-beam methods by accounting for the divergent geometry of the source and detector, effectively "stretching" or interpolating 2D projection images to a focal point in 3D space and accumulating the intersecting volume fractions [S2].

## How it works
The method reconstructs a 3D volume by mapping projection weights to volume expansion coefficients, building on the general [Back-projection](2450-back-projection.md) framework [G]. The process involves placing a virtual detector and focus point in 3D space exactly as they were during the scanning process, stretching the 2D projection image to the focal point, and adding the fraction of the cone beam that intersects the reconstruction area to the volume buffer [S2]. This is repeated for every available projection [S2].

Two primary implementation approaches exist: voxel-driven and ray-driven [S2].

### Voxel-driven Cone-beam Backprojection
This approach starts from the voxel volume buffer [S2]. For every voxel, a virtual ray is sent from the focal point through the voxel to determine which pixel of the current projection contributes to that voxel [S2].

**Inputs:**
- Volume grid dimensions $(N_x, N_y, N_z)$ and voxel size [G].
- Set of 2D projection images [S2].
- Geometry: Focal point position, detector plane orientation and position [S2].

**Data Structures:**
- 3D array `volume[N_x][N_y][N_z]` initialized to zero [G].
- Projection images stored as 2D arrays [S2].

**Steps:**
1. Initialize `volume` to zero [G].
2. For each projection image $P$ in the set:
3. For each voxel $v$ at coordinates $(x, y, z)$ in `volume`:
4. Construct a ray origin at the focal point $F$ and direction vector $\vec{d}$ pointing through voxel $v$ [G].
5. Intersect this ray with the virtual detector plane to find the intersection point $(u, v)$ [G].
6. Sample the intensity $I$ from projection image $P$ at $(u, v)$ [G].
7. If the intersection is within the detector bounds, add $I$ to `volume[x][y][z]` [G].

**Pitfalls:**
- Ray density weighting must be explicitly implemented to avoid intensity artifacts [S2].
- Theoretically, weighting can be ignored if the focal point is far from the volume, as rays become nearly parallel [S2].

### Ray-driven Cone-beam Backprojection
This approach casts virtual rays from every pixel of every projection towards the focal point [S2]. The intersecting sections with the destination voxel volume buffer are added to it [S2].

**Inputs:**
- Set of 2D projection images [S2].
- Volume grid dimensions and voxel size [G].
- Geometry: Focal point position, detector plane orientation and position [S2].

**Data Structures:**
- 3D array `volume[N_x][N_y][N_z]` initialized to zero [G].
- Projection images stored as 2D arrays [S2].

**Steps:**
1. Initialize `volume` to zero [G].
2. For each projection image $P$:
3. For each pixel $p$ at coordinates $(u, v)$ in $P$:
4. Construct a ray origin at the pixel location on the detector plane and direction vector $\vec{d}$ pointing towards the focal point $F$ [G].
5. Calculate ray-box intersections for the ray against the voxel volume bounding box [S2].
6. Rasterize (voxelize) the ray segment inside the volume [S2].
7. For each voxel $v$ intersected by the ray, add the pixel intensity $P[u][v]$ to `volume[v]` [G].

**Pitfalls:**
- If projections are not high resolution, some voxels might be missed entirely or hit only a few times, causing high noise [S2].
- This often requires massive upsampling of projections, which decimates reconstruction speed [S2].
- The method unintentionally applies ray density weighting, giving higher average intensity to volume areas closer to the focal point where rays are denser [S2].

## Subtopics

### Voxel-driven variant
A backprojection approach starting from the voxel volume buffer, where a virtual ray is sent from the focal point through each voxel to determine which pixel of the current projection contributes to that voxel [S2]. It produces a clean result for any resolution of the volume and projection but requires explicit implementation of ray density weighting [S2].

### Ray-driven variant
A backprojection approach where virtual rays are cast from every pixel of every projection towards the focal point, and the intersecting sections with the destination voxel volume buffer are added to it [S2]. It offers speed and simplicity but suffers from noise if projections are low resolution and unintentionally applies ray density weighting [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Direct reconstruction without axial movement; simple geometric interpretation [S2].
- **Limitations:** Ray-driven method requires high-resolution projections to avoid noise; voxel-driven method requires explicit density weighting [S2].
- **When to use:** Not given in the sources.

## Background
The method was described in the context of a backprojection tool built in BDS 2006 Turbo C++ for Windows XP/7, capable of loading projection images defined by an INI file, performing filtering, backprojection, and volume raycasting [S2]. It is used in software like 3D Slicer [S2]. Feldkamp's algorithm is cited as a practical cone-beam algorithm (Feldkamp, Davis, and Kress, JOSA A, 1984) [S1]. Grangeat's method is cited as a more accurate cone-beam method based on the first derivative of the Radon transform (Grangeat, 1991) [S1]. Modern texture-mapping hardware has been shown to accelerate these algorithms, providing speed improvements around three orders of magnitude over uniprocessor implementations [S1].

## Sources
[S1] Tomographic image reconstruction and rendering with texture-mapping hardware, https://doi.org/10.1117/12.179259, fetched 2026-10-26
[S2] Cone-beam backprojection tool, https://elektronika.kvalitne.cz/SW/graphics/cone_beam_backprojection/cone_beam_backprojection_eng.html, fetched 2026-10-29
