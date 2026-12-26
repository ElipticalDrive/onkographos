# Shear-Warp Algorithm

Also called: Lacroute-Levoy algorithm, Lacroute and Levoy Method, Shear Warp Factorization

## Overview
The Shear-Warp Algorithm is a fast, software-based hybrid volume rendering technique that reduces the number of resampling passes from three to two by factorizing the viewing transformation matrix into a 3D shear and a 2D warp [S1, unofficial][S2][S3, unofficial]. It solves the problem of efficient memory access and interpolation in arbitrary viewing angles by transforming the volume into a "sheared object space" where viewing rays are parallel to a coordinate axis, enabling efficient slice-by-slice compositing [S3, unofficial][S23, unofficial]. Unlike full image-order ray casting which requires trilinear interpolation for every sample, Shear-Warp substitutes this with bilinear interpolation within slices, significantly reducing computational cost [S12, unofficial][S9, unofficial]. It is distinct from texture-based warp methods by avoiding hardware texture memory limits and OpenGL dependencies, making it suitable for pure software implementations or clusters without dedicated graphics cards [S1, unofficial].

## How it works
The algorithm operates in three main phases: Permutation, Shear/Compositing, and Warp [S3, unofficial][S4, unofficial]. It assumes a volume dataset $V$ with dimensions $W \times H \times D$ (width, height, depth) and a viewing transformation matrix $M_{view}$ [G].

### Inputs and Outputs
*   **Input:** Volume data $V$ (density/opacity values), Transfer Function $TF$ (mapping density to color $C$ and opacity $\alpha$), Viewing Matrix $M_{view}$, Screen resolution $(W_{screen}, H_{screen})$ [G].
*   **Output:** Final 2D image $I_{final}$ of size $W_{screen} \times H_{screen}$ [G].

### Data Structures
1.  **Volume Data:** Stored as a 3D array or 3D texture [S10, unofficial]. For optimization, it may be pre-computed into Run-Length Encoded (RLE) structures for the three principal axes (X, Y, Z) to skip transparent voxels [S3, unofficial][S30, unofficial].
2.  **Intermediate Image ($I_{inter}$):** A 2D buffer storing the composited result in sheared object space [G].
3.  **Shade Table:** A lookup table mapping voxel density to pre-shaded color and opacity, used if the transfer function is fixed [S30, unofficial].

### Step 1: Permutation ($P$)
Determine the principal viewing axis. The axis of the volume most aligned with the view direction $v_o$ is chosen as the slicing direction (Z-axis in the intermediate system) [S2][S3, unofficial].
*   Compute view direction $v_o$ from $M_{view}$:
    $$ v_o = \begin{bmatrix} m_{12}m_{23} - m_{22}m_{13} \\ m_{21}m_{13} - m_{11}m_{23} \\ m_{11}m_{22} - m_{21}m_{12} \end{bmatrix} $$
    where $m_{ij}$ are elements of $M_{view}$ [S10, unofficial][S35, unofficial].
*   Select the axis with the largest absolute component in $v_o$ to minimize shear [S23, unofficial].
*   Construct permutation matrix $P$ to reorder volume axes so the principal axis becomes the Z-axis [S3, unofficial][S23, unofficial].

### Step 2: Shear and Compositing
Transform the volume into sheared object space and composite slices into $I_{inter}$ [S20, unofficial].

#### 2.1 Compute Shear Matrix ($S$)
For parallel projection, the shear matrix $S_{par}$ is:
$$ S_{par} = \begin{pmatrix} 1 & 0 & s_x & 0 \\ 0 & 1 & s_y & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix} $$
where $s_x = -v_{o,x}/v_{o,z}$ and $s_y = -v_{o,y}/v_{o,z}$ [S3, unofficial][S10, unofficial].

For perspective projection, an additional scaling component $s'_w$ is required:
$$ S_{persp} = \begin{pmatrix} 1 & 0 & s'_x & 0 \\ 0 & 1 & s'_y & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & s'_w & 1 \end{pmatrix} $$
where $s'_x, s'_y, s'_w$ are derived from the perspective view matrix components [S3, unofficial][S39, unofficial].

#### 2.2 Resample and Composite
Iterate through each slice $z$ of the permuted volume from front to back relative to the viewer [S2].
1.  **Shear the Slice:** Translate the slice coordinates by $(z \cdot s_x, z \cdot s_y)$ [S3, unofficial]. For perspective, also scale each slice by a depth-dependent factor [S3, unofficial][S39, unofficial].
2.  **Resample:** For each pixel $(i, j)$ in the intermediate image corresponding to the slice, sample the volume using bilinear interpolation within the slice plane [S3, unofficial][S9, unofficial]. The sampling interval $\Delta s$ is view-dependent:
    $$ \Delta s = \sqrt{(dx/dz)^2 + (dy/dz)^2} + 1 $$
    where $[dx, dy, dz]^T$ is the normalized viewing vector [S27, unofficial].
3.  **Composite:** Accumulate the sample $(C_{slice}, \alpha_{slice})$ into the intermediate image using front-to-back alpha compositing (Porter-Duff over operator) [S3, unofficial][S15, unofficial]:
    $$ C_{new} = C_{slice} \cdot \alpha_{slice} + C_{accum} \cdot (1 - \alpha_{slice}) $$
    $$ \alpha_{new} = \alpha_{slice} + \alpha_{accum} \cdot (1 - \alpha_{slice}) $$
    Early ray termination can be used: if $\alpha_{accum} \ge 1.0$, stop processing further slices for that pixel [S3, unofficial][S20, unofficial].

#### 2.3 Translation Offsets
To align the intermediate image with the screen, compute translation offsets $T_i, T_j$ based on shear signs and volume depth $K_{max}$:
$$ T_i = -s_x \cdot K_{max}, \quad T_j = -s_y \cdot K_{max} $$
These offsets apply regardless of the signs of $s_x$ and $s_y$ [S9, unofficial].

### Step 3: Warp ($M_{warp2D}$)
Transform the intermediate image $I_{inter}$ to the final screen image $I_{final}$ [S17, unofficial].
1.  Compute the 2D warp matrix: $M_{warp2D} = M_{view} \cdot P \cdot S^{-1}$ (projected to 2D) [S23, unofficial]. Note that some sources define it as $M_{warp2D} = M_{view} \cdot S^{-1}$ [S35, unofficial].
2.  For each screen pixel $(u, v)$, map to intermediate coordinates $(i, j)$ using $M_{warp2D}$ [S13, unofficial].
3.  Resample $I_{inter}$ at $(i, j)$ using bilinear interpolation to get $(C_{final}, \alpha_{final})$ [S3, unofficial][S9, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shear_warp_render(volume, m_view, screen_w, screen_h, transfer_func):
    # Volume dimensions
    D, W, H = len(volume), len(volume[0]), len(volume[0][0])
    
    # 1. Permutation & View Direction
    m11, m12, m13 = m_view[0][0], m_view[0][1], m_view[0][2]
    m21, m22, m23 = m_view[1][0], m_view[1][1], m_view[1][2]
    m31, m32, m33 = m_view[2][0], m_view[2][1], m_view[2][2]
    
    vx = m12 * m23 - m22 * m13
    vy = m21 * m13 - m11 * m23
    vz = m11 * m22 - m21 * m12
    
    # Assume Z is principal axis (permuted)
    # 2. Shear Parameters
    sx = -vx / vz
    sy = -vy / vz
    is_perspective = False # Simplified for parallel projection
    
    # 3. Shear and Compositing
    # Intermediate image buffer [w][h][4] (RGBA)
    inter_img = [[[0.0]*4 for _ in range(screen_h)] for _ in range(screen_w)]
    
    # Compute translation to center the sheared volume in the intermediate image
    t_x = -sx * (D / 2.0)
    t_y = -sy * (D / 2.0)
    
    # Iterate slices front-to-back (assuming Z increases away from viewer)
    for z in range(D):
        shear_x = z * sx + t_x
        shear_y = z * sy + t_y
        scale = 1.0
        if is_perspective:
            # Placeholder: scale would be 1.0 / (1.0 + z * s_prime_w)
            pass 
            
        for j in range(screen_h):
            for i in range(screen_w):
                # Map intermediate image pixel (i, j) to volume coordinates in slice z
                x = i - shear_x
                y = j - shear_y
                
                # Check bounds and sample
                if 0 <= x < W and 0 <= y < H:
                    # Bilinear interpolation placeholder: use nearest neighbor for simplicity
                    x_int, y_int = int(x), int(y)
                    density = volume[z][y_int][x_int]
                    color, alpha = transfer_func(density)
                    
                    # Front-to-back compositing
                    acc_color = inter_img[i][j][:3]
                    acc_alpha = inter_img[i][j][3]
                    
                    new_alpha = alpha + acc_alpha * (1.0 - alpha)
                    new_color = [
                        color[0]*alpha + acc_color[0]*(1.0-alpha),
                        color[1]*alpha + acc_color[1]*(1.0-alpha),
                        color[2]*alpha + acc_color[2]*(1.0-alpha)
                    ]
                    
                    inter_img[i][j] = new_color + [new_alpha]
                    
                    if new_alpha >= 1.0:
                        break

    # 4. Warp to Screen
    final_img = [[[0.0]*4 for _ in range(screen_h)] for _ in range(screen_w)]
    
    # Compute Warp Matrix M_warp2D
    # M_warp2D = M_view * P * S^-1 (projected to 2D) [S23, unofficial]
    # For parallel projection, this simplifies to a 2D affine transform
    warp_a00, warp_a01, warp_a02 = 1.0, 0.0, 0.0
    warp_a10, warp_a11, warp_a12 = 0.0, 1.0, 0.0
    
    for j in range(screen_h):
        for i in range(screen_w):
            # Map screen coordinates to intermediate image coordinates
            u = warp_a00 * i + warp_a01 * j + warp_a02
            v = warp_a10 * i + warp_a11 * j + warp_a12
            
            if 0 <= u < screen_w and 0 <= v < screen_h:
                # Bilinear interpolation of intermediate image
                u0, v0 = int(u), int(v)
                u1, v1 = min(u0+1, screen_w-1), min(v0+1, screen_h-1)
                dx, dy = u - u0, v - v0
                
                c00 = inter_img[u0][v0]
                c10 = inter_img[u1][v0]
                c01 = inter_img[u0][v1]
                c11 = inter_img[u1][v1]
                
                c0 = [c00[k]*(1-dx) + c10[k]*dx for k in range(4)]
                c1 = [c01[k]*(1-dx) + c11[k]*dx for k in range(4)]
                final_img[i][j] = [c0[k]*(1-dy) + c1[k]*dy for k in range(4)]
                
    return final_img
```

### Edge Cases and Pitfalls
*   **45-Degree Artifacts:** Stair-casing artifacts appear when the viewing angle is near 45 degrees to the volume axes, as the shear becomes large and interpolation errors accumulate [S1, unofficial][S7, unofficial].
*   **Perspective Scaling:** For perspective projection, each slice must be scaled individually [S23, unofficial].
*   **Memory Coherency:** The algorithm relies on accessing volume data in storage order [S2].
*   **Polygon Embedding:** Embedding polygons into the rendered volume is difficult due to the mismatch between pixels in the base plane and the image plane [S2].

## Subtopics

### [Parallel Perspective Shear-Warp Rendering](802-parallel-perspective-shear-warp-rendering.md)
Parallel Perspective Shear-Warp Rendering is a distributed volume rendering technique that parallelizes the compositing step of the perspective shear-warp algorithm across multiple nodes using Message Passing Interface (MPI). It solves the problem of rendering high-resolution perspective volumes on distributed memory clusters by offloading the computationally expensive 2D warping step to the graphics hardware of a remote display machine. Unlike parallel projection methods that distribute volume data, this method requires every node to hold a full copy of the volume, partitioning the intermediate image scanlines instead. It is distinct from hardware-based texture mapping approaches by avoiding OpenGL extension dependencies and texture memory limits, making it suitable for clusters without dedicated graphics cards.

### [CPU-based Shear-Warp](1161-cpu-based-shear-warp.md)
CPU-based Shear-Warp is a software implementation of the Shear-Warp algorithm. It accelerates volume rendering by compressing voxel data into run-length encoded (RLE) structures to skip empty voxels during the traversal phase. Unlike the original Shear-Warp proposal which suggested 3D data structures like octrees, this method relies exclusively on 1D RLE compression per axis. It is significantly slower than GPU-based counterparts, limiting its practical use to lower sampling rates.

### [Permutation Proof for Projection and Warp](1702-permutation-proof-for-projection-and-warp.md)
A mathematical proof demonstrating that the projection matrix $P$ and warp matrix $W$ can be permuted (applied as $W \cdot P \cdot S$ instead of $P \cdot W \cdot S$) in the perspective shear-warp algorithm, provided specific constraints on $W$ are met. This property is a basic premise for the perspective projection shear-warp algorithm.

### [Spatially Partitioned Shear-Warp Method](3481-spatially-partitioned-shear-warp-method.md)
The Spatially Partitioned Shear-Warp Method is a parallel volume rendering technique that partitions a 3D volume dataset into axis-aligned sub-volumes, renders each independently into intermediate baseplanes using the shear-warp factorization, composites these baseplanes using a binary tree to resolve occlusion, and finally warps the result to the image plane. It distinguishes itself from its sibling, the Distributed Data Volume Rendering via Shear-Warp Factorisation, by explicitly defining a hierarchical rendering tree with configurable branching factors and specific optimizations for network transfer (window-encoding, RLE) and memory storage (multi-order copies) to handle large datasets on distributed clusters. Unlike standard shear-warp which processes the whole volume, this method allows view-independent partitioning, meaning the volume is partitioned once in object coordinates and can be rendered from any viewing direction without repartitioning.

### [Optimization Technique](7922-optimization-technique.md)
Optimization techniques in shear-warp rendering address performance bottlenecks by accelerating visibility testing [1906-warped-isosurface-extraction.md], accelerating volume rotation [2006-fast-volume-rotation-using-binary-shear-warp-factorization.md], and maintaining frame rate stability. Unlike the base [Shear-Warp Algorithm](4304-shear-warp-algorithm.md) which decomposes viewing transformations to facilitate interpolation, these methods introduce structural changes such as warped plane projections for culling, binary mask-based rotation, or dynamic resolution scaling to maintain interactive frame rates [G].

#### Software Warp
A warp implementation that computes the final 2D image using a pure software algorithm and pastes it to the viewport [S39, unofficial]. Parallel Warp Operations require 4 multiplications and 4 additions (8 FLOPs) per pixel, while Perspective Warp Operations require 6 multiplications, 6 additions, and 2 divisions (14 FLOPs) [S39, unofficial]. Software warp does not allow automatic object ordering; the programmer must choose to draw the volume before or after polygons, which is incorrect for intersecting polygons [S39, unofficial]. It is faster than texture-based warp for small images due to texturing hardware overhead, but slower for large images [S39, unofficial].

#### GPU-Accelerated On-the-Fly Deskewing
An open-source software package that transforms the display of Oblique Plane Microscopy (OPM) imaging data in real time to produce a live extended depth of field projection, correcting the distorted coordinate frame [S32, abstract only, unofficial]. It utilizes GPU acceleration and multiprocessing to achieve processing rates of several Hz [S32, abstract only, unofficial].

#### 4D Shear-Warp with RLE
An extension of the Shear-Warp algorithm into 4D by Anagnostou, using Run-Length Encoding (RLE) to handle time-variant data [S21, unofficial]. It inserts a new run block into the data structure whenever a change is detected over time and composites the rendered run block with partial rays of temporally-unchanged volume portions [S21, unofficial].

## Operating characteristics
*   **Performance:** Enables frame rates in excess of 10 frames/s on current PC processors for a 128^3 volume [S21, unofficial]. Original implementation needed one second for orthographic projection and three seconds for perspective projection on an SGI Indigo R4000 rendering a 256x256 viewport [S1, unofficial].
*   **Strengths:** Fast software implementation [S3, unofficial], memory coherency [S2], efficient bilinear interpolation [S3, unofficial], and support for early ray termination [S3, unofficial].
*   **Limitations:** Artifacts at 45-degree viewing angles, difficulty embedding polygons, quality limited by warp step interpolation [S1, unofficial][S2].

## Background
The Shear-Warp Algorithm was proposed by Lacroute and Levoy in 1994 [S6, unofficial][S7, unofficial][S31]. It was developed as a fast software implementation for volume rendering, reducing the number of resampling passes from three to two [S1, unofficial]. The algorithm combines the advantages of image-order and object-order rendering by factorizing the viewing transformation into shear, warp, and permutation matrices [S3, unofficial]. It has been used in commercial systems like VolumePro 500 [S2][S37, unofficial] and is considered one of the fastest purely software-based volume rendering algorithms [S9, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Shear-image order ray casting volume rendering, https://doi.org/10.1145/641480.641510, fetched 2026-10-31
[S3] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S4] Direct Volume Rendering Data, https://www.scribd.com/document/1050958395/Direct-Volume-Rendering-Data, fetched 2026-10-25 (unofficial)
[S5] Visualization Lecture 11: VolVis Part 5-The Shear Warp Algorithm, Run Length Encoding, https://www.youtube.com/watch?v=IgwFJ1x_YbY, fetched 2026-10-27 (unofficial)
[S6] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S7] NASA Technical Reports Server (NTRS) 19970021689: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970021689, fetched 2026-10-26 (unofficial)
[S8] NASA Technical Reports Server (NTRS) 19970022121: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970022121, fetched 2026-10-26 (unofficial)
[S9] Shear-warp factorization volume rendering visualization system, https://archive.org/details/0162018299360, fetched 2026-10-26 (unofficial)
[S10] GPU-Based Volume Rendering for Medical Imagery, https://inria.hal.science/inria-00461484v1, fetched 2026-10-26 (unofficial)
[S11] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S12] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S13] examachine/promptspace, https://github.com/examachine/promptspace, fetched 2026-10-26 (unofficial)
[S14] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S15] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S16] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S17] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S18] Mastering Volume Rendering in CT Scans - numberanalytics.com, https://www.numberanalytics.com/blog/mastering-volume-rendering-ct-scans, fetched 2026-10-26 (unofficial)
[S19] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S20] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
[S21] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S22] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S23] PDF Shear-Warp Volume Rendering, https://www.cs.unh.edu/~cs880/lectureNotes/ShearWarp.pdf, fetched 2026-10-27 (unofficial)
[S24] Ray Casting Architectures for Volume Visualization, https://vcg.seas.harvard.edu/publications/19990101-ray-casting-architetures-for-volume-visualization/paper, fetched 2026-10-27
[S25] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S26] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S27] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S28] PDF Direct Volume Rendering, https://www.sci.utah.edu/~stevec/classes/cs5630/dvr.pdf, fetched 2026-10-27 (book)
[S29] (PDF) EWA volume splatting - ResearchGate, https://www.researchgate.net/publication/48546966_EWA_volume_splatting, fetched 2026-10-28 (unofficial)
[S30] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S31] PDF Fast Volume Rendering Using a Shear-warp Factorization of The Viewing ..., http://i.stanford.edu/pub/cstr/reports/csl/tr/95/678/CSL-TR-95-678.pdf, fetched 2026-11-04
[S32] Fast volume rendering using a shear-warp factorisation ... - ResearchGate, https://www.researchgate.net/publication/243763776_Fast_volume_rendering_using_a_shear-warp_factorisation_of_the_viewing_transform, fetched 2026-10-27 (abstract only, unofficial)
[S33] Fast Volume Rendering Using a Shear-Warp Factorization of the Viewing Transform [#LaLe##1#], https://www.cg.tuwien.ac.at/studentwork/VisFoSe98/ak/FoSe_Notes/node46.html, fetched 2026-10-27 (unofficial)
[S34] Volume ray casting techniques and applications using general purpose computations on graphics processing units, https://repository.rit.edu/cgi/viewcontent.cgi?article=6466&context=theses, fetched 2026-10-28 (unofficial)
[S35] GPU-Based Volume Rendering for Medical Imagery, https://scholarly.org/pdf/display/gpu-based-volume-rendering-for-medical-imagery, fetched 2026-10-28 (unofficial)
[S36] The Shear-Warp algorithm. Rendering a sliced volume is replaced by ..., https://www.researchgate.net/figure/The-Shear-Warp-algorithm-Rendering-a-sliced-volume-is-replaced-by-shearing-the-volume_fig1_228912978, fetched 2026-10-28 (unofficial)
[S37] Shear Warp, https://www.cg.tuwien.ac.at/courses/Visualisierung/2002-2003/Beispiel1/2-BrucknerSt-SeemannR/index.htm, fetched 2026-10-28 (unofficial)
[S38] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S39] The Perspective Shear-Warp Algorithm in a Virtual Environment., https://www.researchgate.net/publication/220943822_The_Perspective_Shear-Warp_Algorithm_in_a_Virtual_Environment, fetched 2026-10-29 (unofficial)
[S40] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S41] o,,ect Volume Rendering with Shading via Three- ..., https://ntrs.nasa.gov/api/citations/19970021689/downloads/19970021689.pdf?attachment=true, fetched 2026-10-29 (unofficial)
[S42] VTK: vtkOpenGLVolumeShearWarpMapper Class Reference, https://davis.lbl.gov/Manuals/VTK-4.5/classvtkOpenGLVolumeShearWarpMapper.html, fetched 2026-10-29
[S43] Introduction to volume rendering, https://slidetodoc.com/introduction-to-volume-rendering-presented-by-zvi-devir/, fetched 2026-10-29 (unofficial)
