# Perspective Shear-Warp

Also called: Perspective S-W, Shear/Warp Projection, Shear-Warp with Perspective Projection, Shear-warp factorization for perspective projection, Perspective Projection Shear-Warp Rendering

## Overview
Perspective Shear-Warp is a volume rendering algorithm that extends the parallel Shear-Warp method [Parent](24-shear-warp.md) to handle perspective projections by introducing a distance-dependent scaling factor during the shear step [S4, S5, S9]. It solves the diverging-ray sampling problem inherent to perspective viewing by maintaining uniform sampling rates within slices [S4]. It sets itself apart from [Parallel Shear-Warp](5556-parallel-projection-rendering.md) by requiring non-affine warping and slice scaling, and from [Ray Casting](5558-perspective-projection-rendering.md) by offering significantly higher performance at the cost of increased image blur due to double resampling [S1, unofficial][S2, S4].

## How it works
The method decomposes the perspective viewing transformation into a permutation, a shear (with scaling), and a 2D warp [S5]. It processes volume slices perpendicular to a principal axis, aligning them with the view direction via shear, compositing them in an intermediate image, and warping the result to screen space [S6, unofficial][S9].

### Inputs and Outputs
- **Input:** 3D volume data (scalar/RGBA), camera parameters (eye position, view direction, field of view), transfer functions (opacity/color), and rendering parameters (intermediate image size, compositing mode) [S5][S6, S7, unofficial].
- **Output:** 2D image (color and opacity) in viewport coordinates [S5].

### Data Structures
- **Volume Texture:** 3D texture (e.g., `GL_TEXTURE_3D`) storing voxel data [S6, unofficial].
- **Intermediate Image:** 2D texture or framebuffer object (FBO) storing the sheared and composited slices before warping [S6, S7, unofficial].
- **Transformation Matrices:**
  - $M^{os}$: Permutation matrix aligning the principal axis with a coordinate axis [S5].
  - $M^{sd}$: Shear matrix transforming object space to deformed space [S5].
  - $M^{scale}$: Scaling matrix adjusting slice sizes for perspective [S5].
  - $M^{di}$: Projection matrix mapping deformed space to intermediate image coordinates [S5].
  - $M^{iv}$: Warp matrix transforming intermediate image to viewport space [S5].
  - $M^{oi} = M^{di} \cdot M^{scale} \cdot M^{sd} \cdot M^{os}$: Combined shear/projection matrix [S5].
- **Octree (Optional):** Acceleration structure for sparse data, supporting transparent, non-transparent, and combination modes [S7, unofficial].
- **RLE (Optional):** Run-Length Encoded representation of the intermediate image to optimize uniform regions [S7, unofficial].

### Numbered Steps

1.  **Determine Principal Axis and Permutation:**
    Compare the absolute values of the view direction components $(v_x, v_y, v_z)$ [S6, unofficial]. The axis with the largest absolute value is the principal axis [S6, unofficial]. Construct the permutation matrix $M^{os}$ to align this axis with the corresponding coordinate axis (e.g., if $|v_x|$ is largest, align X with Z) [S5][S6, unofficial].

2.  **Compute Object Space Eye Position:**
    Calculate the eye position in object space $e^o$ using the inverse world-to-object matrix $M^{wo}$ and the camera direction vector $(0, 0, -1, 0)^T$:
    $$ e^o = M^{wo} \cdot \begin{pmatrix} 0 \\ 0 \\ -1 \\ 0 \end{pmatrix} $$
    [S5]

3.  **Compute Standard Eye Position:**
    Transform $e^o$ using the permutation matrix to get the standard eye position $e^s$:
    $$ e^s = M^{os} \cdot e^o $$
    [S5]

4.  **Compute Shear Matrix ($M^{sd}$):**
    Construct the shear matrix to align viewing rays with the principal axis [S6, unofficial]. For a principal axis aligned with Z (after permutation), the matrix is:
    $$ M^{sd} = \begin{pmatrix} 1 & 0 & -\frac{e_1^s}{e_2^s} & 0 \\ 0 & 1 & -\frac{e_2^s}{e_3^s} & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & -\frac{e_3^s}{e_2^s} & 1 \end{pmatrix} $$
    [S5]

5.  **Compute Scaling Matrix ($M^{scale}$):**
    Apply a uniform scale to the sheared object to map it to the intermediate image size [S5]. The scale factor ensures the slice closest to the viewer is scaled by 1 (no enlargement) [S4, S5]. The matrix $M^{scale}$ depends on object/voxel dimensions and the intermediate image width/height [S5].

6.  **Compute Projection Matrix ($M^{di}$):**
    Project the deformed and scaled object to the intermediate image:
    $$ M^{di} = \begin{pmatrix} 1 & 0 & 0 & \text{width} \\ 0 & 1 & 0 & \text{height} \\ 0 & 0 & 0 & 2 \\ 0 & 0 & 0 & 1 \end{pmatrix} $$
    where `width` and `height` are the dimensions of the intermediate image in pixels [S5].

7.  **Compute Combined Shear Matrix ($M^{oi}$):**
    $$ M^{oi} = M^{di} \cdot M^{scale} \cdot M^{sd} \cdot M^{os} $$
    [S5]

8.  **Resample and Composite Slices:**
    Iterate through volume slices perpendicular to the principal axis in front-to-back order [S5]. For each slice:
    -   Transform slice coordinates using $M^{oi}$ [S5].
    -   Resample the slice into the intermediate image [S4]. Due to perspective, slices farther from the viewer are scaled down [S4]. Use a box reconstruction filter and a box low-pass filter (reducing to bilinear interpolation for unity scaling) [S4].
    -   Composite the resampled slice into the intermediate image using the Porter-Duff "over" operator:
        $$ C_{new} = C_{slice} \cdot \alpha_{slice} + C_{accum} \cdot (1 - \alpha_{slice}) $$
        $$ \alpha_{new} = \alpha_{slice} + \alpha_{accum} \cdot (1 - \alpha_{slice}) $$
        [S2, S4, S5]

9.  **Compute Warp Matrix ($M^{iv}$):**
    The warp matrix transforms the intermediate image to the final viewport [S6, unofficial]. It is derived from the goal $M^{ov} = M^{iv} \cdot M^{oi}$:
    $$ M^{iv} = M^{wv} \cdot M^{ow} \cdot M^{so} \cdot M^{ds} \cdot (M^{scale})^{-1} \cdot M^{id} $$
    where $M^{wv}$ is the world-to-viewport matrix, $M^{ow}$ is the object-to-world matrix, and inverses of the shear/scaling matrices are used [S5]. The perspective warp is non-affine [S5].

10. **Warp to Final Image:**
    Transform the intermediate image using $M^{iv}$ to produce the final image [S5]. This can be done via software or texture mapping hardware (setting OpenGL model/view to $M^{iv}$ and projection to identity) [S5][S6, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def perspective_shear_warp(volume, camera, intermediate_width, intermediate_height):
    # 1. Determine Principal Axis [S6, unofficial]
    vx, vy, vz = abs(camera.view_direction.x), abs(camera.view_direction.y), abs(camera.view_direction.z)
    if vx >= vy and vx >= vz: principal_axis = 'x'
    elif vy >= vx and vy >= vz: principal_axis = 'y'
    else: principal_axis = 'z'

    # 2. Compute Permutation Matrix M_os [G]
    M_os = _build_permutation_matrix(principal_axis)

    # 3. Compute Object Space Eye Position [S5]
    M_wo = camera.inverse_world_to_object_matrix
    eye_obj = M_wo * [0, 0, -1, 0]

    # 4. Compute Standard Eye Position [S5]
    eye_std = M_os * eye_obj

    # 5. Compute Shear Matrix M_sd [S5]
    M_sd = _build_shear_matrix(eye_std, principal_axis)

    # 6. Compute Scale Matrix M_scale [S5]
    M_scale = _build_scale_matrix(volume.dimensions, intermediate_width, intermediate_height, principal_axis)

    # 7. Compute Projection Matrix M_di [S5]
    M_di = [[1, 0, 0, intermediate_width],
            [0, 1, 0, intermediate_height],
            [0, 0, 0, 2],
            [0, 0, 0, 1]]

    # 8. Compute Combined Shear Matrix M_oi [S5]
    M_oi = _mat4_multiply(M_di, _mat4_multiply(M_scale, _mat4_multiply(M_sd, M_os)))

    # 9. Initialize Intermediate Image [G]
    intermediate_image = allocate_buffer(intermediate_width, intermediate_height, format='RGBA32F')
    zero_buffer(intermediate_image)

    # 10. Resample and Composite Slices [S4, S5]
    slices = extract_slices(volume, principal_axis) # Ordered front-to-back
    for slice_data in slices:
        sheared_slice = apply_matrix_to_slice(slice_data, M_oi)
        resampled_data = resample_box_bilinear(sheared_slice, intermediate_width, intermediate_height)
        composite_front_to_back(intermediate_image, resampled_data)

    # 11. Compute Warp Matrix M_iv [S5]
    M_wv = camera.world_to_viewport_matrix
    M_ow = camera.object_to_world_matrix
    M_so = invert_matrix(M_os)
    M_ds = invert_matrix(M_sd)
    M_scale_inv = invert_matrix(M_scale)
    M_id = invert_matrix(M_di)
    M_iv = _mat4_multiply(M_wv, _mat4_multiply(M_ow, _mat4_multiply(M_so, _mat4_multiply(M_ds, _mat4_multiply(M_scale_inv, M_id)))))

    # 12. Warp to Final Image [S5][S6, unofficial]
    final_image = warp_texture(intermediate_image, M_iv)
    return final_image

# Helper definitions [G]
def _build_permutation_matrix(axis):
    # [G] Construct 4x4 permutation matrix aligning principal axis with coordinate axis
    pass

def _build_shear_matrix(eye_std, axis):
    M = [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
    if axis == 'z':
        M[0][2] = -eye_std[0] / eye_std[2]
        M[1][2] = -eye_std[1] / eye_std[2]
        M[3][2] = -1.0 / eye_std[2]
    elif axis == 'y':
        M[0][1] = -eye_std[0] / eye_std[1]
        M[2][1] = -eye_std[2] / eye_std[1]
        M[3][1] = -1.0 / eye_std[1]
    elif axis == 'x':
        M[1][0] = -eye_std[1] / eye_std[0]
        M[2][0] = -eye_std[2] / eye_std[0]
        M[3][0] = -1.0 / eye_std[0]
    return M

def _build_scale_matrix(vol_dims, width, height, axis):
    # [G] Compute uniform scale matrix mapping sheared volume to intermediate image bounds
    pass

def _mat4_multiply(A, B):
    # [G] Standard 4x4 matrix multiplication
    pass

def invert_matrix(M):
    # [G] Standard 4x4 matrix inversion
    pass

def apply_matrix_to_slice(slice_data, M):
    # [G] Transform slice voxel coordinates by 4x4 matrix
    pass

def resample_box_bilinear(slice_coords, width, height):
    # [G] Box reconstruction + low-pass filter, degenerating to bilinear at unity scale
    pass

def composite_front_to_back(img, slice_data):
    # [G] Apply Porter-Duff over operator: C_new = C_s * a_s + C_a * (1 - a_s)
    pass

def warp_texture(img, M):
    # [G] Render fullscreen quad with M as model/view matrix
    pass
```

### Parameters
- **Intermediate Image Size:** Width and height in pixels. Must be large enough for the viewing range; affects quality and speed [S5].
- **FunctionType:** Compositing mode (Composite, MIP, Isosurface) [S7, unofficial].
- **RunlengthEncoding:** Boolean flag to enable RLE for uniform regions [S7, unofficial].
- **ImageSampleDistance:** Integer clamp (1-32) for adaptive sampling [S7, unofficial].
- **IsoValue:** Threshold for isosurface rendering [S7, unofficial].

### Edge Cases and Pitfalls
- **Blur:** Double resampling (shear and warp) causes more blur than ray casting [S1, unofficial].
- **Zooming:** Zooming is done via the warp step, increasing blur [S1, unofficial].
- **Non-isotropic Voxels:** Degrade quality; require resampling to isotropic voxels during extraction [S1, unofficial].
- **Clipping:** OpenGL clipping planes cannot be used; clipping must be handled in the compositing loop by limiting slice intersections [S5].
- **View Behind Viewer:** Requires a clipping plane in front of the eye point [S5].
- **Hardware Warp Artifacts:** Texture-based warp may produce incorrect results for polygons intersecting the volume due to Z-buffer reliance [S5].
- **Power of Two Sizes:** Performance jumps at 512/1024 pixel intermediate image sizes due to hardware texturing requirements [S5].

## Subtopics

### [Stereo Rendering via Similarity Utilization](6077-stereo-rendering-via-similarity-utilization.md)
Stereo Rendering via Similarity Utilization is a volume rendering technique that generates stereoscopic image pairs for 3D viewing by exploiting geometric similarity between left and right eye views to accelerate computation. It is identical to the Perspective Shear-Warp method but produces two distinct images from nearby camera positions. The method leverages similarities between left and right eye views to render stereo images faster than rendering them separately.

### Distributed-Data Volume Rendering Architecture
A system architecture that distributes sub-volumes of 3D images to leaf nodes of a cluster for independent rendering, then composites the resulting sub-images at junction nodes to form the final view [S9]. It allows rendering of datasets exceeding single-node memory (e.g., >1GB) by distributing data, unlike previous parallel S-W implementations that require all nodes to know all data [S9]. A 512x512x512 data volume is rendered in less than four seconds using 16 rendering nodes and 15 compositing nodes [S9].

### Shear-Warp with Pfister et al. Implementation
A variant that performs projection using ray-casting instead of interpolation to prevent view-dependent artifacts when switching base planes [S10, unofficial]. It sends rays into the data set from the base plane instead of casting from image space, guaranteeing a one-to-one mapping of sample points to voxels and accommodating supersampling [S10, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by compositing and warping [S5]. The perspective warp requires 14 FLOPs per pixel (6 mults, 6 adds, 2 divs) vs 8 FLOPs for parallel warp (4 mults, 4 adds) [S5].
- **Memory Complexity:** Requires storage for the volume, intermediate image, and transformation matrices [S7, unofficial]. RLE and Octree structures can reduce memory usage for sparse data [S7, unofficial].
- **Measured Performance:** On a typical SGI Onyx2 with texture-based warp, the warp accounts for less than 2% of total rendering time [S5]. Perspective projection is ~1.43-1.46x slower than parallel projection [S5]. For large output images, software warp time may approach compositing time [S5].
- **Strengths:** High performance for software rendering; cache-efficient sequential processing; suitable for immersive virtual environments (CAVE) [S1, unofficial][S5][S8, unofficial].
- **Limitations:** Lower image quality (blur) compared to ray casting; non-affine warp is more expensive; hardware warp has limitations with intersecting polygons [S1, unofficial][S2, S5].
- **When to Use:** Real-time volume rendering on low-end hardware or in virtual environments where performance is critical and slight blur is acceptable [S1, unofficial][S5][S8, unofficial].
- **When Not to Use:** When highest image quality is required (use Ray Casting) or when data is extremely sparse and non-commutative (use Splatting) [S2, S9].

## Background
The Perspective Shear-Warp algorithm was developed to extend the parallel Shear-Warp factorization (originally by Lacroute and Levoy) to perspective projections, which were missing in libraries like Volpack [S5]. It was implemented in the VIRVO system and integrated with the COVER virtual reality rendering subsystem of COVISE, used in the CUBE CAVE-like environment [S5]. It is also used in the Virvo system for distributed-data implementation on Beowulf-class clusters for large astronomical cubes [S9]. The algorithm was mathematically proven for the permutation of projection and warp in [S5].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S2] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S3] PDF Shear-Warp Volume Rendering - Computer Science, https://www.cs.unh.edu/~cs880/lectureNotes/ShearWarp.color.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Fast Volume Rendering Using a Shear-warp Factorization of The Viewing ..., http://i.stanford.edu/pub/cstr/reports/csl/tr/95/678/CSL-TR-95-678.pdf, fetched 2026-11-04
[S5] The Perspective Shear-Warp Algorithm In A Virtual ..., http://web.eng.ucsd.edu/~jschulze/publications/Schulze01b.pdf, fetched 2026-10-28
[S6] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
[S7] vtkVolumeShearWarpMapper.h, https://davis.lbl.gov/Manuals/VTK-4.5/vtkVolumeShearWarpMapper_8h-source.html, fetched 2026-10-29 (unofficial)
[S8] "Volume Rendering with Animation of Gulf Stream Currents", http://web.eng.ucsd.edu/~jschulze/publications/Ehrens2005.pdf, fetched 2026-10-29 (unofficial)
[S9] "A Distributed-Data Implementation of the Perspective Shear-Warp Volume Rendering Algorithm for Visualisation of Large Astronomical Cubes", http://web.eng.ucsd.edu/~jschulze/projects/Beeson2003.pdf, fetched 2026-10-29
[S10] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
