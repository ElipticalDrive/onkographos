# Simple Shear-Warp Algorithm

Also called: CompositeIntermediateLinearSimple, CompositeIntermediateNearestSimple, Shear Warp Factorization, Shear-warp method, vtkVolumeShearWarpMapper

## Overview
The Simple Shear-Warp Algorithm is an optimization technique for ray casting that accelerates volume rendering by pre-computing and storing sheared and warped versions of the volume data [S1, unofficial]. It speeds up ray casting by projecting the ray tracing process onto a set of 2D slices, differing from standard ray casting by using this 2D slice projection approach to reduce computational overhead [S2, unofficial]. Unlike its sibling [Fast Shear-Warp with Runlength Encoding](6737-fast-shear-warp-with-runlength-encoding.md), which uses acceleration data structures (RLE) on the volume itself, the Simple Shear-Warp algorithm does not use acceleration data structures (except for the runlength-encoded intermediate image for early ray termination), resulting in a low memory footprint [S3]. It builds on the general [Shear-Warp Algorithm](52-shear-warp-algorithm.md) by decomposing the viewing transformation into permutation, shear, and warp components [S4].

## How it works
The algorithm traverses both image and object space simultaneously by shearing the volume so rays become perpendicular to the base plane, allowing efficient precomputation of interpolation weights and run-length encoding [S5, book]. It uses an intermediate image buffer to accumulate contributions before unwarping to the final screen space [S4].

### Inputs and Outputs
**Inputs:**
*   Volume data: `vtkShearWarpBase` (encoded volume) [S4].
*   View parameters: View matrix, viewport matrix, clipping planes [S4].
*   Rendering parameters: `ImageSampleDistance`, `RunlengthEncoding` flag, interpolation type (nearest or linear) [S4].
*   Image dimensions: `ImageWidth`, `ImageHeight` [S4].

**Outputs:**
*   Final image: `ImageData` (unsigned char array) [S4].
*   Z-buffer: `ZBuffer` (float array) for depth information [S4].

### Data Structures
The implementation relies on specific data structures defined in the VTK mapper [S4]:

1.  **Matrices:** Multiple `vtkMatrix4x4` pointers storing transformation matrices:
    *   `PerspectiveMatrix`, `ViewToWorldMatrix`, `ViewToVoxelsMatrix`, `VoxelsToViewMatrix`, `WorldToVoxelsMatrix`, `VoxelsToWorldMatrix`, `VoxelTransformMatrix`, `ViewportMatrix`, `ShearMatrix`, `WarpMatrix`, `PermutationMatrix`, `PermutedViewToVoxelsMatrix`, `PermutedVoxelsToViewMatrix` [S4].
2.  **Intermediate Image:** A pointer to `vtkShearWarpRLEImage` (`IntemediateImage`), used to store the intermediate rendered image data, supporting runlength encoding [S4]. Dimensions are stored in `IntermediateWidth` and `IntermediateHeight` [S4].
3.  **Shading Tables:** Six float arrays (`RedDiffuseShadingTable`, `GreenDiffuseShadingTable`, `BlueDiffuseShadingTable`, `RedSpecularShadingTable`, `GreenSpecularShadingTable`, `BlueSpecularShadingTable`) used for precomputed shading lookups [S4].
4.  **Encoded Data:** `EncodedNormals` (unsigned short array) and `GradientMagnitudes` (unsigned char array) store precomputed gradient information for shading [S4].
5.  **Z-Buffer:** `ZBuffer` (float array) and `IntermediateZBuffer` (float array) store depth information. `ZBufferSize[2]` and `ZBufferOrigin[2]` store dimensions and origin [S4].
6.  **Clipping Planes:** Array of 24 floats (`ClippingPlane[4*6]`) storing clipping plane coefficients, with `ClippingPlaneCount` tracking the number of active planes [S4].
7.  **Viewing Parameters:** Double arrays for `WorldViewingDirection[4]`, `ObjectViewingDirection[4]`, `StandardViewingDirection[4]`, `WorldEyePosition[4]`, `ObjectEyePosition[4]`, and `StandardEyePosition[4]` [S4].
8.  **Transformation Parameters:**
    *   `ShearI`, `ShearJ`: Floats storing shear transformation parameters [S4].
    *   `TranslationI`, `TranslationJ`: Floats storing translation parameters for the shear stage [S4].
    *   `Scale`: Float storing the scaling factor for the transformation [S4].
    *   `CountI`, `CountJ`, `CountK`: Integers storing iteration counts for the three axes [S4].
    *   `ReverseOrder`: Integer flag indicating if the processing order should be reversed [S4].
    *   `MajorAxis`: Integer identifying the major axis of projection [S4].
9.  **Flags:**
    *   `ParallelProjection`, `MyPerspectiveProjection`: Integers indicating the type of projection (parallel or perspective) [S4].
    *   `RunlengthEncoding`: Integer flag enabling or disabling run-length encoding for the intermediate image [S4].
    *   `FastClassification`: Integer flag enabling fast classification mode [S4].
    *   `Shade`: Integer flag enabling or disabling shading [S4].
    *   `IntermixIntersectingGeometry`: Integer flag enabling z-buffer usage for intersecting geometry [S4].
10. **Image Data:** `ImageData` (unsigned char array) storing raw image data. `ImageWidth` and `ImageHeight` store the output image dimensions [S4].

### Numbered Steps

1.  **Compute Matrices:** Compute the view matrix and factor it into permutation, shear, and warp matrices using helper functions: `ComputeMatrices`, `FactorViewMatrix`, `ComputeViewMatrix`, `ComputeViewportMatrix`, `ComputePrincipalAxisParallel/Perspective`, `ComputePermutationMatrix`, `ComputeShearMatrixParallel/Perspective`, and `ComputeWarpMatrix` [S4].
    *   For parallel projection, use `ComputePrincipalAxisParallel` and `ComputeShearMatrixParallel` [S4].
    *   For perspective projection, use `ComputePrincipalAxisPerspective` and `ComputeShearMatrixPerspective` [S4].
2.  **Initialize Clipping Planes:** Initialize clipping planes from a `vtkPlaneCollection` and check if voxels are clipped using `IsVoxelClipped` [S4].
3.  **Extract Z-Buffer:** If `IntermixIntersectingGeometry` is enabled, extract the Z-buffer from the renderer to handle intersecting geometry [S4].
4.  **Shear:** Shear the volume such that orthographic rays originating from the base plane become perpendicular to the base plane [S5, book]. This is achieved using the `ShearMatrix` [S4].
5.  **Precompute Weights:** Use bilinear interpolation on 2D planes to precompute one set of interpolation weights for each plane, as rays intersect voxels at consistent locations [S5, book].
6.  **Traverse:** Perform an object-order traversal visiting voxels along each row in each plane in front-to-back order. There is a one-to-one correspondence between samples in a plane and pixels on the image plane [S5, book].
    *   If `RunlengthEncoding` is enabled, use the run-length encoded intermediate image for early ray termination [S3].
    *   If `ParallelProjection` is false (perspective), perspective viewing may require traversing all three compressed copies to achieve correct traversal order [S5, book].
7.  **Composite Intermediate:** Compositing is performed using templated functions based on interpolation type and encoding strategy:
    *   `CompositeIntermediateNearestSimple` for nearest neighbor interpolation [S4].
    *   `CompositeIntermediateLinearSimple` for linear interpolation [S4].
    *   These functions accumulate contributions into the `IntemediateImage` (`vtkShearWarpRLEImage`) [S4].
8.  **Warp:** Perform a final resampling (warping) operation to transform the image from sheared space on the base plane to Cartesian space on the image plane [S5, book]. This uses the `WarpMatrix` [S4].
9.  **Unwarp:** Unwarp the intermediate image to the final screen coordinates using the warp matrix `W`, source dimensions (`left`, `top`, `sWidth`, `sHeight`), and destination dimensions (`dWidth`, `dHeight`) [S4].
10. **Build Image:** Build the final image by calling `BuildImage`, which takes an ID buffer and a `vtkShearWarpPixelData` image object [S4].

### Pseudocode
The following pseudocode represents the core compositing logic for the Simple Shear-Warp algorithm, specifically the `CompositeIntermediateLinearSimple` function, as described in the VTK implementation [S4].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def CompositeIntermediateLinearSimple(image: vtkShearWarpRLEImage, mapper: vtkVolumeShearWarpMapper):
    """
    Composites the intermediate image using linear interpolation and simple (non-RLE) traversal.
    """
    # Access mapper parameters
    volume = mapper.EncodedVolume
    intermediate_image = mapper.IntemediateImage
    shear_matrix = mapper.ShearMatrix
    warp_matrix = mapper.WarpMatrix
    image_width = mapper.ImageWidth
    image_height = mapper.ImageHeight
    intermediate_width = mapper.IntermediateWidth
    intermediate_height = mapper.IntermediateHeight
    sample_distance = mapper.ImageSampleDistance
    
    # Precompute interpolation weights for the current view
    # This is done once per view change, leveraging the fact that rays intersect voxels at consistent locations in sheared space
    weights = precompute_linear_weights(volume, shear_matrix, sample_distance)
    
    # Initialize intermediate image buffer
    intermediate_image.clear()
    
    # Traverse volume in sheared space
    # CountI, CountJ, CountK are iteration counts for axes I, J, K
    # MajorAxis determines the primary traversal direction
    for k in range(mapper.CountK):
        for j in range(mapper.CountJ):
            for i in range(mapper.CountI):
                # Check clipping
                if mapper.IsVoxelClipped(i, j, k):
                    continue
                
                # Get voxel value
                voxel_value = volume.get_voxel(i, j, k)
                
                # Apply transfer function (classification)
                color, opacity = mapper.classify(voxel_value)
                
                # If opacity is zero, skip
                if opacity == 0:
                    continue
                
                # Compute sheared coordinates
                sheared_x, sheared_y = apply_shear(i, j, k, shear_matrix, sample_distance)
                
                # Check bounds in intermediate image
                if 0 <= sheared_x < intermediate_width and 0 <= sheared_y < intermediate_height:
                    # Accumulate into intermediate image
                    # Using front-to-back compositing
                    existing_color, existing_opacity = intermediate_image.get_pixel(sheared_x, sheared_y)
                    
                    # New color = existing_color + (1 - existing_opacity) * color * opacity
                    new_opacity = existing_opacity + (1 - existing_opacity) * opacity
                    new_color = existing_color + (1 - existing_opacity) * color * opacity
                    
                    intermediate_image.set_pixel(sheared_x, sheared_y, new_color, new_opacity)
                    
                    # Early ray termination: if fully opaque, skip further processing for this pixel
                    if new_opacity >= 1.0:
                        # Mark pixel as fully opaque to skip future writes
                        intermediate_image.mark_fully_opaque(sheared_x, sheared_y)

    # Unwarp the intermediate image to screen space
    final_image = unwarp(intermediate_image, warp_matrix, image_width, image_height, mapper)
    
    # Build final image
    mapper.BuildImage(final_image)
```

### Parameters
*   **ImageSampleDistance:** Controls sampling density. Default value is 1 (every voxel processed). Value 2 processes every second voxel, etc. [S4].
*   **MinimumImageSampleDistance and MaximumImageSampleDistance:** Bounds for the auto-adjusted image sample distance. [S4].
*   **AutoAdjustSampleDistances:** Boolean flag. When on, `ImageSampleDistance` is varied dynamically to achieve an allocated render time controlled by the desired update rate and culling. [S4].
*   **RunlengthEncoding:** Boolean flag to enable or disable runlength encoding optimization for the intermediate image representation. [S4].
*   **FastClassification:** Boolean flag to enable or disable classification optimization. [S4].
*   **ParallelProjection:** Boolean flag to switch between parallel and perspective projection modes. [S4].
*   **IntermixIntersectingGeometry:** Boolean flag. When on, the z-buffer is captured and used to limit the traversal of rays during volume rendering. [S4].
*   **IsoValue:** Float storing the isosurface value for rendering. [S4].
*   **FunctionType:** Integer storing the type of transfer function used. [S4].

### Edge Cases and Pitfalls
*   **Perspective Viewing:** Perspective viewing may require traversing all three compressed copies to achieve correct traversal order [S5, book].
*   **Precision:** The algorithm relies on floating-point arithmetic for matrix transformations and interpolation. Precision errors can accumulate, especially in the unwarping step.
*   **Boundaries:** Care must be taken to handle voxels near the boundaries of the volume, ensuring that sheared coordinates remain within the intermediate image bounds.
*   **Clipping:** Voxels must be correctly checked against clipping planes using `IsVoxelClipped` to avoid rendering artifacts.

## Operating characteristics
*   **Time Complexity:** The algorithm has a time complexity proportional to the number of voxels traversed, which is reduced by early ray termination and sampling distance. The precomputation of weights and matrices is done once per view change.
*   **Memory Complexity:** The Simple Shear-Warp algorithm has a low memory footprint because it does not use acceleration data structures on the volume itself, unlike the Fast Shear-Warp variant [S3]. It requires storage for the intermediate image, which is run-length encoded, and the transformation matrices.
*   **Measured Performance:** Run-length encoding can achieve a greater than 10:1 reduction in voxels depending on data classification [S5, book].
*   **Scaling:** Performance scales with the image sample distance; increasing the sample distance reduces the number of voxels processed, improving frame rate at the cost of image quality.
*   **Strengths:** Low memory footprint, efficient for volumes with large transparent regions (due to early ray termination), supports both parallel and perspective projection.
*   **Limitations:** Does not use volume-level acceleration structures, so it may be slower than Fast Shear-Warp for volumes with many transparent voxels. Requires recomputation of matrices and weights for each view change.
*   **When to use:** Use when memory is constrained and the volume does not have large transparent regions that would benefit from volume-level RLE. Suitable for interactive applications where view changes are frequent but memory bandwidth is limited.
*   **When not to use:** Do not use when the volume has many transparent voxels and memory is not a constraint; use [Fast Shear-Warp with Runlength Encoding](6737-fast-shear-warp-with-runlength-encoding.md) instead.

## Background
The Shear-Warp factorization algorithm was introduced by P. Lacroute in a 1995 PhD thesis at Stanford University and published in the 1994 SIGGRAPH proceedings with M. Levoy [S4]. The VTK implementation was developed by Stefan Bruckner with fixes by Namkug Kim [S4]. It is used in various volume rendering applications, particularly in medical imaging, where efficient rendering of large datasets is required [S2, unofficial].

## Sources
[S1] The Principles and Practice of Computed Tomography Volume Rendering, https://www.flyriver.com/g/ct-volume-rendering, fetched 2026-10-28 (unofficial)
[S2] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S3] Shear Warp, https://www.cg.tuwien.ac.at/courses/Visualisierung/2002-2003/Beispiel2/2-BrucknerSt-SeemannR/index2.htm, fetched 2026-10-29
[S4] VTK: vtkVolumeShearWarpMapper Class Reference, https://davis.lbl.gov/Manuals/VTK-4.5/classvtkVolumeShearWarpMapper.html, fetched 2026-10-29
[S5] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
