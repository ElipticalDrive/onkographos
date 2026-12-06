# 1D Volume Ray Casting with Z-Buffer Clipping

Also called: CUDA 1D Volume Ray Caster, vtkCUDAVolumeMapper

## Overview
A GPU-accelerated volume rendering technique that casts rays through a 3D volume using a pre-computed Z-buffer to determine ray entry and exit points, and 1D transfer functions for opacity and color mapping [S1, unofficial]. It differs from its sibling [GPU Volume Rendering with Shared Memory Caching and Phong Shading](21421-gpu-volume-rendering-with-shared-memory-caching-and-phong-sh.md) by using the Z-buffer to compute exact ray segment bounds rather than relying on shared memory caching for texture access optimization [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume texture (`CUDA_vtkCUDA1DVolumeMapper_input_texture`), 1D transfer function textures (`alpha_texture_1D`, `galpha_texture_1D`, `colorR_texture_1D`, `colorG_texture_1D`, `colorB_texture_1D`), Z-buffer texture (`zbuffer_texture`), clipping planes, view-to-voxels matrix, volume bounds, and spacing [S1, unofficial].
*   **Output:** Composited RGBA color and opacity for each pixel.

**Data Structures:**
*   `cudaVolumeInformation` (`volInfo`): Contains volume bounds (`Bounds[0..5]`), spacing (`Spacing[0..2]`), and minimum spacing (`MinSpacing`) [S1, unofficial].
*   `cudaRendererInformation` (`renInfo`): Contains number of clipping planes (`NumberOfClippingPlanes`), array of clipping planes (`ClippingPlanes`, array of `float4`), and the view-to-voxels transformation matrix (`ViewToVoxelsMatrix`, 16 floats) [S1, unofficial].
*   `cudaOutputImageInformation` (`outInfo`): Contains image resolution (`resolution`, `int2`) and per-ray intermediate data arrays: `rayStartX/Y/Z`, `rayIncX/Y/Z`, and `numSteps` [S1, unofficial].
*   **Textures:** Z-buffer stored in `cudaArray*` bound to `texture<float, 2, cudaReadModeElementType>` with normalized coordinates, point filtering, and clamp addressing [S1, unofficial]. Transfer functions and volume use read-only 1D and 3D textures respectively [S1, unofficial].

**Parameters:**
*   `BLOCK_DIM2D`: Block dimension for 2D grid. Default 16. Range [4, 16] [S1, unofficial].
*   `dRandomRayOffsets`: Array of size `BLOCK_DIM2D * BLOCK_DIM2D` floats, used for de-artefacting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cuda_1d_volume_ray_casting(pixel_index, outInfo, zbuffer_texture, renInfo, volInfo, vol_texture, tf_textures):
    # 1. Ray Setup
    viewRayX = 1.0 - (pixel_index.x / outInfo.resolution.x)
    viewRayY = pixel_index.y / outInfo.resolution.y
    endDepth = tex2D(zbuffer_texture, 1.0 - viewRayX, viewRayY)

    # 2. Ray Origin/End Calculation
    M = renInfo.ViewToVoxelsMatrix
    startNorm = viewRayX * M[12] + viewRayY * M[13] + M[15]
    rayStart = vec3(
        viewRayX * M[0] + viewRayY * M[1] + M[3],
        viewRayX * M[4] + viewRayY * M[5] + M[7],
        viewRayX * M[8] + viewRayY * M[9] + M[11]
    )
    rayEnd = vec3(
        rayStart.x + endDepth * M[2],
        rayStart.y + endDepth * M[6],
        rayStart.z + endDepth * M[10]
    )
    endNorm = startNorm + endDepth * M[14]

    # 3. Clipping against Clipping Planes
    rayDir = rayEnd - rayStart
    for i in range(renInfo.NumberOfClippingPlanes):
        plane = renInfo.ClippingPlanes[i]
        dp = dot(plane.xyz, rayDir)
        t = -(dot(plane.xyz, rayStart) + plane.w) / dp
        if 0.0 < t < 1.0:
            if dp > 0.0:
                rayStart = rayStart + t * rayDir
            else:
                rayEnd = rayStart + t * rayDir

    # 4. Clipping against Volume Bounds
    bounds = vec6(
        volInfo.Bounds[0] + 1.0, volInfo.Bounds[1] - 1.0,
        volInfo.Bounds[2] + 1.0, volInfo.Bounds[3] - 1.0,
        volInfo.Bounds[4] + 1.0, volInfo.Bounds[5] - 1.0
    )
    for axis in range(3):
        k = axis
        if rayDir[k] > 0.0:
            diffS = (bounds[2*k] - rayStart[k]) / rayDir[k]
            diffE = (bounds[2*k+1] - rayStart[k]) / rayDir[k]
        else:
            diffS = (bounds[2*k+1] - rayStart[k]) / rayDir[k]
            diffE = (bounds[2*k] - rayStart[k]) / rayDir[k]
        rayStart[k] += rayDir[k] * max(0.0, diffS)
        rayEnd[k] = rayStart[k] + rayDir[k] * max(0.0, diffE)

    if rayStart.x > rayEnd.x or rayStart.y > rayEnd.y or rayStart.z > rayEnd.z:
        rayStart = rayEnd  # Zero length

    # 5. Step Calculation
    rayInc = rayEnd - rayStart
    lenSq = (rayInc.x**2 * volInfo.Spacing.x**2) + (rayInc.y**2 * volInfo.Spacing.y**2) + (rayInc.z**2 * volInfo.Spacing.z**2)
    numSteps = sqrt(lenSq) / volInfo.MinSpacing
    rayInc = rayInc / numSteps

    # 6. Ray Casting Loop (1D)
    C_out = vec4(0.0)
    alpha_out = 0.0
    p = rayStart
    for i in range(int(numSteps)):
        v = tex3D(vol_texture, p)
        alpha_src = tex1D(tf_textures.alpha, v)
        C_src = vec4(tex1D(tf_textures.colorR, v), tex1D(tf_textures.colorG, v), tex1D(tf_textures.colorB, v), alpha_src)
        C_out = C_out + C_src * alpha_src * (1.0 - alpha_out)
        alpha_out += alpha_src * (1.0 - alpha_out)
        if alpha_out >= 1.0:
            break
        p += rayInc
    return C_out
```

**Pitfalls:**
*   **Division by Zero:** If `dp = 0`, division by zero occurs. The implementation relies on the subsequent `t` range check (`0 < t < 1`) to skip the update, which typically fails for parallel rays, but may produce NaN/Inf values depending on hardware floating-point handling [S1, unofficial].
*   **Zero-Length Rays:** If clipping results in `rayStart` being outside `rayEnd`, the ray is set to zero length (`rayStart = rayEnd`) to avoid sampling [S1, unofficial].

## Operating characteristics
Not given in the sources. The method relies on early termination via Z-buffer clipping to reduce the average number of steps compared to full-volume traversal [S1, unofficial].

## Background
This method is part of the CUDA Volume Rendering module in 3D Slicer, specifically implemented in `vtkCUDAVolumeMapper` [S1, unofficial]. It was developed by John Stuart Haberl Baxter (Dr. Peter's Lab at Robarts Research Institute) and first documented in source code comments on March 28, 2011 [S1, unofficial]. It is used for medical imaging visualization within the Slicer platform.

## Sources
[S1] CUDAVolumeRendering, https://github.com/finetjul/CUDAVolumeRendering, fetched 2026-10-27 (unofficial)
