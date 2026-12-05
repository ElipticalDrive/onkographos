# GPU Volume Rendering with Shared Memory Caching and Phong Shading

Also called: CUDA volume ray marching, volume-viz kernel

## Overview
An interactive CUDA-based volume rendering method that performs ray marching through a 3D texture while employing a shared memory cache to store voxel samples for a block of pixels, enabling efficient neighbor access for gradient-based Phong shading [S1, unofficial]. It differs from standard per-pixel ray marching by batching sample fetches into shared memory to reduce global memory bandwidth pressure when computing gradients for lighting [S1, unofficial]. It differs from its sibling [1D Volume Ray Casting with Z-Buffer Clipping](22426-1d-volume-ray-casting-with-z-buffer-clipping.md) by explicitly supporting plane slicing and adaptive shading calculations within a block-based execution model [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `inTexture0`: 2D texture (`texture<uchar4, cudaTextureType2D>`) storing front buffer colors (RGBA) from OpenGL, used to determine ray origins [S1, unofficial].
    *   `inTexture1`: 2D texture (`texture<uchar4, cudaTextureType2D>`) storing back buffer colors (RGBA) from OpenGL, used to determine ray destinations [S1, unofficial].
    *   `texVolume`: 3D texture (`texture<unsigned char, cudaTextureType3D, cudaReadModeNormalizedFloat>`) storing the scalar volume data [S1, unofficial].
    *   `transferTexture`: 1D texture (`texture<float4, cudaTextureType1D>`) mapping 8-bit voxel values (0-255) to 32-bit float4 (color/opacity) [S1, unofficial].
    *   `pixels`: Device memory array for output [S1, unofficial].
    *   `cameraPosition`: World-space camera position [S1, unofficial].
    *   `cameraLook`: World-space look-at vector [S1, unofficial].
    *   `cameraUp`: World-space up vector [S1, unofficial].
    *   `fov`: Field of view angle [S1, unofficial].
    *   `imageWidth`, `imageHeight`: Resolution of the output image [S1, unofficial].
    *   `sliceType`: Enum for plane slicing (`SLICE_PLANE_CUT` or `SLICE_PLANE`) [S1, unofficial].
    *   `planeNormal`, `planeDistance`: Plane definition for slicing [S1, unofficial].
*   **Outputs:**
    *   `pixels`: Array of `uchar4` containing the composited RGBA color for each pixel [S1, unofficial].

**Data Structures:**
*   **Shared Memory:** A 1D array of `unsigned char` (uchar) with size `CACHE_DEPTH * BLOCK_WIDTH * BLOCK_HEIGHT` [S1, unofficial].
    *   Layout: `sharedMemory[offset * cacheDim.x * cacheDim.y + cacheIdx.y * cacheDim.x + cacheIdx.x]` [S1, unofficial].
    *   `offset`: Sample index along the ray (0 to `CACHE_DEPTH-1`) [S1, unofficial].
    *   `cacheIdx`: Relative position within the block's slab (x, y) [S1, unofficial].
*   **Constants:**
    *   `BLOCK_WIDTH`: 16 [S1, unofficial].
    *   `BLOCK_HEIGHT`: 16 [S1, unofficial].
    *   `CACHE_DEPTH`: 32 [S1, unofficial].
    *   `CACHE_DEPTH_MINUS_TWOF`: 30.0f (`CACHE_DEPTH - 2`) [S1, unofficial].
    *   `DIRECT_FACTOR`: 0.3f [S1, unofficial].
    *   `ONE_MINUS_DIRECT_FACTOR`: 0.7f [S1, unofficial].

**Step-by-Step Method:**

1.  **Initialization:**
    *   Register OpenGL resources (textures 0, 1, and pixel buffer) with CUDA [S1, unofficial].
    *   Map resources [S1, unofficial].
    *   Bind OpenGL textures to CUDA 2D textures (`inTexture0`, `inTexture1`) [S1, unofficial].
    *   Bind device memory array to CUDA 1D transfer function texture (`transferTexture`) [S1, unofficial].
    *   Bind volume array to 3D texture (`texVolume`) [S1, unofficial].

2.  **Grid/Block Setup:**
    *   Calculate slab dimensions: `slabSize.x = BLOCK_WIDTH - 2`, `slabSize.y = BLOCK_HEIGHT - 2` [S1, unofficial].
    *   Calculate block dimensions: `blockDims.x = ceil(imageWidth / slabSize.x)`, `blockDims.y = ceil(imageHeight / slabSize.y)` [S1, unofficial].
    *   Launch kernel with block size `(BLOCK_WIDTH, BLOCK_HEIGHT)` [S1, unofficial].

3.  **Thread Indexing:**
    *   Each thread calculates its global pixel coordinate `(x, y)` [S1, unofficial].
    *   Determine the `slab` boundaries (`slabLowerX`, `slabLowerY`, `slabUpperX`, `slabUpperY`) the thread belongs to [S1, unofficial].
    *   Threads on the border of the block (`threadIdx.x == 0`, `threadIdx.y == 0`, or `threadIdx.x == BLOCK_WIDTH - 1`, `threadIdx.y == BLOCK_HEIGHT - 1`) are marked as `isBorder` and do not write to the output buffer [S1, unofficial].

4.  **Ray Origin/Direction Calculation:**
    *   Sample front color `c_front` from `inTexture0` at `(x, y)` and back color `c_back` from `inTexture1` at `(x, y)` [S1, unofficial].
    *   Convert `c_front` and `c_back` to `float3` world positions [S1, unofficial].
    *   Calculate `camDist` from `cameraPosition` to `front` [S1, unofficial].
    *   Perform a block-wide reduction in shared memory to find the minimum distance `rad` from the camera to the bounding sphere of the volume for all threads in the block [S1, unofficial].
    *   Calculate ray direction `ray = normalize(back - front)` [S1, unofficial].
    *   **Pitfall:** If `length(back - front) < 0.001f`, the ray is degenerate. Output black/transparent and return [S1, unofficial].

5.  **Main Loop Initialization:**
    *   Initialize `dist = 0.0f`, `result = (0.0f, 0.0f, 0.0f, 0.0f)` [S1, unofficial].
    *   Calculate `tanFovX` and `tanFovY` from camera FOV and image dimensions [S1, unofficial].
    *   Calculate `scaledDirection` and `scaledStep` based on voxel dimensions and ray direction [S1, unofficial].

6.  **Plane Slicing (Optional):**
    *   If `sliceType == SLICE_PLANE_CUT`:
        *   Check if the ray segment (front to back) is entirely on one side of the plane using `signedDistancePlane` [S1, unofficial].
        *   If entirely on one side, return (pixel remains transparent/black) [S1, unofficial].
        *   Otherwise, calculate intersection `t` with the plane [S1, unofficial].
        *   If intersection exists, set `dist = t`. If not, adjust `upper` bound [S1, unofficial].
    *   If `sliceType == SLICE_PLANE`:
        *   This is handled during shading (see Step 8) [S1, unofficial].

7.  **Ray Marching Loop:**
    *   While `dist < upper`:
        1.  Call `rayMarch` to fill the shared memory cache with `CACHE_DEPTH` samples starting from `pos` along `scaledDirection` [S1, unofficial].
        2.  Synchronize threads: `__syncthreads()` [S1, unofficial].
        3.  Iterate `i` from 1 to `CACHE_DEPTH - 2` [S1, unofficial].
        4.  Calculate `voxelDist` for sample `i`. If `voxelDist > upper`, break loop [S1, unofficial].
        5.  Calculate `voxelDim` and `voxelPos` [S1, unofficial].
        6.  Call `shadeVoxel` to get shaded color `shaded` [S1, unofficial].
        7.  If opacity `shaded.w > 1e-6`, blend `shaded` into `result` using front-to-back alpha blending [S1, unofficial].
        8.  If `result.w > 0.95f`, break loop (early ray termination) [S1, unofficial].

8.  **Shading (Phong):**
    *   Inside `shadeVoxel`:
        *   If `phongShading` is true and opacity > 1e-6:
            1.  Get neighbor voxels from shared memory:
                *   Front: `offset - 1`
                *   Back: `offset + 1`
                *   Left: `cacheIdx.x - 1`
                *   Right: `cacheIdx.x + 1`
                *   Top: `cacheIdx.y + 1`
                *   Bottom: `cacheIdx.y - 1` [S1, unofficial].
            2.  Convert neighbor values to float [S1, unofficial].
            3.  Calculate gradient:
                $$ \nabla = \left( \frac{R - L}{voxelDim.x}, \frac{T - B}{voxelDim.y}, \frac{A - F}{voxelDim.z} \right) $$
                Where $R, L, T, B, A, F$ are Right, Left, Top, Bottom, Back, Front neighbor values [S1, unofficial].
            4.  Normalize gradient if non-zero [S1, unofficial].
            5.  Calculate direct lighting:
                $$ direct = \max(0.0f, \text{dot}(\nabla, \text{normalize}(-1, -1, 1))) \times DIRECT\_FACTOR $$
                Clamp `direct` to `[0, DIRECT_FACTOR]` [S1, unofficial].
            6.  Update color:
                $$ value = value \times ONE\_MINUS\_DIRECT\_FACTOR + (direct, direct, direct, 0) $$ [S1, unofficial].
        *   If `sliceType == SLICE_PLANE`:
            *   Calculate distance `d` from voxel position to plane [S1, unofficial].
            *   If `d < 0.01f`, boost color:
                $$ value.x = \text{clamp}(value.x + (0.01f - d) \times 100.0f, 0.0f, 1.0f) $$ [S1, unofficial].

9.  **Blending:**
    *   Standard front-to-back alpha blending:
        $$ blendFactor = src.w \times (1.0f - dst.w) $$
        $$ ret.rgb = dst.rgb + src.rgb \times blendFactor $$
        $$ ret.w = dst.w + blendFactor $$ [S1, unofficial].

10. **Output:**
    *   If not a border thread:
        *   Clamp result RGBW to `[0, 1]` [S1, unofficial].
        *   Convert to `uchar4` (multiply by 0xff) [S1, unofficial].
        *   Write to `pixels[index]` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
BLOCK_WIDTH = 16
BLOCK_HEIGHT = 16
CACHE_DEPTH = 32
CACHE_DEPTH_MINUS_TWOF = 30.0
DIRECT_FACTOR = 0.3
ONE_MINUS_DIRECT_FACTOR = 0.7
EPSILON = 1e-6

def ray_march_kernel(inTexture0, inTexture1, texVolume, transferTexture, pixels, 
                     cameraPosition, fov, imageWidth, imageHeight,
                     sliceType, planeNormal, planeDistance, phongShading, voxelScale):
    # 1. Grid/Block Setup
    slabSizeX = BLOCK_WIDTH - 2
    slabSizeY = BLOCK_HEIGHT - 2
    blockDimsX = math.ceil(imageWidth / slabSizeX)
    blockDimsY = math.ceil(imageHeight / slabSizeY)
    
    # 2. Thread Indexing
    globalX = blockIdx.x * slabSizeX + threadIdx.x
    globalY = blockIdx.y * slabSizeY + threadIdx.y
    
    isBorder = (threadIdx.x == 0 or threadIdx.y == 0 or 
                threadIdx.x == BLOCK_WIDTH - 1 or threadIdx.y == BLOCK_HEIGHT - 1)
    
    if globalX >= imageWidth or globalY >= imageHeight:
        return

    # 3. Ray Origin/Direction Calculation
    c_front = sample_2d(inTexture0, globalX, globalY)
    c_back = sample_2d(inTexture1, globalX, globalY)
    
    front = [c_front[0] / 255.0, c_front[1] / 255.0, c_front[2] / 255.0]
    back = [c_back[0] / 255.0, c_back[1] / 255.0, c_back[2] / 255.0]
    
    ray_vec = [back[i] - front[i] for i in range(3)]
    ray_length = math.sqrt(sum(v**2 for v in ray_vec))
    
    if ray_length < 0.001:
        if not isBorder:
            pixels[globalY * imageWidth + globalX] = [0, 0, 0, 0]
        return

    ray = [v / ray_length for v in ray_vec]
    
    # Block-wide reduction for bounding sphere radius 'rad'
    # [G] Standard shared memory reduction to find min distance from camera to front points
    rad = compute_block_min_distance(cameraPosition, front)
    
    # 4. Main Loop Initialization
    dist = 0.0
    result = [0.0, 0.0, 0.0, 0.0]
    
    tanFovX = math.tan(fov / 2.0) * (imageWidth / imageHeight)
    tanFovY = math.tan(fov / 2.0)
    scaledStep = 1.0 / ray_length
    scaledDirection = [ray[i] * scaledStep for i in range(3)]
    
    upper = ray_length
    
    # 5. Plane Slicing (SLICE_PLANE_CUT)
    if sliceType == "SLICE_PLANE_CUT":
        d_front = signed_distance_plane(front, planeNormal, planeDistance)
        d_back = signed_distance_plane(back, planeNormal, planeDistance)
        
        if (d_front > 0 and d_back > 0) or (d_front < 0 and d_back < 0):
            return # Entirely on one side
            
        t = intersection_t(front, back, planeNormal, planeDistance)
        if t >= 0:
            dist = t
            upper = min(upper, t + EPSILON)
            
    # 6. Ray Marching Loop
    while dist < upper:
        # Fill shared memory cache
        for i in range(CACHE_DEPTH):
            pos = [front[i] + ray[i] * (dist + i * scaledStep) for i in range(3)]
            texCoord = [(pos[i] - 0.5) / voxelScale[i] + 0.5 for i in range(3)]
            val = sample_3d(texVolume, texCoord[0], texCoord[1], texCoord[2])
            val = max(0.0, min(1.0, val))
            
            cacheIdxX = threadIdx.x
            cacheIdxY = threadIdx.y
            idx = i * BLOCK_WIDTH * BLOCK_HEIGHT + cacheIdxY * BLOCK_WIDTH + cacheIdxX
            sharedMemory[idx] = int(round(val * 255.0))
            
        sync_threads()
        
        # Iterate through cached samples
        for i in range(1, CACHE_DEPTH - 1):
            voxelDist = dist + i * scaledStep
            if voxelDist > upper:
                break
                
            cacheIdxX = threadIdx.x
            cacheIdxY = threadIdx.y
            idx = i * BLOCK_WIDTH * BLOCK_HEIGHT + cacheIdxY * BLOCK_WIDTH + cacheIdxX
            
            currentVal = sharedMemory[idx]
            
            # Get neighbors
            val_front = sharedMemory[(i-1) * BLOCK_WIDTH * BLOCK_HEIGHT + cacheIdxY * BLOCK_WIDTH + cacheIdxX]
            val_back = sharedMemory[(i+1) * BLOCK_WIDTH * BLOCK_HEIGHT + cacheIdxY * BLOCK_WIDTH + cacheIdxX]
            val_left = sharedMemory[i * BLOCK_WIDTH * BLOCK_HEIGHT + cacheIdxY * BLOCK_WIDTH + (cacheIdxX-1)]
            val_right = sharedMemory[i * BLOCK_WIDTH * BLOCK_HEIGHT + cacheIdxY * BLOCK_WIDTH + (cacheIdxX+1)]
            val_top = sharedMemory[i * BLOCK_WIDTH * BLOCK_HEIGHT + (cacheIdxY+1) * BLOCK_WIDTH + cacheIdxX]
            val_bottom = sharedMemory[i * BLOCK_WIDTH * BLOCK_HEIGHT + (cacheIdxY-1) * BLOCK_WIDTH + cacheIdxX]
            
            f_front = float(val_front)
            f_back = float(val_back)
            f_left = float(val_left)
            f_right = float(val_right)
            f_top = float(val_top)
            f_bottom = float(val_bottom)
            f_current = float(currentVal)
            
            # Calculate gradient
            gradX = (f_right - f_left) / voxelScale[0]
            gradY = (f_top - f_bottom) / voxelScale[1]
            gradZ = (f_back - f_front) / voxelScale[2]
            gradient = [gradX, gradY, gradZ]
            grad_len = math.sqrt(sum(v**2 for v in gradient))
            if grad_len > 0:
                gradient = [v / grad_len for v in gradient]
            
            # Phong Shading
            shaded = [0.0, 0.0, 0.0, 0.0]
            if phongShading and f_current > EPSILON:
                lightDir = [-1.0, -1.0, 1.0]
                light_len = math.sqrt(sum(v**2 for v in lightDir))
                lightDir = [v / light_len for v in lightDir]
                diff = max(0.0, sum(gradient[i] * lightDir[i] for i in range(3))) * DIRECT_FACTOR
                diff = min(diff, DIRECT_FACTOR)
                
                tf = sample_1d(transferTexture, f_current / 255.0)
                
                shaded = [
                    tf[0] * ONE_MINUS_DIRECT_FACTOR + diff,
                    tf[1] * ONE_MINUS_DIRECT_FACTOR + diff,
                    tf[2] * ONE_MINUS_DIRECT_FACTOR + diff,
                    tf[3]
                ]
            else:
                tf = sample_1d(transferTexture, f_current / 255.0)
                shaded = tf
                
            # Plane Slicing (SLICE_PLANE)
            if sliceType == "SLICE_PLANE":
                d = signed_distance_plane(pos, planeNormal, planeDistance)
                if d < 0.01:
                    shaded[0] = max(0.0, min(1.0, shaded[0] + (0.01 - d) * 100.0))
                    
            # Blending
            blendFactor = shaded[3] * (1.0 - result[3])
            result[0] = result[0] + shaded[0] * blendFactor
            result[1] = result[1] + shaded[1] * blendFactor
            result[2] = result[2] + shaded[2] * blendFactor
            result[3] = result[3] + blendFactor
            
            if result[3] > 0.95:
                break
                
        dist += CACHE_DEPTH_MINUS_TWOF * scaledStep
        
    # 7. Output
    if not isBorder:
        result[0] = max(0.0, min(1.0, result[0]))
        result[1] = max(0.0, min(1.0, result[1]))
        result[2] = max(0.0, min(1.0, result[2]))
        result[3] = max(0.0, min(1.0, result[3]))
        outColor = [int(result[0] * 255.0), int(result[1] * 255.0), int(result[2] * 255.0), int(result[3] * 255.0)]
        pixels[globalY * imageWidth + globalX] = outColor
```

## Subtopics

### [CUDA 1D Volume Mapper with Adaptive Step Size and Shading](22425-cuda-1d-volume-mapper-with-adaptive-step-size-and-shading.md)
A GPU-based volume rendering method that casts rays through a 3D volume using an adaptive step size to skip empty space and compute photorealistic shading (Phong-Lambert) based on volume gradients. It uses 1D transfer functions for opacity and color, and early ray termination for performance. It builds on [GPU Volume Rendering with Shared Memory Caching and Phong Shading](21421-gpu-volume-rendering-with-shared-memory-caching-and-phong-sh.md) by replacing the shared memory caching with a direct 1D texture lookup approach and introducing adaptive stepping logic that backtracks in opaque regions to improve gradient estimation.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ where $N$ is the number of pixels and $M$ is the average number of samples per ray (dependent on volume density and `CACHE_DEPTH`) [S1, unofficial]. The shared memory cache reduces the number of global memory reads per shading calculation from 7 (for neighbors) to 1 (for the block), improving memory bandwidth efficiency [S1, unofficial].
*   **Memory Complexity:** $O(BLOCK\_WIDTH \cdot BLOCK\_HEIGHT \cdot CACHE\_DEPTH)$ bytes of shared memory per block [S1, unofficial]. For default values, this is $16 \cdot 16 \cdot 32 = 8192$ bytes (8 KB) per block [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance scales with the number of blocks launched [S1, unofficial]. The shared memory cache is most effective when the volume is dense and shading is enabled, as it amortizes the cost of fetching neighbor samples [S1, unofficial].
*   **Strengths:** Efficient gradient computation for Phong shading due to shared memory caching; supports plane slicing; early ray termination [S1, unofficial].
*   **Limitations:** Fixed block size and cache depth; requires OpenGL interop for front/back buffer inputs; border threads do not contribute to output, potentially causing artifacts at image edges if not handled correctly [S1, unofficial].
*   **When to use:** Interactive volume rendering on CUDA-capable GPUs where shading quality is important and memory bandwidth is a bottleneck [S1, unofficial].
*   **When not to use:** When adaptive stepping is required (use [CUDA 1D Volume Mapper with Adaptive Step Size and Shading](22425-cuda-1d-volume-mapper-with-adaptive-step-size-and-shading.md)) or when running on non-CUDA hardware [S1, unofficial].

## Background
This method originates from a final project for CS224 Interactive Computer Graphics, developed by Travis Fischer and Ben Herila in Fall 2010 [S1, unofficial]. It is part of the `volume-viz` repository, which demonstrates interactive volume rendering techniques using CUDA and OpenGL interop [S1, unofficial].

## Sources
[S1] jacobstern/volume-viz, https://github.com/jacobstern/volume-viz, fetched 2026-10-27 (unofficial)
