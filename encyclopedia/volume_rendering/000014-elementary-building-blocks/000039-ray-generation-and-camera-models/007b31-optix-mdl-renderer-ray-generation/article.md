# OptiX MDL Renderer Ray Generation

Also called: MDL Renderer Ray Generation, RS_SINGLE_GPU rendering strategy

## Overview
This method implements the ray generation program for an MDL-based path tracer within the NVIDIA OptiX framework, specifically designed to handle multi-GPU tiling, lens shading, and volume scattering via random walks [S1, unofficial]. It distinguishes itself from direct-write renderers by writing results into individual launch-sized local buffers, which are subsequently composited in a separate native CUDA kernel, thereby decoupling ray generation from final image assembly [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   `sysData`: A global structure containing system parameters including `deviceCount`, `tileShift`, `tileSize`, `resolution`, `iterationIndex`, `typeLens`, `texelBuffer`, and `clockScale` [S1, unofficial].
    *   `optixGetLaunchIndex()`: Returns the current thread's launch index [S1, unofficial].
    *   `optixGetLaunchDimensions()`: Returns the total launch dimensions [S1, unofficial].
*   **Outputs:**
    *   `sysData.texelBuffer`: A `CUdeviceptr` to the output buffer. When `USE_FP32_OUTPUT` is defined, it is interpreted as an array of `float4` (RGBA32F); otherwise, it is interpreted as `Half4` [S1, unofficial].

**Data Structures**
*   `PerRayData prd`: A structure holding ray state. Key fields include:
    *   `seed`: Random number generator seed (uint).
    *   `pos`: Ray origin (float3).
    *   `wi`: Ray direction (float3).
*   `LensRay`: The return type of the lens shader, containing:
    *   `org`: Ray origin (float3).
    *   `dir`: Ray direction (float3).

**Numbered Steps**
1.  **Initialization:** Get the current launch index `theLaunchIndex` and dimensions `theLaunchDim` [S1, unofficial].
2.  **Multi-GPU Tiling (Optional):** If `sysData.deviceCount > 1`, calculate the `launchColumn` using the `distribute` function. If `launchColumn` exceeds `sysData.resolution.x`, terminate the thread [S1, unofficial].
3.  **Coordinate Setup:** Define `screen` as `sysData.resolution` and `pixel` as `(launchColumn, theLaunchIndex.y)` [S1, unofficial].
4.  **RNG Seeding:** Initialize `prd.seed` using the TEA (Tiny Encryption Algorithm) hash of the linear pixel index and the current iteration index:
    $$ \text{prd.seed} = \text{tea}<4>(\text{theLaunchIndex.y} \times \text{theLaunchDim.x} + \text{launchColumn}, \text{sysData.iterationIndex}) $$
    [S1, unofficial].
5.  **Sample Generation:** Generate a 2D random sample `sample` using `rng2(prd.seed)` [S1, unofficial].
6.  **Lens Shader Invocation:** Call the lens shader identified by `sysData.typeLens` using `optixDirectCall`. Pass `screen`, `pixel`, and `sample` to obtain the initial ray geometry [S1, unofficial]:
    ```cpp
    const LensRay ray = optixDirectCall<LensRay, const float2, const float2, const float2>(sysData.typeLens, screen, pixel, sample);
    ```
7.  **Ray Payload Setup:** Assign the ray origin and direction to the payload:
    $$ \text{prd.pos} = \text{ray.org} $$
    $$ \text{prd.wi} = \text{ray.dir} $$
    [S1, unofficial].
8.  **Integration:** Compute the initial radiance by invoking the integrator function with the payload:
    $$ \text{radiance} = \text{integrator}(\text{prd}) $$
    [S1, unofficial].
9.  **Error Handling:**
    *   If `USE_DEBUG_EXCEPTIONS` is defined:
        *   If any component of `radiance` is NaN, set `radiance` to `(1000000.0f, 0.0f, 0.0f)` (super red) [S1, unofficial].
        *   Else if any component is Inf, set `radiance` to `(0.0f, 1000000.0f, 0.0f)` (super green) [S1, unofficial].
        *   Else if any component is negative, set `radiance` to `(0.0f, 0.0f, 1000000.0f)` (super blue) [S1, unofficial].
    *   If `USE_DEBUG_EXCEPTIONS` is not defined:
        *   If any component of `radiance` is NaN, skip writing to the buffer [S1, unofficial].
10. **Temporal View (Optional):** If `USE_TIME_VIEW` is defined, record `clockBegin` at start and `clockEnd` after integration. Calculate alpha:
    $$ \alpha = (\text{clockEnd} - \text{clockBegin}) \times \text{sysData.clockScale} $$
    [S1, unofficial].
11. **Buffer Index Calculation:** Calculate the linear index into the local buffer:
    $$ \text{index} = \text{theLaunchIndex.y} \times \text{theLaunchDim.x} + \text{theLaunchIndex.x} $$
    [S1, unofficial].
12. **Temporal Accumulation (Optional):** If `sysData.iterationIndex > 0`:
    *   Read the destination value `dst` from `buffer[index]` [S1, unofficial].
    *   If `USE_FP32_OUTPUT` and `USE_TIME_VIEW`:
        $$ \text{result} = \text{lerp}(\text{dst}, \text{make\_float4}(\text{radiance}, \alpha), \frac{1.0f}{\text{sysData.iterationIndex} + 1}) $$
        [S1, unofficial].
    *   If `USE_FP32_OUTPUT` and not `USE_TIME_VIEW`:
        $$ \text{radiance} = \text{lerp}(\text{make\_float3}(\text{dst}), \text{radiance}, \frac{1.0f}{\text{sysData.iterationIndex} + 1}) $$
        [S1, unofficial].
    *   If not `USE_FP32_OUTPUT` and `USE_TIME_VIEW`:
        $$ \text{result} = \text{lerp}(\text{dst}, \text{make\_float4}(\text{radiance}, \alpha), \frac{1.0f}{\text{sysData.iterationIndex} + 1}) $$
        [S1, unofficial].
    *   If not `USE_FP32_OUTPUT` and not `USE_TIME_VIEW`:
        $$ \text{radiance} = \text{lerp}(\text{make\_float3}(\text{dst}), \text{radiance}, \frac{1.0f}{\text{sysData.iterationIndex} + 1}) $$
        [S1, unofficial].
13. **Write Output:**
    *   If `USE_FP32_OUTPUT`:
        *   If `USE_TIME_VIEW`: Write `result` to `buffer[index]` [S1, unofficial].
        *   Else: Write `make_float4(radiance, 1.0f)` to `buffer[index]` [S1, unofficial].
    *   If not `USE_FP32_OUTPUT`:
        *   If `USE_TIME_VIEW`: Write `result` to `buffer[index]` [S1, unofficial].
        *   Else: Write `make_half4(radiance, 1.0f)` to `buffer[index]` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for OptiX MDL Renderer Ray Generation
# Assumes access to OptiX runtime functions and sysData global structure

def raygen_path_tracer_local_copy():
    # 1. Get launch info
    theLaunchIndex = make_uint2(optixGetLaunchIndex())
    theLaunchDim = make_uint2(optixGetLaunchDimensions())
    launchColumn = theLaunchIndex.x

    # 2. Multi-GPU Tiling
    if sysData.deviceCount > 1:
        launchColumn = distribute(theLaunchIndex)
        if launchColumn >= sysData.resolution.x:
            return

    # 3. Initialize PerRayData
    prd = PerRayData()
    
    # 4. Seed RNG
    linearPixelIndex = theLaunchIndex.y * theLaunchDim.x + launchColumn
    prd.seed = tea<4>(linearPixelIndex, sysData.iterationIndex)

    # 5. Coordinates
    screen = make_float2(sysData.resolution)
    pixel = make_float2(launchColumn, theLaunchIndex.y)

    # 6. Sample
    sample = rng2(prd.seed)

    # 7. Lens Shader
    ray = optixDirectCall<LensRay, const float2, const float2, const float2>(
        sysData.typeLens, screen, pixel, sample
    )
    prd.pos = ray.org
    prd.wi = ray.dir

    # 8. Integrate
    radiance = integrator(prd)

    # 9. Error Handling
    if USE_DEBUG_EXCEPTIONS:
        if isnan(radiance.x) or isnan(radiance.y) or isnan(radiance.z):
            radiance = make_float3(1000000.0f, 0.0f, 0.0f)
        elif isinf(radiance.x) or isinf(radiance.y) or isinf(radiance.z):
            radiance = make_float3(0.0f, 1000000.0f, 0.0f)
        elif radiance.x < 0.0f or radiance.y < 0.0f or radiance.z < 0.0f:
            radiance = make_float3(0.0f, 0.0f, 1000000.0f)
    else:
        if isnan(radiance.x) or isnan(radiance.y) or isnan(radiance.z):
            return # Skip write

    # 10. Temporal View Setup
    alpha = 0.0f
    if USE_TIME_VIEW:
        clockEnd = clock()
        alpha = (clockEnd - clockBegin) * sysData.clockScale

    # 11. Buffer Index
    index = theLaunchIndex.y * theLaunchDim.x + theLaunchIndex.x

    # 12. Accumulation
    if sysData.iterationIndex > 0:
        if USE_FP32_OUTPUT:
            buffer = reinterpret_cast<float4*>(sysData.texelBuffer)
            dst = buffer[index]
            if USE_TIME_VIEW:
                result = lerp(dst, make_float4(radiance, alpha), 1.0f / float(sysData.iterationIndex + 1))
                buffer[index] = result
            else:
                radiance = lerp(make_float3(dst), radiance, 1.0f / float(sysData.iterationIndex + 1))
                buffer[index] = make_float4(radiance, 1.0f)
        else:
            buffer = reinterpret_cast<Half4*>(sysData.texelBuffer)
            dst = buffer[index]
            if USE_TIME_VIEW:
                result = lerp(dst, make_half4(radiance, alpha), 1.0f / float(sysData.iterationIndex + 1))
                buffer[index] = result
            else:
                radiance = lerp(make_float3(dst), radiance, 1.0f / float(sysData.iterationIndex + 1))
                buffer[index] = make_half4(radiance, 1.0f)
    else:
        # No accumulation, just write
        if USE_FP32_OUTPUT:
            buffer = reinterpret_cast<float4*>(sysData.texelBuffer)
            if USE_TIME_VIEW:
                buffer[index] = make_float4(radiance, alpha)
            else:
                buffer[index] = make_float4(radiance, 1.0f)
        else:
            buffer = reinterpret_cast<Half4*>(sysData.texelBuffer)
            if USE_TIME_VIEW:
                buffer[index] = make_half4(radiance, alpha)
            else:
                buffer[index] = make_half4(radiance, 1.0f)

def distribute(launchIndex):
    # Calculate block coordinates
    xBlock = launchIndex.x >> sysData.tileShift.x
    yBlock = launchIndex.y >> sysData.tileShift.y
    
    # Calculate tile coordinate
    xTile = xBlock * sysData.deviceCount + ((sysData.deviceIndex + yBlock) % sysData.deviceCount)
    
    # Calculate horizontal pixel coordinate
    # tileSize must be power-of-two for bitwise AND modulo
    return xTile * sysData.tileSize.x + (launchIndex.x & (sysData.tileSize.x - 1))
```

**Parameters**
*   `sysData.typeLens`: Identifier for the lens shader implementation [S1, unofficial].
*   `sysData.texelBuffer`: Device pointer to the output buffer [S1, unofficial].
*   `sysData.iterationIndex`: Current accumulation iteration index [S1, unofficial].
*   `sysData.clockScale`: Scaling factor for time view alpha calculation [S1, unofficial].
*   `sysData.deviceCount`: Number of GPUs in the system [S1, unofficial].
*   `sysData.tileShift`: Used to calculate block coordinates from launch index [S1, unofficial].
*   `sysData.tileSize`: Tile width, must be a power of two for the modulo operation in `distribute` [S1, unofficial].
*   `sysData.resolution`: Full rendering resolution [S1, unofficial].

**Edge Cases and Pitfalls**
*   **NaN Handling:** In debug mode (`USE_DEBUG_EXCEPTIONS`), NaN radiance values are replaced with super red `(1000000.0f, 0.0f, 0.0f)`. In release mode, threads producing NaN radiance skip writing to the buffer entirely [S1, unofficial].
*   **Negative Radiance:** Detected in debug mode and replaced with super blue `(0.0f, 0.0f, 1000000.0f)` [S1, unofficial].
*   **Multi-GPU Tiling:** The `distribute` function relies on `sysData.tileSize` being a power of two to use bitwise AND for the modulo operation [S1, unofficial].
*   **Buffer Interpretation:** The output buffer format depends on `USE_FP32_OUTPUT`. If false, the buffer is treated as `Half4` [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The ray generation step is $O(1)$ per thread, dominated by the lens shader evaluation and the integrator call. The accumulation step is also $O(1)$ per thread.
*   **Memory Complexity:** Each thread writes to a local launch-sized buffer. The total memory usage scales with the number of threads and the buffer size (float4 or half4 per pixel) [S1, unofficial].
*   **Performance:** The use of local buffers and subsequent compositing allows for efficient multi-GPU tiling without direct contention on the final image buffer during ray generation [S1, unofficial].
*   **Strengths:** Decouples ray generation from final image assembly, facilitating multi-GPU scaling and flexible output formats (FP32/Half) [S1, unofficial].
*   **Limitations:** Requires a separate compositing step. Debug coloring consumes extra instructions and memory writes [S1, unofficial].

## Background
This method originates from the NVIDIA OptiX Apps project, specifically the MDL renderer implementation [S1, unofficial]. It is part of the `RS_SINGLE_GPU` rendering strategy, which can be extended to multi-GPU setups via the tiling mechanism [S1, unofficial]. The code is found in `raygeneration.cu` within the OptiX Apps repository [S1, unofficial].

## Sources
[S1] OptiX_Apps/apps/MDL_renderer/shaders/raygeneration.cu at ... - GitHub, https://github.com/NVIDIA/OptiX_Apps/blob/master/apps/MDL_renderer/shaders/raygeneration.cu, fetched 2026-11-05 (unofficial)
