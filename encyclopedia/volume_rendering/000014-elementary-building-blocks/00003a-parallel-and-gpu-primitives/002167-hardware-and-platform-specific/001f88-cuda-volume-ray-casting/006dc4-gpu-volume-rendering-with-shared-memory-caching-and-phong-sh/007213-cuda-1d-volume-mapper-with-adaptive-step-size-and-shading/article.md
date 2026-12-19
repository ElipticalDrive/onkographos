# CUDA 1D Volume Mapper with Adaptive Step Size and Shading

Also called: Adaptive Ray Casting with Gradient-Based Shading

## Overview
A GPU-based volume rendering method that casts rays through a 3D volume using an adaptive step size to skip empty space and compute photorealistic Phong-Lambert shading based on volume gradients [S1, unofficial]. It builds on [GPU Volume Rendering with Shared Memory Caching and Phong Shading](21421-gpu-volume-rendering-with-shared-memory-caching-and-phong-sh.md) by replacing shared memory caching with direct 1D texture lookups and introducing adaptive stepping logic that backtracks in opaque regions to improve gradient estimation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: 3D volume texture (`CUDA_vtkCUDA1DVolumeMapper_input_texture`), 1D transfer function textures for alpha (`alpha_texture_1D`), gradient alpha (`galpha_texture_1D`), and color components (`colorR_texture_1D`, `colorG_texture_1D`, `colorB_texture_1D`) [S1, unofficial].
- Input Data Structures: `CUDA_vtkCUDA1DVolumeMapper_trfInfo` (struct containing `intensityLow`, `intensityMultiplier`, `gradientLow`, `gradientMultiplier`), `volInfo` (struct containing `SpacingReciprocal` (float3), `Spacing` (float3), `Ambient` (float), `Diffuse` (float), `Specular` (float2)), `outInfo` (struct containing `rayStartX/Y/Z`, `rayIncX/Y/Z`, `numSteps`, `deviceOutputImage`), `dRandomRayOffsets` (array indexed by `threadIdx.x + BLOCK_DIM2D * threadIdx.y`), `BLOCK_DIM2D` (constant block dimension) [S1, unofficial].
- Output: `uchar4` pixel value in `outInfo.deviceOutputImage` [S1, unofficial].

**Data Structures:**
- Textures are bound with linear filter and clamp address mode [S1, unofficial]. The 3D input texture uses unnormalized coordinates [S1, unofficial].

**Numbered Steps:**
1. Initialize output `outputVal` (float4): `x=0.0f`, `y=0.0f`, `z=0.0f`, `w=1.0f` (where `w` represents remaining opacity) [S1, unofficial].
2. Load transfer function and volume info into registers: `functRangeLow` (`intensityLow`), `functRangeMulti` (`intensityMultiplier`), `gradRangeLow` (`gradientLow`), `gradRangeMulti` (`gradientMultiplier`), `space` (`SpacingReciprocal`), `incSpace` (`Spacing`), `ambient` (`Ambient`), `diffuse` (`Diffuse`), `spec` (`Specular`) [S1, unofficial].
3. Apply randomized offset: `retDepth = dRandomRayOffsets[threadIdx.x + BLOCK_DIM2D * threadIdx.y]` [S1, unofficial]. Update `maxSteps = __float2int_rd(numSteps - retDepth)` [S1, unofficial]. Update `rayStart` by adding `retDepth * rayInc` to each component [S1, unofficial].
4. Calculate `rayLength = sqrtf(rayInc.x*rayInc.x*incSpace.x*incSpace.x + rayInc.y*rayInc.y*incSpace.y*incSpace.y + rayInc.z*rayInc.z*incSpace.z*incSpace.z)` [S1, unofficial].
5. Initialize step flags: `step.x = 0`, `step.y = 0` [S1, unofficial].
6. Loop `while(maxSteps > 0)`:
   - Calculate `tempIndex = functRangeMulti * (tex3D(CUDA_vtkCUDA1DVolumeMapper_input_texture, rayStart.x, rayStart.y, rayStart.z) - functRangeLow)` [S1, unofficial].
   - Fetch `alpha = tex1D(alpha_texture_1D, tempIndex)` [S1, unofficial].
   - If `alpha > 0.0f`: Set `step.x = step.y`, `step.y = 0` [S1, unofficial]. Move ray: `rayStart += (step.x ? -rayInc : rayInc)` [S1, unofficial]. Update `maxSteps += (step.x ? 1 : -1)` [S1, unofficial]. If `!step.x`: Compute gradient using central differences: `gradient.x = (tex3D(CUDA_vtkCUDA1DVolumeMapper_input_texture, rayStart.x+0.5f, rayStart.y, rayStart.z) - tex3D(CUDA_vtkCUDA1DVolumeMapper_input_texture, rayStart.x-0.5f, rayStart.y, rayStart.z)) * space.x` (similarly for y, z) [S1, unofficial]. Compute `gradMag = sqrtf(dot(gradient, gradient))` [S1, unofficial]. Update `alpha *= isfinite(gradRangeMulti) ? tex1D(galpha_texture_1D, gradRangeMulti*(gradMag-gradRangeLow)) : 1.0f` [S1, unofficial]. Compute `phongLambert = saturate(abs(gradient.x*rayInc.x*incSpace.x + gradient.y*rayInc.y*incSpace.y + gradient.z*rayInc.z*incSpace.z) / (gradMag * rayLength))` [S1, unofficial]. Compute `shadeD = ambient + diffuse * phongLambert` [S1, unofficial]. Compute `shadeS = spec.x * pow(phongLambert, spec.y)` [S1, unofficial]. Accumulate opacity: `multiplier = outputVal.w * alpha`, `outputVal.w *= (1.0f - alpha)` [S1, unofficial]. Accumulate color: `outputVal.x += multiplier * saturate(shadeD * tex1D(colorR_texture_1D, tempIndex) + shadeS)` (similarly for y, z) [S1, unofficial].
   - Check early termination: If `outputVal.w < 0.015625f`, set `outputVal.w = 0.0f` and `break` [S1, unofficial].
   - Else (if `alpha <= 0.0f`): If `!step.x`, move ray forward: `rayStart += rayInc`, `maxSteps--` [S1, unofficial]. Set `step.y = !(step.x)` [S1, unofficial]. Move ray forward: `rayStart += rayInc`, `maxSteps--` [S1, unofficial]. Set `step.x = 0` [S1, unofficial].
7. After loop, adjust output: `outputVal.w = 1.0f - outputVal.w`. Saturate color components: `outputVal.x = saturate(outputVal.x)`, etc. [S1, unofficial].
8. In `CUDA_vtkCUDA1DVolumeMapper_CUDAkernel_Composite`: Calculate `index.x = blockDim.x * blockIdx.x + threadIdx.x`, `index.y = blockDim.y * blockIdx.y + threadIdx.y` [S1, unofficial]. Calculate `outindex = index.x + index.y * outInfo.resolution.x` [S1, unofficial]. Load `rayStart`, `rayInc`, `numSteps` from `outInfo` arrays [S1, unofficial]. Call `CUDA_vtkCUDA1DVolumeMapper_CUDAkernel_CastRays1D(rayStart, numSteps, rayInc, outputVal)` [S1, unofficial]. Convert `outputVal` to `uchar4` by multiplying by 255.0f [S1, unofficial]. Store in `outInfo.deviceOutputImage[outindex]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def saturate(val):
    return max(0.0, min(1.0, val))

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def CastRays1D(rayStart, numSteps, rayInc, outputVal, trfInfo, volInfo, outInfo, dRandomRayOffsets, BLOCK_DIM2D, threadIdx):
    # 1. Initialize output
    outputVal[0] = 0.0
    outputVal[1] = 0.0
    outputVal[2] = 0.0
    outputVal[3] = 1.0

    # 2. Load constants
    functRangeLow = trfInfo['intensityLow']
    functRangeMulti = trfInfo['intensityMultiplier']
    gradRangeLow = trfInfo['gradientLow']
    gradRangeMulti = trfInfo['gradientMultiplier']
    space = volInfo['SpacingReciprocal']
    incSpace = volInfo['Spacing']
    ambient = volInfo['Ambient']
    diffuse = volInfo['Diffuse']
    spec = volInfo['Specular']

    # 3. Randomized offset
    thread_idx = threadIdx[0] + BLOCK_DIM2D * threadIdx[1]
    retDepth = dRandomRayOffsets[thread_idx]
    maxSteps = int(numSteps - retDepth)  # __float2int_rd
    rayStart[0] += retDepth * rayInc[0]
    rayStart[1] += retDepth * rayInc[1]
    rayStart[2] += retDepth * rayInc[2]

    # 4. Ray length
    rayLength = math.sqrt(rayInc[0]**2 * incSpace[0]**2 + rayInc[1]**2 * incSpace[1]**2 + rayInc[2]**2 * incSpace[2]**2)

    # 5. Step flags
    step_x = 0
    step_y = 0

    # 6. Loop
    while maxSteps > 0:
        # Calculate texture index
        intensity = tex3D_vol(rayStart[0], rayStart[1], rayStart[2])
        tempIndex = functRangeMulti * (intensity - functRangeLow)
        
        # Fetch opacity
        alpha = tex1D_alpha(tempIndex)

        if alpha > 0.0:
            step_x = step_y
            step_y = 0
            
            # Move ray
            if step_x:
                rayStart[0] -= rayInc[0]
                rayStart[1] -= rayInc[1]
                rayStart[2] -= rayInc[2]
                maxSteps += 1
            else:
                rayStart[0] += rayInc[0]
                rayStart[1] += rayInc[1]
                rayStart[2] += rayInc[2]
                maxSteps -= 1

            if not step_x:
                # Compute gradient using central differences
                grad_x = (tex3D_vol(rayStart[0] + 0.5, rayStart[1], rayStart[2]) - 
                          tex3D_vol(rayStart[0] - 0.5, rayStart[1], rayStart[2])) * space[0]
                grad_y = (tex3D_vol(rayStart[0], rayStart[1] + 0.5, rayStart[2]) - 
                          tex3D_vol(rayStart[0], rayStart[1] - 0.5, rayStart[2])) * space[1]
                grad_z = (tex3D_vol(rayStart[0], rayStart[1], rayStart[2] + 0.5) - 
                          tex3D_vol(rayStart[0], rayStart[1], rayStart[2] - 0.5)) * space[2]
                
                gradMag = math.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
                
                # Update alpha with gradient info
                if math.isfinite(gradRangeMulti):
                    galpha_idx = gradRangeMulti * (gradMag - gradRangeLow)
                    alpha *= tex1D_galpha(galpha_idx)
                else:
                    alpha *= 1.0

                # Phong-Lambert shading
                numerator = abs(grad_x * rayInc[0] * incSpace[0] + 
                                grad_y * rayInc[1] * incSpace[1] + 
                                grad_z * rayInc[2] * incSpace[2])
                phongLambert = saturate(numerator / (gradMag * rayLength))
                
                shadeD = ambient + diffuse * phongLambert
                shadeS = spec[0] * (phongLambert ** spec[1])

                # Accumulate
                multiplier = outputVal[3] * alpha
                outputVal[3] *= (1.0 - alpha)
                
                colorR = tex1D_colorR(tempIndex)
                colorG = tex1D_colorG(tempIndex)
                colorB = tex1D_colorB(tempIndex)
                
                outputVal[0] += multiplier * saturate(shadeD * colorR + shadeS)
                outputVal[1] += multiplier * saturate(shadeD * colorG + shadeS)
                outputVal[2] += multiplier * saturate(shadeD * colorB + shadeS)

            # Early termination
            if outputVal[3] < 0.015625:
                outputVal[3] = 0.0
                break

        else:
            # Alpha <= 0
            if not step_x:
                rayStart[0] += rayInc[0]
                rayStart[1] += rayInc[1]
                rayStart[2] += rayInc[2]
                maxSteps -= 1
            
            step_y = not step_x
            
            rayStart[0] += rayInc[0]
            rayStart[1] += rayInc[1]
            rayStart[2] += rayInc[2]
            maxSteps -= 1
            step_x = 0

    # 7. Final adjustment
    outputVal[3] = 1.0 - outputVal[3]
    outputVal[0] = saturate(outputVal[0])
    outputVal[1] = saturate(outputVal[1])
    outputVal[2] = saturate(outputVal[2])

def Composite(outInfo, BLOCK_DIM2D, threadIdx, blockIdx, blockDim):
    index_x = blockDim[0] * blockIdx[0] + threadIdx[0]
    index_y = blockDim[1] * blockIdx[1] + threadIdx[1]
    outindex = index_x + index_y * outInfo['resolution'][0]
    
    rayStart = (outInfo['rayStartX'][outindex], outInfo['rayStartY'][outindex], outInfo['rayStartZ'][outindex])
    rayInc = (outInfo['rayIncX'][outindex], outInfo['rayIncY'][outindex], outInfo['rayIncZ'][outindex])
    numSteps = outInfo['numSteps'][outindex]
    
    outputVal = [0.0, 0.0, 0.0, 1.0]
    CastRays1D(rayStart, numSteps, rayInc, outputVal, trfInfo, volInfo, outInfo, dRandomRayOffsets, BLOCK_DIM2D, threadIdx)
    
    # Convert to uchar4
    out = (
        int(outputVal[0] * 255.0),
        int(outputVal[1] * 255.0),
        int(outputVal[2] * 255.0),
        int(outputVal[3] * 255.0)
    )
    outInfo['deviceOutputImage'][outindex] = out
```

**Edge Cases and Pitfalls:**
- Gradient calculation uses central differences with offsets of +/-0.5f. If the volume texture coordinates are out of bounds, the clamp address mode handles it, but the gradient might be inaccurate at boundaries [S1, unofficial].
- Early ray termination threshold is hardcoded to `0.015625f` (1/64). If remaining opacity drops below this, the ray is terminated and opacity is set to 0 [S1, unofficial].
- The step size adaptation logic uses `step.x` and `step.y` flags to alternate between forward and backward steps when encountering opaque regions, potentially moving backward along the ray [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of steps per ray, but adaptive stepping reduces the average number of steps by skipping empty space. Early ray termination further reduces computation for opaque regions [S1, unofficial].
- **Memory Complexity:** Low per-thread memory usage (registers for constants and flags). Global memory usage includes the 3D volume texture and 1D transfer function textures [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of pixels (threads) and the complexity of the volume (density of non-zero alpha regions) [S1, unofficial].
- **Strengths:** Photorealistic shading via gradient-based Phong-Lambert model. Adaptive stepping improves performance in sparse volumes. Early ray termination handles opaque objects efficiently [S1, unofficial].
- **Limitations:** Gradient calculation at boundaries can be inaccurate due to clamp address mode. Backstepping logic adds complexity and potential for oscillation in highly opaque regions [S1, unofficial].
- **When to use:** Interactive volume rendering where shading quality is important and volumes have significant empty space [S1, unofficial].
- **When not to use:** Volumes with uniform density (adaptive stepping provides no benefit) or where boundary artifacts are critical [S1, unofficial].

## Background
Origin: Developed by John Stuart Haberl Baxter at Dr. Peter's Lab at Robarts Research Institute, first documented on May 11, 2012 [S1, unofficial]. It is part of the CUDAVolumeRendering library [S1, unofficial].

## Sources
[S1] finetjul/CUDAVolumeRendering, https://github.com/finetjul/CUDAVolumeRendering, fetched 2026-10-27 (unofficial)
