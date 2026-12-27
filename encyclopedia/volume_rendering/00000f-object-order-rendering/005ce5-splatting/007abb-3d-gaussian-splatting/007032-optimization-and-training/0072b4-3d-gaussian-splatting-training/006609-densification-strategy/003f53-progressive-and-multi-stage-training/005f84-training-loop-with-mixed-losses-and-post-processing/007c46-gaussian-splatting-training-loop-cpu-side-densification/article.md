# Gaussian Splatting Training Loop (CPU-side Densification)

Also called: CPU-side Densification

## Overview
This method implements the iterative optimization cycle for 3D Gaussian Splatting, specifically handling the densification phase where new Gaussians are created or existing ones are pruned based on training gradients [S1, unofficial]. It builds on [Training Loop with Mixed Losses and Post-Processing](17879-training-loop-with-mixed-losses-and-post-processing.md) by executing the forward/backward rasterization and gradient accumulation on the GPU, then transferring necessary state to the CPU to perform complex, non-parallelizable logic for splitting, cloning, and culling splats [S1, unofficial]. It is distinguished from pure GPU-side densification approaches by its explicit host-device synchronization for topology changes, trading off transfer latency for implementation simplicity given that densification occurs infrequently [S1, unofficial].

## How it works
**Inputs:**
- `model`: Current Gaussian model state on device (`ModelSplatsDevice`), containing `count` (number of splats), `shCoeffs` (SH coefficients count), and device pointers for locations, SHs, scales, opacities, rotations [S1, unofficial].
- `truthFrameBuffersW`: List of truth frame buffers (ground truth images) for the current iteration [S1, unofficial].
- `devRasterized`: Device pointer to the rasterized output image [S1, unofficial].
- `devLossPixels`: Device pointer to the computed loss pixels [S1, unofficial].
- `devVarLocations`: Device pointer to per-splat variance data [S1, unofficial].
- `devAvgGradLocations`, `devAvgGradShs`, `devAvgGradScales`, `devAvgGradOpacities`, `devAvgGradRotations`: Device pointers for accumulated gradients [S1, unofficial].
- `project`: Configuration object containing learning rates (`lrLocation`, `lrSh`, `lrScale`, `lrOpacity`, `lrRotation`), culling/densification thresholds (`paramCullOpacity`, `paramSplitSize`, etc.), and capacity limits [S1, unofficial].
- `camera`: Camera state including `location`, `fovDegY` [S1, unofficial].
- `matView`, `matProjView`: View and projection matrices [S1, unofficial].
- `densify`: Boolean flag indicating if densification should occur this iteration [S1, unofficial].

**Outputs:**
- Updated `model` with new splat count and parameters [S1, unofficial].
- Updated gradient buffers for the next iteration [S1, unofficial].

**Data Structures:**
- `ModelSplatsHost`: Host-side representation of the Gaussian model, containing arrays for `locations` (float, size `count * 3`), `scales` (float, size `count * 3`), `rotations` (float, size `count * 4`), `opacities` (float, size `count`), and `shCoeffs` (float, size `count * 3 * shCoeffs`) [S1, unofficial].
- `devGradLocations`: Float array, size `model->count * 3` [S1, unofficial].
- `devGradShs`: Float array, size `model->count * 3 * model->shCoeffs` [S1, unofficial].
- `devGradScales`: Float array, size `model->count * 3` [S1, unofficial].
- `devGradOpacities`: Float array, size `model->count` [S1, unofficial].
- `devGradRotations`: Float array, size `model->count * 4` [S1, unofficial].
- `devGradMean2D`: Float array, size `model->count * 3` [S1, unofficial].
- `devGradConic`: Float array, size `model->count * 4` [S1, unofficial].
- `devGradColor`: Float array, size `model->count * 3` [S1, unofficial].
- `devGradCov3D`: Float array, size `model->count * 6` [S1, unofficial].
- `devAvgGradLocations`: Float array, size `model->count * 3` [S1, unofficial].
- `devAvgGradShs`: Float array, size `model->count * 3 * model->shCoeffs` [S1, unofficial].
- `devAvgGradScales`: Float array, size `model->count * 3` [S1, unofficial].
- `devAvgGradOpacities`: Float array, size `model->count` [S1, unofficial].
- `devAvgGradRotations`: Float array, size `model->count * 4` [S1, unofficial].
- `devVarLocations`: Float array, size `model->count` [S1, unofficial].

**Steps:**
1. **Forward Rasterization:** Allocate temporary buffers `geomBuffer`, `binningBuffer`, `imgBuffer` on the device [S1, unofficial]. Call `CudaRasterizer::Rasterizer::forward` with parameters: `model->count`, `model->shDegree`, `model->shCoeffs`, `devBackground`, `RENDER_RESOLUTION_X`, `RENDER_RESOLUTION_Y`, `model->devLocations`, `model->devShs`, `nullptr`, `model->devOpacities`, `model->devScales`, `1.0f`, `model->devRotations`, `nullptr`, `devMatView`, `devMatProjView`, `devCameraLocation`, `tan(glm::radians(camera.fovDegY) * 0.5f)`, `tan(glm::radians(camera.fovDegY) * 0.5f)`, `false`, `devRasterized`, `nullptr`, `true` [S1, unofficial]. This returns `countRendered` [S1, unofficial].
2. **Loss Computation:** Execute kernel `imageIntToLoss<<<256, 256>>>(truthFrameBuffer, devRasterized, devLossPixels, 256 * 256, RENDER_RESOLUTION_X, RENDER_RESOLUTION_Y)` to convert float-based rasterized image to int-based loss values [S1, unofficial].
3. **Gradient Buffer Initialization:** Zero-initialize all gradient buffers on the device using `cudaMemset`: `devGradLocations` (size `model->count * 3 * sizeof(float)`), `devGradShs` (size `model->count * 3 * model->shCoeffs * sizeof(float)`), `devGradScales` (size `model->count * 3 * sizeof(float)`), `devGradOpacities` (size `model->count * sizeof(float)`), `devGradRotations` (size `model->count * 4 * sizeof(float)`), `devGradMean2D` (size `model->count * 3 * sizeof(float)`), `devGradConic` (size `model->count * 4 * sizeof(float)`), `devGradColor` (size `model->count * 3 * sizeof(float)`), `devGradCov3D` (size `model->count * 6 * sizeof(float)`) [S1, unofficial].
4. **Backward Rasterization:** Call `CudaRasterizer::Rasterizer::backward` with parameters: `model->count`, `model->shDegree`, `model->shCoeffs`, `countRendered`, `devBackground`, `RENDER_RESOLUTION_X`, `RENDER_RESOLUTION_Y`, `model->devLocations`, `model->devShs`, `nullptr`, `model->devScales`, `1.0f`, `model->devRotations`, `nullptr`, `devMatView`, `devMatProjView`, `devCameraLocation`, `tan(glm::radians(camera.fovDegY) * 0.5f)`, `tan(glm::radians(camera.fovDegY) * 0.5f)`, `nullptr`, `geomBuffer`, `binningBuffer`, `imgBuffer`, `devLossPixels`, `devGradMean2D`, `devGradConic`, `devGradOpacities`, `devGradColor`, `devGradLocations`, `devGradCov3D`, `devGradShs`, `devGradScales`, `devGradRotations`, `true` [S1, unofficial].
5. **Gradient Accumulation:** Execute kernel `accumulateGradients<<<256, 256>>>(devVarLocations, devAvgGradLocations, devAvgGradShs, devAvgGradScales, devAvgGradOpacities, devAvgGradRotations, devGradLocations, devGradShs, devGradScales, devGradOpacities, devGradRotations, (float)truthFrameBuffersW.size() * 2.0f, model->shCoeffs, 256 * 256, model->count)` to accumulate gradients into an averaged pool [S1, unofficial].
6. **Free Rasterizer Buffers:** Call `cudaFree(geomBuffer)`, `cudaFree(binningBuffer)`, `cudaFree(imgBuffer)` [S1, unofficial].
7. **Gradient Application:** Execute kernel `applyGradients<<<256, 256>>>(model->devLocations, model->devShs, model->devScales, model->devOpacities, model->devRotations, devAvgGradLocations, devAvgGradShs, devAvgGradScales, devAvgGradOpacities, devAvgGradRotations, project.lrLocation, project.lrSh, project.lrScale, project.lrOpacity, project.lrRotation, project.paramScaleMax, model->shCoeffs, 256 * 256, model->count)` to update model parameters using averaged gradients [S1, unofficial].
8. **Densification (if `densify` is true):** Transfer state to host, classify splats, split/clone/prune, and transfer back to device. The logic is implemented as follows:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def densify(model, project, var_locations, grad_locations):
    model_host = ModelSplatsHost(model)
    to_split, to_clone, to_remove = set(), set(), set()
    
    for i in range(model_host.count):
        size_mag = glm.length(glm.vec3(model_host.scales[i*3], model_host.scales[i*3+1], model_host.scales[i*3+2]))
        if model_host.opacities[i] <= project.paramCullOpacity or size_mag < project.paramCullSize:
            to_remove.add(i)
        elif var_locations[i] - glm.length(glm.vec3(grad_locations[i*3], grad_locations[i*3+1], grad_locations[i*3+2])) > project.paramDensifyVariance:
            if size_mag > project.paramSplitSize:
                to_split.add(i)
            else:
                to_clone.add(i)
                
    for i in to_split:
        if model_host.count < model_host.capacity:
            loc_pre = glm.vec3(model_host.locations[i*3], model_host.locations[i*3+1], model_host.locations[i*3+2])
            scale_pre = glm.vec3(model_host.scales[i*3], model_host.scales[i*3+1], model_host.scales[i*3+2])
            rot_pre = glm.quat(model_host.rotations[i*4], model_host.rotations[i*4+1], model_host.rotations[i*4+2], model_host.rotations[i*4+3])
            
            scale_offset4 = glm.vec4(scale_pre.x, scale_pre.y, scale_pre.z, 1.0)
            if scale_pre.x > scale_pre.y and scale_pre.x > scale_pre.z:
                scale_offset4 *= glm.vec4(1.0, 0.0, 0.0, 1.0)
            elif scale_pre.y > scale_pre.z:
                scale_offset4 *= glm.vec4(0.0, 1.0, 0.0, 1.0)
            else:
                scale_offset4 *= glm.vec4(0.0, 0.0, 1.0, 1.0)
                
            scale_offset4 = glm.mat4(rot_pre) * scale_offset4
            offset_vec = glm.vec3(scale_offset4.x / scale_offset4.w, scale_offset4.y / scale_offset4.w, scale_offset4.z / scale_offset4.w)
            
            loc_new1 = loc_pre + offset_vec * project.paramSplitDistance * 0.5
            loc_new2 = loc_pre - offset_vec * project.paramSplitDistance * 0.5
            scale_new = scale_pre * project.paramSplitScale
            
            i2 = model_host.count
            model_host.locations[i2] = loc_new2
            model_host.scales[i2] = scale_new
            model_host.copy_features(i, i2)
            
            model_host.locations[i] = loc_new1
            model_host.scales[i] = scale_new
            model_host.count += 1
            
    for i in to_clone:
        if model_host.count < model_host.capacity:
            loc_pre = glm.vec3(model_host.locations[i*3], model_host.locations[i*3+1], model_host.locations[i*3+2])
            scale_pre = glm.vec3(model_host.scales[i*3], model_host.scales[i*3+1], model_host.scales[i*3+2])
            rot_pre = glm.quat(model_host.rotations[i*4], model_host.rotations[i*4+1], model_host.rotations[i*4+2], model_host.rotations[i*4+3])
            
            dir_gradient = glm.normalize(glm.vec3(grad_locations[i*3], grad_locations[i*3+1], grad_locations[i*3+2]))
            offset4 = glm.mat4(rot_pre) * glm.vec4(scale_pre.x, scale_pre.y, scale_pre.z, 1.0)
            loc_new = loc_pre + glm.vec3(offset4.x / offset4.w, offset4.y / offset4.w, offset4.z / offset4.w) * dir_gradient * project.paramCloneDistance
            
            i2 = model_host.count
            model_host.locations[i2] = loc_new
            model_host.copy_features(i, i2)
            model_host.count += 1
            
    if to_remove:
        current_preserved = 0
        for j in range(model_host.count):
            if j not in to_remove:
                if j != current_preserved:
                    model_host.copy_splat(j, current_preserved)
                current_preserved += 1
        model_host.count = current_preserved
        
    return ModelSplatsDevice(model_host)
```

**Parameters:**
- `project.paramCullOpacity`: Threshold for culling splats based on opacity [S1, unofficial].
- `project.paramCullSize`: Threshold for culling splats based on size magnitude [S1, unofficial].
- `project.paramDensifyVariance`: Threshold for densification decision, comparing variance minus gradient magnitude [S1, unofficial].
- `project.paramSplitSize`: Threshold for deciding whether to split or clone a volatile splat [S1, unofficial].
- `project.paramSplitDistance`: Distance factor for splitting splats along the largest scale axis [S1, unofficial].
- `project.paramSplitScale`: Scaling factor applied to the new splats during splitting [S1, unofficial].
- `project.paramCloneDistance`: Distance factor for offsetting cloned splats along the gradient direction [S1, unofficial].

**Edge Cases and Pitfalls:**
- Densification operations are performed on the CPU because they are complicated and not easily parallelizable, despite being slower, because they occur only about 1/200 of the iterations [S1, unofficial].
- Capacity checks (`modelHost.count < modelHost.capacity`) are required before splitting or cloning to prevent buffer overflows [S1, unofficial].
- The variance calculation `varLocations[i] - glm::length(...)` assumes `varLocations` represents a scalar variance metric per splat, while `gradLocations` is a 3D vector [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The GPU rasterization and gradient computation are $O(N \cdot M)$ where $N$ is the number of splats and $M$ is the number of pixels [G]. The CPU densification step is $O(N)$ for classification and $O(K)$ for splitting/cloning/pruning where $K$ is the number of splats affected [G]. Since densification occurs infrequently (approx. 1/200 iterations), the average overhead per iteration is low [S1, unofficial].
- **Memory Complexity:** Requires host memory for `ModelSplatsHost`, `varLocations`, and `gradLocations`, sized proportional to the number of splats [S1, unofficial]. Device memory for gradient buffers is also proportional to the number of splats [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of splats and resolution [G]. CPU transfer becomes a bottleneck if the number of splats is very large, but the infrequent nature of densification mitigates this [S1, unofficial].
- **Strengths:** Simplifies implementation by avoiding complex parallel algorithms for topology changes [S1, unofficial]. Leverages CPU for logic that is hard to parallelize efficiently [S1, unofficial].
- **Limitations:** Host-device transfer overhead [S1, unofficial]. Slower than a fully GPU-based approach if densification were frequent [S1, unofficial].
- **When to use:** When implementing 3D Gaussian Splatting training with standard densification strategies and when GPU-side parallelization of topology changes is not feasible or desired [G].
- **When not:** When real-time densification is required or when the number of splats is so large that host-device transfer dominates training time [G].

## Background
This method is derived from the implementation details of the Gaussian-Splatterer project, an unofficial implementation of 3D Gaussian Splatting [S1, unofficial]. It reflects the practical engineering decisions made to balance performance and implementation complexity in a CUDA-based renderer [S1, unofficial]. The approach of performing densification on the CPU is a common trade-off in early implementations of 3D Gaussian Splatting to avoid the complexity of implementing atomic operations and parallel reduction for topology changes on the GPU [G].

## Sources
[S1] osreboot/Gaussian-Splatterer, https://github.com/osreboot/Gaussian-Splatterer, fetched 2026-11-03 (unofficial)
