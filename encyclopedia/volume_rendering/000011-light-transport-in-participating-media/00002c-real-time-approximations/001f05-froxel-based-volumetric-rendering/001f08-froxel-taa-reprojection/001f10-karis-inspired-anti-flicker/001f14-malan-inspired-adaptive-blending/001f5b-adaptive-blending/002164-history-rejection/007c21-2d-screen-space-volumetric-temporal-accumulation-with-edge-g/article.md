# 2D Screen-Space Volumetric Temporal Accumulation with Edge Ghosting Fix

Also called: 2D volumetric temporal accumulation

## Overview
A screen-space technique for accumulating 2D volumetric lighting over time, designed to eliminate edge ghosting and improve rendering quality to match 3D prefix sum variants [S1, unofficial]. It sets itself apart from standard temporal accumulation by using smooth viewport edge validity masking, motion vector reprojection fallback, tightened relative depth rejection, and depth-bilateral weighted neighborhood clamping [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `uv`: Current fragment UV coordinates (0.0 to 1.0) [S1, unofficial].
    *   `current_vol`: The current frame's volumetric lighting contribution (vec4) [S1, unofficial].
    *   `uVelocityTexture`: 2D texture storing motion vectors in RG channels for the current frame [S1, unofficial].
    *   `uPrevAccumulated`: 2D texture storing the accumulated volumetric result from the previous frame [S1, unofficial].
    *   `uDepthTexture`: 2D texture storing depth values in the R channel for the current frame [S1, unofficial].
    *   `uVolumetric3D`: 3D texture storing volumetric data, sampled at `(UV, w)` where `w` is the current slice index [S1, unofficial].
    *   `uTemporalAlpha`: Base temporal blending factor provided by the shader uniform [S1, unofficial].
    *   `size`: Vector2 defining the resolution or scaling factor for UV offsets in the neighborhood clamp loop (e.g., `vec2(160.0, 90.0)`) [S1, unofficial].
    *   `prevViewProjection`: Previous frame's view-projection matrix [S1, unofficial].
    *   `invView`: Inverse view matrix [S1, unofficial].
    *   `invProjection`: Inverse projection matrix [S1, unofficial].
    *   `viewPos`: Current fragment's position in view space [S1, unofficial].
    *   `pixel`: Output image coordinate [S1, unofficial].
    *   `w`: Current slice index for the 3D volumetric texture [S1, unofficial].
*   **Outputs:**
    *   `outAccumulated`: Output image for storing the updated accumulated volumetric lighting at `pixel` [S1, unofficial].

**Data Structures:**
*   `uVelocityTexture`: 2D texture, RG format, normalized float or fixed-point representing screen-space velocity [S1, unofficial].
*   `uPrevAccumulated`: 2D texture, RGBA format, storing accumulated color values [S1, unofficial].
*   `uDepthTexture`: 2D texture, R format, storing depth values [S1, unofficial].
*   `uVolumetric3D`: 3D texture, RGBA format, storing volumetric data [S1, unofficial].

**Parameters:**
*   `edgeFactor margin`: Smoothstep range 0.0 to 0.02 (2% of screen) used for viewport edge attenuation [S1, unofficial].
*   `depth tolerance constants`: 0.12 (relative factor) and 0.8 (absolute offset) used in `maxAllowedDiff = 0.12 * clampedZ + 0.8` [S1, unofficial].
*   `bilateral depth weight scale`: `0.1 * linearZ + 0.5` used in the denominator of the exponential depth weight calculation [S1, unofficial].
*   `gamma range`: Mixes between 1.2 and 2.5 based on stability [S1, unofficial].

**Steps:**

1.  **Reproject previous frame UV using motion vectors:** Sample velocity from `uVelocityTexture` at `uv` [S1, unofficial]. Subtract velocity from `uv` to get `prevUV` [S1, unofficial]. If `prevUV` is out of bounds (`x<0`, `x>1`, `y<0`, `y>1`) AND velocity length is negligible (`< 0.00001`), fallback to view-projection reprojection [S1, unofficial]. Calculate `prevClipPosFallback = prevViewProjection * (invView * viewPos)` [S1, unofficial]. Divide by the clip-space `w` component to get NDC: `prevNDCFallback = prevClipPosFallback.xyz / prevClipPosFallback.w` [S1, unofficial]. Convert to UV: `prevUV = prevNDCFallback.xy * 0.5 + 0.5` [S1, unofficial].
2.  **Apply smooth viewport edge validity masking:** Calculate `edgeDist = min(prevUV, 1.0 - prevUV)` [S1, unofficial]. Compute `edgeFactor = smoothstep(0.0, 0.02, edgeDist.x) * smoothstep(0.0, 0.02, edgeDist.y)` [S1, unofficial]. If `edgeFactor <= 0.0`, store `current_vol` directly to `outAccumulated` and return, skipping accumulation [S1, unofficial].
3.  **Fetch history volume:** Sample `uPrevAccumulated` at `prevUV` [S1, unofficial]. If any component is NaN, replace `history_vol` with `current_vol` [S1, unofficial].
4.  **Perform physical relative depth validation:** Sample `prevDepth` from `uDepthTexture` at `prevUV` [S1, unofficial]. Convert to NDC Z: `prev_z_ndc = prevDepth * 2.0 - 1.0` [S1, unofficial]. Construct clip space: `prevClipPos = vec4(prevUV * 2.0 - 1.0, prev_z_ndc, 1.0)` [S1, unofficial]. Convert to view space (`invProjection * prevClipPos`), divide by the clip-space `w` component to get linear Z: `prevLinearZ = max(0.1, -viewPosCalc.z)` [S1, unofficial]. Calculate `linearZ` for the current pixel using the same conversion pipeline on the current depth [S1, unofficial]. Clamp `linearZ` and `prevLinearZ` to 200.0 [S1, unofficial]. Calculate `depthDiff = abs(clampedZ - clampedPrevZ)` [S1, unofficial]. If `depthDiff > maxAllowedDiff` (`0.12 * clampedZ + 0.8`), store `current_vol` directly and return [S1, unofficial].
5.  **Compute depth-aware neighborhood clamping:** Initialize `m1=0`, `m2=0`, `totalWeight=0` [S1, unofficial]. Loop `x,y` from -1 to 1 [S1, unofficial]. Calculate `sampleUV = uv + vec2(x,y)/size` [S1, unofficial]. Sample `sampleDepth` from `uDepthTexture` [S1, unofficial]. Convert to linear Z (`sampleLinearZ`) using the same conversion pipeline as the current pixel [S1, unofficial]. Calculate bilateral depth weight: `depthWeight = exp(-abs(linearZ - sampleLinearZ) / (0.1 * linearZ + 0.5))` [S1, unofficial]. Sample volumetric value `val` from `uVolumetric3D` at `(sampleUV, w)` [S1, unofficial]. Accumulate: `m1 += val * depthWeight`, `m2 += val * val * depthWeight`, `totalWeight += depthWeight` [S1, unofficial].
6.  **Calculate mean and standard deviation of neighborhood:** `totalWeight = max(0.0001, totalWeight)` [S1, unofficial]. `mean = m1 / totalWeight` [S1, unofficial]. `stddev = sqrt(max(vec4(0.0), (m2 / totalWeight) - (mean * mean)))` [S1, unofficial].
7.  **Determine stability and gamma:** Calculate `spatialLum = dot(mean.rgb, vec3(0.2126, 0.7152, 0.0722))` and `spatialStd = dot(stddev.rgb, vec3(0.2126, 0.7152, 0.0722))` [S1, unofficial]. Calculate `stability = 1.0 - clamp(spatialStd / (spatialLum + 0.001), 0.0, 1.0)` [S1, unofficial]. Calculate `gamma = mix(1.2, 2.5, stability)` [S1, unofficial].
8.  **Clamp history volume:** Calculate `minColor = mean - gamma * stddev` and `maxColor = mean + gamma * stddev` [S1, unofficial]. Clamp `history_vol` to `[minColor, maxColor]` [S1, unofficial].
9.  **Accumulate:** Calculate `activeAlpha = uTemporalAlpha * edgeFactor` [S1, unofficial]. Perform temporal accumulation using `activeAlpha` to blend `history_vol` and `current_vol` [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def accumulate_volumetric(uv, current_vol, uVelocityTexture, uPrevAccumulated, uDepthTexture, uVolumetric3D, uTemporalAlpha, size, prevViewProjection, invView, invProjection, viewPos, pixel, outAccumulated, w):
    # 1. Reprojection using motion vectors + prevViewProjection fallback
    velocity = uVelocityTexture.sample(uv).rg
    prevUV = uv - velocity
    
    # Out of bounds check
    if prevUV.x < 0.0 or prevUV.x > 1.0 or prevUV.y < 0.0 or prevUV.y > 1.0:
        # Fallback reprojection using viewProjection matrices if motion vector is negligible or uninitialized
        if length(velocity) < 0.00001:
            prevClipPosFallback = prevViewProjection * (invView * viewPos)
            if abs(prevClipPosFallback.w) > 0.0001:
                prevNDCFallback = prevClipPosFallback.xyz / prevClipPosFallback.w
                prevUV = prevNDCFallback.xy * 0.5 + 0.5
    
    # Screen edge validity / smooth border attenuation
    edgeDist = min(prevUV, 1.0 - prevUV)
    edgeFactor = smoothstep(0.0, 0.02, edgeDist.x) * smoothstep(0.0, 0.02, edgeDist.y)
    
    if edgeFactor <= 0.0:
        outAccumulated.store(pixel, current_vol)
        return
    
    # 2. Fetch history volume
    history_vol = uPrevAccumulated.sample(prevUV)
    if any(isnan(history_vol)):
        history_vol = current_vol
    
    # 3. Physical relative depth validation
    # Calculate current linear Z
    currentDepth = uDepthTexture.sample(uv).r
    current_z_ndc = currentDepth * 2.0 - 1.0
    currentClipPos = vec4(uv * 2.0 - 1.0, current_z_ndc, 1.0)
    currentViewPosCalc = invProjection * currentClipPos
    w_cur = currentViewPosCalc.w if abs(currentViewPosCalc.w) > 0.0001 else 1.0
    currentViewPosCalc /= w_cur
    linearZ = max(0.1, -currentViewPosCalc.z)
    
    # Calculate reprojected linear Z
    prevDepth = uDepthTexture.sample(prevUV).r
    prev_z_ndc = prevDepth * 2.0 - 1.0
    prevClipPos = vec4(prevUV * 2.0 - 1.0, prev_z_ndc, 1.0)
    prevViewPosCalc = invProjection * prevClipPos
    w_prev = prevViewPosCalc.w if abs(prevViewPosCalc.w) > 0.0001 else 1.0
    prevViewPosCalc /= w_prev
    prevLinearZ = max(0.1, -prevViewPosCalc.z)
    
    clampedZ = min(linearZ, 200.0)
    clampedPrevZ = min(prevLinearZ, 200.0)
    depthDiff = abs(clampedZ - clampedPrevZ)
    maxAllowedDiff = 0.12 * clampedZ + 0.8
    
    if depthDiff > maxAllowedDiff:
        outAccumulated.store(pixel, current_vol)
        return
    
    # 4. Depth-Aware Neighborhood Clamping
    m1 = vec4(0.0)
    m2 = vec4(0.0)
    totalWeight = 0.0
    
    for y in range(-1, 2):
        for x in range(-1, 2):
            sampleUV = uv + vec2(x, y) / size
            sampleDepth = uDepthTexture.sample(sampleUV).r
            
            # Convert sampleDepth to linear Z
            sample_z_ndc = sampleDepth * 2.0 - 1.0
            sampleClipPos = vec4(sampleUV * 2.0 - 1.0, sample_z_ndc, 1.0)
            sampleViewPosCalc = invProjection * sampleClipPos
            w_samp = sampleViewPosCalc.w if abs(sampleViewPosCalc.w) > 0.0001 else 1.0
            sampleViewPosCalc /= w_samp
            sampleLinearZ = max(0.1, -sampleViewPosCalc.z)
            if sampleDepth >= 1.0:
                sampleLinearZ = 1000.0
            
            # Bilateral weight based on depth similarity
            depthWeight = exp(-abs(linearZ - sampleLinearZ) / (0.1 * linearZ + 0.5))
            
            val = uVolumetric3D.sample(vec3(sampleUV, w))
            m1 += val * depthWeight
            m2 += val * val * depthWeight
            totalWeight += depthWeight
    
    totalWeight = max(0.0001, totalWeight)
    mean = m1 / totalWeight
    stddev = sqrt(max(vec4(0.0), (m2 / totalWeight) - (mean * mean)))
    
    # 5. Determine stability and gamma
    spatialLum = dot(mean.rgb, vec3(0.2126, 0.7152, 0.0722))
    spatialStd = dot(stddev.rgb, vec3(0.2126, 0.7152, 0.0722))
    stability = 1.0 - clamp(spatialStd / (spatialLum + 0.001), 0.0, 1.0)
    gamma = mix(1.2, 2.5, stability)
    
    # 6. Clamp history volume
    minColor = mean - gamma * stddev
    maxColor = mean + gamma * stddev
    history_vol = clamp(history_vol, minColor, maxColor)
    
    # 7. Accumulate
    activeAlpha = uTemporalAlpha * edgeFactor
    # Standard temporal accumulation blend [G]
    outAccumulated.store(pixel, history_vol * activeAlpha + current_vol * (1.0 - activeAlpha))
```

**Pitfalls:**
*   Motion vectors may be uninitialized or negligible at screen edges or static areas [S1, unofficial]. Handled by checking `length(velocity) < 0.00001` and falling back to view-projection matrix reprojection [S1, unofficial].
*   History samples may contain NaN values [S1, unofficial]. Handled by checking `any(isnan(history_vol))` and replacing with `current_vol` [S1, unofficial].
*   Depth discontinuities cause ghosting [S1, unofficial]. Handled by relative depth validation (`maxAllowedDiff`) and depth-bilateral neighborhood clamping, which restricts history values to the statistical range of the current neighborhood weighted by depth similarity [S1, unofficial].
*   Screen edges cause ghosting due to invalid reprojection [S1, unofficial]. Handled by `edgeFactor` smoothstep attenuation; if `edgeFactor` is 0, current frame is stored directly without accumulation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** O(1) per pixel, driven by a fixed 3×3 neighborhood loop [G].
*   **Memory Complexity:** O(1) additional memory per pixel for temporary accumulation buffers [G].
*   **Performance:** Bounded by texture sampling latency and the cost of matrix multiplications for the view-projection fallback reprojection [G].
*   **Strengths:** Eliminates edge ghosting and reduces flickering in volumetric lighting by combining motion vector reprojection with depth-aware clamping [S1, unofficial].
*   **Limitations:** Requires accurate motion vectors and depth textures; fallback reprojection may introduce artifacts if projection matrices are incorrect [G].
*   **When to use:** Real-time volumetric rendering where temporal stability is critical and 3D prefix sum accumulation is too expensive [S1, unofficial].
*   **When not to use:** Scenes with highly dynamic geometry where motion vectors are unreliable, or when high precision is required at extreme depth ranges [G].

## Background
This method was developed by @ricecake and introduced in a pull request to the `boidsish` repository [S1, unofficial]. It is an enhancement of 2D screen-space volumetric temporal accumulation, specifically targeting edge ghosting artifacts [S1, unofficial].

## Sources
[S1] Improve 2D volumetric lighting temporal accumulation quality and fix edge ghosting, https://github.com/ricecake/boidsish/pull/737/commits/0b162d64b7ede996c2474bc1c784d2a2e5b48f93, fetched 2026-11-08 (unofficial)
