# GPU Screen-Space Ray Tracing via DDA

Also called: Efficient GPU Screen-Space Ray Tracing via DDA, Linear 2D Iteration, Perspective-Correct DDA Ray Tracing, Thin-line Rasterization for Ray Casting

## Overview
This method provides an efficient GPU solution for screen-space 3D ray tracing against a depth buffer by adapting the perspective-correct Digital Differential Analyzer (DDA) line rasterization algorithm [S1, unofficial]. It solves the inefficiency and missing intersections inherent in linear 3D marching by ensuring that samples are placed at a contiguous set of pixels with no oversampling [S1, unofficial]. Unlike linear 3D ray marching, which projects 3D points to screen space and can skip pixels or oversample the same pixel multiple times, this method places each sampled pixel adjacent (in x, y, or diagonally) to the previous one and samples each pixel at most once [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   `csOrig`: Camera-space ray origin (vec3) [S1, unofficial].
*   `csDir`: Camera-space ray direction (vec3) [S1, unofficial].
*   `proj`: Projection matrix (mat4) [S1, unofficial].
*   `nearPlaneZ`: Negative near plane Z value (float) [S1, unofficial].
*   `csZBuffer`: Depth buffer texture (sampler2D) [S1, unofficial].
*   `csZBufferSize`: Depth buffer dimensions (vec2) [S1, unofficial].
*   `csZBufferIsHyperbolic`: Boolean encoding flag for the depth buffer (bool) [S1, unofficial].
*   `csZThickness`: Camera-space z-thickness ascribed to each point in the depth buffer (float) [S1, unofficial].
*   `maxDistance`: Maximum trace distance in camera-space (float) [S1, unofficial].
*   `maxSteps`: Maximum number of steps allowed during the trace (int) [S1, unofficial].
*   `stride`: Controls spacing between samples (float). `stride = 1.0` produces thin-line rasterization [S1, unofficial].
*   `jitter`: A value in the range $[0,1]$ used to bump the ray in pixels to conceal banding artifacts introduced by spaced samples (float) [S1, unofficial].

**Outputs:**
*   `hitPixel`: Coordinates of the hit pixel (vec2) [S1, unofficial].
*   `hitLayer`: The hit layer in the depth buffer (int) [S1, unofficial].
*   `csHitPoint`: The camera-space hit point (vec3) [S1, unofficial].
*   Return value: Boolean indicating if the ray hit a surface [S1, unofficial].

### Data Structures
The depth buffer `csZBuffer` is sampled using `texelFetch` [S1, unofficial]. The method assumes a right-handed camera space where $+z$ is out of the screen [S1, unofficial].

### Steps
1.  **Project Endpoints**: Calculate the screen-space pixel endpoints $P_0$ and $P_1$ for the ray segment defined by `csOrig` and `csDir` using the projection matrix `proj` [S1, unofficial].
2.  **Clip Far End**: Clip only the far end of the ray against the near plane [S1, unofficial]. The caller ensures the ray origin lies within the view frustum, eliminating the need for complex frustum clipping logic [S1, unofficial].
3.  **Unify DDA Cases**: To avoid divergent execution on GPUs caused by branching for different quadrants and iteration directions, unify the eight classic DDA cases (4 quadrants $\times$ 2 iteration directions) by permuting axes and taking derivatives relative to the sign of $\Delta x$ [S1, unofficial]. This ensures iteration is always performed along the x-axis [S1, unofficial]. A matrix permutation compensates for this in the vertical case, so all code after the permutation can assume iteration in x [S1, unofficial].
4.  **Implicit Viewport Clip**: Structure the test so that a zero value returned by `texelFetch` for an out-of-bounds depth-buffer sample terminates iteration [S1, unofficial].
5.  **Iterate**: Perform the DDA loop. For each step: calculate the current screen-space position $(x, y)$, sample the depth buffer at $(x, y)$, convert the 2D screen point to a 3D camera-space point $Q'$, check for intersection with the depth surface using `csZThickness`, advance the step counter, and terminate on hit or `maxSteps` [S1, unofficial].
6.  **Handle Stride and Jitter**: If `stride > 1.0`, space samples for efficiency [S1, unofficial]. Apply `jitter` to the ray position to conceal banding artifacts [S1, unofficial].

### Formulas
The 3D point $Q'$ corresponding to a 2D screen point $(x, y)$ is calculated as [S1, unofficial]:

$$Q'(x,y) = \frac{(Q \cdot k)(x,y)}{k(x,y)}$$

where $k(x,y) = 1/w(x,y)$ is the reciprocal of the homogeneous w component, and $Q \cdot k$ interpolates linearly in 2D [S1, unofficial].

### Pseudocode
The following pseudocode implements the core DDA loop, adapted from Listing 1 in [S1, unofficial] and the optimization descriptions. It assumes the caller has provided the inputs and handles the unification of DDA cases by always iterating along the x-axis after permutation.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traceRay(csOrig, csDir, proj, nearPlaneZ, csZBuffer, csZBufferSize, 
             csZBufferIsHyperbolic, csZThickness, maxDistance, maxSteps, 
             stride, jitter):
    # 1. Project ray endpoints to screen space
    P0 = projectToScreen(csOrig, proj, csZBufferSize)
    P1 = projectToScreen(csDir, proj, csZBufferSize)
    
    # 2. Clip far end against near plane
    # Caller ensures origin is in frustum; clip P1 if it is behind near plane
    if P1.z < nearPlaneZ:
        t = (nearPlaneZ - csOrig.z) / csDir.z
        P1 = projectToScreen(csOrig + csDir * t, proj, csZBufferSize)
        
    # 3. Unify DDA cases: Permute axes so iteration is always along x
    deltaX = P1.x - P0.x
    deltaY = P1.y - P0.y
    swapAxes = abs(deltaX) < abs(deltaY)
    
    if swapAxes:
        deltaX, deltaY = deltaY, deltaX
        P0, P1 = permuteCoordinates(P0, P1)
        proj = permuteProjectionMatrix(proj)
        
    # Calculate slope and step size
    slope = deltaY / deltaX
    stepX = 1.0 / stride
    
    # Initialize DDA state
    x = P0.x
    y = P0.y
    
    # 4. Iterate
    for step in range(maxSteps):
        # Apply jitter if stride > 1.0
        if stride > 1.0:
            jitterOffset = jitter * (stride - 1.0)
            x += jitterOffset * sign(deltaX)
            y += jitterOffset * sign(deltaY) * slope
            
        # 5. Implicit Viewport Clip
        if not isWithinViewport(x, y, csZBufferSize):
            break
            
        # Sample depth buffer
        # texelFetch returns 0.0 for out-of-bounds, which terminates iteration
        depthValue = texelFetch(csZBuffer, int(x), int(y))
        
        if depthValue == 0.0:
            break
            
        # Convert 2D screen point to 3D camera-space point Q'
        Q_prime = screenToCameraSpace(x, y, proj, csZBufferIsHyperbolic)
        
        # Check for intersection
        if isHit(Q_prime, csZThickness, csZBufferIsHyperbolic):
            hitPixel = vec2(x, y)
            hitLayer = 0
            csHitPoint = Q_prime
            return True, hitPixel, hitLayer, csHitPoint
            
        # Advance DDA
        x += stepX
        y += slope * stepX
        
    return False, vec2(0, 0), 0, vec3(0, 0, 0)

def projectToScreen(point, proj, csZBufferSize):
    clipSpace = proj * vec4(point, 1.0)
    ndc = clipSpace.xyz / clipSpace.w
    screenX = (ndc.x + 1.0) * 0.5 * csZBufferSize.x
    screenY = (ndc.y + 1.0) * 0.5 * csZBufferSize.y
    return vec2(screenX, screenY), ndc.z

def permuteCoordinates(P0, P1):
    return vec2(P0.y, P0.x), vec2(P1.y, P1.x)

def permuteProjectionMatrix(proj):
    # Swap rows/cols 0 and 1 to compensate for axis swap
    return swapRowsCols(proj, 0, 1)

def isWithinViewport(x, y, csZBufferSize):
    return 0 <= x < csZBufferSize.x and 0 <= y < csZBufferSize.y

def texelFetch(texture, ix, iy):
    # Standard texture fetch; returns 0.0 for out-of-bounds coordinates
    return texture[ix, iy]

def screenToCameraSpace(x, y, proj, isHyperbolic):
    ndcX = (x / csZBufferSize.x) * 2.0 - 1.0
    ndcY = (y / csZBufferSize.y) * 2.0 - 1.0
    # [G]: Standard inverse projection logic to recover camera-space coordinates
    # from NDC and depth buffer value, applying perspective correction k(x,y)
    pass

def isHit(Q_prime, zThickness, isHyperbolic):
    # [G]: Check if Q_prime lies within the ascribed z-thickness of the depth surface
    pass
```

### Edge Cases and Pitfalls
*   **Divergent Execution**: Classic DDA implementations suffer from divergent execution on GPUs due to branching for different quadrants and iteration directions [S1, unofficial]. This method avoids this by unifying cases via axis permutation [S1, unofficial].
*   **Banding Artifacts**: Banding artifacts appear when using `stride > 1.0` for efficiency [S1, unofficial]. This is handled by applying a `jitter` value in $[0,1]$ to the ray [S1, unofficial].
*   **Precision**: The method uses floating-point operations, which are at full speed on GPUs, avoiding integer arithmetic bottlenecks [S1, unofficial].
*   **Out-of-Bounds**: Implicit clipping to the viewport is achieved by structuring the test so that a zero value returned by `texelFetch` for an out-of-bounds depth-buffer sample terminates iteration [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: The method performs a fixed number of steps up to `maxSteps`, with each step involving simple DDA updates and a texture fetch [S1, unofficial]. The unification of DDA cases eliminates branching, leading to consistent performance across different ray directions [S1, unofficial].
*   **Memory Complexity**: The method requires minimal additional memory beyond the depth buffer and a few registers for DDA state [S1, unofficial].
*   **Measured Performance**: Used in production for reflections in ripply water, achieving 2 ms at 1080p on GeForce 650M [S1, unofficial].
*   **Strengths**: Ensures sampling at a contiguous set of pixels with no oversampling, addressing the inefficiency and missing intersections of linear 3D marching [S1, unofficial]. Optimized for GPU architectures by minimizing branching and register count [S1, unofficial].
*   **Limitations**: Quality decreases with larger `stride` values, requiring jitter to conceal banding [S1, unofficial]. Relies on the caller ensuring the ray origin is within the view frustum [S1, unofficial].
*   **When to Use**: Suitable for screen-space effects like reflections in ripply water where performance is critical and the depth buffer is available [S1, unofficial].
*   **When Not to Use**: Not suitable for scenes where rays may originate outside the view frustum or where high-quality, non-oversampled sampling is not required (linear 3D marching may be simpler) [S1, unofficial].

## Background
The underlying method of 2D iteration is about 20 years old, evolving from Bresenham's algorithm through DDA [S1, unofficial]. Recent games brought details for reflection tracing and GPU optimizations [S1, unofficial]. Wronski [2014a, 80][2014b] and Valient [2014b, 90][2014a] sketched algorithms in presentations [S1, unofficial]. The method has been proven in production of recent major game titles [S1, unofficial].

## Sources
[S1] Efficient GPU screen-space ray tracing, https://jcgt.org/published/0003/04/04/paper.pdf, fetched 2026-10-25 (unofficial)
