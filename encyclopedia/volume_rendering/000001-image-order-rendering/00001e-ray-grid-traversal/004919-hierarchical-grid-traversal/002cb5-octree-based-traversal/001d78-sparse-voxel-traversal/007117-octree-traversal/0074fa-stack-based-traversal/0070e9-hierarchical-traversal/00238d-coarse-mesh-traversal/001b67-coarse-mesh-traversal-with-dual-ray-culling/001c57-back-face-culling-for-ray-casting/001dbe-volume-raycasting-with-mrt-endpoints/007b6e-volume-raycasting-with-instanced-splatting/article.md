# Volume Raycasting with Instanced Splatting
Also called: Instanced Splatting for Volume Raycasting

## Overview
A technique to render volumetric data by casting rays through a 3D texture, using instanced rendering to generate ray start/stop coordinates and performing front-to-back blending in a fragment shader [S1, unofficial]. It differs from its parent, [Volume Raycasting with MRT Endpoints](1584-volume-raycasting-with-mrt-endpoints.md), by explicitly leveraging the MRT (Multiple Render Targets) mechanism to separate front and back face coordinates into distinct textures in a single draw call, thereby simplifying the setup of ray endpoints for the subsequent raycasting pass [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D volume texture (scalar density field), a cube mesh defining the volume bounds, and a fullscreen quad for the final compositing pass [S1, unofficial].
*   **Outputs:** A 2D color buffer containing the composited volume image [S1, unofficial].

**Data Structures:**
1.  **RayStart Texture:** A 2D floating-point RGB texture storing the object-space coordinates of the front-facing entry points of rays [S1, unofficial].
2.  **RayStop Texture:** A 2D floating-point RGB texture storing the object-space coordinates of the back-facing exit points of rays [S1, unofficial].
3.  **Volume Texture:** A 3D texture containing the scalar density values [S1, unofficial].

**Numbered Steps:**
1.  **Setup MRT Surfaces:** Create two 2D floating-point RGB textures (`RayStart` and `RayStop`) [S1, unofficial]. Bind them to an FBO as `GL_COLOR_ATTACHMENT0` and `GL_COLOR_ATTACHMENT1` [S1, unofficial].
2.  **Configure Draw Buffers:** Before rendering the cube, specify the active color attachments using `glDrawBuffers(2, renderTargets)`, where `renderTargets` contains `GL_COLOR_ATTACHMENT0` and `GL_COLOR_ATTACHMENT1` [S1, unofficial].
3.  **Render Cube Endpoints:** Draw the cube mesh [S1, unofficial]. The vertex shader transforms positions to clip space and passes the original object-space position to the fragment shader [S1, unofficial]. The fragment shader writes normalized object-space coordinates to the MRTs based on face orientation: if front-facing, write `0.5 * (vPosition + 1.0)` to `FragData[0]` and `vec3(0)` to `FragData[1]`; if back-facing, write `vec3(0)` to `FragData[0]` and `0.5 * (vPosition + 1.0)` to `FragData[1]` [S1, unofficial]. Clear the MRT surfaces to black and enable additive blending before this pass [S1, unofficial].
4.  **Raycasting Pass:** Draw a fullscreen quad [S1, unofficial]. The fragment shader performs the following for each pixel: sample `RayStart` and `RayStop` textures using screen coordinates `coord = 0.5 * (vPosition.xy + 1.0)` [S1, unofficial]. If `rayStart == rayStop`, discard the fragment [S1, unofficial]. Calculate the ray vector, length, and step vector [S1, unofficial]. Initialize position to `rayStart` and destination color `dst` to `vec4(0)` [S1, unofficial]. Loop while `dst.a < 1` and `rayLength > 0`: sample density from the Volume texture at `pos`, compute `src = vec4(density)`, scale `src.rgb` by `src.a`, update `dst = (1.0 - dst.a) * src + dst`, advance `pos` by `stepVector`, and decrement `rayLength` by `StepLength` [S1, unofficial]. Output `dst` as the final fragment color [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Cube endpoint pass (fragment shader)
def render_endpoints(vPosition, gl_FrontFacing):
    if gl_FrontFacing:
        FragData[0] = 0.5 * (vPosition + 1.0)
        FragData[1] = vec3(0)
    else:
        FragData[0] = vec3(0)
        FragData[1] = 0.5 * (vPosition + 1.0)

# Raycasting pass (fragment shader)
def raycast(vPosition, RayStart, RayStop, Volume, StepLength):
    coord = 0.5 * (vPosition.xy + 1.0)
    rayStart = RayStart.sample(coord).xyz
    rayStop = RayStop.sample(coord).xyz

    if rayStart == rayStop:
        return  # Discard pixel

    ray = rayStop - rayStart
    rayLength = ray.magnitude()
    stepVector = StepLength * ray / rayLength

    pos = rayStart
    dst = vec4(0)
    while dst.a < 1 and rayLength > 0:
        density = Volume.sample(pos)[0]
        src = vec4(density)
        src.rgb *= src.a
        dst = (1.0 - dst.a) * src + dst
        pos += stepVector
        rayLength -= StepLength

    return dst
```

**Formulas:**
*   **Coordinate Normalization:** $C = 0.5 \times (P + 1.0)$, where $P$ is the object-space position and $C$ is the normalized coordinate stored in the MRT [S1, unofficial].
*   **Step Vector:** $\vec{s} = L_{step} \times \frac{\vec{r}}{|\vec{r}|}$, where $L_{step}$ is the step length, $\vec{r}$ is the ray vector, and $|\vec{r}|$ is the ray length [S1, unofficial].
*   **Front-to-Back Blending:** $C_{dst} = (1 - \alpha_{dst}) \times C_{src} + C_{dst}$, where $C_{src}$ is the sampled voxel color (density scaled by itself) and $\alpha_{dst}$ is the accumulated alpha [S1, unofficial].

**Parameters:**
*   **StepLength:** A uniform float controlling the distance between samples along the ray. Typical value is 0.01 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **No Intersection:** If a ray does not intersect the cube, `rayStart` equals `rayStop`. The shader must discard these fragments to avoid rendering artifacts [S1, unofficial].
*   **Early Termination:** The loop breaks early if `dst.a >= 1`. This optimizes performance by skipping samples behind fully opaque voxels [S1, unofficial].
*   **Precision:** Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
This technique was described in a blog post on The Little Grasshopper website [S1, unofficial]. It demonstrates a practical approach to volume rendering using modern GPU features like MRTs and instancing [S1, unofficial]. The method builds upon the concept of obtaining ray endpoints, as discussed in the parent article, by explicitly separating front and back faces into different render targets [S1, unofficial].

## Sources
[S1] volume rendering at The Little Grasshopper, https://prideout.net/blog/old/blog/index.html@tag=volume-rendering.html, fetched 2026-11-05 (unofficial)
