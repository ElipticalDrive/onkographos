# Efficient Ray Casting Pipeline

Also called: EfficientRayCast, Raycasting Rendering Pipeline

## Overview
This article covers two distinct implementations sharing the name "Efficient Ray Casting Pipeline," which solve the problem of rendering volumetric or 2D grid data with minimal computational overhead [S1, S2, unofficial]. The first is a minimal Wolfenstein 3D-style raycaster that achieves high performance by casting one ray per screen column and writing directly to the canvas buffer [S1, unofficial]. The second is a multi-pass Direct3D 11 pipeline for 3D volume raycasting that uses geometry shaders for active brick detection and ray generation, separating output and debug buffers [S2, unofficial].

## How it works

### 2D Minimal Raycaster (Wolfenstein 3D Style)
This method renders a 2D grid map into a 3D perspective view using a column-based approach [S1, unofficial].

**Inputs and Outputs:**
- Input: A 2D integer grid map representing walls/cells, camera position, and orientation [S1, unofficial].
- Output: A `Uint32Array` view over the canvas’s raw pixel buffer [S1, unofficial].

**Data Structures:**
- Map: 2D integer array [S1, unofficial].
- Framebuffer: Internal resolution of 480x300 pixels (144,000 pixels total) [S1, unofficial].

**Steps:**
1. Initialize the internal framebuffer at 480x300 resolution [S1, unofficial].
2. For each screen column $x$ from $0$ to width-1:
   a. Cast one ray from the camera origin through the column's angle [S1, unofficial].
   b. In the hot column loop, perform a texture fetch and fog multiply (three integer multiplies and shifts) per pixel [S1, unofficial].
   c. Write every visible pixel exactly once directly into the `Uint32Array` view [S1, unofficial].
3. Upscale the 480x300 framebuffer to fill the viewport using an integer scale factor [S1, unofficial].
4. Apply CSS style `image-rendering: pixelated` to maintain sharp edges during upscaling [S1, unofficial].

**Formulas:**
- Per-pixel work: Three integer multiplies and shifts for fog multiplication [S1, unofficial].
- Complexity: $O(C \times H + S)$, where $C$ is the number of screen columns, $H$ is the height, and $S$ is the number of visible sprites [S1, unofficial].

**Parameters:**
- Internal Resolution: 480x300 [S1, unofficial].
- Scaling: Integer scale factor [S1, unofficial].

**Edge Cases:**
- The method assumes a state where the system never permits overlapped boxes or solid cells with entities inside, making such states unreachable rather than patched [S1, unofficial].

### 3D Volume Raycaster (D3D11 Pipeline)
This method renders 3D volumetric data using a multi-pass approach on a GPU [S2, unofficial].

**Inputs and Outputs:**
- Input: Volumetric data (voxels), view/projection matrices, camera position, density thresholds [S2, unofficial].
- Output: Final output texture (`m_pOutputTex`) and near/far position texture (`m_pFarNearTex`) [S2, unofficial].

**Data Structures:**
- `CB_EfficientRayCast_Frame` (Constant Buffer):
  - `mInvView`: XMMATRIX (Inverse View Matrix)
  - `mView`: XMMATRIX (View Matrix)
  - `mViewProj`: XMMATRIX (View-Projection Matrix)
  - `f4ViewPos`: XMFLOAT4 (Camera Position)
  - `f2HalfWinSize`: XMFLOAT2 (Half Window Size)
  - `f2WinReso`: XMFLOAT2 (Window Resolution)
  - `f2MinMaxDensity`: XMFLOAT2 (Density Range)
  - `NIU`: float (Not given in the sources)
  - `NIU1`: float (Not given in the sources)
- `m_pActiveCellAndSOGS`: Geometry shader for active brick check and cube mesh generation [S2, unofficial].
- `m_pRaymarchGS`: Geometry shader for ray casting [S2, unofficial].
- `m_pFarNearTex`: Texture for storing near/far ray positions [S2, unofficial].
- `m_pOutputTex`: Final output texture [S2, unofficial].

**Steps:**
1. Update constant buffers (`m_pCB_VolumeInfo`, `m_pCB_Balls`) with current view matrices and camera data [S2, unofficial].
2. If animated, reset the data volume using `m_pResetVolumeCS` with a dispatch size of `VOXEL_NUM_X / THREAD_X`, `VOXEL_NUM_Y / THREAD_Y`, `VOXEL_NUM_Z / THREAD_Z` [S2, unofficial].
3. If flag update is required, reset the flag volume using `m_pRestFlagVolumeCS` with a dispatch size of `ceil(VOXEL_NUM_X / VOXEL_BRICK_RATIO / THREAD_X)`, `ceil(VOXEL_NUM_Y / VOXEL_BRICK_RATIO / THREAD_Y)`, `ceil(VOXEL_NUM_Z / VOXEL_BRICK_RATIO / THREAD_Z)` [S2, unofficial].
4. Update the data volume using `m_pVolumeUpdatewithFlagUpdateCS` if flags are updated, otherwise use `m_pVolumeUpdateCS` [S2, unofficial].
5. Render the volume:
   a. Use `m_pActiveCellAndSOGS` to detect active bricks and generate cube meshes [S2, unofficial].
   b. Use `m_pRaymarchGS` to perform ray casting and store near/far positions in `m_pFarNearTex` [S2, unofficial].
   c. Composite the result into `m_pOutputTex` [S2, unofficial].

**Parameters:**
- `MIN_DENSITY`, `MAX_DENSITY`: Constants for density range, initialized in constructor [S2, unofficial].
- `THREAD_X`, `THREAD_Y`, `VOXEL_NUM_X`, `VOXEL_NUM_Y`, `VOXEL_NUM_Z`, `VOXEL_BRICK_RATIO`: Used in dispatch calculations but their exact values are not given in the sources [S2, unofficial].

**Edge Cases:**
- Not given in the sources.

## Operating characteristics

### 2D Minimal Raycaster
- **Time Complexity:** $O(C \times H + S)$, where $C$ is screen columns, $H$ is height, $S$ is visible sprites [S1, unofficial]. Rendering time depends on screen resolution and sprite count, not map size [S1, unofficial].
- **Memory Complexity:** Low. Uses a small 480x300 internal framebuffer [S1, unofficial].
- **Strengths:** Extremely fast due to integer arithmetic and direct buffer access; predictable performance [S1, unofficial].
- **Limitations:** Limited to 2D grid maps; no true 3D volumetric support [S1, unofficial].

### 3D Volume Raycaster
- **Time Complexity:** Depends on voxel count and brick detection efficiency [S2, unofficial].
- **Memory Complexity:** High. Requires multiple textures and constant buffers [S2, unofficial].
- **Strengths:** Supports dynamic 3D volumes; efficient brick culling via geometry shaders [S2, unofficial].
- **Limitations:** Complex pipeline; requires D3D11 support [S2, unofficial].

## Background
The 2D raycasting approach originates from early FPS games like Wolfenstein 3D, using DDA algorithms for fast voxel traversal [S1, unofficial]. The 3D volume raycasting pipeline is a modern GPU-based technique leveraging Direct3D 11 features for efficient volumetric rendering [S2, unofficial].

## Sources
[S1] A minimal Wolfenstein 3D raycasting engine, https://4rknova.com/blog/2026/07/06/wolfenstein-3d-raycasting, fetched 2026-10-24 (unofficial)
[S2] pengliu916/DynamicVolumeRayCasting, https://github.com/pengliu916/DynamicVolumeRayCasting, fetched 2026-10-26 (unofficial)
