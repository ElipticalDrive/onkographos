# Unity 3DGS Rendering Pipeline Integration

Also called: Command Buffer Sorting Pass, Transparent Mesh Custom Shader Approach

## Overview
This method integrates 3D Gaussian Splatting (3DGS) into the Unity engine by treating Gaussian primitives as transparent meshes, allowing them to be rendered via the existing forward rendering path without intermediate render textures [S1, unofficial]. It differs from separate render texture approaches by avoiding an intermediate texture and color space conversion pass after alpha blending, which simplifies the pipeline but requires the project to use Gamma color space for correct appearance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians and the standard Unity camera command buffer [G].
*   **Output:** The final composited image on the screen or active render target [G].

**Data Structures:**
*   **Gaussian Primitives:** Treated as transparent mesh objects, each represented by a bounding box for culling and sorting purposes [S1, unofficial].
*   **Command Buffer:** The Unity `CommandBuffer` associated with the camera, modified to include specific rendering steps [S1, unofficial].

**Steps:**
1.  **Insert Sorting Pass:** An additional sorting pass is inserted into each camera's command buffer [S1, unofficial].
2.  **Insert Draw Calls:** Draw calls for the 3DGS objects are inserted into the existing rendering queue for transparent meshes, positioned according to their bounding boxes [S1, unofficial].
3.  **Render with Custom Shader:** The Gaussians are rendered using a custom shader that performs alpha blending directly in the pipeline's current color space [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Color Space:** The project color space must be set to Gamma (`Edit > Project Settings > Player > Other Settings > Rendering > Color Space`) because most 3DGS assets are trained in Gamma space and this method performs alpha blending directly in that space without a subsequent conversion pass [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Color Space Mismatch:** If the project color space is not Gamma, alpha blending occurs in the wrong space, yielding incorrect appearance [S1, unofficial].
*   **Pipeline Integration:** This method relies on the standard transparent mesh queue, so deviations in how Unity handles transparent objects may affect sorting or blending behavior [S1, unofficial].

## Subtopics

### [Standard 3DGS Rendering Pipeline](24281-standard-3dgs-rendering-pipeline.md)
The Standard 3DGS Rendering Pipeline is the core method for rendering scenes represented by millions of explicit 3D Gaussians, optimizing them by projecting primitives onto a camera plane, depth-sorting, alpha-blending, and backpropagating loss to update parameters. It differs from conventional neural implicit representations by using explicit 3D Gaussians, which captures richer spatial details and achieves significantly higher rendering efficiency. The pipeline is characterized by a tightly coupled "checking-while-blending" dataflow where pixel validity checking, transmittance checking, and blending are executed simultaneously in each iteration due to shared alpha calculation.

## Operating characteristics
*   **Performance:** Avoids the overhead of rendering to an intermediate texture and performing color space conversions, potentially offering better performance than separate render texture approaches [S1, unofficial].
*   **Limitations:** Requires the entire project to use Gamma color space for correct 3DGS rendering, which may conflict with projects using Linear color space for physically based rendering [S1, unofficial].
*   **Integration:** Easier to integrate into existing Unity pipelines compared to methods requiring custom render passes or separate render textures [S1, unofficial].

## Background
This approach is inspired by the [PlayCanvas](https://github.com/playcanvas/engine) engine's handling of 3DGS objects, adapting the concept for Unity [S1, unofficial]. It was developed as an alternative to the `aras-p/UnityGaussianSplatting` implementation, which uses separate render textures [S1, unofficial].

## Sources
[S1] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
