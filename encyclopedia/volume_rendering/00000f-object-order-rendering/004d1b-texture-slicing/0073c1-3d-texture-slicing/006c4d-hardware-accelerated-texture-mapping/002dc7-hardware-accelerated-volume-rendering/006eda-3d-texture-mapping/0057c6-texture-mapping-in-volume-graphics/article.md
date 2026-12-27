# Texture Mapping in Volume Graphics
Also called: Photo mapping
## Overview
Texture mapping in volume graphics performs texture mapping during the voxelization stage, storing the texture color in each voxel in the volume buffer [S1, book]. This approach makes the mapping viewpoint-independent and prevents texture complexity from degrading rendering performance [S1, book].
## How it works
**Inputs and Outputs:**
- Input: A 3D volume dataset (voxel grid) and texture data (e.g., orthogonal photographs) [S1, book].
- Output: A volume buffer where each voxel stores the mapped texture color alongside its geometric data [S1, book].

**Data Structures:**
- Volume Buffer: A 3D array where each element (voxel) stores a composite value containing the mapped texture color [S1, book]. Not given in the sources.

**Steps:**
1. **Voxelization:** Convert the continuous object representation into a discrete voxel grid [S1, book].
2. **Texture Projection (Photo Mapping):** Project six orthogonal photographs of the real object back onto the voxelized object [S1, book].
3. **Storage:** Store the resulting texture color directly into each voxel in the volume buffer during the voxelization stage [S1, book].
4. **Rendering:** Render the volume using standard volume rendering techniques [S1, book].

**Formulas:**
Not given in the sources. The opacity field example mentions $1-r$ where $r$ is the radius, but this defines geometry, not the texture mapping algorithm itself [S1, book].

**Parameters:**
- Number of orthogonal photographs: Six [S1, book].

**Edge Cases and Pitfalls:**
- The method assumes the texture can be accurately projected onto the voxelized geometry. Not given in the sources.
- Rendering performance is not degraded by the texture complexity because the mapping is pre-computed and stored [S1, book].

## Subtopics

### [Four-level Volume-Loading Pipeline with Min-Max Trimming](23741-four-level-volume-loading-pipeline-with-min-max-trimming.md)
This method accelerates volume rendering on hardware with limited texture memory by preprocessing large volume datasets to exclude empty voxels before they enter the rendering pipeline. It differs from standard 3D texture mapping by introducing a classification and trimming stage that reduces the volume of data transferred to texture memory, thereby saving 40% to 60% of rendering time for large datasets. It builds on [Texture Mapping in Volume Graphics](16044-texture-mapping-in-volume-graphics.md) by adding a specific four-level loading and preprocessing architecture. Choose it when rendering large static volumes on hardware with constrained texture memory.

## Operating characteristics
**Time and Memory Complexity:**
- Preprocessing (Voxelization + Mapping): Complexity is proportional to the voxelization process [S1, book].
- Rendering: Rendering performance is not degraded by the texture mapping because the mapping is pre-computed and stored [S1, book].

**Strengths and Limitations:**
- Strengths: Viewpoint independence; texture need not be repeated during rendering; efficient for applications like voxel-based flight simulators and CAD systems where the object geometry and texture are static [S1, book].
- Limitations: Requires storing texture data within the volume buffer, increasing memory footprint. Not given in the sources.

**When to Use:**
- Use when the object's texture is static and the inner structures need to be explored with consistent appearance [S1, book].
- Use in voxel-based flight simulators and CAD systems [S1, book].

## Background
**Origin:**
The method is described in the context of Volume Visualization and Volume Graphics [S1, book].

**History and Development:**
The technique is presented as a fundamental difference between surface and volume rendering pipelines [S1, book]. It is noted that volumetric representation can reveal inner structures, which surface representation cannot, and texture mapping is adapted to fit this volumetric nature [S1, book].

**Applications:**
- Voxel-based flight simulators [S1, book].
- CAD systems [S1, book].

## Sources
[S1] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
