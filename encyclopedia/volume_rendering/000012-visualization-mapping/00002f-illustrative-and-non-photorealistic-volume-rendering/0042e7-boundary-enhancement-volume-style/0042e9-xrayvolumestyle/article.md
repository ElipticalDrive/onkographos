# XRayVolumeStyle
## Overview
XRayVolumeStyle is a non-composable render style used alternatively in the `renderStyle` field of a `VolumeData` node [S1, unofficial]. It belongs to the boundary enhancement family, providing an alternative to other volume rendering styles within the same field [S1, unofficial].
## How it works
Inputs and outputs: 
Data structures: Configuration is managed via scene graph nodes. The `renderSettings` field holds an array of setting objects [S1, unofficial].
Numbered steps: 
Formulas: 
Parameters: Ray generation uses `stepSize` and `type` ("simple" or "interleaved"), where interleaved reduces wood artifacts [S1, unofficial]. Acceleration uses `boundingVolumeType` ("boxGeometry", "boundaryGeometry") for outer space skipping and `traversalFunction` ("simple", "blockSkipping") for inner space skipping [S1, unofficial].
Edge cases and pitfalls: 
Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Configuration structure representing the scene graph nodes from the source [S1, unofficial]
volume_data = {
    "renderStyle": "XRayVolumeStyle",
    "renderSettings": [
        {"stepSize": 1.0, "type": "simple"},
        {"boundingVolumeType": "boxGeometry", "traversalFunction": "simple"}
    ]
}
```
## Subtopics

### [EdgeEnhancementVolumeStyle](22179-edgeenhancementvolumestyle.md)
A non-composable render style that enhances structural edges by darkening voxels based on geometric orientation relative to the view direction. It differs from XRayVolumeStyle by using surface normals to drive visual properties, specifically targeting voxels perpendicular to the camera. Choose it when normal-based edge highlighting is required.

## Operating characteristics
Time and memory complexity: 
Measured performance: 
Strengths and limitations: It is a non-composable style, meaning it must be used exclusively in the `renderStyle` field [S1, unofficial].
When to use it: 
## Background
Origin: 
History and development: 
Where it is used: 
## Sources
[S1] instantreality 1.0 - tutorial - Volume Rendering, https://doc.instantreality.org/tutorial/volume-rendering/, fetched 2026-10-28 (unofficial)
