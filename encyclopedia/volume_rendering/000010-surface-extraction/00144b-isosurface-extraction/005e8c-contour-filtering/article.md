# Contour Filtering

Also called: Isosurface Extraction via Contour, vtkContourFilter

## Overview
Contour Filtering generates isocontours (lines or surfaces) from scalar field data at specified scalar values [S1, unofficial][S2, unofficial]. It differs from general-purpose isosurface extraction algorithms like Marching Cubes by being implemented as a processing filter in visualization pipelines, often coupled with normal generation and stripification to optimize rendering [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A dataset containing scalar values (e.g., `vtkImageData`, `vtkUnstructuredGrid`) [S2, unofficial].
- Output: A `vtkPolyData` mesh representing the isosurface [S2, unofficial].

**Data Structures:**
The method relies on the VTK pipeline architecture [S2, unofficial]. The core data structure is `vtkPolyData`, which stores vertices, lines, and polygons [S2, unofficial]. The input scalar field is accessed via the filter's input connection [S2, unofficial].

**Parameters:**
- **Isovalues:** A list of scalar values at which to extract contours [S2, unofficial].
- **FeatureAngle:** An angle threshold (in degrees) used by the subsequent normal generation step to determine whether to smooth normals across edges [S2, unofficial]. A typical value is 60.0 degrees [S2, unofficial].

**Steps:**
1. Instantiate the contour filter object [S2, unofficial].
2. Connect the input scalar data to the filter [S2, unofficial].
3. Set the desired contour value(s) using `SetValue(index, value)` [S2, unofficial].
4. Connect the output to a normal generation filter to compute vertex normals [S2, unofficial].
5. Connect the result to a stripification filter to convert polygons into triangle strips for efficient rendering [S2, unofficial].
6. Map the resulting polydata to a renderer [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def contour_filter_pipeline(scalar_field, isovalues, feature_angle=60.0):
    # 1. Instantiate contour filter and connect input
    contour_filter = Object()
    contour_filter.input = scalar_field
    
    # 2. Set contour values (must be floats)
    for i, val in enumerate(isovalues):
        contour_filter.values[i] = float(val)
        
    # 3. Extract isosurface mesh via cell traversal and interpolation
    mesh = contour_filter.extract()
    
    # 4. Compute vertex normals with feature angle threshold
    normals_filter = Object()
    normals_filter.input = mesh
    normals_filter.feature_angle = feature_angle
    mesh_with_normals = normals_filter.compute()
    
    # 5. Stripify polygons for rendering
    stripper = Object()
    stripper.input = mesh_with_normals
    output_mesh = stripper.optimize()
    
    return output_mesh
```

**Edge Cases and Pitfalls:**
- If the input data lacks scalar arrays, the filter may fail or produce empty output [G].
- The `FeatureAngle` setting affects the visual smoothness of the resulting mesh; incorrect values may lead to faceted or overly smoothed appearances [S2, unofficial].

## Subtopics

### [Marching Cubes](30-isosurface-extraction.md)
A geometric algorithm that computes surface geometry within each cell by linear interpolation. It sets itself apart by providing the core triangulation logic for contour filters. Choose it when you need the underlying cell traversal and interpolation details.

### [vtkPolyDataNormals](8434-visualization-and-techniques.md)
A companion filter for computing surface normals. It sets itself apart by using edge angle thresholds to smooth or preserve sharp features. Choose it when shading quality or lighting calculations require accurate vertex normals.

### [vtkStripper](8434-visualization-and-techniques.md)
A filter for optimizing polygon data for rendering. It sets itself apart by converting independent polygons into triangle strips to reduce draw calls. Choose it when rendering performance is critical.

## Operating characteristics
- **Time Complexity:** Depends on the number of cells intersected by the isosurface and the complexity of the underlying cell geometry [G].
- **Memory Complexity:** Proportional to the size of the output mesh (vertices and polygons) [G].
- **Strengths:** Provides built-in tools for normal generation and stripification [S2, unofficial].
- **Limitations:** The resulting unstructured mesh may not be conforming if downstream filters (like shrink filters) are applied, as noted in specific AMR contexts [S1, unofficial].

## Background
The method is implemented as `vtkContourFilter` in the Visualization Toolkit (VTK) [S2, unofficial]. It is part of the standard VTK filter hierarchy for extracting isosurfaces from volumetric data [S2, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
[S2] researchxr/3DMR, https://github.com/researchxr/3DMR, fetched 2026-10-27 (unofficial)
