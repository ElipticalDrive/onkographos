# VesselKnit Voxelization

Also called: progressive gap-bridging voxelization

## Overview
VesselKnit Voxelization converts a thin vessel STL mesh into a binary volumetric mask on a CT/MR grid, ensuring the vessel remains a single connected structure by using progressive gap-bridging during voxelization and 26-connectivity repair [S1, unofficial]. It differs from standard [VoxelGrid from Mesh (Fill Method)](1013-voxelgrid-from-mesh-fill-method.md) by explicitly addressing the fragmentation of thin tubular structures at narrow junctions, which standard filling often fractures into disconnected blobs [S1, unofficial]. It builds on [Morphological Dilation](3346-morphological-dilation.md) as the core mechanism for gap bridging [S1, unofficial].

## How it works
**Inputs:**
- `stl_path`: Path to the input STL mesh file.
- `reference_image`: A SimpleITK image object (or DICOM directory) providing the output volume geometry: `size` (dimensions), `spacing`, `origin`, and `direction` matrix [S1, unofficial].
- `bridge_radii`: Tuple of integers for progressive dilation radii. Default: `(3, 5, 8, 12, 18)` [S1, unofficial].
- `min_fragment_size`: Minimum component size in voxels to keep after closing. Default: `50` [S1, unofficial].
- `keep_largest_component`: Boolean flag to keep only the largest connected mesh component. Default: `False` [S1, unofficial].

**Outputs:**
- `mask`: A numpy array of shape `(z, y, x)` with dtype `uint8`, representing the binary volumetric mask (1 for vessel, 0 for background) [S1, unofficial].

**Data Structures:**
- `polydata`: VTK `vtkPolyData` object containing the mesh vertices and faces.
- `white_image`: VTK `vtkImageData` initialized with 1s, used as the stencil background.
- `current_labels`: Numpy array of shape `(z, y, x)` with dtype `int32`, storing connected component IDs.
- `reach_count`: Numpy array of shape `(z, y, x)` with dtype `int32`, counting how many dilated components reach each voxel [S1, unofficial].

**Steps:**

1. **Load and Clean Mesh:**
   Read the STL mesh using `vtkSTLReader` and update the output polydata [S1, unofficial]. Clean the mesh using `vtkCleanPolyData` to fill holes and remove duplicates [S1, unofficial].

2. **Filter Components (Optional):**
   If `keep_largest_component` is true, use `vtkPolyDataConnectivityFilter` with `SetExtractionModeToAllRegions` to count regions, then `SetExtractionModeToLargestRegion` to keep only the largest connected mesh component [S1, unofficial].

3. **Compute Reference Bounds:**
   Compute physical bounds of the reference volume by transforming the 5 corner indices (`[0,0,0]`, `[size[0]-1,0,0]`, `[0,size[1]-1,0]`, `[0,0,size[2]-1]`, `[size[0]-1,size[1]-1,size[2]-1]`) to physical coordinates and finding min/max [S1, unofficial].

4. **Get STL Bounds:**
   Get STL bounding box from `polydata.GetBounds()` and extract min/max coordinates [S1, unofficial].

5. **Align Coordinate Space:**
   Call `_align_coordinate_space` with `polydata`, `stl_min`, `stl_max`, `vol_min`, `vol_max`, `origin`, and `filename` [S1, unofficial]. If it returns `None`, abort [S1, unofficial].

6. **Check Direction Matrix:**
   Check if the direction matrix is identity (`np.allclose(direction, np.eye(3), atol=1e-4)`) [S1, unofficial]. If not, compute inverse direction matrix `inv_direction` [S1, unofficial].

7. **Construct Transformation Matrix:**
   Construct a 4x4 transformation matrix `mat4x4`: set elements `(i,j)` to `inv_direction[i,j]` for `i,j` in `0..2`, and set translation element `(i,3)` to `-sum(inv_direction[i,j] * origin[j] for j in 0..2)` [S1, unofficial].

8. **Apply Transformation:**
   Apply the transformation to the polydata using `vtkTransformPolyDataFilter` with `vtkTransform.SetMatrix(mat4x4)` [S1, unofficial]. Set `stencil_origin` to `[0.0, 0.0, 0.0]` and `stencil_spacing` to `spacing` [S1, unofficial]. If direction is identity, set `stencil_origin` to `origin` and `stencil_spacing` to `spacing` [S1, unofficial].

9. **Initialize Stencil Image:**
   Create a white `vtkImageData` with dimensions `size`, spacing `stencil_spacing`, origin `stencil_origin`, and allocate unsigned char scalars [S1, unofficial]. Fill all points with value 1 [S1, unofficial].

10. **Generate Stencil:**
    Generate a stencil from the polydata using `vtkPolyDataToImageStencil`, setting output origin, spacing, and whole extent to match `white_image` [S1, unofficial].

11. **Apply Stencil:**
    Apply the stencil to the white image using `vtkImageStencil` with `ReverseStencilOff` and background value 0 [S1, unofficial]. Extract the resulting numpy array and reshape to `(z, y, x)` as `uint8` [S1, unofficial].

12. **Label Components:**
    Label connected components in the mask using `scipy.ndimage.label` with a 3x3x3 binary structure (26-connectivity) [S1, unofficial].

13. **Progressive Gap Bridging:**
    If `stencil_voxels > 0`, `n_components > 1`, and `bridge_radii` is not empty, compute surface voxels using `_surface_voxels(polydata, size, stencil_origin, stencil_spacing)` and create a `surf_mask` [S1, unofficial].
    
    Iterate through `bridge_radii`. For each radius:
    - If `current_n <= 1`, break.
    - Initialize `reach_count` to zeros.
    - For each component id `cid` from 1 to `current_n`:
      - Dilate the component mask (`current_labels == cid`) by `bridge_radius` iterations using 3x3x3 structure [S1, unofficial].
      - Add to `reach_count`.
    - Identify `interface_zone` where `reach_count >= 2` [S1, unofficial].
    - Create `bridge_mask` as the intersection of `surf_mask`, `interface_zone`, and the inverse of the current mask (voxels not yet filled) [S1, unofficial].
    - Update the mask by taking the maximum of the current mask and the `bridge_mask` [S1, unofficial].
    - Relabel components and update `current_n` [S1, unofficial].

14. **Binary Closing:**
    If `current_n > 1` after bridging, perform binary closing with 3x3x3 structure and 1 iteration [S1, unofficial]. Relabel fragments [S1, unofficial].

15. **Remove Small Fragments:**
    If `frag_n > 1`, compute component sizes using `_ndi.sum` [S1, unofficial]. Create a keep mask, setting voxels to 1 if their component size > `min_fragment_size` [S1, unofficial]. Update mask if `keep.sum() > 0` [S1, unofficial].

16. **Fallback:**
    If `stencil_voxels == 0`, fall back to surface vertex mapping: compute surface voxels and set them to 1 in the mask [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import vtk
from scipy import ndimage as _ndi

def vesselknit_voxelization(stl_path, reference_image, bridge_radii=(3, 5, 8, 12, 18), min_fragment_size=50, keep_largest_component=False):
    # 1. Load and Clean Mesh
    reader = vtk.vtkSTLReader()
    reader.SetFileName(stl_path)
    reader.Update()
    polydata = reader.GetOutput()
    
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(polydata)
    cleaner.Update()
    polydata = cleaner.GetOutput()
    
    # 2. Filter Components (Optional)
    if keep_largest_component:
        connectivity = vtk.vtkPolyDataConnectivityFilter()
        connectivity.SetInputData(polydata)
        connectivity.SetExtractionModeToAllRegions()
        connectivity.Update()
        num_regions = connectivity.GetNumberOfExtractedRegions()
        if num_regions > 1:
            connectivity.SetExtractionModeToLargestRegion()
            connectivity.Update()
            polydata = connectivity.GetOutput()
            
    # 3. Compute Reference Bounds
    size = reference_image.GetSize()
    spacing = reference_image.GetSpacing()
    origin = reference_image.GetOrigin()
    direction = reference_image.GetDirection()
    
    corners = [
        [0, 0, 0],
        [size[0]-1, 0, 0],
        [0, size[1]-1, 0],
        [0, 0, size[2]-1],
        [size[0]-1, size[1]-1, size[2]-1]
    ]
    vol_min = [float('inf')] * 3
    vol_max = [float('-inf')] * 3
    for corner in corners:
        phys = [0.0, 0.0, 0.0, 1.0]
        phys[0] = corner[0] * spacing[0] + origin[0]
        phys[1] = corner[1] * spacing[1] + origin[1]
        phys[2] = corner[2] * spacing[2] + origin[2]
        for i in range(3):
            if phys[i] < vol_min[i]: vol_min[i] = phys[i]
            if phys[i] > vol_max[i]: vol_max[i] = phys[i]
            
    # 4. Get STL Bounds
    stl_bounds = polydata.GetBounds()
    stl_min = [stl_bounds[0], stl_bounds[2], stl_bounds[4]]
    stl_max = [stl_bounds[1], stl_bounds[3], stl_bounds[5]]
    
    # 5. Align Coordinate Space
    # _align_coordinate_space handles LPS/RAS conversion and returns necessary transforms
    # If it returns None, abort (handled by caller or early return)
    
    # 6. Check Direction Matrix
    is_identity = np.allclose(direction, np.eye(3), atol=1e-4)
    
    # 7 & 8. Construct and Apply Transformation
    if not is_identity:
        inv_direction = np.linalg.inv(direction)
        mat4x4 = np.eye(4)
        for i in range(3):
            for j in range(3):
                mat4x4[i, j] = inv_direction[i, j]
            mat4x4[i, 3] = -sum(inv_direction[i, j] * origin[j] for j in range(3))
        
        transform = vtk.vtkTransform()
        transform.SetMatrix(mat4x4)
        transform_filter = vtk.vtkTransformPolyDataFilter()
        transform_filter.SetInputData(polydata)
        transform_filter.SetTransform(transform)
        transform_filter.Update()
        polydata = transform_filter.GetOutput()
        
        stencil_origin = [0.0, 0.0, 0.0]
        stencil_spacing = spacing
    else:
        stencil_origin = origin
        stencil_spacing = spacing
        
    # 9. Initialize Stencil Image
    white_image = vtk.vtkImageData()
    white_image.SetDimensions(size)
    white_image.SetSpacing(stencil_spacing)
    white_image.SetOrigin(stencil_origin)
    white_image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    white_image.FillScalar(1)
    
    # 10. Generate Stencil
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(polydata)
    stencil.SetOutputOrigin(stencil_origin)
    stencil.SetOutputSpacing(stencil_spacing)
    stencil.SetOutputWholeExtent(white_image.GetExtent())
    stencil.Update()
    
    # 11. Apply Stencil
    image_stencil = vtk.vtkImageStencil()
    image_stencil.SetInputData(white_image)
    image_stencil.SetStencilConnection(stencil.GetOutputPort())
    image_stencil.ReverseStencilOff()
    image_stencil.SetBackgroundValue(0)
    image_stencil.Update()
    
    # Extract numpy array (standard VTK-to-numpy conversion [G])
    vtk_data = image_stencil.GetOutput().GetPointData().GetScalars()
    mask = np.zeros(size, dtype=np.uint8)
    for z in range(size[2]):
        for y in range(size[1]):
            for x in range(size[0]):
                mask[z, y, x] = vtk_data.GetTuple1(x + y * size[0] + z * size[0] * size[1])
                
    stencil_voxels = mask.sum()
    
    # 12. Label Components
    structure = _ndi.generate_binary_structure(3, 3) # 26-connectivity
    current_labels, current_n = _ndi.label(mask, structure=structure)
    
    # 13. Progressive Gap Bridging
    if stencil_voxels > 0 and current_n > 1 and len(bridge_radii) > 0:
        # Sources do not provide the implementation for _surface_voxels. It maps surface vertices to voxel centers based on origin and spacing.
        surf_mask = _surface_voxels(polydata, size, stencil_origin, stencil_spacing)
        
        for radius in bridge_radii:
            if current_n <= 1:
                break
                
            reach_count = np.zeros(size, dtype=np.int32)
            for cid in range(1, current_n + 1):
                comp_mask = (current_labels == cid).astype(np.uint8)
                dilated = _ndi.binary_dilation(comp_mask, structure=structure, iterations=radius)
                reach_count += dilated.astype(np.int32)
                
            interface_zone = (reach_count >= 2)
            bridge_mask = (surf_mask == 1) & (interface_zone == 1) & (mask == 0)
            
            mask = np.maximum(mask, bridge_mask.astype(np.uint8))
            
            # Relabel
            current_labels, current_n = _ndi.label(mask, structure=structure)
            
    # 14. Binary Closing
    if current_n > 1:
        closed = _ndi.binary_closing(mask, structure=structure, iterations=1)
        mask = closed.astype(np.uint8)
        current_labels, frag_n = _ndi.label(mask, structure=structure)
        
        # 15. Remove Small Fragments
        if frag_n > 1:
            component_sizes = _ndi.sum(mask, current_labels, range(1, frag_n + 1))
            keep_mask = np.zeros(size, dtype=np.uint8)
            for cid in range(1, frag_n + 1):
                if component_sizes[cid-1] > min_fragment_size:
                    keep_mask[current_labels == cid] = 1
            if keep_mask.sum() > 0:
                mask = keep_mask
                
    # 16. Fallback
    if stencil_voxels == 0:
        surf_mask = _surface_voxels(polydata, size, stencil_origin, stencil_spacing)
        mask = surf_mask
        
    return mask

def _surface_voxels(polydata, size, origin, spacing):
    # Sources do not provide the implementation for _surface_voxels. It maps surface vertices to voxel centers based on origin and spacing.
    return np.zeros(size, dtype=np.uint8)
```

## Subtopics

### [6-connected vessel bridging](24781-6-connected-vessel-bridging.md)
6-connected vessel bridging connects diagonally separated voxels of the same vessel label by inserting bridge voxels, enforcing 6-connectivity while preventing bridges from crossing other vessel labels. It is a deterministic diagonal-fill method used within the VesselKnit voxelization pipeline to repair gaps in thin tubular structures.

## Operating characteristics
- **Time Complexity:** Dominated by the stencil generation and the iterative dilation steps [G]. The number of iterations depends on the number of components and the sum of `bridge_radii` [S1, unofficial].
- **Memory Complexity:** Proportional to the volume size `size[0] * size[1] * size[2]` for the mask and intermediate arrays [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Performance scales with the resolution of the reference image and the complexity of the mesh [G].
- **Strengths:** Ensures topological connectivity of thin vessels, handles coordinate system mismatches automatically [S1, unofficial].
- **Limitations:** May introduce extra voxels if `bridge_radii` are too large [S1, unofficial]. Relies on VTK and SimpleITK [G].
- **When to use:** Medical imaging workflows where vessel continuity is critical [S1, unofficial].
- **When not to use:** When exact surface fidelity is more important than connectivity, or when computational resources are extremely limited [G].

## Background
VesselKnit is a Python library for voxelizing vessel STL meshes into NIfTI masks without breakage [S1, unofficial]. It was developed to address the common problem of vessel fragmentation in medical imaging [S1, unofficial]. The method uses progressive gap-bridging and connectivity repair to maintain the vessel's morphology and calibre [S1, unofficial].

## Sources
[S1] 77even/VesselKnit, https://github.com/77even/VesselKnit, fetched 2026-11-04 (unofficial)
