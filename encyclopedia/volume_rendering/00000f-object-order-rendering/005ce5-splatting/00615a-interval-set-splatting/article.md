# Interval Set Splatting

Also called: Fast Volume Rendering of Data Slices, SoListSplat

## Overview
Interval Set Splatting is a method for the interactive visualization of "thin" interval sets within volumetric data by maintaining a sorted list of data values and their coordinates [S1]. It solves the problem of efficiently rendering specific value ranges by using binary search to isolate relevant data points and splatting them with constant color and opacity [S1]. It differs from general volume splatting by pre-filtering data into a sorted structure to enable rapid, selective rendering of narrow value bands, and from pure iso-surface extraction by rendering a thickness (interval) rather than a single surface [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset, a user-defined selection range ($[RangeMin, RangeMax]$), a target contour value ($C$), a thickness parameter ($\Delta$), and viewing parameters (projection matrix, rotation) [S1].
*   **Output:** A 2D image where data points with values in $[C-\Delta, C+\Delta]$ are rendered as semi-transparent splats [S1].

**Data Structures:**
The core data structure is a sorted list encapsulated in a class (e.g., `SoListSplat`) [S1].
*   **List Layout:** An array of four-component vectors ($\mathbf{v}$) [S1].
*   **Components 0-2:** 3D coordinates $(x, y, z)$ [S1].
*   **Component 3:** The scalar data value $d$ [S1].
*   **Sorting:** The list is sorted by the scalar data value (Component 3) [S1].
*   **Metadata:** The class stores bounding box members `bboxMin` and `bboxMax` [S1].

**Numbered Steps:**
1.  **List Construction:** Traverse the entire volumetric dataset once [S1]. Select only data points where $RangeMin \leq d \leq RangeMax$ [S1]. Store selected points as four-component vectors $(x, y, z, d)$ [S1]. Sort the array by $d$ [S1].
2.  **View Transformation:** Inquire the viewing transformation and determine a rotation matrix to orient the volume with projection space [S1].
3.  **Pipeline Initialization:** Initialize the rendering pipeline for global settings, blending functions, and texture splats [S1].
4.  **Interval Selection:** Perform a binary search on the sorted list to find entries one delta before and one delta after the desired contour value [S1].
5.  **Splat Rendering:** Traverse the subset of entries within the resulting range [S1]. Transform the position $(x, y, z)$ using the rotation matrix [S1]. Project to screen space [G]. Render each entry individually: use a texture-mapped square containing the reconstruction function of Crawfis and Max in the alpha channel for higher accuracy [S1]. Alternatively, use a semi-transparent point primitive for large datasets where splats project to few pixels [S1]. Points do not require orientation transformations and can be cached [S1]. Apply the constant $Color$ and $Opacity$, scaled by $SplatSize$ [S1].

**Formulas:**
*   $[RangeMin, RangeMax]$: User-defined selection range for data inclusion [S1].
*   $C$: Contour value (e.g., 37.0) [S1].
*   $\Delta$: Delta/thickness parameter (e.g., 4.0) [S1].
*   Rendered interval: $[C-\Delta, C+\Delta]$ (e.g., 35.0 to 41.0) [S1].
*   $SplatSize$: User parameter scaling the splats [S1].
*   $\mathbf{v} = (x, y, z, d)$: Four-component vector layout where components 0-2 are coordinates and component 3 is the data value [S1].

**Parameters:**
*   $RangeMin, RangeMax$: Define the initial filter for data inclusion. Changing these requires rebuilding the list [S1].
*   $C$ (Contour Value): The center of the interval to render (e.g., 37.0) [S1].
*   $\Delta$ (Delta): Half-thickness of the interval (e.g., 4.0) [S1].
*   $SplatSize$: A user parameter scaling the size of the splats [S1].
*   $Color, Opacity$: Constant values applied to all splats in the interval [S1].
*   $bboxMin, bboxMax$: Coordinate boundaries of the dataset [S1].

**Edge Cases and Pitfalls:**
*   **Performance:** For large datasets, rendering a moderate number of texture splats can take greater than 0.5 seconds, disrupting smooth rotation [S1]. Use point splats for interactive rates in such cases [S1].
*   **Mesh Topology:** Reconstruction properties of splatting on regular grids break down for curvilinear and unstructured meshes [S1]. Results require careful examination [S1].
*   **List Rebuild:** Changing $RangeMin$ or $RangeMax$ requires traversing the data and rebuilding the sorted list, which is an expensive operation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class IntervalSetSplat:
    def __init__(self, data, range_min, range_max):
        self.range_min = range_min
        self.range_max = range_max
        self.sorted_list = []
        self._build_list(data)

    def _build_list(self, data):
        """Traverse data, filter by range, and sort by value [S1]."""
        filtered = []
        for x, y, z, val in data:
            if self.range_min <= val <= self.range_max:
                filtered.append([x, y, z, val])
        filtered.sort(key=lambda item: item[3])
        self.sorted_list = filtered

    def render(self, contour_value, delta, rotation_matrix, splat_type='texture', 
               color=(1.0, 1.0, 1.0), opacity=0.5, splat_size=1.0):
        """Render interval set for a single frame [S1]."""
        lower_bound = contour_value - delta
        upper_bound = contour_value + delta
        
        lower_idx = self._binary_search_lower(self.sorted_list, lower_bound, key_idx=3)
        upper_idx = self._binary_search_upper(self.sorted_list, upper_bound, key_idx=3)
        
        # Not given in the sources: Initialize rendering pipeline for global settings, blending functions, and texture splats [S1]
        
        for i in range(lower_idx, upper_idx):
            voxel = self.sorted_list[i]
            x, y, z, val = voxel
            
            # Not given in the sources: Transform coordinates using rotation matrix to orient volume with projection space [S1]
            # Apply rotation_matrix to (x, y, z)
            
            # Not given in the sources: Project to screen space [G]
            
            if splat_type == 'point':
                # Render semi-transparent point primitive [S1]
                # Points do not require orientation transformations parallel to screen and can be cached [S1]
                # Rasterize point at projected position with size scaled by splat_size
                pass
            elif splat_type == 'texture':
                # Render texture-mapped square containing reconstruction function in alpha channel [S1]
                # Rasterize quad at projected position with size scaled by splat_size
                pass

    def _binary_search_lower(self, arr, target, key_idx):
        """Find first index where arr[i][key_idx] >= target."""
        low = 0
        high = len(arr)
        while low < high:
            mid = (low + high) // 2
            if arr[mid][key_idx] < target:
                low = mid + 1
            else:
                high = mid
        return low

    def _binary_search_upper(self, arr, target, key_idx):
        """Find first index where arr[i][key_idx] > target."""
        low = 0
        high = len(arr)
        while low < high:
            mid = (low + high) // 2
            if arr[mid][key_idx] <= target:
                low = mid + 1
            else:
                high = mid
        return low
```

## Operating characteristics
*   **Time Complexity:** List construction requires a single traversal and sorting of the filtered data [S1]. Rendering iterates over the data points in the interval $[C-\Delta, C+\Delta]$ [S1]. Exact asymptotic complexity is Not given in the sources.
*   **Memory Complexity:** $O(N)$ to store the sorted list of selected data points [S1].
*   **Performance:** Point splats offer substantial speed-up over texture splats, enabling interactive exploration of large datasets (e.g., 1 million data points) [S1]. Texture splats are slower but more accurate [S1].
*   **Strengths:** Fast selection of specific value ranges; interactive animation possible with point splats; simple implementation [S1].
*   **Limitations:** Not suitable for unstructured/curvilinear meshes without modification; texture splatting can be slow for large selection sizes; rebuilding the list is costly [S1].

## Background
The method was introduced in "Real-time slicing of data space" [S1]. It combines hardware-assisted splatting techniques with ideas from Shen and Johnson and Ihm and Lee to create a simple algorithm for representing "thin" interval sets [S1]. It was implemented as a C++ class extending Open Inventor graphics classes, specifically as `SoListSplat` [S1].

## Sources
[S1] Real-time slicing of data space, https://www.osti.gov/biblio/632502, fetched 2026-10-26
