# Dual Isosurface Intersection

Also called: Dual Scalar Field Intersection, Isosurface Intersection Actor

## Overview
Dual Isosurface Intersection computes and renders the 3-D lines formed by the intersection of two distinct isosurfaces derived from different scalar fields defined on the same 3-D grid [S1]. It solves the problem of visualizing complex 3-D features where two physical thresholds cross, such as the extratropical tropopause delineated by potential vorticity and potential temperature surfaces [S1]. Unlike single isosurface extraction methods like [Marching Cubes](30-isosurface-extraction.md) which produce closed surfaces, this method produces 1-D line structures representing the locus of points where $V_a(\mathbf{x}) = \alpha_a$ and $V_b(\mathbf{x}) = \alpha_b$ simultaneously [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two scalar fields ($V_a, V_b$) defined on the same 3-D grid; two isovalue thresholds ($\alpha_a, \alpha_b$); a bounding box defining the computational volume; optional filter variable $V_f$ and threshold $\alpha_f$; line length threshold $L_{min}$; ensemble member selection [S1].
*   **Outputs:** A set of 3-D line segments (polylines) representing the intersection curves, rendered as tubes or lines with configurable color and thickness [S1].

**Data Structures:**
The method operates cell-by-cell across the volume defined by the bounding box [S1].

**Steps:**
1.  **Variable Selection:** Select Variable $a$ and its Isovalue $\alpha_a$, and Variable $b$ and its Isovalue $\alpha_b$ [S1]. Both variables must be defined on the same 3-D grid [S1].
2.  **Cell-wise Intersection:** Compute the intersection cell by cell across the volume defined by the bounding box [S1].
3.  **Line Length Filtering:** Apply a minimum length filter. Remove any line segment with length $L < L_{min}$ [S1]. The default $L_{min}$ is 200 km [S1]. This discards small, isolated intersection artifacts caused by noise [S1].
4.  **Variable Value Filtering (Optional):** If a filter variable $V_f$ and threshold $\alpha_f$ are specified, remove line segments where the value of $V_f$ falls below $\alpha_f$ [S1].
5.  **Rendering Preparation:**
    *   **Coloring:** Apply color based on the selected mode: *Constant* (uniform color, default red), *Map pressure (hPa)* (color encodes pressure level via a transfer function), or *Map variable* (color sampled from a chosen actor variable at each vertex via a transfer function) [S1].
    *   **Thickening:** Apply tube radius based on the selected mode: *Constant* (uniform tube radius) or *Map variable* (tube radius linearly mapped from a chosen actor variable using an input value range and output thickness range) [S1].
    *   **Droplines:** Optionally place vertical pole markers at specific points along each intersection line to indicate pressure levels [S1].
6.  **Ensemble Handling:** Enable ensemble member selection to display intersection lines computed across multiple members simultaneously; each selected member triggers a separate intersection computation [S1].

**Parameters:**
*   $L_{min}$: Minimum line length in km. Default: 200 km [S1].
*   Recompute on property change: Boolean flag. Default: Enabled. When enabled, intersection recomputes automatically on variable/isovalue/filter changes. When disabled, manual trigger via Compute intersection button is required [S1].
*   Color mode: Enum {Constant, Map pressure (hPa), Map variable} [S1].
*   Thickness mode: Enum {Constant, Map variable} [S1].
*   Thickness mapping: Sub-group for variable, input value range, and output thickness range [S1].

**Pitfalls and Edge Cases:**
*   **Noise:** Noise in input variables $V_a$ or $V_b$ produces short, fragmented segments [S1]. Mitigation: Smooth input variables using actor variable smoothing settings before computing the intersection [S1].
*   **Performance:** Computational expense increases with the number of ensemble members, as each triggers a separate intersection computation [S1].
*   **Grid Alignment:** Both variables must be defined on the exact same 3-D grid; mismatched grids are not supported [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_isosurface_intersection(grid, var_a, var_b, alpha_a, alpha_b, 
                                  bounding_box, min_length_km=200.0, 
                                  var_f=None, alpha_f=None, 
                                  color_mode='constant', thickness_mode='constant',
                                  ensemble_members=None,
                                  pressure_tf=None, var_f_tf=None,
                                  var_f_range=None, thickness_range=None):
    """
    Computes 3-D intersection lines of two isosurfaces.
    """
    if ensemble_members is None:
        ensemble_members = [0]
        
    all_segments = []
    
    for member in ensemble_members:
        data_a = var_a[member]
        data_b = var_b[member]
        data_f = var_f[member] if var_f is not None else None
        
        segments_for_member = []
        
        for cell in grid.cells_in_bounding_box(bounding_box):
            # The sources do not give the exact cell intersection algorithm.
            # Standard implementation interpolates cell vertex values and solves
            # V_a(x) = alpha_a, V_b(x) = alpha_b to find the line segment.
            cell_segments = [] 
            
            for seg in cell_segments:
                # Step 3: Line length filter
                p0, p1 = seg.points[0], seg.points[1]
                # Assume grid coordinates are in meters; convert to km for comparison
                length_km = ((p1[0]-p0[0])**2 + (p1[1]-p0[1])**2 + (p1[2]-p0[2])**2)**0.5 * 1e-3
                if length_km < min_length_km:
                    continue
                
                # Step 4: Variable value filter
                if data_f is not None:
                    # Evaluate filter variable at segment midpoint
                    mid_idx = (seg.indices[0] + seg.indices[1]) // 2
                    val_f = data_f[mid_idx]
                    if val_f < alpha_f:
                        continue
                
                segments_for_member.append(seg)
        
        # Step 5: Rendering preparation
        rendered_lines = []
        for seg in segments_for_member:
            # Coloring
            if color_mode == 'constant':
                color = (1.0, 0.0, 0.0, 1.0)
            elif color_mode == 'map_pressure':
                color = lookup_transfer_function(seg.pressure_values, pressure_tf)
            elif color_mode == 'map_variable':
                color = lookup_transfer_function(seg.var_f_values, var_f_tf)
            
            # Thickening
            if thickness_mode == 'constant':
                radius = 1.0
            elif thickness_mode == 'map_variable':
                radius = linear_map(seg.var_f_values, var_f_range, thickness_range)
            
            rendered_lines.append({
                'points': seg.points,
                'color': color,
                'radius': radius
            })
        
        all_segments.append(rendered_lines)
        
    return all_segments

def lookup_transfer_function(values, tf):
    # Standard transfer function lookup: maps scalar values to RGBA colors [G].
    return (1.0, 1.0, 1.0, 1.0)

def linear_map(values, input_range, output_range):
    # Standard linear mapping: scales values from input_range to output_range [G].
    if input_range[1] == input_range[0]:
        return output_range[0]
    return output_range[0] + (values - input_range[0]) * (output_range[1] - output_range[0]) / (input_range[1] - input_range[0])
```

## Subtopics

### Topologically Accurate Dual Isosurfacing Using Ray Intersection
Uses ray casting instead of cell-wise traversal to locate intersections, offering different topological guarantees [G]. Not given in the sources. [Link](800-topologically-accurate-dual-isosurfacing-using-ray-intersect.md)

### Isosurface Extraction API
Provides a standardized interface for integrating isosurface methods, including dual isosurface intersection, into larger visualization pipelines [G]. Not given in the sources. [Link](836-isosurface-extraction-api.md)

### VESTA
A volume rendering method for scalar fields [G]. Not given in the sources. [Link](900-vesta.md)

### Marching Squares
Extracts 2-D contours from scalar grids [G]. Not given in the sources. [Link](918-marching-squares.md)

### Dual Contouring and Surface Nets
Extracts a single isosurface with optimized geometry or simplified vertices [G]. Not given in the sources. [Link](6319-dual-contouring-and-surface-nets.md)

## Operating characteristics
*   **Time Complexity:** Increases with the number of cells in the bounding box and the number of ensemble members, as each member triggers a separate computation [S1].
*   **Memory Complexity:** Linear with respect to the number of intersection segments generated [S1].
*   **Performance:** Computationally expensive for large domains or many ensemble members, especially when auto-recompute is enabled [S1]. Disabling auto-recompute and using manual triggers is recommended for large domains [S1].
*   **Strengths:** Directly visualizes the 3-D locus of intersection between two physical thresholds, useful for meteorological features like the tropopause [S1]. Flexible filtering and appearance options aid in interpreting complex data [S1].
*   **Limitations:** Sensitive to noise in input data, requiring pre-smoothing [S1]. Limited to variables on the same 3-D grid [S1]. Performance degrades with many ensemble members [S1].
*   **When to use:** When the scientific question involves the interaction or boundary between two distinct scalar thresholds in 3-D space [S1].
*   **When not to use:** When single isosurface visualization is sufficient, or when variables are on different grids [S1].

## Background
Dual Isosurface Intersection is used primarily in meteorological visualization to study features such as PV streamers and cutoffs near the extratropical tropopause [S1]. The method builds on the concept of isosurface extraction but extends it to the intersection of two distinct fields [S1]. Key references include Wernli & Sprenger (2007) and Kunz et al. (2015), who identified and analyzed these features using ERA-15 and other datasets [S1].

## Sources
[S1] Isosurface intersection, https://met3d.readthedocs.io/en/latest/03_user_manual/actors/isosurface_intersection.html, fetched 2026-10-27
