# Trimmed Voxel Lists
## Overview
Trimmed Voxel Lists is a surface extraction algorithm that represents an iso-surface using 3D points as geometric primitives, projecting exactly one point per visible surface cell to ensure image coverage without recursive subdivision [S1, unofficial][S2, unofficial][S3, book]. It differs from Dividing Cubes by avoiding subdivision; instead, it allows a single projected point to span up to three pixels on the image plane to guarantee coverage [S1, unofficial][S2, unofficial][S3, book]. It builds on [Extraction of Surface Points (Sobierajski)](5721-extraction-of-surface-points-sobierajski.md) [G].

## How it works
**Inputs:**
- Volumetric data grid [S2, unofficial].
- Camera parameters (view and projection matrices) [G].

**Outputs:**
- A list of visible surface points, each associated with a 3D position and a normal vector [S1, unofficial].

**Data Structures:**
- A list of surface points. Each entry contains:
  - `position`: 3D coordinates $(x, y, z)$ of the point [S1, unofficial].
  - `normal`: 3D normal vector $(n_x, n_y, n_z)$ at that position [S1, unofficial].

**Steps:**
1. Identify visible surface cells.
2. Select exactly one 3D point per cell.
3. Project each point onto the image plane, allowing it to cover up to three pixels to guarantee coverage [S2, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
- Camera: View and projection parameters [G].
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Coverage:** The method relies on projecting a single point to cover up to three pixels [S1, unofficial][S2, unofficial].
- **Accuracy:** Since only one point per cell is used, the approximation of the surface may be less accurate than methods that subdivide cells [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trimmed_voxel_lists(volume_data, camera):
    surface_points = []
    for cell in volume_data.cells:
        if not is_surface_cell(cell):
            continue
        if not is_visible(cell, camera):
            continue
        point = compute_surface_point(cell)
        normal = compute_normal(cell, point)
        screen_pos = project_to_screen(point, camera)
        surface_points.append({'position': point, 'normal': normal, 'screen_pos': screen_pos})
    return surface_points

def is_surface_cell(cell):
    # Determine if the iso-surface passes through the cell. [G]
    return True

def is_visible(cell, camera):
    # Check if the cell is within the view frustum and not occluded. [G]
    return True

def compute_surface_point(cell):
    # Compute a representative 3D point on the surface within the cell. [G]
    return (0.0, 0.0, 0.0)

def compute_normal(cell, point):
    # Compute the surface normal at the point. [G]
    return (0.0, 0.0, 1.0)

def project_to_screen(point, camera):
    # Transform 3D point to 2D screen coordinates. [G]
    return (0.0, 0.0)
```

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of visible surface cells, as it avoids recursive subdivision [S1, unofficial][S2, unofficial].
- **Memory Complexity:** Proportional to the number of visible surface points, which is typically less than the total number of cells [S2, unofficial].
- **Strengths:** Avoids recursive subdivision [S1, unofficial][S2, unofficial].
- **Limitations:** Geometric primitives can only approximate surfaces contained within the original data, requiring a trade-off between accuracy and space requirements [S2, unofficial].
- **When to Use:** Applications where a trade-off between accuracy and space requirements is acceptable [S2, unofficial].
- **When Not to Use:** Applications requiring high-precision surface geometry where subdivision-based methods are preferred [G].

## Background
The Trimmed Voxel Lists method was introduced as an alternative to Dividing Cubes, which subdivides cells to ensure each subcell projects onto a single pixel [S1, unofficial][S2, unofficial][S3, book]. Representing a surface contained within a volumetric data set using geometric primitives can be useful in many applications [S2, unofficial].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
