# Voxel Editing Tools

Also called: Interactive voxel manipulation, Voxel eraser and paint

## Overview
Voxel Editing Tools provide interactive, post-voxelization modification of volumetric data, allowing users to surgically alter individual or grouped voxels for tasks such as surgical planning, artifact correction, or data abstraction [S1]. Unlike the parent [Post-Voxelization Modifiers](16402-post-voxelization-modifiers.md) which apply transformation rules to an existing grid without re-evaluating source geometry [G], this method relies on direct user input via a stylus or pointer to define local regions of influence [S1]. It distinguishes itself from siblings like [Avatar Head Data Variant Application](22734-avatar-head-data-variant-application.md) by focusing on arbitrary spatial manipulation (removal, transparency, recoloring) rather than variant-specific attribute mapping [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A fully populated voxel grid with initial attributes (solid/empty, material ID, density, color) [S1]. A user input device (stylus/pointer) providing 3D position and switch state [S1].
*   **Output:** A modified voxel grid where specific voxels have their properties changed (e.g., set to transparent, recolored, or restored) [S1].

**Data Structures:**
*   **Voxel Grid:** Standard 3D array or sparse hash map storing voxel attributes [G]. Each voxel must support at least:
    *   `opacity` or `is_solid` (boolean or float 0.0-1.0) [G]
    *   `color` (RGB or RGBA) [G]
    *   `original_values` (backup of initial state for restoration) [S1].
*   **Tool State:**
    *   `shape`: Enum {RECTANGULAR, CYLINDRICAL, SPHERICAL} [S1].
    *   `size`: Float or Vector3 defining tool dimensions [S1].
    *   `switch_pressed`: Boolean indicating if the tool switch is pressed [S1].

**Numbered Steps:**
1.  **Initialize Tool:** Set default `shape` (e.g., SPHERICAL) and `size` [G]. Initialize a backup of the initial voxel grid as `original_grid` for restoration capabilities [S1].
2.  **Receive Input:** Get current 3D position $P$ from the stylus/pointer and the state of the tool switch $S$ (1 if pressed, 0 if not) [S1].
3.  **Adjust Size:** Update `size` based on stylus orientation: pointing upwards enlarges the tool, pointing downwards shrinks it [S1].
4.  **Determine Tool Volume:** Calculate the set of voxel indices $V_{tool}$ intersected by the tool shape centered at $P$ with current `size` [S1].
    *   For SPHERICAL: $V_{tool} = \{ v \mid \|v - P\| \le \text{size} \}$ [G]
    *   For RECTANGULAR: $V_{tool} = \{ v \mid |v_x - P_x| \le \text{size}_x, |v_y - P_y| \le \text{size}_y, |v_z - P_z| \le \text{size}_z \}$ [G]
    *   For CYLINDRICAL: $V_{tool} = \{ v \mid \sqrt{(v_x - P_x)^2 + (v_y - P_y)^2} \le \text{size}_{\text{rad}}, |v_z - P_z| \le \text{size}_{\text{len}} \}$ [G]
5.  **Execute Mode:**
    *   If `mode` is INSPECT ($S=0$): Do not modify the grid [S1]. During rendering, voxels in $V_{tool}$ are hidden to reveal underlying tissue [S1].
    *   If `mode` is EDIT ($S=1$): For each voxel $v \in V_{tool}$, apply the edit operation:
        *   **Remove:** Set $v.\text{opacity} = 0.0$ (or mark as empty) [S1].
        *   **Paint:** Set $v.\text{color} = \text{user\_selected\_color}$ [S1].
        *   **Restore:** If a restoration command is issued, set $v = \text{original\_grid}[v]$ [S1].
6.  **Render/Update:** Refresh the visualization [G]. In INSPECT mode, the view updates to show the hidden region [S1]. In EDIT mode, the grid is modified [S1].

**Parameters:**
*   **Tool Shapes:** Rectangular, Cylindrical, Spherical [S1].
*   **Size Control:** Dynamic, controlled by stylus orientation (up to enlarge, down to shrink) [S1].
*   **Typical Values:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Interaction Errors:** Interaction errors during editing can be corrected by restoring modified voxels to their original values [S1].
*   **Boundary Conditions:** The tool shape may extend beyond the voxel grid boundaries [G].
*   **Precision:** Floating-point position $P$ must be accurately mapped to voxel indices [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def copy_grid(grid):
    """Deep copy voxel attributes for restoration backup."""
    return [[[grid[z][y][x] for x in range(len(grid[0][0]))] for y in range(len(grid[0]))] for z in range(len(grid))]

def in_bounds(x, y, z, dims):
    """Check if voxel indices are within grid dimensions."""
    return 0 <= x < dims[0] and 0 <= y < dims[1] and 0 <= z < dims[2]

class VoxelEditor:
    def __init__(self, voxel_grid):
        self.grid = voxel_grid
        self.original_grid = copy_grid(voxel_grid)
        self.tool_shape = "SPHERICAL"
        self.tool_size = 1.0
        self.switch_pressed = False

    def update_tool_size(self, direction):
        """direction: +1 for enlarge (up), -1 for shrink (down)"""
        self.tool_size += 0.1 * direction
        if self.tool_size < 0.1:
            self.tool_size = 0.1

    def get_voxels_in_tool(self, position, grid_dims):
        """Returns list of voxel indices within the tool's shape centered at position."""
        voxels = []
        r = self.tool_size
        min_x = max(0, int(position.x - r))
        max_x = min(grid_dims[0] - 1, int(position.x + r))
        min_y = max(0, int(position.y - r))
        max_y = min(grid_dims[1] - 1, int(position.y + r))
        min_z = max(0, int(position.z - r))
        max_z = min(grid_dims[2] - 1, int(position.z + r))

        for z in range(min_z, max_z + 1):
            for y in range(min_y, max_y + 1):
                for x in range(min_x, max_x + 1):
                    if self.tool_shape == "SPHERICAL":
                        if (x - position.x)**2 + (y - position.y)**2 + (z - position.z)**2 <= r**2:
                            voxels.append((x, y, z))
                    elif self.tool_shape == "RECTANGULAR":
                        if abs(x - position.x) <= r and abs(y - position.y) <= r and abs(z - position.z) <= r:
                            voxels.append((x, y, z))
                    elif self.tool_shape == "CYLINDRICAL":
                        # Assumes cylinder axis aligned with Z-axis [G]
                        if (x - position.x)**2 + (y - position.y)**2 <= r**2:
                            voxels.append((x, y, z))
        return voxels

    def process_input(self, position, switch_state, grid_dims):
        self.switch_pressed = switch_state
        voxels = self.get_voxels_in_tool(position, grid_dims)

        if not self.switch_pressed:
            # INSPECT MODE: Do not modify grid. Return voxels for rendering to hide them.
            return voxels, "HIDE"
        else:
            # EDIT MODE: Modify grid. Default action is removal (transparency).
            # Painting and restoration are additional operations triggered by UI commands.
            for v in voxels:
                self.grid[v[2]][v[1]][v[0]].opacity = 0.0
            return voxels, "MODIFY"

    def restore_voxels(self, voxels):
        """Restores specified voxels to their original state."""
        for v in voxels:
            self.grid[v[2]][v[1]][v[0]] = self.original_grid[v[2]][v[1]][v[0]]
```

## Subtopics

### [Dual-Mode Voxel Editing](22289-dual-mode-voxel-editing.md)
A workflow strategy separating voxel data into **View** (mesh-based rendering) and **Edit** (voxel-grid manipulation) states to balance performance and flexibility. It isolates heavy voxel computation to a single active object, avoiding the cost of scanning all chunks for every object update.

## Operating characteristics
*   **Time Complexity:** $O(N_{\text{tool}})$ per interaction, where $N_{\text{tool}}$ is the number of voxels intersected by the tool shape [G].
*   **Memory Complexity:** $O(N_{\text{grid}})$ for the voxel grid plus $O(N_{\text{grid}})$ for the `original_grid` backup required for restoration [G].
*   **Measured Performance:** Not given in the sources. [G]
*   **Strengths:** Allows precise, user-driven modification of volume data for planning and correction. Supports immediate visual feedback (inspect mode) and permanent changes (edit mode) [S1].
*   **Limitations:** Performance may degrade if the tool size becomes very large or if the grid is extremely dense and sparse structures are not used [G]. Restoration requires storing a full copy of the original data [S1].
*   **When to use:** Surgical planning (e.g., simulating craniotomies), correcting voxelization artifacts, or marking regions of interest [S1].
*   **When not to use:** When real-time performance on massive, unoptimized dense grids is critical and user interaction is not required [G].

## Background
Voxel Editing Tools were developed as part of the VIVIAN (Virtual Interactive Volume-based Neurosurgery) system for multimodal volume-based tumor neurosurgery planning [S1]. The system allows surgeons to interactively change voxel properties to simulate surgical procedures, such as turning voxels transparent to study anatomical relationships or removing tumor parts for approach planning [S1]. The method was described in the context of a virtual workbench for neurosurgery [S1].

## Sources
[S1] Multimodal volume-based tumor neurosurgery planning in the virtual workbench, https://doi.org/10.1007/bfb0056289, fetched 2026-10-26
