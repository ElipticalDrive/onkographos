# 2D Transfer Function Widget

Also called: 2D TF Display, TF Widget, Transfer Function Widget, Transfer Function Widget Implementation

## Overview
The 2D Transfer Function Widget is an interactive visualization interface that presents a 2D slice of a multi-dimensional transfer function (TF) domain, allowing users to manually define classification parameters while receiving real-time feedback from volume queries [S2]. It solves the problem of mapping spatial volume characteristics to optical properties by projecting voxel data (values and derivatives) into the TF domain, enabling users to distinguish between homogeneous regions and boundaries based on geometric configurations [S2]. Unlike standard point probes, it visualizes how transfer function variables change near a probe by re-projecting a voxel from the spatial domain to the TF domain and connecting corner points with edges that reflect spatial connectivity [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** User mouse interactions (drag, right-click) within the widget canvas; visual feedback from volume queries (probe or clip position) showing data values and derivatives [S2].
*   **Output:** A set of control points (handles) defining the transfer function segments; a generated 1D lookup table (LUT) for rendering; visual feedback balls and edges in the widget [S1, unofficial][S2].

**Data Structures:**
The core implementation uses a class `TransferFunctionWidget` with the following fields [S1, unofficial]:
*   `domain_` (int): Size of the TF lookup table (number of entries per channel).
*   `width_`, `height_` (float): Canvas dimensions in pixels [S1, unofficial].
*   `scaling_` (float): Scaling factor for the canvas [S1, unofficial].
*   `handleRadius_`, `handleBorder_` (float): Visual properties of control points [S1, unofficial].
*   `isHandleCaptured_`, `isFocusMode_` (bool): Interaction state flags [S1, unofficial].
*   `groupActive_`, `handleActive_` (size_t): Indices of the currently active channel group and handle [S1, unofficial].
*   `handleCountMax_` (size_t): Maximum number of handles allowed per group [S1, unofficial].
*   `margins_`, `origin_` (ImVec2): Canvas layout offsets [S1, unofficial].
*   `label_` (string): Widget label [S1, unofficial].
*   `groups_` (array of 4 vectors of ImVec2): Stores control points for R, G, B, A channels. Indexed by `GROUP_R=0`, `GROUP_G=1`, `GROUP_B=2`, `GROUP_A=3` [S1, unofficial].

**Formulas:**
Two coordinate systems are used: Screen coordinates (pixels) and Canvas coordinates (normalized 0.0 to 1.0) [S1, unofficial].
*   **Screen to Canvas:**
    $$
    \begin{aligned}
    height &= height_ \times scaling_ \\
    px &= (pos.x - origin_.x) / scaling_ \\
    py &= -((pos.y - origin_.y - height) / scaling_) \\
    canvas.x &= px / width_ \\
    canvas.y &= py / height_
    \end{aligned}
    $$
*   **Canvas to Screen:**
    $$
    \begin{aligned}
    height &= height_ \times scaling_ \\
    screen.x &= (pos.x \times width_) \times scaling_ + origin_.x \\
    screen.y &= (height - (pos.y \times height_) \times scaling_) + origin_.y
    \end{aligned}
    $$
*   **Transfer Function Interpolation:**
    $$
    \begin{aligned}
    a &= group[idx-1] \times scaleToDomain \\
    b &= group[idx] \times scaleToDomain \\
    interval &= \text{round}(b.x) - \text{round}(a.x) \\
    slope &= (b.y - a.y) / interval \\
    function[x] &= handleId \times slope + a.y \\
    x &= groupId + groupCount \times (handleId + \text{round}(a.x))
    \end{aligned}
    $$
    where $scaleToDomain = (domain_, 1.0f)$ and $handleId$ ranges from $0$ to $interval-1$ [S1, unofficial].

**Parameters:**
*   `domain_`: Size of the transfer function lookup table (number of entries per channel) [S1, unofficial].
*   `handleCountMax_`: Maximum number of handles allowed per group [S1, unofficial].

**Interaction Steps:**
1.  **Volume Query & Reprojection:** When a user queries the volume (via probe or clip), the system identifies the voxel containing the query point [S2]. It calculates the data value and derivatives for the query point and the 8 corners of that voxel [S2].
2.  **Visual Feedback:** The system renders 9 balls in the TF widget: one for the query point and eight for the voxel corners [S2]. Edges connect the corner balls to reflect spatial voxel connectivity [S2]. Second derivative values are indicated by colormapping the balls (blue for negative, white for zero, yellow for positive) [S2].
3.  **Handle Creation:** If the user right-clicks within the canvas bounds (0.0, 1.0 for both x and y) and no handle is selected, a new handle is appended to the active group at the clicked position [S1, unofficial]. The handles in the group are then sorted by x-coordinate ascending [S1, unofficial].
4.  **Handle Manipulation:** If a handle is active and dragged, the new position `posNext` is clamped: `posNext.x` is clamped to `[xMin, xMax]` (where `xMin` is the x of the previous handle or 0, and `xMax` is the x of the next handle or 1), and `posNext.y` is clamped to `[0.0f, 1.0f]` [S1, unofficial]. The active handle is updated, and the widget is marked as changed [S1, unofficial].
5.  **Transfer Function Generation:** The widget computes the LUT by iterating through sorted handles in each channel group, calculating slopes between consecutive points, and filling domain indices from `round(a.x)` to `round(b.x)` for each segment [S1, unofficial].
6.  **Export:** The generated function can be exported to a file with a header and rows of values [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class TransferFunctionWidget:
    def __init__(self, domain, width, height, scaling, handle_count_max):
        self.domain = domain
        self.width = width
        self.height = height
        self.scaling = scaling
        self.handle_count_max = handle_count_max
        self.groups = [[], [], [], []]  # R, G, B, A
        self.group_active = 0
        self.handle_active = -1
        self.origin = (0, 0)
        self.is_handle_captured = False

    def screen_to_canvas(self, screen_pos):
        """Convert screen pixel coordinates to normalized canvas coordinates (0-1)."""
        height = self.height * self.scaling
        px = (screen_pos.x - self.origin.x) / self.scaling
        py = -((screen_pos.y - self.origin.y - height) / self.scaling)
        return (px / self.width, py / self.height)

    def canvas_to_screen(self, canvas_pos):
        """Convert normalized canvas coordinates to screen pixel coordinates."""
        height = self.height * self.scaling
        screen_x = (canvas_pos.x * self.width) * self.scaling + self.origin.x
        screen_y = (height - (canvas_pos.y * self.height) * self.scaling) + self.origin.y
        return (screen_x, screen_y)

    def handle_mouse_down(self, screen_pos, is_right_click):
        """Handle mouse press events."""
        canvas_pos = self.screen_to_canvas(screen_pos)
        if is_right_click and self.handle_active == -1:
            if 0.0 < canvas_pos.x < 1.0 and 0.0 < canvas_pos.y < 1.0:
                if len(self.groups[self.group_active]) < self.handle_count_max:
                    self.groups[self.group_active].append(canvas_pos)
                    self.groups[self.group_active].sort(key=lambda p: p[0])
                    return True
        return False

    def handle_mouse_drag(self, screen_pos):
        """Handle mouse drag events for an active handle."""
        if self.handle_active == -1:
            return False
        canvas_pos = self.screen_to_canvas(screen_pos)
        group = self.groups[self.group_active]
        idx = self.handle_active
        x_min = 0.0
        if idx > 0:
            x_min = group[idx - 1][0]
        x_max = 1.0
        if idx < len(group) - 1:
            x_max = group[idx + 1][0]
        new_x = max(x_min, min(x_max, canvas_pos.x))
        new_y = max(0.0, min(1.0, canvas_pos.y))
        group[idx] = (new_x, new_y)
        return True

    def generate_transfer_function(self):
        """Generate the 1D LUT from the control points."""
        group_count = len(self.groups)
        function = [0.0] * (self.domain * group_count)
        scale_to_domain = self.domain
        for group_id in range(group_count):
            group = self.groups[group_id]
            if len(group) < 2:
                continue
            for idx in range(1, len(group)):
                b = (group[idx][0] * scale_to_domain, group[idx][1])
                a = (group[idx - 1][0] * scale_to_domain, group[idx - 1][1])
                a_x_int = round(a[0])
                b_x_int = round(b[0])
                interval = b_x_int - a_x_int
                if interval == 0:
                    continue  # Guard against division by zero [G]
                slope = (b[1] - a[1]) / interval
                for handle_id in range(interval):
                    x = group_id + group_count * (handle_id + a_x_int)
                    function[x] = (handle_id * slope + a[1])
        return function

    def export_to_file(self, filename):
        """Export the generated TF to a text file."""
        function = self.generate_transfer_function()
        col_size = len(self.groups)
        with open(filename, 'w') as f:
            f.write("# Transfer Function\n")
            f.write("# Value    R    G    B    A\n")
            for row in range(self.domain):
                f.write(f"{row:>{len(str(self.domain))}}")
                for col in range(col_size):
                    f.write(f"{function[row * col_size + col]:>8.4f}")
                f.write("\n")
```

**Edge Cases and Pitfalls:**
*   **Handle Ordering:** Handles must be sorted by x-coordinate after creation to ensure correct linear interpolation between segments [S1, unofficial].
*   **Clamping:** X-coordinates of handles are clamped to the x-range of adjacent handles to prevent segment crossing, and Y-coordinates are clamped to [0.0, 1.0] [S1, unofficial].
*   **Zero Interval:** The source code divides by the interval without a conditional check; implementations should guard against division by zero when two handles share the same rounded x-coordinate [G].

## Subtopics

### [Re-projected Voxel Visualization](6550-re-projected-voxel-visualization.md)
Maps spatial voxels to the TF domain to show local gradient/curvature structure via connected corner points. Choose when interpreting local volume characteristics is needed.

### [Gaussian Widget for Transfer Function Design](6568-gaussian-widget-for-transfer-function-design.md)
Defines TFs using Gaussian distributions in a reduced-dimensional domain. Choose when direct manipulation of smooth, probabilistic transitions is preferred over piecewise linear handles.

## Operating characteristics
*   **Time Complexity:** Generating the lookup table iterates through each channel group and fills domain indices proportional to the domain size and number of channels [S1, unofficial]. Sorting handles upon creation requires $O(H \log H)$ time where $H$ is the number of handles per group [G].
*   **Memory Complexity:** The lookup table storage requires $O(D \cdot C)$ space, where $D$ is the domain size and $C$ is the number of channels (typically 4) [S1, unofficial]. Handles are stored in an array of 4 vectors, requiring $O(H \cdot C)$ space [S1, unofficial].
*   **Strengths:** Provides direct visual feedback of volume data characteristics (via re-projection) alongside manual TF editing [S2].
*   **Limitations:** The 2D slice representation may not fully capture complex 3D TF relationships without additional sub-widgets [S2].
*   **When to use:** Suitable for interactive volume rendering applications requiring manual TF tuning with immediate visual feedback from the volume data [S2].

## Background
The 2D Transfer Function Widget was introduced in the context of interactive volume rendering using multi-dimensional transfer functions [S2]. It is part of a dual-domain interaction framework where spatial queries are mapped to the TF domain to aid user understanding [S2]. The implementation described in [S1, unofficial] is an unofficial, open-source adaptation using the ImGui library, demonstrating a practical approach to building such widgets in modern UI frameworks.

## Sources
[S1] kogiokka/imgui-transfer-function, https://github.com/kogiokka/imgui-transfer-function, fetched 2026-10-27 (unofficial)
[S2] Interactive Volume Rendering Using Multi-Dimensional Transfer Functions, https://publications.sci.utah.edu/publications/jmk01/simian-paper.pdf, fetched 2026-10-27
