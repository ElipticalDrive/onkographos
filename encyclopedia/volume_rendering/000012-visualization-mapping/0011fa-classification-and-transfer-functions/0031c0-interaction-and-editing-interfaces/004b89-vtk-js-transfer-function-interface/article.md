# VTK.js Transfer Function Interface

Also called: Interactive Transfer Function Editing via Histogram Overlay, control point TF editing, histogram-based TF editor

## Overview
The VTK.js Transfer Function Interface is a JavaScript class that provides an interactive UI for defining and editing volume rendering transfer functions (opacity and color) using control points [S2, unofficial]. It solves the problem of mapping scalar volume data to optical properties by generating a 1D texture sent to the GPU for rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
* **Input:** A scalar volume dataset (to compute histogram), configuration parameters (dimensions, data range, initial control points), and user mouse/keyboard interactions [S1, unofficial][S2, unofficial].
* **Output:** A `Uint8Array` representing a 1D RGBA texture (180×1 pixels) uploaded to the GPU, and updated control point arrays stored in the UI state [S1, unofficial][S2, unofficial].

**Data Structures:**
1. **Opacity Control Points:** Array of arrays `[[scalarValue, opacity], ...]` [S2, unofficial]. Scalar values must be within `[minMax[0], minMax[1]]` and sorted ascending [S2, unofficial]. Opacity values are floats in `[0, 1]` [S2, unofficial].
2. **Color Control Points:** Array of arrays `[[scalarValue, R, G, B], ...]` [S2, unofficial]. Scalar values sorted ascending [S2, unofficial]. RGB values are floats in `[0, 1]` [S2, unofficial].
3. **Histogram:** Array of integers representing bin counts [S1, unofficial].

**Parameters:**
* `bins`: Number of histogram bins, typically 200 [S1, unofficial].
* `_parentElementID`: ID of the HTML container for the UI (string, e.g., `'#TFInterface'`) [S2, unofficial].
* `_visWidth`, `_visHeight`: Dimensions of the SVG interface in pixels (number) [S2, unofficial].
* `_opacityViewPercentage`: Height ratio of the opacity view area relative to total height, range `[0, 1]` (number, e.g., 0.8) [S2, unofficial].
* `_updateRenderFunc`: Callback function to trigger VTK.js volume re-rendering (function) [S2, unofficial].
* `_getVolumeActorPropertyFunc`: Callback function returning the VTK volume actor's property object for TF application (function) [S2, unofficial].
* `_minMax`: Array `[min, max]` of the scalar data range (number array, e.g., `[-400.23, 200.12]`) [S2, unofficial].
* `_initOpaCtrolPoint`: Array of opacity control points `[[dataValue, opacity], ...]` sorted by dataValue [S2, unofficial]. If `null`, defaults to `[[min, 0], [max, 1]]` [S2, unofficial].
* `_initNumColorCtrlPoint`: Number of color control points to generate [S2, unofficial]. If `-1`, `_initColorCtrlPoint` is treated as a d3 color map function [S2, unofficial]. Otherwise, must be `>= 2` [S2, unofficial].
* `_initColorCtrlPoint`: Either an array of color control points `[[dataValue, R, G, B], ...]` with values `0-1`, or a d3 color interpolation function (e.g., `d3.interpolateRdBu`) [S2, unofficial].

**Numbered Steps:**
1. **Initialize Histogram:** Bin the volume data into a histogram [S1, unofficial]. If type is `'8bit'`, use 200 bins and 256 levels; if `'16bit'`, use 200 bins and 65536 levels; if `'float'`, use 200 bins and 1 level [S1, unofficial]. Compute the log-scale histogram for display: `histLog[i] = log(hist[i] + 1)` [S1, unofficial].
2. **Initialize Color Control Points:** If `_initNumColorCtrlPoint` is not `-1`, calculate `step = 1 / (_initNumColorCtrlPoint - 1)` [S2, unofficial]. Initialize `colorMapValue = 0` [S2, unofficial]. Loop `i` from 0 to `_initNumColorCtrlPoint - 1`: call `_initColorCtrlPoint(colorMapValue)` to get a color string, parse RGB components, divide each by 255.0 to normalize to `[0, 1]` [S2, unofficial]. Map `colorMapValue` to data range: `dataValue = colorMapValue * (minMax[1] - minMax[0]) + minMax[0]` [S2, unofficial]. Push `[dataValue, r, g, b]` to `this.colorCtrlPoint` [S2, unofficial]. Increment `colorMapValue += step` [S2, unofficial].
3. **Initialize Default Opacity Control Points:** Create `numControlPoints` (default 5) points spaced evenly across the width (`step = w / (numControlPoints - 1)`), positioned at `h/2` vertically, with initial colors from `initControlColors` [S1, unofficial].
4. **Draw Histogram:** Calculate x-step as `(w - (border.left + border.right)) / bins` and y-step as `(h - border.top) / max(histLog)` [S1, unofficial]. Add visual anchors at `border.left + i * xStep` and `h - histLog[i] * yStep` [S1, unofficial].
5. **Draw Transfer Function Controls:** Sort control points by x-coordinate [S1, unofficial]. Create a path with anchors starting at `controlPoints[0].pt.translation.x` at the bottom (`div.offsetHeight`), including all control points, and ending at `controlPoints[last].pt.translation.x` at the bottom [S1, unofficial]. Generate a linear gradient: for each control point `i`, calculate normalized x-position `(pt.translation.x - controlPoints[0].pt.translation.x) / polyWidth` [S1, unofficial]. Create a gradient stop with this position, the point's fill color, and opacity 0.75 [S1, unofficial].
6. **Handle User Interactions:** Double-click adds a new control point at the click location with the interpolated color from existing points [S1, unofficial]. Dragging moves the point (clamped to div bounds) [S1, unofficial]. Right-click opens a color picker [S1, unofficial]. Delete key + click removes the point [S1, unofficial].
7. **Add Opacity Control Point on Click:** Get mouse position `(mousePosX, mousePosY)` in SVG coordinates [S2, unofficial]. Invert scales: `newDataValue = xScale.invert(mousePosX)`, `newOpacity = yScale.invert(mousePosY) / opacityFactor` [S2, unofficial]. Find insertion index: `idx = opaCtrlPoint.findIndex(d => d[0] > newDataValue)` [S2, unofficial]. If `idx == -1`, set `idx = len(opaCtrlPoint)` to append correctly [S2, unofficial]. Insert: `opaCtrlPoint.splice(idx, 0, [newDataValue, newOpacity])` [S2, unofficial]. Call `updateTFInterface()` [S2, unofficial].
8. **Add Color Control Point on Click:** Get `mousePosX` [S2, unofficial]. Invert: `newDataValue = xScale.invert(mousePosX)` [S2, unofficial]. Find insertion index: `idx = colorCtrlPoint.findIndex(d => d[0] > newDataValue)` [S2, unofficial]. If `idx == -1`, set `idx = len(colorCtrlPoint)` [S2, unofficial]. Get neighbors: `prev = colorCtrlPoint[idx-1]`, `next = colorCtrlPoint[idx]` [S2, unofficial]. Compute interpolation factor: `a = (newDataValue - prev[0]) / (next[0] - prev[0])` [S2, unofficial]. Guard against division by zero: if `next[0] == prev[0]`, set `a = 0.0` [S2, unofficial]. Interpolate RGB: `newColorCtrlPoint = [newDataValue, (1-a)*prev[1] + a*next[1], (1-a)*prev[2] + a*next[2], (1-a)*prev[3] + a*next[3]]` [S2, unofficial]. Insert: `colorCtrlPoint.splice(idx, 0, newColorCtrlPoint)` [S2, unofficial]. Call `updateTFInterface()` [S2, unofficial].
9. **Generate and Upload Texture:** Iterate `i` from 0.5 to 180 with step `div.offsetWidth / 180` [S1, unofficial]. For each `i`, get alpha via `getAlpha(i * step, controlPoints, div.offsetHeight)` and color via `getColor(i * step, controlPoints)` [S1, unofficial]. Concatenate RGB and Alpha into a `Uint8Array` (scaled by 255) [S1, unofficial]. Send the transfer function texture to the shader using `gl.texSubImage2D` on `gl.TEXTURE1` with dimensions 180×1, format `RGBA`, type `UNSIGNED_BYTE` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class VTKjsTransferFunctionInterface:
    def __init__(self, parent_element_id, vis_width, vis_height, opacity_view_percentage, 
                 update_render_func, get_volume_actor_property_func, min_max, 
                 init_opa_ctrl_point=None, init_num_color_ctrl_point=5, init_color_ctrl_point=None):
        self.parent_element_id = parent_element_id
        self.vis_width = vis_width
        self.vis_height = vis_height
        self.opacity_view_percentage = opacity_view_percentage
        self.update_render_func = update_render_func
        self.get_volume_actor_property_func = get_volume_actor_property_func
        self.min_max = min_max
        self.bins = 200
        self.opacity_factor = 1.0
        
        # Initialize Opacity Control Points
        if init_opa_ctrl_point is not None:
            self.opa_ctrl_point = sorted(init_opa_ctrl_point, key=lambda x: x[0])
        else:
            self.opa_ctrl_point = [[min_max[0], 0.0], [min_max[1], 1.0]]
            
        # Initialize Color Control Points
        self.color_ctrl_point = []
        if init_num_color_ctrl_point == -1:
            # Treated as a d3 color map function [S2, unofficial]
            num_pts = 5  # Default fallback for demonstration [G]
            step = 1.0 / (num_pts - 1)
            for i in range(num_pts):
                val = i * step
                color_str = init_color_ctrl_point(val)
                r, g, b = [float(c.strip()) for c in color_str.strip("()").split(",")]
                data_val = val * (self.min_max[1] - self.min_max[0]) + self.min_max[0]
                self.color_ctrl_point.append([data_val, r/255.0, g/255.0, b/255.0])
        else:
            step = 1.0 / (init_num_color_ctrl_point - 1)
            color_map_value = 0.0
            for _ in range(init_num_color_ctrl_point):
                color_str = init_color_ctrl_point(color_map_value)
                r, g, b = [float(c.strip()) for c in color_str.strip("()").split(",")]
                data_val = color_map_value * (self.min_max[1] - self.min_max[0]) + self.min_max[0]
                self.color_ctrl_point.append([data_val, r/255.0, g/255.0, b/255.0])
                color_map_value += step
            self.color_ctrl_point.sort(key=lambda x: x[0])

        self.init_vis()

    def init_vis(self):
        # 1. Compute Histogram [S1, unofficial]
        hist = self.compute_histogram(self.volume_data, self.bins)
        hist_log = [math.log(x + 1) for x in hist]
        
        # 2. Draw Histogram Bars [S1, unofficial]
        border = {'left': 50, 'right': 20, 'top': 20}
        w, h = self.vis_width, self.vis_height
        x_step = (w - (border['left'] + border['right'])) / self.bins
        y_step = (h - border['top']) / max(hist_log) if max(hist_log) > 0 else 1
        # Anchors added via Two.js or SVG paths at border.left + i * x_step, h - hist_log[i] * y_step
        
        # 3. Draw TF Controls [S1, unofficial]
        # Setup d3 scales
        # x_scale = d3.scaleLinear().domain(self.min_max).range([0, self.vis_width])
        # y_scale = d3.scaleLinear().domain([1, 0]).range([0, self.vis_height * self.opacity_view_percentage])
        
        # Draw Opacity Area and Circles using d3.area and d3.line generators
        # Draw Color Area and Circles centered vertically in color area
        
        # Bind Events
        self.bind_events()

    def bind_events(self):
        # Mouse down/move/up for dragging
        # Click for adding points
        # Double click for adding points
        # Right click for color picker
        # Keydown for delete
        
        # Example: Add Opacity Point on Click [S2, unofficial]
        def on_click(event):
            mouse_pos = d3_mouse(this.svg.node())
            new_data_val = x_scale.invert(mouse_pos[0])
            new_opacity = y_scale.invert(mouse_pos[1]) / self.opacity_factor
            
            # Find insertion index [S2, unofficial]
            idx = -1
            for i, pt in enumerate(self.opa_ctrl_point):
                if pt[0] > new_data_val:
                    idx = i
                    break
            
            # Pitfall fix: findIndex returns -1 if not found, splice(-1) removes last element [S2, unofficial]
            if idx == -1:
                idx = len(self.opa_ctrl_point)
            
            self.opa_ctrl_point.insert(idx, [new_data_val, new_opacity])
            self.update_tf_interface()
        
        self.svg.on("click", on_click)

    def update_tf_interface(self):
        # Redraw SVG elements based on current control points
        # Update gradient stops and paths
        self.upload_texture()
        self.update_render_func()

    def upload_texture(self):
        # Generate 1D Texture [S1, unofficial]
        texture_data = bytearray(180 * 4)
        step = self.vis_width / 180.0
        
        for i in range(1, 181):
            x_pos = i * step
            alpha = self.get_alpha(x_pos, self.opa_ctrl_point, self.vis_height)
            color = self.get_color(x_pos, self.color_ctrl_point)
            
            idx = (i - 1) * 4
            texture_data[idx] = int(max(0, min(255, color[0] * 255)))
            texture_data[idx+1] = int(max(0, min(255, color[1] * 255)))
            texture_data[idx+2] = int(max(0, min(255, color[2] * 255)))
            texture_data[idx+3] = int(max(0, min(255, alpha * 255)))
            
        # Upload to GPU [S1, unofficial]
        # gl.texSubImage2D(gl.TEXTURE1, 0, 0, 0, 180, 1, gl.RGBA, gl.UNSIGNED_BYTE, texture_data)

    def get_alpha(self, x, ctrl_points, height):
        if not ctrl_points: return 0.0
        if x <= ctrl_points[0][0]: return ctrl_points[0][1]
        if x >= ctrl_points[-1][0]: return ctrl_points[-1][1]
        
        for i in range(len(ctrl_points) - 1):
            if ctrl_points[i][0] <= x <= ctrl_points[i+1][0]:
                denom = ctrl_points[i+1][0] - ctrl_points[i][0]
                t = 0.0 if denom == 0 else (x - ctrl_points[i][0]) / denom
                return ctrl_points[i][1] + t * (ctrl_points[i+1][1] - ctrl_points[i][1])
        return 0.0

    def get_color(self, x, ctrl_points):
        if not ctrl_points: return [0.0, 0.0, 0.0]
        if x <= ctrl_points[0][0]: return ctrl_points[0][1:]
        if x >= ctrl_points[-1][0]: return ctrl_points[-1][1:]
        
        for i in range(len(ctrl_points) - 1):
            if ctrl_points[i][0] <= x <= ctrl_points[i+1][0]:
                denom = ctrl_points[i+1][0] - ctrl_points[i][0]
                t = 0.0 if denom == 0 else (x - ctrl_points[i][0]) / denom
                r = ctrl_points[i][1] + t * (ctrl_points[i+1][1] - ctrl_points[i][1])
                g = ctrl_points[i][2] + t * (ctrl_points[i+1][2] - ctrl_points[i][2])
                b = ctrl_points[i][3] + t * (ctrl_points[i+1][3] - ctrl_points[i][3])
                return [r, g, b]
        return [0.0, 0.0, 0.0]
```

**Pitfalls and Edge Cases:**
* Division by zero when interpolating color control points if `prev[0]` equals `next[0]`. The original code calculates `a = (newDataValue - prev[0]) / (next[0] - prev[0])` without a zero-check, producing `NaN` or `Infinity` if adjacent control points share the same scalar value [S2, unofficial].
* `findIndex` returns `-1` when `newDataValue` is greater than all existing control points. Using `splice(idx, 0, ...)` with `idx = -1` removes the last element instead of appending, corrupting the control point array [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Provides immediate visual feedback via histogram overlay [S1, unofficial]. Integrates directly with VTK.js rendering pipeline [S2, unofficial]. Supports both opacity and color editing [S1, unofficial][S2, unofficial].
* **Limitations:** Relies on JavaScript/DOM performance for UI responsiveness [G]. Fixed texture resolution (180) may limit precision for very fine TF details [S1, unofficial]. Requires manual handling of edge cases like division by zero in interpolation [S2, unofficial].
* **When to use:** When using VTK.js for volume rendering and a built-in, interactive TF editor is required without external heavy libraries [S2, unofficial].
* **When not to use:** Not given in the sources.

## Background
The VTK.js Transfer Function Interface originated as part of the VTK.js ecosystem, a JavaScript port of the Visualization Toolkit (VTK) [S1, unofficial][S2, unofficial]. It was developed to provide web-based volume rendering capabilities with interactive classification tools [S2, unofficial]. The specific implementation is found in community repositories such as `caseywang777/VTKjsVolumeRendering` and `johanna-b/VisWeb` [S1, unofficial][S2, unofficial]. It leverages D3.js for the visual interface and Two.js for vector graphics rendering within the SVG context [S1, unofficial][S2, unofficial].

## Sources
[S1] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
[S2] caseywang777/VTKjsVolumeRendering, https://github.com/caseywang777/VTKjsVolumeRendering, fetched 2026-10-27 (unofficial)
