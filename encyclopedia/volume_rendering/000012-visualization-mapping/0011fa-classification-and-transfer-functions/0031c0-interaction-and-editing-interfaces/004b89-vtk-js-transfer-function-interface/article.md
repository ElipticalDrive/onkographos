# VTK.js Transfer Function Interface

Also called: Interactive Transfer Function Editing via Histogram Overlay, control point TF editing, histogram-based TF editor

## Overview
The VTK.js Transfer Function Interface is a JavaScript-based user interface technique for defining and editing volume rendering transfer functions by manipulating control points on a histogram overlay [S1, unofficial]. It solves the problem of interactive classification in web-based volume rendering by allowing users to adjust opacity and color mappings via a graphical interface, which are then interpolated into a 1D texture sent to the GPU [S1, unofficial]. It builds on [Classification and transfer functions](38-classification-and-transfer-functions.md) and provides an interactive editing interface as described in [Interaction and Editing Interfaces](6592-interaction-and-editing-interfaces.md) [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Scalar volume data for histogram generation [S1, unofficial].
    *   Data range `[min, max]` (e.g., `[-400.23, 200.12]`) [S2, unofficial].
    *   HTML container ID (e.g., `'#TFInterface'`) [S2, unofficial].
    *   Initial opacity control points `[[dataValue, opacity], ...]` [S2, unofficial].
    *   Initial color control points `[[dataValue, R, G, B], ...]` or a d3 color interpolation function [S2, unofficial].
    *   Callback functions for re-rendering the VTK.js volume and accessing the volume actor property [S2, unofficial].
*   **Outputs:**
    *   A 1D RGBA texture (180x1 pixels) uploaded to `gl.TEXTURE1` [S1, unofficial].
    *   Updated VTK.js `vtkVolume` actor properties [S2, unofficial].

**Data Structures:**
*   **Opacity Control Point Array:** `[[scalarValue, opacity], ...]`. Scalar values are floats in `[minMax[0], minMax[1]]`, sorted ascending. Opacity values are floats in `[0, 1]` [S2, unofficial].
*   **Color Control Point Array:** `[[scalarValue, R, G, B], ...]`. Scalar values are sorted ascending. RGB values are floats in `[0, 1]` [S2, unofficial].
*   **Histogram:** An array of bin counts. For display, it is transformed to log-scale: `histLog[i] = log(hist[i] + 1)` [S1, unofficial].

**Parameters:**
*   `bins`: Number of histogram bins. Typically 200 [S1, unofficial].
*   `numControlPoints`: Default number of control points. Typically 5 [S1, unofficial].
*   `opacityViewPercentage`: Height ratio of the opacity view area relative to total height. Range `[0, 1]`. Typical value 0.8 [S2, unofficial].
*   `visWidth`, `visHeight`: Dimensions of the SVG interface in pixels [S2, unofficial].
*   `polyWidth`: Width of the control point area, calculated as `controlPoints[last].x - controlPoints[0].x` [S1, unofficial].

**Steps:**

1.  **Initialize Histogram:**
    *   Bin the volume data into `bins` (typically 200) [S1, unofficial].
    *   Determine levels based on data type: 256 for 8-bit, 65536 for 16-bit, 1 for float [S1, unofficial].
    *   Compute log-scale histogram for display: `histLog = hist.map(x => Math.log(x + 1))` [S1, unofficial].

2.  **Initialize Color Control Points:**
    *   If `_initNumColorCtrlPoint` is -1, treat `_initColorCtrlPoint` as a d3 color map function [S2, unofficial].
    *   Calculate `step = 1 / (_initNumColorCtrlPoint - 1)` [S2, unofficial].
    *   Initialize `colorMapValue = 0` [S2, unofficial].
    *   Loop `i` from 0 to `_initNumColorCtrlPoint - 1`:
        *   Get color string from `_initColorCtrlPoint(colorMapValue)` (e.g., `'(r, g, b)'`) [S2, unofficial].
        *   Parse RGB components and normalize to `[0, 1]` by dividing by 255.0 [S2, unofficial].
        *   Map `colorMapValue` to data range: `dataValue = colorMapValue * (max - min) + min` [S2, unofficial].
        *   Push `[dataValue, r, g, b]` to `colorCtrlPoint` [S2, unofficial].
        *   Increment `colorMapValue += step` [S2, unofficial].

3.  **Initialize Opacity Control Points:**
    *   If `_initOpaCtrolPoint` is null, default to `[[min, 0], [max, 1]]` [S2, unofficial].
    *   Otherwise, use the provided array, ensuring it is sorted by `dataValue` [S2, unofficial].

4.  **Render Histogram and Transfer Function:**
    *   Create visual histogram curve using `Two.js` anchors [S1, unofficial].
    *   Calculate x-step: `(width - (border.left + border.right)) / bins` [S1, unofficial].
    *   Calculate y-step: `(height - border.top) / max(histLog)` [S1, unofficial].
    *   Compute anchor positions for the histogram curve using linear scaling of bin indices to x-coordinates and log-histogram values to y-coordinates [S1, unofficial].
    *   Draw transfer function polygon:
        *   Sort control points by x-coordinate [S1, unofficial].
        *   Create a path starting at `controlPoints[0].x` at the bottom, including all control points, ending at `controlPoints[last].x` at the bottom [S1, unofficial].
        *   Generate linear gradient: For each control point `i`, calculate normalized position `pos = (pt.x - controlPoints[0].x) / polyWidth` [S1, unofficial]. Create a `Two.Stop` at `pos` with the point's fill color and opacity 0.75 [S1, unofficial].

5.  **Handle User Interaction (Add/Move/Delete):**
    *   **Add Opacity Control Point (Click):**
        *   Get mouse position `(mousePosX, mousePosY)` in SVG coordinates [S2, unofficial].
        *   Invert scales: `newDataValue = xScale.invert(mousePosX)`, `newOpacity = yScale.invert(mousePosY) / opacityFactor` [S2, unofficial].
        *   Find insertion index: `idx = opaCtrlPoint.findIndex(d => d[0] > newDataValue)` [S2, unofficial].
        *   Insert: `opaCtrlPoint.splice(idx, 0, [newDataValue, newOpacity])` [S2, unofficial].
        *   Call `updateTFInterface()` [S2, unofficial].
    *   **Add Color Control Point (Click):**
        *   Get `mousePosX` [S2, unofficial].
        *   Invert: `newDataValue = xScale.invert(mousePosX)` [S2, unofficial].
        *   Find insertion index: `idx = colorCtrlPoint.findIndex(d => d[0] > newDataValue)` [S2, unofficial].
        *   Get neighbors: `prev = colorCtrlPoint[idx-1]`, `next = colorCtrlPoint[idx]` [S2, unofficial].
        *   Compute interpolation factor: `a = (newDataValue - prev[0]) / (next[0] - prev[0])` [S2, unofficial].
        *   Interpolate RGB: `newColorCtrlPoint = [newDataValue, (1-a)*prev[1] + a*next[1], (1-a)*prev[2] + a*next[2], (1-a)*prev[3] + a*next[3]]` [S2, unofficial].
        *   Insert: `colorCtrlPoint.splice(idx, 0, newColorCtrlPoint)` [S2, unofficial].
        *   Call `updateTFInterface()` [S2, unofficial].
    *   **Drag Control Point:**
        *   Update `dataValue` and/or `opacity` based on mouse position, clamped to bounds [S2, unofficial].
        *   Prevent crossing adjacent points by clamping `mousePosX` to `prevPointX + 0.0001` or `nextPointX - 0.0001` if not at endpoints [S2, unofficial].
    *   **Delete Control Point:**
        *   Double-click adds a new point with interpolated color [S1, unofficial].
        *   Right-click opens color picker [S1, unofficial].
        *   Delete key + click removes the point [S1, unofficial].

6.  **Generate and Upload Texture:**
    *   Iterate `i` from 0.5 to 180 with step `div.offsetWidth / 180` [S1, unofficial].
    *   For each `i`, get alpha via `getAlpha(i * step, controlPoints, div.offsetHeight)` and color via `getColor(i * step, controlPoints)` [S1, unofficial].
    *   Concatenate RGB and Alpha into a `Uint8Array` (scaled by 255) [S1, unofficial].
    *   Send texture to shader using `gl.texSubImage2D` on `gl.TEXTURE1` with dimensions 180x1, format `RGBA`, type `UNSIGNED_BYTE` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import re

def map_linear(value, in_min, in_max, out_min, out_max):
    return out_min + (out_max - out_min) * ((value - in_min) / (in_max - in_min))

class VTKjsTransferFunctionInterface:
    def __init__(self, parent_element_id, vis_width, vis_height, opacity_view_percentage, update_render_func, get_volume_actor_property_func, min_max, init_opa_ctrl_point, init_num_color_ctrl_point, init_color_ctrl_point):
        self.parentElementID = parent_element_id
        self.tfSvgWidth = vis_width
        self.tfSvgHeight = vis_height
        self.opacityViewPercentage = opacity_view_percentage
        self.updateRenderFunc = update_render_func
        self.getVolumeActorPropertyFunc = get_volume_actor_property_func
        self.minMax = min_max
        self.min = min_max[0]
        self.max = min_max[1]
        self.container_width = vis_width
        
        if init_opa_ctrl_point is None:
            self.opaCtrlPoint = [[self.min, 0], [self.max, 1]]
        else:
            self.opaCtrlPoint = init_opa_ctrl_point
            
        self.colorCtrlPoint = []
        if init_num_color_ctrl_point == -1:
            num_points = 5 # [G] Default assumed when using d3 color map function
        else:
            num_points = init_num_color_ctrl_point
            
        step = 1.0 / (num_points - 1)
        color_map_value = 0.0
        for i in range(num_points):
            color_str = init_color_ctrl_point(color_map_value)
            r, g, b = self._parse_rgb_string(color_str)
            r /= 255.0
            g /= 255.0
            b /= 255.0
            data_value = color_map_value * (self.max - self.min) + self.min
            self.colorCtrlPoint.append([data_value, r, g, b])
            color_map_value += step
            
        self.opacityFactor = 1.0
        self.initVis()

    def _parse_rgb_string(self, s):
        nums = re.findall(r'\d+', s)
        return [int(x) for x in nums[:3]]

    def initVis(self):
        tf_margin = {'top': 20, 'right': 20, 'bottom': 25, 'left': 50}
        tf_width = self.tfSvgWidth - tf_margin['left'] - tf_margin['right']
        tf_height = self.tfSvgHeight * self.opacityViewPercentage - tf_margin['top'] - tf_margin['bottom']
        
        self.xScale = lambda v: map_linear(v, self.min, self.max, 0, tf_width)
        self.yScale = lambda v: map_linear(v, 1, 0, 0, tf_height)
        self.xScaleInvert = lambda v: map_linear(v, 0, tf_width, self.min, self.max)
        self.yScaleInvert = lambda v: map_linear(v, 0, tf_height, 1, 0)
        
        hist = self._bin_volume_data(200)
        hist_log = [math.log(x + 1) for x in hist]
        
        self._render_histogram(hist_log, tf_width, tf_height, tf_margin)
        self._render_tf_polygon()
        self._setup_interactions()

    def _bin_volume_data(self, bins):
        # The sources do not specify the exact binning algorithm.
        return [0] * bins

    def _render_histogram(self, hist_log, width, height, margin):
        x_step = (width - (margin['left'] + margin['right'])) / len(hist_log)
        max_hist = max(hist_log) if hist_log else 1
        y_step = (height - margin['top']) / max_hist
        
        for i, h in enumerate(hist_log):
            x = margin['left'] + i * x_step
            y = height - h * y_step
            # The sources do not specify the exact Two.js or SVG anchor creation syntax.
            pass

    def _render_tf_polygon(self):
        sorted_opa = sorted(self.opaCtrlPoint, key=lambda p: p[0])
        poly_width = sorted_opa[-1][0] - sorted_opa[0][0]
        
        for p in sorted_opa:
            norm_x = (p[0] - sorted_opa[0][0]) / poly_width
            # The sources do not specify the exact Two.Stop creation syntax.
            pass

    def _setup_interactions(self):
        # The sources do not specify the exact event binding syntax.
        pass

    def add_opacity_point(self, event):
        mouse_pos_x, mouse_pos_y = self._get_svg_mouse_position(event)
        new_data_value = self.xScaleInvert(mouse_pos_x)
        new_opacity = self.yScaleInvert(mouse_pos_y) / self.opacityFactor
        
        idx = -1
        for i, p in enumerate(self.opaCtrlPoint):
            if p[0] > new_data_value:
                idx = i
                break
        if idx == -1:
            idx = len(self.opaCtrlPoint)
            
        self.opaCtrlPoint.insert(idx, [new_data_value, new_opacity])
        self.update_tf_interface()

    def add_color_point(self, event):
        mouse_pos_x = self._get_svg_mouse_position_x(event)
        new_data_value = self.xScaleInvert(mouse_pos_x)
        
        idx = -1
        for i, p in enumerate(self.colorCtrlPoint):
            if p[0] > new_data_value:
                idx = i
                break
        if idx == -1:
            idx = len(self.colorCtrlPoint)
            
        if idx == 0:
            prev = self.colorCtrlPoint[0]
            next_p = self.colorCtrlPoint[1] if len(self.colorCtrlPoint) > 1 else prev
        elif idx == len(self.colorCtrlPoint):
            prev = self.colorCtrlPoint[-2]
            next_p = self.colorCtrlPoint[-1]
        else:
            prev = self.colorCtrlPoint[idx-1]
            next_p = self.colorCtrlPoint[idx]
            
        denom = next_p[0] - prev[0]
        if denom == 0:
            a = 0.5 # [G] Guard against division by zero
        else:
            a = (new_data_value - prev[0]) / denom
            
        new_r = (1 - a) * prev[1] + a * next_p[1]
        new_g = (1 - a) * prev[2] + a * next_p[2]
        new_b = (1 - a) * prev[3] + a * next_p[3]
        
        self.colorCtrlPoint.insert(idx, [new_data_value, new_r, new_g, new_b])
        self.update_tf_interface()

    def update_tf_interface(self):
        self._render_tf_polygon()
        self.upload_texture()
        self.updateRenderFunc()

    def upload_texture(self):
        texture_data = bytearray(180 * 4)
        step = self.container_width / 180
        for i in range(180):
            val = (i + 0.5) * step
            alpha = self._get_alpha(val, self.opaCtrlPoint)
            color = self._get_color(val, self.colorCtrlPoint)
            idx = i * 4
            texture_data[idx] = int(color[0] * 255)
            texture_data[idx+1] = int(color[1] * 255)
            texture_data[idx+2] = int(color[2] * 255)
            texture_data[idx+3] = int(alpha * 255)
            
        # The sources do not specify the exact WebGL context variable names.
        pass

    def _get_alpha(self, data_value, opa_ctrl_points):
        for i in range(len(opa_ctrl_points) - 1):
            p1 = opa_ctrl_points[i]
            p2 = opa_ctrl_points[i+1]
            if p1[0] <= data_value <= p2[0]:
                t = (data_value - p1[0]) / (p2[0] - p1[0])
                return p1[1] + t * (p2[1] - p1[1])
        return 0

    def _get_color(self, data_value, color_ctrl_points):
        for i in range(len(color_ctrl_points) - 1):
            p1 = color_ctrl_points[i]
            p2 = color_ctrl_points[i+1]
            if p1[0] <= data_value <= p2[0]:
                t = (data_value - p1[0]) / (p2[0] - p1[0])
                r = p1[1] + t * (p2[1] - p1[1])
                g = p1[2] + t * (p2[2] - p1[2])
                b = p1[3] + t * (p2[3] - p1[3])
                return [r, g, b]
        return [0, 0, 0]

    def _get_svg_mouse_position(self, event):
        return event.get('clientX', 0), event.get('clientY', 0)

    def _get_svg_mouse_position_x(self, event):
        return event.get('clientX', 0)
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** When interpolating color control points, if `prev[0]` equals `next[0]`, the interpolation factor `a` becomes undefined (NaN or Infinity) [S2, unofficial]. A guard is required [G].
*   **Insertion Index Error:** `findIndex` returns -1 if `newDataValue` is greater than all existing control points. Using `splice(-1, 0, ...)` removes the last element instead of appending, corrupting the array [S2, unofficial]. The index must be clamped to `len(array)` if -1 [G].
*   **Boundary Clamping:** Dragging control points must be clamped to the div bounds and prevented from crossing adjacent points to maintain sorted order [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.

## Background
The VTK.js Transfer Function Interface was developed as part of the VTK.js ecosystem for web-based visualization [S2, unofficial]. It builds on the principles of [Classification and transfer functions](38-classification-and-transfer-functions.md) and provides an interactive editing interface as described in [Interaction and Editing Interfaces](6592-interaction-and-editing-interfaces.md) [S2, unofficial]. The implementation uses D3.js for SVG manipulation and Two.js for rendering [S1, unofficial].

## Sources
[S1] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
[S2] caseywang777/VTKjsVolumeRendering, https://github.com/caseywang777/VTKjsVolumeRendering, fetched 2026-10-27 (unofficial)
