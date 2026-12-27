# Interactive UI for Volume Rendering

Also called: Dear ImGui UI for Volume Rendering, Interactive IV Decomposition Interface, Interactive Panes and Gizmos, Interactive UI, Peeling IVs interface, Smooth viewpoint transition

## Overview
Interactive UI for Volume Rendering provides a structured graphical interface that maps user inputs to semantic parameters for volume decomposition, selection, and viewpoint optimization [G]. It solves the problem of navigating complex, multi-layered volumetric data by allowing users to iteratively "peel" away outer isosurfaces (IVs) to reveal internal structures while simultaneously optimizing the camera viewpoint for maximum information gain [S2, book]. It differs from [Clipping](1444-clipping.md) and [Cropping](1648-cropping.md) by operating on logical volume components (IVs) rather than geometric bounds, and from [Focus+Context Visualization via Deformation](3001-focus-context-visualization-via-deformation.md) by using explicit geometric proxies or transparency modulation rather than spatial warping [G].

## How it works
The method typically employs a multi-pane layout to decouple data selection, visual preview, and viewpoint analysis [S2, book]. The core workflow involves selecting an IV, previewing its removal, confirming the removal, and smoothly transitioning the camera to a new optimal viewpoint [S2, book].

### Inputs and Outputs
*   **Inputs**: User mouse clicks/selections, current volume dataset (represented as a set of IVs), current viewpoint (position and orientation), and transfer function parameters [S1][S2, book][S3, unofficial].
*   **Outputs**: Updated volume rendering (with selected IV removed or transparent), updated viewpoint, and updated UI state (graph highlighting, entropy distribution) [S2, book].

### Data Structures
1.  **Level-Set Graph**: A directed acyclic graph representing IV inclusion relationships. Nodes are IVs; edges represent containment. Each node has a unique ID and a color identifier [S2, book].
2.  **IV State**: For each IV, a boolean flag `is_active` (visible) or `is_peeled` (removed). If `is_peeled`, a silhouette representation is retained [S2, book].
3.  **Viewpoint Entropy Map**: A color-coded distribution on the viewing sphere representing the entropy of information gain for remaining IV combinations [S2, book].
4.  **Camera State**: Represented by a quaternion $q$ for orientation and a vector $p$ for position [S2, book].

### Steps
1.  **Initialize Interface**: Create three windows: Left Window displays the level-set graph and highlights links corresponding to active IVs. Middle Window renders the volume with active IVs, supporting a "peeling" view where outer IVs are rendered transparently. Right Window displays the viewpoint entropy distribution [S2, book].
2.  **Select IV**: User clicks an IV in the Left Window or Middle Window. The interface changes the status of the selected IV by rendering it transparently in the Middle Window and emphasizing the corresponding link in the Left Window [S2, book]. This allows the user to look at the structure of the interior IVs through the outer transparent one [S2, book].
3.  **Confirm Removal**: Upon user confirmation, the interface removes the selected IV and leaves its silhouettes in its place in the Middle Window, while graying out the corresponding link in the Left Window [S2, book]. The interface recalculates the viewpoint entropy distribution for the updated combinations of remaining IVs [S2, book].
4.  **Smooth Viewpoint Transition**: The interface moves the viewpoint smoothly from the previous best viewpoint to the next optimal position using spherical linear interpolation based on quaternion representations [S2, book]. The interpolation follows:
    $$ q(t) = \frac{\sin((1-t)\Omega)}{\sin(\Omega)} q_{old} + \frac{\sin(t\Omega)}{\sin(\Omega)} q_{new} $$
    where $\Omega = \arccos(q_{old} \cdot q_{new})$ and $t \in [0, 1]$ is the animation time [S2, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class InteractiveVolumeUI:
    def __init__(self, volume_data, iv_graph):
        self.ivs = volume_data.isosurfaces
        self.graph = iv_graph
        self.active_ivs = set(self.ivs)
        self.camera_quat = [1.0, 0.0, 0.0, 0.0]  # Identity quaternion [G]
        self.target_quat = self._compute_optimal_viewpoint(self.active_ivs)
        self.preview_iv = None

    def on_iv_select(self, iv_id):
        self.preview_iv = iv_id
        # Highlight corresponding link in Left Window [S2, book]
        # Render Middle Window with transparency override for selected IV [S2, book]

    def on_iv_confirm(self, iv_id):
        if iv_id in self.active_ivs:
            self.active_ivs.remove(iv_id)
            self.ivs[iv_id].status = "peeled"
            self.ivs[iv_id].render_mode = "silhouette"
            # Gray out corresponding link in Left Window [S2, book]
            self.preview_iv = None
            self.entropy_map = self._compute_entropy(self.active_ivs)
            self.target_quat = self._compute_optimal_viewpoint(self.active_ivs)
            # Update Right Window with new entropy distribution [S2, book]

    def update_rendering(self, dt):
        # Smoothly interpolate camera orientation using SLERP [S2, book]
        if self._quat_dist(self.camera_quat, self.target_quat) > 1e-6:
            self.camera_quat = self._slerp(self.camera_quat, self.target_quat, dt)
        # Render Middle Window: active IVs opaque, peeled IVs as silhouettes, preview IV transparent [S2, book]
        # Render Left Window: level-set graph with active links highlighted [S2, book]
        # Render Right Window: viewpoint entropy distribution [S2, book]

    def _slerp(self, q1, q2, t):
        dot = sum(a * b for a, b in zip(q1, q2))
        if dot < 0.0:
            q2 = [-x for x in q2]
            dot = -dot
        if dot > 0.9995:
            return self._normalize([q1[i] + t * (q2[i] - q1[i]) for i in range(4)])
        theta = math.acos(dot)
        sin_theta = math.sin(theta)
        s1 = math.sin((1.0 - t) * theta) / sin_theta
        s2 = math.sin(t * theta) / sin_theta
        return [s1 * q1[i] + s2 * q2[i] for i in range(4)]

    def _normalize(self, q):
        mag = math.sqrt(sum(x * x for x in q))
        return [x / mag for x in q]

    def _compute_optimal_viewpoint(self, active_ivs):
        # Sources do not specify the exact optimization algorithm for the viewpoint [S2, book]
        return self._normalize([1.0, 0.0, 0.0, 0.0])

    def _compute_entropy(self, active_ivs):
        # Sources do not specify the exact entropy aggregation algorithm [S2, book]
        return {}

    def _quat_dist(self, q1, q2):
        return 1.0 - abs(sum(a * b for a, b in zip(q1, q2)))
```

### Parameters
*   **Transparency Factor**: Not given in the sources.
*   **Interpolation Speed**: Not given in the sources.
*   **Entropy Metric**: Calculated as the sum of the viewpoint entropies assigned to the remaining combinations of IVs [S2, book].

### Edge Cases and Pitfalls
*   **Degenerate IVs**: If an IV has no interior (e.g., a single point or empty set), silhouette rendering may fail or produce artifacts [G].
*   **Viewpoint Singularity**: If the optimal viewpoint is identical to the current one, SLERP may encounter division by zero in $\Omega$. Guard against this by checking if $q_{old} \approx q_{new}$ [G].
*   **Graph Consistency**: Removing an IV must correctly update the level-set graph to maintain inclusion relationships for remaining IVs [G].

## Subtopics

### [Interactive Editing with Proxy Plane Manipulation](19238-interactive-editing-with-proxy-plane-manipulation.md)
This method maps 2D user input to 3D space for interactive editing using a proxy plane. It addresses the lack of a fixed projection plane in volumetric displays and the need for explicit geometric input in 3D Gaussian splatting. It differs from [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md) by relying on an explicit geometric proxy rather than implicit field interpolation, and from [Omniview View Volume Control](22730-omniview-view-volume-control.md) by targeting direct editing operations instead of view volume navigation [G].

### [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md)
This method maintains a visible focus marker in 3D volume rendering and linked 2D slices, using fractional coordinates for interpolation and smooth animation between target positions. It decouples the logical position (fractional) from the display coordinate (world mm), ensuring alignment during orbit, zoom, resize, and PNG export.

### [Omniview View Volume Control](22730-omniview-view-volume-control.md)
Omniview View Volume Control is a user interface technique for a true 3-D display device that allows users to control the position and size (radius) of the 3D view volume using a mouse tracking window and a joystick. It provides a direct manipulation alternative to the indirect WIMP (Windows, Icons, Menus, Pointer) interface, enabling rapid large-scale movements to a desired display area. While the WIMP interface offers finer control, it requires the user to be 3–4 feet from the display, whereas the direct manipulation methods allow for more immersive interaction.

#### VTK.js Volume Rendering
A method for interactive 3D visualization using the VTK.js library, supporting camera rotation, zooming, and spatial exploration of the volume representation [S3, unofficial]. It renders the 3D volume using VTK.js to allow interactive camera rotation, zooming, and spatial exploration [S3, unofficial]. The surface and volume appearance depends on the configuration of the transfer function and image density [S3, unofficial].

#### Dual-View Rendering and Hover Decode
This variant uses two side-by-side panes: a Summary view and a Canonical (UVW-as-color) view [S4, unofficial]. The left pane shader computes atlas UVs from instance UVW using `voxelToAtlasUV`, samples a `summaryAtlas` DataTexture, maps the R channel to a class ID via a LUT, and modulates brightness by the G channel [S4, unofficial]. The right pane shader outputs UVW divided by 255.0 as RGBA [S4, unofficial]. Hover decoding involves rendering the right pane to an offscreen WebGLRenderTarget (RGBA8, nearest-filter) with a null background and hidden grid [S4, unofficial]. On mousemove, a single pixel is read back using `readRenderTargetPixels` [S4, unofficial]. A JS Map with key `u | (v << 8) | (w << 16)` retrieves the 4-byte summary entry [S4, unofficial]. A pitfall is that `readRenderTargetPixels` is a synchronous GPU stall; for continuous tracking, async readback via PIXEL_PACK_BUFFER is required [S4, unofficial].

## Operating characteristics
*   **Time Complexity**: Viewpoint recalculation and entropy map update depend on the number of remaining IVs and the complexity of the entropy metric [S2, book]. SLERP is $O(1)$ [G].
*   **Memory Complexity**: Requires storing the level-set graph, IV data, and entropy map [S2, book].
*   **Strengths**: Provides intuitive, iterative exploration of complex layered structures. Smooth viewpoint transitions reduce cognitive load [S2, book].
*   **Limitations**: Requires pre-computation of IVs and entropy. Performance may degrade with a very large number of IVs or high-resolution entropy maps [G].
*   **When to Use**: When exploring multi-layered volumetric data where the internal structure is obscured by outer layers [S2, book].
*   **When Not to Use**: When real-time, unstructured exploration without pre-defined IVs is required [G].

## Background
The method originated in the context of interactive volume decomposition and viewpoint optimization [S2, book]. Key contributions include the use of Dear ImGui for creating interactive panes and gizmos in NeRFshop [S1], and the development of an interactive IV decomposition interface that uses level-set graphs and viewpoint entropy for peeling IVs [S2, book]. The approach has been adapted for web-based volume rendering using VTK.js [S3, unofficial] and for dual-view hover decoding in WebGL [S4, unofficial].

## Sources
[S1] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
[S2] Previewing Volume Decomposition Through Optimal Viewpoints, https://doi.org/10.4230/dfu.vol2.sciviz.2011.346, fetched 2026-10-26 (book)
[S3] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S4] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
