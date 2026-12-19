# Interactive UI for Volume Rendering

Also called: Dear ImGui UI for Volume Rendering, Interactive IV Decomposition Interface, Interactive Panes and Gizmos, Interactive UI, Peeling IVs interface, Smooth viewpoint transition

## Overview
Interactive UI for Volume Rendering provides a structured graphical interface to manipulate volume decomposition parameters, specifically focusing on the interactive peeling of Isosurface Volumes (IVs) and optimizing viewpoint selection [S2, book]. It solves the problem of navigating complex, multi-layered volumetric structures by decoupling the selection of volume components from the camera orientation [G]. It differs from general [Clipping](1444-clipping.md) or [Cropping](1648-cropping.md) by operating on semantic volume layers (IVs) rather than geometric bounds, and from [Focus+Context Visualization via Deformation](3001-focus-context-visualization-via-deformation.md) by using explicit layer removal and entropy-based viewpoint optimization rather than spatial distortion [G].

## How it works
The method implements a three-window interface layout to manage the state of volume decomposition and viewpoint entropy [S2, book].

**Inputs and Outputs:**
*   **Input:** User selection via pointing device in the interface windows; current volume dataset; current set of decomposed IVs [S2, book].
*   **Output:** Updated visual rendering with selected IVs transparent or removed; updated viewpoint camera position; updated graph state [S2, book].

**Data Structures:**
1.  **Left Window (Level-Set Graph):** Displays a graph of IV inclusion relationships. Each node corresponds to an IV and shares a color-coded link identifier with its 3D counterpart [S2, book].
2.  **Middle Window (Peeling View):** The 3D rendering context showing decomposed feature IVs. Each IV maintains a rendering state: `visible`, `transparent`, or `removed` (silhouette) [S2, book].
3.  **Right Window (Entropy Distribution):** A 2D projection of the upper viewing hemisphere storing a color-coded map of viewpoint entropy $E(v)$ for each direction $v$ [S2, book].

**Steps:**
1.  **Initialization:** Render the initial volume decomposition. Calculate the initial viewpoint entropy distribution for all combinations of IVs. Display the three windows [S2, book].
2.  **Selection Preview:** When the user selects an IV link in the left window: identify the corresponding IV in the middle window, change its rendering state to `transparent`, and emphasize its link in the left window [S2, book]. This allows inspection of interior structures through the transparent outer layer [S2, book].
3.  **Confirmation and Removal:** Upon user confirmation: remove the selected IV from the active set, leave a silhouette in the middle window, and gray out the corresponding link in the left window [S2, book].
4.  **Entropy Recalculation:** Recalculate the viewpoint entropy distribution for the updated combinations of remaining IVs. Update the right window's color-coded map [S2, book].
5.  **Smooth Viewpoint Transition:** Identify the new optimal viewpoint. Compute the path from the current camera orientation to the new optimal orientation. Use spherical linear interpolation (slerp) based on quaternion representations to move the viewpoint smoothly [S2, book].

**Formulas:**
*   Viewpoint Entropy: Not given in the sources. [G] The distribution is calculated as the sum of viewpoint entropies assigned to the remaining combinations of IVs [S2, book].
*   Slerp: $q(t) = \frac{\sin((1-t)\theta)}{\sin\theta}q_0 + \frac{\sin(t\theta)}{\sin\theta}q_1$, where $q_0, q_1$ are unit quaternions and $\theta = \arccos(q_0 \cdot q_1)$. [G]

**Parameters:**
*   **Transparency Level:** Not given in the sources. [G] Typically a low opacity (e.g., 0.1-0.3) for preview.
*   **Slerp Speed:** Not given in the sources. [G] Depends on user preference or fixed time step.

**Edge Cases:**
*   **Degenerate Input:** If all IVs are removed, the entropy calculation may be undefined. [G] Handle by disabling viewpoint optimization or resetting to a default view.
*   **Precision:** Quaternion slerp requires normalized quaternions. [G] Ensure quaternions are normalized before interpolation.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize_quaternion(q):
    """Normalize a quaternion to unit length."""
    length = math.sqrt(sum(c * c for c in q))
    if length == 0: return [1.0, 0.0, 0.0, 0.0]
    return [c / length for c in q]

def slerp(q0, q1, t):
    """Spherical linear interpolation between two quaternions."""
    q0 = normalize_quaternion(q0)
    q1 = normalize_quaternion(q1)
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = [-c for c in q1]
        dot = -dot
    if dot > 0.9995:
        return normalize_quaternion([q0[i] + t * (q1[i] - q0[i]) for i in range(4)])
    theta = math.acos(min(max(dot, -1.0), 1.0))
    sin_theta = math.sin(theta)
    s0 = math.sin((1.0 - t) * theta) / sin_theta
    s1 = math.sin(t * theta) / sin_theta
    return [s0 * q0[i] + s1 * q1[i] for i in range(4)]

def calculate_viewpoint_entropy(ivs):
    """Calculate entropy distribution for remaining IVs.
    Note: Exact entropy formula is not provided in the sources. [G]
    Placeholder logic: sum of weights for each sampled direction."""
    directions = 36  # Example grid resolution
    entropy_map = [0.0] * directions
    for iv in ivs:
        for i in range(directions):
            entropy_map[i] += iv.visibility_weight[i]  # [G]
    return entropy_map

def find_optimal_viewpoint(entropy_map):
    """Return the index of the direction with maximum entropy."""
    return max(range(len(entropy_map)), key=lambda i: entropy_map[i])

def handle_iv_selection(all_ivs, selected_iv_id, user_action):
    """Handles user interaction with the IV selection interface."""
    iv = next(i for i in all_ivs if i.id == selected_iv_id)
    if user_action == "HOVER":
        iv.render_state = "TRANSPARENT"
        # [G] Standard UI highlight operation for the corresponding graph link
    elif user_action == "CONFIRM":
        iv.render_state = "SILHOUETTE"
        iv.active = False
        # [G] Standard UI gray-out operation for the corresponding graph link
        remaining_ivs = [i for i in all_ivs if i.active]
        entropy_map = calculate_viewpoint_entropy(remaining_ivs)
        # [G] Standard UI update operation for the entropy window
        new_optimal_quaternion = find_optimal_viewpoint(entropy_map)
        current_quaternion = get_current_camera_quaternion()
        target_quaternion = new_optimal_viewpoint
        t = 0.0
        dt = 0.05
        while t <= 1.0:
            t += dt
            if t > 1.0: t = 1.0
            interpolated_q = slerp(current_quaternion, target_quaternion, t)
            set_camera_quaternion(interpolated_q)
            render_scene()
            wait_for_frame()
        current_quaternion = target_quaternion
```

## Subtopics

### [Interactive Editing with Proxy Plane Manipulation](19238-interactive-editing-with-proxy-plane-manipulation.md)
This method maps 2D user input to 3D space for interactive editing using a proxy plane. It addresses the lack of a fixed projection plane in volumetric displays and the need for explicit geometric input in 3D Gaussian splatting. It differs from [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md) by relying on an explicit geometric proxy rather than implicit field interpolation, and from [Omniview View Volume Control](22730-omniview-view-volume-control.md) by targeting direct editing operations instead of view volume navigation [G].

### [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md)
This method maintains a visible focus marker in 3D volume rendering and linked 2D slices, using fractional coordinates for interpolation and smooth animation between target positions. It decouples the logical position (fractional) from the display coordinate (world mm), ensuring alignment during orbit, zoom, resize, and PNG export.

### [Omniview View Volume Control](22730-omniview-view-volume-control.md)
Omniview View Volume Control is a user interface technique for a true 3-D display device that allows users to control the position and size (radius) of the 3D view volume using a mouse tracking window and a joystick. It provides a direct manipulation alternative to the indirect WIMP (Windows, Icons, Menus, Pointer) interface, enabling rapid large-scale movements to a desired display area. While the WIMP interface offers finer control, it requires the user to be 3–4 feet from the display, whereas the direct manipulation methods allow for more immersive interaction.

### VTK.js Volume Rendering
A method for interactive 3D visualization using the VTK.js library, supporting camera rotation, zooming, and spatial exploration of the volume representation [S3, unofficial]. It renders the 3D volume using VTK.js to allow interactive camera rotation, zooming, and spatial exploration [S3, unofficial]. The surface and volume appearance depends on the configuration of the transfer function and image density [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Entropy recalculation is $O(N \cdot M)$ where $N$ is the number of remaining IVs and $M$ is the number of sampled viewpoints, per removal step. Slerp is $O(1)$. [G]
*   **Memory Complexity:** $O(N)$ to store IV states and graph structure. $O(V)$ for the entropy map where $V$ is the resolution of the viewing sphere projection. [G]
*   **Strengths:** Provides intuitive, semantic control over complex volume layers. The entropy-based viewpoint optimization helps users find informative angles automatically. [G]
*   **Limitations:** Requires pre-computed or efficiently computable viewpoint entropy. The three-window layout may consume significant screen real estate. [G]
*   **When to use:** When analyzing multi-layered volumetric data (e.g., medical imaging, scientific simulations) where understanding the internal structure by peeling away outer layers is critical. [G]
*   **When not to use:** For simple volume visualization where basic clipping or opacity transfer is sufficient. [G]

## Background
The method originates from research on interactive volume decomposition and viewpoint optimization [S2, book]. Dear ImGui is used in tools like NeRFshop to create interactive panes, tabs and gizmos for intuitive 3D manipulation [S1]. The VTK.js variant represents a method for interactive 3D visualization using the VTK.js library [S3, unofficial].

## Sources
[S1] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
[S2] Previewing Volume Decomposition Through Optimal Viewpoints, https://doi.org/10.4230/dfu.vol2.sciviz.2011.346, fetched 2026-10-26 (book)
[S3] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
