# Interactive UI for Volume Rendering

Also called: Dear ImGui UI for Volume Rendering, Interactive IV Decomposition Interface, Interactive Panes and Gizmos, Interactive UI, Peeling IVs interface, Smooth viewpoint transition

## Overview
This method provides an interactive graphical user interface for volume rendering, specifically focusing on the decomposition of isovolume (IV) layers and dynamic camera viewpoint adjustment [S2, book]. It sets itself apart from general clipping or cropping methods by integrating a specific IV decomposition workflow with an entropy-based viewpoint optimization system, where the camera position is automatically adjusted via smooth interpolation to reflect the new structural state [S2, book].

## How it works
The interface operates via a feedback loop where user selection of an IV triggers a visual preview, a structural update, and a camera transition [G]. The layout consists of three synchronized windows [S2, book].

### Inputs and Outputs
*   **Inputs:** User mouse selections on UI elements, current volume dataset, current transfer function, and current camera state [S2, book].
*   **Outputs:** Updated rendering image, updated camera position, and updated UI state with highlighted or grayed elements [S2, book].

### Data Structures
The interface maintains three synchronized views [S2, book]:
1.  **Left Window (Level-set Graph):** Displays the hierarchical inclusion relationships of IVs as nodes and links [S2, book].
2.  **Middle Window (Peeling View):** Renders the decomposed feature IVs, supporting transparency for previewing inner structures [S2, book].
3.  **Right Window (Entropy Distribution):** Displays a color-coded distribution of viewpoint entropy on the viewing sphere, calculated from the remaining combinations of IVs [S2, book].

### Parameters
*   **IV Status:** Boolean flag indicating if an IV is active, transparent (preview), or removed [S2, book].
*   **Viewpoint Entropy:** A scalar value representing the information content of a specific viewpoint given the current set of visible IVs [S2, book].
*   **Quaternion:** Used to represent the camera orientation for smooth interpolation [S2, book].

### Steps
1.  **Initialization:** Render the initial volume with all IVs active and display the entropy distribution for the current IV combination [S2, book].
2.  **Selection:** User selects an IV via the Left Window or Middle Window [S2, book]. The interface changes the status of the selected IV to transparent in the Middle Window, allowing the user to look at the structure of the interior IVs through the outer transparent one [S2, book]. The corresponding link in the Left Window is emphasized [S2, book].
3.  **Confirmation:** User confirms the selection [S2, book]. The interface removes the selected IV and leaves its silhouettes in its place in the Middle Window, while the corresponding link in the Left Window is grayed out [S2, book].
4.  **Recalculation:** The interface recalculates the distribution of the viewpoint entropy for the updated combinations of the remaining IVs in the Right Window [S2, book].
5.  **Viewpoint Transition:** The interface identifies the new optimal viewpoint (marked as a black spot on the projection of the upper viewing hemisphere) [S2, book]. It moves the viewpoint smoothly from the previous best viewpoint to the next optimal position using spherical linear interpolation (SLERP) based on quaternion representations [S2, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Quaternion:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w
    def normalize(self):
        mag = math.sqrt(self.x**2 + self.y**2 + self.z**2 + self.w**2)
        return Quaternion(self.x/mag, self.y/mag, self.z/mag, self.w/mag)

def slerp(q0, q1, t):
    dot = q0.x*q1.x + q0.y*q1.y + q0.z*q1.z + q0.w*q1.w
    if dot < 0.0:
        q1 = Quaternion(-q1.x, -q1.y, -q1.z, -q1.w)
        dot = -dot
    if dot > 0.9995:
        return Quaternion(q0.x + t*(q1.x-q0.x), q0.y + t*(q1.y-q0.y), q0.z + t*(q1.z-q0.z), q0.w + t*(q1.w-q0.w)).normalize()
    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_theta_0 = math.sin(theta_0)
    s = math.sin(theta) / sin_theta_0
    return Quaternion(q0.x * math.cos(theta) + (q1.x - q0.x * dot) / sin_theta_0 * math.sin(theta),
                      q0.y * math.cos(theta) + (q1.y - q0.y * dot) / sin_theta_0 * math.sin(theta),
                      q0.z * math.cos(theta) + (q1.z - q0.z * dot) / sin_theta_0 * math.sin(theta),
                      q0.w * math.cos(theta) + (q1.w - q0.w * dot) / sin_theta_0 * math.sin(theta)).normalize()

def compute_entropy_distribution(active_ivs):
    # Sources do not specify the entropy calculation algorithm [G]
    return {}

def find_best_viewpoint_quaternion(active_ivs):
    # Sources do not specify the optimal viewpoint selection algorithm [G]
    return Quaternion(0, 0, 0, 1)

def run_iv_decomposition_ui(iv_list, transfer_function):
    active_ivs = list(iv_list)
    current_quaternion = find_best_viewpoint_quaternion(active_ivs)
    entropy_map = compute_entropy_distribution(active_ivs)

    while active_ivs:
        render_middle_window(active_ivs, transfer_function)  # Standard UI rendering call [G]
        render_left_window(active_ivs)                      # Standard UI rendering call [G]
        render_right_window(entropy_map)                    # Standard UI rendering call [G]

        selected_id = get_user_selection()                  # Standard UI input call [G]
        if selected_id is not None:
            set_iv_transparency(selected_id, alpha=0.5)     # Standard UI state update [G]
            highlight_link_in_left_window(selected_id)      # Standard UI state update [G]

            if confirm_selection():
                active_ivs.remove(selected_id)
                render_iv_silhouette(selected_id)           # Standard UI rendering call [G]
                gray_out_link_in_left_window(selected_id)   # Standard UI state update [G]

                entropy_map = compute_entropy_distribution(active_ivs)
                new_quaternion = find_best_viewpoint_quaternion(active_ivs)
                current_quaternion = slerp(current_quaternion, new_quaternion, t=0.5)  # Animation step parameter [G]

    return current_quaternion, entropy_map
```

### Edge Cases and Pitfalls
*   **Synchronization:** The three windows must update in lockstep. A delay in updating the entropy map while the volume is already modified can confuse the user [G].
*   **Degenerate IVs:** If an IV has no volume or is fully occluded, its removal may not change the entropy distribution significantly [G].
*   **Quaternion Interpolation:** When viewpoints are nearly identical or antipodal, standard SLERP can become numerically unstable; implementations typically check the dot product and fall back to linear interpolation or normalize carefully [G].

## Subtopics

### [Interactive Editing with Proxy Plane Manipulation](19238-interactive-editing-with-proxy-plane-manipulation.md)
This method enables interactive editing of volumetric data by mapping 2D user input to 3D space using a proxy plane. It solves the ambiguity of depth selection in volumetric displays or 3D Gaussian splatting where a fixed projection plane is not naturally available or intuitive. It sets itself apart from [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md) by using an explicit geometric proxy for input rather than implicit field interpolation, and from [Omniview View Volume Control](22730-omniview-view-volume-control.md) by focusing on editing operations rather than view volume navigation.

### [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md)
This method provides a system to maintain a visible focus marker in 3D volume rendering and linked 2D slices, using fractional coordinates for interpolation and smooth animation between target positions. It sets itself apart from sibling methods like [Interactive Editing with Proxy Plane Manipulation](19238-interactive-editing-with-proxy-plane-manipulation.md) by decoupling the logical position (fractional) from the display coordinate (world mm), ensuring alignment during orbit, zoom, resize, and PNG export, whereas proxy planes typically manipulate the view volume directly.

### [Omniview View Volume Control](22730-omniview-view-volume-control.md)
Omniview View Volume Control is a user interface technique for a true 3-D display device that allows users to control the position and size (radius) of the 3D view volume using a mouse tracking window and a joystick. It provides a direct manipulation alternative to the indirect WIMP (Windows, Icons, Menus, Pointer) interface, enabling rapid large-scale movements to a desired display area. While the WIMP interface offers finer control, it requires the user to be 3-4 feet from the display, whereas the direct manipulation methods allow for more immersive interaction.

### VTK.js Volume Rendering
A method for interactive 3D visualization using the VTK.js library, supporting camera rotation, zooming, and spatial exploration of the volume representation [S3, unofficial]. It renders the 3D volume using VTK.js to allow interactive camera rotation, zooming, and spatial exploration [S3, unofficial]. The surface and volume appearance depends on the configuration of the transfer function and image density [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The recalculation of viewpoint entropy is the most expensive operation. It depends on the number of IV combinations and the resolution of the viewing sphere discretization [G]. SLERP is $O(1)$ [G].
*   **Memory Complexity:** Requires storing the level-set graph, IV data, and the entropy map. The entropy map size depends on the discretization of the viewing sphere [G].
*   **Strengths:** Provides an intuitive way to explore nested volumetric structures ("peeling"). The automatic viewpoint adjustment ensures the user always has an informative view of the remaining data [G].
*   **Limitations:** The "peeling" workflow is specific to IV decomposition and may not be suitable for all volume visualization tasks. The reliance on entropy calculation assumes that information content correlates with visual clarity, which may not always hold for all datasets [G].
*   **When to use:** When analyzing complex, multi-layered volumetric data (e.g., scientific simulations with multiple isovolumes) where understanding the internal structure is critical [G].
*   **When not to use:** For simple volume visualization where only the outer surface is of interest, or when real-time performance is critical and entropy calculation is too slow [G].

## Background
The method originates from research on interactive volume decomposition and optimal viewpoint selection [S2, book]. The specific implementation using Dear ImGui and OpenGL for auxiliary elements is described in the context of NeRFshop [S1]. The core algorithm for IV decomposition and entropy-based viewpoint selection was introduced in "Previewing Volume Decomposition Through Optimal Viewpoints" [S2, book]. A variant using the VTK.js library for interactive 3D visualization is documented in a public repository [S3, unofficial].

## Sources
[S1] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
[S2] Previewing Volume Decomposition Through Optimal Viewpoints, https://doi.org/10.4230/dfu.vol2.sciviz.2011.346, fetched 2026-10-26 (book)
[S3] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
