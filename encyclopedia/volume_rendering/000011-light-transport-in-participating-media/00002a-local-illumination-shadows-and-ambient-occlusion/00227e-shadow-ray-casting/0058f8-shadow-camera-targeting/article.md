# Shadow Camera Targeting

Also called: Dynamic Shadow Camera Targeting, Shadow Focus, Sun Light Tracking

## Overview
Shadow Camera Targeting positions a directional light source (typically the sun) and its associated shadow camera in world space to ensure shadow maps remain stable and cover the relevant ground plane beneath the viewer [S1, unofficial]. It solves the problem of shadow map jitter and boundary clipping that occurs when a static light direction is used with a moving camera [S1, unofficial].

## How it works
The method computes a focus point on the ground plane based on the camera's position and view direction, snaps this point to the shadow map's texel grid to reduce jitter, and then positions the sun light at a fixed distance along the sun's direction vector from this focus point [S1, unofficial].

**Inputs:**
- Camera position $\mathbf{c}$ (world space) [S1, unofficial].
- Camera forward vector $\mathbf{fw}$ (world space, normalized) [S1, unofficial].
- Sun direction vector $\mathbf{s}$ (world space, normalized) [S1, unofficial].
- Shadow map half-width $H$ [S1, unofficial].
- Shadow map resolution $R$ (assumed square, $R \times R$) [S1, unofficial].
- Ground plane height $y_g = 1$ [S1, unofficial].

**Outputs:**
- Shadow camera target position $\mathbf{f}_{snapped}$ (world space) [S1, unofficial].
- Sun light position $\mathbf{l}_{pos}$ (world space) [S1, unofficial].

**Data Structures:**
- No complex data structures. The method operates on vectors and scalars [S1, unofficial]. The shadow map grid is implicit in the snapping step [S1, unofficial].

**Steps:**

1.  **Calculate Initial Focus Distance:**
    Initialize a distance $t$ based on the shadow map half-width:
    $$ t = 0.5 H $$

2.  **Determine Focus Point $\mathbf{f}$:**
    Check if the camera is looking downwards. A threshold of $\mathbf{fw}_y < -0.02$ is used [S1, unofficial].
    - If looking down:
      Calculate the intersection distance $t_{ground}$ to the ground plane $y = y_g$:
      $$ t_{ground} = \frac{\mathbf{c}_y - y_g}{-\mathbf{fw}_y} $$
      Clamp $t_{ground}$ to be non-negative:
      $$ t_{ground} = \max(0, t_{ground}) $$
      Update $t$:
      $$ t = \min(t, t_{ground}) $$
    - If not looking down:
      Keep $t$ as calculated in Step 1 [S1, unofficial].
    
    Calculate the focus point:
    $$ \mathbf{f} = \mathbf{c} + \mathbf{fw} \cdot t $$

3.  **Snap Focus Point to Texel Grid:**
    To reduce shadow map jitter, snap $\mathbf{f}$ to the nearest texel center in the light's view space [S1, unofficial].
    - Define the light space basis vectors:
      $$ \mathbf{z} = \mathbf{s} $$
      $$ \mathbf{x} = \text{normalize}(\text{cross}((0, 1, 0), \mathbf{z})) $$
      $$ \mathbf{y}_v = \text{cross}(\mathbf{z}, \mathbf{x}) $$
    - Calculate texel size:
      $$ \tau = \frac{2 H}{R} $$
    - Project $\mathbf{f}$ onto the $\mathbf{x}$ and $\mathbf{y}_v$ axes:
      $$ p_x = \mathbf{f} \cdot \mathbf{x} $$
      $$ p_y = \mathbf{f} \cdot \mathbf{y}_v $$
    - Round to nearest texel:
      $$ l_x = \text{round}\left(\frac{p_x}{\tau}\right) \cdot \tau $$
      $$ l_y = \text{round}\left(\frac{p_y}{\tau}\right) \cdot \tau $$
    - Reconstruct the snapped focus point $\mathbf{f}_{snapped}$:
      $$ \mathbf{f}_{snapped} = \mathbf{x} \cdot l_x + \mathbf{y}_v \cdot l_y + \mathbf{z} \cdot (\mathbf{f} \cdot \mathbf{z}) $$
      The $\mathbf{z}$ component is preserved from the original $\mathbf{f}$ to maintain depth consistency along the light direction [S1, unofficial].

4.  **Set Shadow Camera Target:**
    The shadow camera's target (look-at point) is set to $\mathbf{f}_{snapped}$ [S1, unofficial].

5.  **Set Sun Light Position:**
    Position the sun light at a fixed distance $D = 130$ along the sun direction from the snapped focus point:
    $$ \mathbf{l}_{pos} = \mathbf{f}_{snapped} + \mathbf{s} \cdot 130 $$

6.  **Update Matrices:**
    Update the world matrices for the shadow camera and the sun light [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar): return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __rmul__(self, scalar): return self.__mul__(scalar)
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z
    def cross(self, other): return Vec3(self.y * other.z - self.z * other.y, self.z * other.x - self.x * other.z, self.x * other.y - self.y * other.x)
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self):
        l = self.length()
        return Vec3(self.x / l, self.y / l, self.z / l) if l > 1e-8 else Vec3(0, 0, 0)

def shadow_camera_targeting(camera_pos, camera_fw, sun_dir, shadow_half_width, shadow_map_size, ground_y=1.0, sun_offset_distance=130.0):
    # Step 1: Initial distance
    t = shadow_half_width * 0.5
    
    # Step 2: Determine focus point
    # Check if looking down
    if camera_fw.y < -0.02:
        # Calculate intersection with ground plane y = ground_y
        t_ground = (camera_pos.y - ground_y) / (-camera_fw.y)
        t_ground = max(0.0, t_ground)
        t = min(t, t_ground)
    
    # Calculate initial focus point
    focus_point = camera_pos + camera_fw * t
    
    # Step 3: Snap to texel grid
    # Define light space basis
    up = Vec3(0, 1, 0)
    z = sun_dir
    x = up.cross(z).normalize()
    y_v = z.cross(x)
    
    # Texel size
    texel_size = (2.0 * shadow_half_width) / shadow_map_size
    
    # Project and round
    p_x = focus_point.dot(x)
    p_y = focus_point.dot(y_v)
    
    l_x = round(p_x / texel_size) * texel_size
    l_y = round(p_y / texel_size) * texel_size
    
    # Reconstruct snapped focus point
    # Preserve the z-component (depth along sun direction)
    z_component = focus_point.dot(z)
    snapped_focus = x * l_x + y_v * l_y + z * z_component
    
    # Step 4 & 5: Set targets
    shadow_camera_target = snapped_focus
    sun_light_position = snapped_focus + sun_dir * sun_offset_distance
    
    return shadow_camera_target, sun_light_position
```

**Parameters:**
- `shadow_half_width` ($H$): Half the width of the shadow map frustum. Not given in the sources.
- `shadow_map_size` ($R$): Resolution of the shadow map. Not given in the sources.
- `ground_y`: Height of the ground plane. Set to $1$ [S1, unofficial].
- `sun_offset_distance`: Distance of the sun light from the focus point. Set to $130$ [S1, unofficial].
- `looking_down_threshold`: Threshold for $\mathbf{fw}_y$. Set to $-0.02$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Camera above ground looking up:** The ground intersection calculation yields a negative $t$, which is clamped to $0$ [S1, unofficial]. The focus point defaults to $\mathbf{c} + \mathbf{fw} \cdot 0.5 H$ [S1, unofficial]. This may result in the shadow map not covering the ground if the camera is high up [S1, unofficial].
- **Sun direction parallel to up vector:** If $\mathbf{s}$ is parallel to $(0,1,0)$, the cross product for $\mathbf{x}$ becomes zero [G]. A fallback basis must be defined [G].
- **Precision:** Floating-point precision issues in the snapping step can cause jitter if not handled carefully. The rounding step mitigates this [S1, unofficial].

## Subtopics

### [Cloud Shadow Map Centering Logic](25413-cloud-shadow-map-centering-logic.md)
This method determines the spatial alignment of a cloud shadow map relative to the camera and sun direction to ensure that the ground plane beneath the camera remains covered by the shadow sampling window, regardless of the camera's vertical position relative to the cloud layer. It distinguishes itself from generic shadow targeting by implementing a mode switch based on the camera's height relative to the cloud layer's bottom boundary, ensuring continuity for receivers that span this boundary despite the abrupt shift in the map's center.

## Operating characteristics
- **Time Complexity:** $O(1)$ per frame. The method involves a constant number of vector operations and a single ground intersection test [S1, unofficial].
- **Memory Complexity:** $O(1)$. No additional data structures are required [S1, unofficial].
- **Strengths:** Reduces shadow map jitter by snapping to the texel grid [S1, unofficial]. Ensures the shadow map covers the ground plane when the camera is looking down [S1, unofficial]. Simple to implement.
- **Limitations:** May not cover the ground plane effectively when the camera is high up and looking up. The fixed sun offset distance may not be optimal for all scene scales [G].
- **When to use:** Suitable for voxel-based games or terrain-heavy scenes where the ground plane is a primary receiver of shadows and the camera movement is relatively smooth [S1, unofficial].
- **When not to use:** Not suitable for scenes with complex, dynamic shadow receivers that are not on a flat ground plane [S1, unofficial]. Not suitable for scenes where the sun direction changes rapidly [G].

## Background
The method originates from the game *Voxel Wars*, a voxel-based multiplayer game [S1, unofficial]. It is described in the game's source code, where it is used to position the shadow camera for the sun light [S1, unofficial]. The method is designed to provide stable shadows for the player's view in a voxel environment [S1, unofficial].

## Sources
[S1] sh1ftmaker/voxel-wars, https://github.com/sh1ftmaker/voxel-wars, fetched 2026-10-28 (unofficial)
