# Adaptive Supersampling

Also called: Adaptive Ray Supersampling

## Overview
Adaptive supersampling is a technique for direct volume ray casting that maintains a user-specified 3D sampling rate by recursively splitting rays when the projected pixel area exceeds the square of the linear sampling rate, thereby avoiding the wasted computation of uniform oversampling near the eye [S1]. Unlike uniform supersampling, which wastes computation on near-eye voxels by applying a constant high sampling rate regardless of distance, adaptive supersampling ensures no computation is wasted by oversampling regions close to the eyepoint while increasing density only where necessary [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A volume dataset, camera parameters (eye position, view direction, field of view), a user-specified minimum linear sampling rate $s$, and a screen resolution [S1].
*   **Output:** A final pixel value for each screen pixel, computed by compositing ray fragments [S1].

**Data Structures**
*   **Ray Structure:** Each ray object contains:
    *   Origin point $\mathbf{o}$ and direction vector $\mathbf{d}$ [G].
    *   Current position along the ray $t$ [G].
    *   Accumulated opacity $\alpha_{acc}$ (initialized to 0) [G].
    *   A child pointer to manage split rays [S1].
    *   A queue or list of active rays (slab queue) for processing [S1].

**Numbered Steps**
1.  **Initialization:** Compute the solid angle subtended by each screen pixel during initialization [S1].
2.  **Ray Casting Loop:** For each active ray, determine its current position along the ray axis [S1].
3.  **Projected Area Calculation:** Calculate the projected area $A_{proj}$ of the screen pixel at the current position along the ray [S1].
4.  **Split Condition Check:** Compare $A_{proj}$ to the square of the linear sampling rate $s^2$ [S1].
5.  **Ray Splitting:** If $A_{proj} > s^2$, split the current ray into four divergent child rays at the split point [S1].
6.  **Recursion:** Recursively apply the split condition to the child rays until they exit the volume boundary [S1].
7.  **Sampling:** Maintain the sampling rate along the ray axis by taking samples at regular intervals along the ray direction [S1].
8.  **Opacity Check:** If accumulated opacity approaches unity, halt the processing of child rays by removing them from the slab queue [S1].
9.  **Compositing:** Composite the resulting ray fragments to yield the final pixel value [S1].

**Formulas**
*   **Split Condition:**
    $$ A_{proj}(t) > s^2 $$
    Where:
    *   $A_{proj}(t)$ is the projected area of the screen pixel at distance $t$ along the ray from the eye [S1].
    *   $s$ is the user-specified linear sampling rate (samples per unit length in the transverse plane) [S1].
    *   $s^2$ is the square of the linear sampling rate, representing the maximum allowed projected pixel area before splitting is required [S1].

**Parameters**
*   **Linear Sampling Rate ($s$):** User-specified threshold [S1].
*   **Uniform Averaging Weight:** In the current implementation, fragments are averaged uniformly [S1].

**Edge Cases and Pitfalls**
*   **Opacity Cutoff:** If accumulated opacity approaches unity, child rays may be halted to save computation by removing them from the slab queue [S1].
*   **Filter Function:** While uniform averaging is used in the source implementation, other filter functions can be used [S1].
*   **Depth of Field:** If depth of field is simulated by jittering ray origins over a finite aperture, the slice processing order must be modified to account for the shifting ray origins, necessitating two passes through the slabs within the minimum and maximum z extents of the lens [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_supersampling(volume, eye_pos, view_dir, up_dir, fov, screen_w, screen_h, s):
    # Initialize rays for each screen pixel [S1]
    rays = []
    # Projected area scales with distance squared [S1]
    base_area = (screen_w * screen_h) / (4.0 * (fov / 2.0) ** 2) # [G]
    for y in range(screen_h):
        for x in range(screen_w):
            ray_o = eye_pos
            # Compute ray direction [G]
            dx = (x - screen_w / 2.0) / screen_w
            dy = (y - screen_h / 2.0) / screen_h
            ray_d = (view_dir[0] + dx * up_dir[0], view_dir[1] + dx * up_dir[1], view_dir[2] + dx * up_dir[2])
            ray_d = (ray_d[0] + dy * up_dir[0], ray_d[1] + dy * up_dir[1], ray_d[2] + dy * up_dir[2])
            l = (ray_d[0]**2 + ray_d[1]**2 + ray_d[2]**2)**0.5
            ray_d = (ray_d[0]/l, ray_d[1]/l, ray_d[2]/l)
            ray = {'origin': ray_o, 'dir': ray_d, 't': 0.0, 'alpha_acc': 0.0, 'children': [], 'pixel_coords': (x, y), 'processed': False}
            rays.append(ray)

    # Process rays through volume slabs in optimized order [S1]
    for slab in volume.get_slabs_in_order():
        active_rays = []
        for ray in rays:
            if ray['processed']:
                continue
            # Calculate distance from eye to current position [G]
            current_pos = (ray['origin'][0] + ray['t'] * ray['dir'][0],
                           ray['origin'][1] + ray['t'] * ray['dir'][1],
                           ray['origin'][2] + ray['t'] * ray['dir'][2])
            dist = ((current_pos[0] - eye_pos[0])**2 + (current_pos[1] - eye_pos[1])**2 + (current_pos[2] - eye_pos[2])**2)**0.5

            # Projected area grows with distance squared [S1]
            a_proj = base_area * (dist ** 2)

            # Split condition check [S1]
            if a_proj > s ** 2:
                # Split into four divergent child rays at current position [S1]
                children = []
                for i in range(4):
                    # Diverge directions slightly [G]
                    new_dir = (ray['dir'][0] + (i % 2) * 0.1, ray['dir'][1] + (i // 2) * 0.1, ray['dir'][2])
                    l = (new_dir[0]**2 + new_dir[1]**2 + new_dir[2]**2)**0.5
                    new_dir = (new_dir[0]/l, new_dir[1]/l, new_dir[2]/l)
                    child = {'origin': current_pos, 'dir': new_dir, 't': 0.0, 'alpha_acc': 0.0, 'children': [], 'pixel_coords': ray['pixel_coords'], 'processed': False}
                    children.append(child)
                ray['children'] = children
                ray['processed'] = True
                active_rays.extend(children)
            else:
                active_rays.append(ray)

            # Sample along ray axis at regular intervals [S1]
            # Volume sampling step not given in the sources [G]
            sample_val = 0.1
            ray['alpha_acc'] = 1.0 - (1.0 - ray['alpha_acc']) * (1.0 - sample_val)

            # Opacity cutoff: halt child rays if opacity approaches unity [S1]
            if ray['alpha_acc'] >= 1.0 - 1e-6:
                ray['children'] = []
                ray['processed'] = True
        rays = active_rays

    # Composite final pixel values by uniformly averaging fragments [S1]
    pixels = {}
    for ray in rays:
        if not ray['children']:
            pixels[ray['pixel_coords']] = ray['alpha_acc']
        else:
            # Recursively average child fragments [S1]
            def avg_children(r):
                if not r['children']:
                    return r['alpha_acc']
                return sum(avg_children(c) for c in r['children']) / max(1, len(r['children']))
            pixels[ray['pixel_coords']] = avg_children(ray)
    return pixels
```

## Operating characteristics
*   **Time Complexity:** The number of samples is adaptive [S1]. In a test case on a 256x256 rendering of a 119x112x73 CT study, adaptive supersampling took about 6 million samples, compared to 12 million samples for uniform supersampling ensuring at least two samples per voxel [S1]. This represents a 50% reduction in sample count for the same minimum sampling rate guarantee [S1].
*   **Memory Complexity:** Requires storing ray structures with child pointers and a slab queue [S1]. The source notes that rays are queued during initialization and the slice processing order is optimized so that each slice of memory is loaded only once [S1].
*   **Strengths:** Automatically computes the number of child rays necessary to maintain a given sampling rate independent of screen resolution [S1]. No computation effort is wasted by oversampling the region close to the eyepoint [S1].
*   **Limitations:** Adds complexity to the ray tracer, which must pass through several sets of slabs and vary the sampling rate along the ray direction [S1]. The recursive splitting and management of child rays can increase implementation complexity compared to uniform supersampling [S1].
*   **When to Use:** When a guaranteed minimum sampling rate is necessary for precision, but uniform supersampling would result in excessive computation due to near-eye oversampling [S1].
*   **When Not to Use:** When computational resources are extremely limited and a lower, non-adaptive sampling rate is acceptable, or when the volume data does not require high-frequency detail that would benefit from adaptive refinement [S1].

## Background
Adaptive supersampling was introduced in the paper "An efficient method for volume rendering using perspective projection" [S1]. The method builds on the concept of supersampling to combat aliasing but adapts the sampling density based on the geometric projection of the pixel onto the volume [S1]. It is used in direct volume ray casting to ensure that voxels are taken into account when precision is absolutely necessary, providing a guarantee that all voxels are sampled adequately without the waste of uniform oversampling [S1]. The technique is implemented as an option to any ray tracer, allowing for easy integration [S1].

## Sources
[S1] An efficient method for volume rendering using perspective projection, https://doi.org/10.1145/99308.99329, fetched 2026-10-26
