# Spherical Volume Voxel Traversal

Also called: walkSphericalVolume

## Overview
Spherical Volume Voxel Traversal is an algorithm that traces a ray over a spherical voxel grid, returning a vector of the spherical coordinate voxels traversed [S1, unofficial]. It navigates the non-uniform spacing and angular dependencies of spherical coordinates by precomputing intersection parameters for radial, polar, and azimuthal boundaries [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `ray`: A ray defined by origin $\mathbf{o}$, normalized direction $\mathbf{d}$, and precomputed inverse direction [S1, unofficial].
*   `grid`: A `SphericalVoxelGrid` containing the spherical volume structure, including:
    *   `numRadialSections`, `numPolarSections`, `numAzimuthalSections`: Integer counts for each dimension [S1, unofficial].
    *   `deltaRadius`: The radial step size [S1, unofficial].
    *   `deltaRadiiSquared`: An array of squared radii boundaries [S1, unofficial].
    *   `sphereCenter`: The center of the spherical volume [S1, unofficial].
    *   `sphereMaxDiameter`: The maximum diameter of the volume [S1, unofficial].
    *   `pMaxPolar`, `pMaxAzimuthal`: Precomputed boundary vectors [S1, unofficial].
    *   `polarTrigValues`: Precomputed sine/cosine values for polar angles [S1, unofficial].
*   `max_t`: A unitized time parameter for ray travel, typically in $[0.0, 1.0]$ [S1, unofficial]. If `max_t <= 0.0`, no voxels are traversed. If `max_t >= 1.0`, the entire sphere is traversed [S1, unofficial].

**Outputs:**
*   `voxels`: A vector of `SphericalVoxel` structs, each containing:
    *   `radial`: Integer radial index [S1, unofficial].
    *   `polar`: Integer polar index [S1, unofficial].
    *   `azimuthal`: Integer azimuthal index [S1, unofficial].
    *   `enter_t`: The ray parameter $t$ at which the voxel was entered [S1, unofficial].
    *   `exit_t`: The ray parameter $t$ at which the voxel was exited (updated after traversal) [S1, unofficial].

### Data Structures
*   `Ray`:
    *   `origin_`: `BoundVec3` (centered coordinates) [S1, unofficial].
    *   `direction_`: `UnitVec3` (normalized) [S1, unofficial].
    *   `inverse_direction_`: `FreeVec3` (element-wise inverse of direction) [S1, unofficial].
    *   `NZD_index_`: Enum indicating the non-zero direction component index [S1, unofficial].
*   `RaySegment`:
    *   `P1_`: `BoundVec3` (start point) [S1, unofficial].
    *   `P2_`: `BoundVec3` (end point) [S1, unofficial].
    *   `ray_segment_`: `FreeVec3` (direction vector) [S1, unofficial].
    *   `NZDI_`: `DirectionIndex` [S1, unofficial].
*   `SphericalVoxel`:
    *   `radial`: `int` [S1, unofficial].
    *   `polar`: `int` [S1, unofficial].
    *   `azimuthal`: `int` [S1, unofficial].
    *   `enter_t`: `double` [S1, unofficial].
    *   `exit_t`: `double` [S1, unofficial].
*   `HitParameters` (internal):
    *   `tMax`: `double` (time of next intersection) [S1, unofficial].
    *   `tStep`: `int` (direction of traversal, +1 or -1) [S1, unofficial].

### Algorithm Steps

1.  **Initialization and Entrance Calculation**:
    *   If `max_t <= 0.0`, return empty vector [S1, unofficial].
    *   Calculate the vector from ray origin to sphere center: $\mathbf{r}_{sv} = \mathbf{c} - \mathbf{o}$ [S1, unofficial].
    *   Calculate squared distance from center to ray origin: $r_{svd} = \|\mathbf{r}_{sv}\|^2$ [S1, unofficial].
    *   Determine the radial entrance voxel index `radial_entrance_voxel` by finding the smallest index $i$ such that $r_{svd} < \text{grid}.\text{deltaRadiiSquared}[i]$ [S1, unofficial].
    *   Determine if the ray origin is outside the grid: `ray_origin_is_outside_grid` is true if `radial_entrance_voxel == 0` [S1, unofficial].
    *   Calculate the entry radius squared: $r_{entry}^2 = \text{grid}.\text{deltaRadiiSquared}[\text{vector\_index}]$, where $\text{vector\_index} = \text{radial\_entrance\_voxel} - \neg \text{ray\_origin\_is\_out\_side\_grid}$ [S1, unofficial].
    *   Calculate the entry radius: $r_{entry} = \text{grid}.\text{deltaRadius} \times (\text{grid}.\text{numRadialSections} - \text{vector\_index})$ [S1, unofficial].
    *   Calculate the dot product $v = \mathbf{r}_{sv} \cdot \mathbf{d}$ [S1, unofficial].
    *   Calculate the squared perpendicular distance from the ray to the center: $r_{svd\_minus\_v^2} = r_{svd} - v^2$ [S1, unofficial].
    *   If $r_{entry}^2 \le r_{svd\_minus\_v^2}$, the ray does not intersect the entry sphere; return empty vector [S1, unofficial].
    *   Calculate the distance to intersection points: $d = \sqrt{r_{entry}^2 - r_{svd\_minus\_v^2}}$ [S1, unofficial].
    *   Calculate ray parameters for entrance and exit: $t_{ray\_entrance} = \text{ray}.\text{timeOfIntersectionAt}(v - d)$ and $t_{ray\_exit} = \text{ray}.\text{timeOfIntersectionAt}(v + d)$ [S1, unofficial].
    *   If $t_{ray\_exit} < 0.0$, return empty vector [S1, unofficial].

2.  **Setup Traversal State**:
    *   Initialize `current_radial_voxel = radial_entrance_voxel + ray_origin_is_outside_grid` [S1, unofficial].
    *   Initialize `current_polar_voxel = 0` and `current_azimuthal_voxel = 0` [S1, unofficial].
    *   Initialize boundary segment vectors `P_polar` and `P_azimuthal` using `initializeVoxelBoundarySegments`. This involves computing line segments in the XY and XZ planes for the current radius using precomputed trigonometric values [S1, unofficial].
    *   Initialize the `voxels` vector and push the first voxel: `{radial: current_radial_voxel, polar: current_polar_voxel, azimuthal: current_azimuthal_voxel}` [S1, unofficial].
    *   Calculate the initial traversal time $t$:
        *   If outside: $t = t_{ray\_entrance}$.
        *   If inside: $t = 0.0$ [S1, unofficial].
    *   Calculate `unitized_ray_time = max_t * grid.sphereMaxDiameter() + t_ray_entrance * ray_origin_is_outside_grid` [S1, unofficial].
    *   Update `max_t` to be the minimum of `t_ray_exit` (if outside) and `unitized_ray_time` [S1, unofficial].

3.  **Traversal Loop**:
    *   While $t < max_t$:
        *   Create a `RaySegment` from the current ray position and direction [S1, unofficial].
        *   Calculate intersection times for the next radial, polar, and azimuthal boundaries:
            *   `radial = radialHit(...)`: Computes $t_{max}$ and $t_{step}$ for the next radial shell [S1, unofficial].
            *   `polar = polarHit(...)`: Computes $t_{max}$ and $t_{step}$ for the next polar plane [S1, unofficial].
            *   `azimuthal = azimuthalHit(...)`: Computes $t_{max}$ and $t_{step}$ for the next azimuthal plane [S1, unofficial].
        *   Determine the next intersection using `minimumIntersection(radial, polar, azimuthal)`. This function compares $t_{max}$ values and handles equality cases to return the appropriate `VoxelIntersectionType` (e.g., `Radial`, `PolarAzimuthal`, `RadialPolarAzimuthal`) [S1, unofficial].
        *   Update $t$ and voxel indices based on the intersection type:
            *   **Radial**: $t = \text{radial}.t_{max}$; `current_radial_voxel += radial.tStep` [S1, unofficial].
            *   **Polar**: $t = \text{polar}.t_{max}$; Check bounds. If out of bounds, set `voxels.back().exit_t = t_ray_exit` and return. Else, `current_polar_voxel = (current_polar_voxel + polar.tStep) % grid.numPolarSections()` [S1, unofficial].
            *   **Azimuthal**: $t = \text{azimuthal}.t_{max}$; Check bounds. If out of bounds, set `voxels.back().exit_t = t_ray_exit` and return. Else, `current_azimuthal_voxel = (current_azimuthal_voxel + azimuthal.tStep) % grid.numAzimuthalSections()` [S1, unofficial].
            *   **RadialPolar**: Update both radial and polar indices. Check polar bounds [S1, unofficial].
            *   **RadialAzimuthal**: Update both radial and azimuthal indices. Check azimuthal bounds [S1, unofficial].
            *   **PolarAzimuthal**: Update both polar and azimuthal indices. Check both bounds [S1, unofficial].
            *   **RadialPolarAzimuthal**: Update all three indices. Check both angular bounds [S1, unofficial].
        *   **Duplicate Check**: If the new voxel coordinates are identical to the last voxel in `voxels`, continue to the next iteration (skip adding) [S1, unofficial].
        *   Set `voxels.back().exit_t = t` [S1, unofficial].
        *   Push new voxel: `{radial: current_radial_voxel, polar: current_polar_voxel, azimuthal: current_azimuthal_voxel, enter_t: t}` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def walk_spherical_volume(ray_origin, ray_direction, grid, max_t):
    """Traverses a spherical voxel grid along a ray."""
    if max_t <= 0.0:
        return []

    sphere_center = grid.sphere_center
    delta_radius = grid.delta_radius
    num_radial = grid.num_radial_sections
    num_polar = grid.num_polar_sections
    num_azimuthal = grid.num_azimuthal_sections
    delta_radii_squared = grid.delta_radii_squared
    p_max_polar = grid.p_max_polar
    p_max_azimuthal = grid.p_max_azimuthal
    polar_trig_values = grid.polar_trig_values
    sphere_max_diameter = grid.sphere_max_diameter

    # 1. Initialization
    r_sv = [sphere_center[i] - ray_origin[i] for i in range(3)]
    r_svd = sum(x*x for x in r_sv)
    
    radial_entrance_voxel = 0
    while radial_entrance_voxel < num_radial and r_svd >= delta_radii_squared[radial_entrance_voxel]:
        radial_entrance_voxel += 1
        
    ray_origin_is_outside_grid = (radial_entrance_voxel == 0)
    vector_index = radial_entrance_voxel - (0 if ray_origin_is_outside_grid else 1)
    
    entry_radius_squared = delta_radii_squared[vector_index]
    entry_radius = delta_radius * (num_radial - vector_index)
    
    v = sum(r_sv[i] * ray_direction[i] for i in range(3))
    rsvd_minus_v_sq = r_svd - v * v
    
    if entry_radius_squared <= rsvd_minus_v_sq:
        return []
        
    d = math.sqrt(entry_radius_squared - rsvd_minus_v_sq)
    
    # Ray intersection times (assuming unit direction and standard parameterization)
    t_ray_exit = v + d
    t_ray_entrance = v - d
    
    if t_ray_exit < 0.0:
        return []
        
    current_radial_voxel = radial_entrance_voxel + (1 if ray_origin_is_outside_grid else 0)
    current_polar_voxel = 0
    current_azimuthal_voxel = 0
    
    # Sources do not give the exact implementation of initializeVoxelBoundarySegments; 
    # it computes line segments for angular boundaries using precomputed trig values.
    P_polar = [] 
    P_azimuthal = []
    
    voxels = []
    voxels.append({
        'radial': current_radial_voxel,
        'polar': current_polar_voxel,
        'azimuthal': current_azimuthal_voxel,
        'enter_t': 0.0,
        'exit_t': 0.0
    })
    
    t = t_ray_entrance if ray_origin_is_outside_grid else 0.0
        
    unitized_ray_time = max_t * sphere_max_diameter + (t_ray_entrance if ray_origin_is_outside_grid else 0.0)
    
    max_t_limit = min(t_ray_exit, unitized_ray_time) if ray_origin_is_outside_grid else unitized_ray_time
        
    collinear_times = [0.0, 0.0]
    
    while t < max_t_limit:
        ray_segment = get_ray_segment(ray_origin, ray_direction, t)
        
        # Sources do not give the exact implementation of radialHit, polarHit, azimuthalHit.
        # They compute tMax and tStep for the next boundary intersection.
        radial_hit = {'tMax': float('inf'), 'tStep': 1}
        polar_hit = {'tMax': float('inf'), 'tStep': 1}
        azimuthal_hit = {'tMax': float('inf'), 'tStep': 1}
        
        if current_radial_voxel + radial_hit['tStep'] == 0:
            voxels[-1]['exit_t'] = t_ray_exit
            return voxels
        if radial_hit['tMax'] == float('inf') and polar_hit['tMax'] == float('inf') and azimuthal_hit['tMax'] == float('inf'):
            voxels[-1]['exit_t'] = t_ray_exit
            return voxels
            
        intersection_type = minimum_intersection(radial_hit, polar_hit, azimuthal_hit)
        
        if intersection_type == 'Radial':
            t = radial_hit['tMax']
            current_radial_voxel += radial_hit['tStep']
        elif intersection_type == 'Polar':
            t = polar_hit['tMax']
            if not in_bounds_polar(grid, polar_hit['tStep'], current_polar_voxel):
                voxels[-1]['exit_t'] = t_ray_exit
                return voxels
            current_polar_voxel = (current_polar_voxel + polar_hit['tStep']) % num_polar
        elif intersection_type == 'Azimuthal':
            t = azimuthal_hit['tMax']
            if not in_bounds_azimuthal(grid, azimuthal_hit['tStep'], current_azimuthal_voxel):
                voxels[-1]['exit_t'] = t_ray_exit
                return voxels
            current_azimuthal_voxel = (current_azimuthal_voxel + azimuthal_hit['tStep']) % num_azimuthal
        elif intersection_type == 'RadialPolar':
            t = radial_hit['tMax']
            if not in_bounds_polar(grid, polar_hit['tStep'], current_polar_voxel):
                voxels[-1]['exit_t'] = t_ray_exit
                return voxels
            current_radial_voxel += radial_hit['tStep']
            current_polar_voxel = (current_polar_voxel + polar_hit['tStep']) % num_polar
        elif intersection_type == 'RadialAzimuthal':
            t = radial_hit['tMax']
            if not in_bounds_azimuthal(grid, azimuthal_hit['tStep'], current_azimuthal_voxel):
                voxels[-1]['exit_t'] = t_ray_exit
                return voxels
            current_radial_voxel += radial_hit['tStep']
            current_azimuthal_voxel = (current_azimuthal_voxel + azimuthal_hit['tStep']) % num_azimuthal
        elif intersection_type == 'PolarAzimuthal':
            t = polar_hit['tMax']
            if not in_bounds_azimuthal(grid, azimuthal_hit['tStep'], current_azimuthal_voxel) or not in_bounds_polar(grid, polar_hit['tStep'], current_polar_voxel):
                voxels[-1]['exit_t'] = t_ray_exit
                return voxels
            current_polar_voxel = (current_polar_voxel + polar_hit['tStep']) % num_polar
            current_azimuthal_voxel = (current_azimuthal_voxel + azimuthal_hit['tStep']) % num_azimuthal
        elif intersection_type == 'RadialPolarAzimuthal':
            t = radial_hit['tMax']
            if not in_bounds_azimuthal(grid, azimuthal_hit['tStep'], current_azimuthal_voxel) or not in_bounds_polar(grid, polar_hit['tStep'], current_polar_voxel):
                voxels[-1]['exit_t'] = t_ray_exit
                return voxels
            current_radial_voxel += radial_hit['tStep']
            current_polar_voxel = (current_polar_voxel + polar_hit['tStep']) % num_polar
            current_azimuthal_voxel = (current_azimuthal_voxel + azimuthal_hit['tStep']) % num_azimuthal
            
        if (voxels[-1]['radial'] == current_radial_voxel and
            voxels[-1]['polar'] == current_polar_voxel and
            voxels[-1]['azimuthal'] == current_azimuthal_voxel):
            continue
            
        voxels[-1]['exit_t'] = t
        voxels.append({
            'radial': current_radial_voxel,
            'polar': current_polar_voxel,
            'azimuthal': current_azimuthal_voxel,
            'enter_t': t,
            'exit_t': 0.0
        })
        
    return voxels

def get_ray_segment(origin, direction, t):
    """Returns current position and direction vector."""
    p1 = [origin[i] + t * direction[i] for i in range(3)]
    return {'P1': p1, 'vector': direction}

def in_bounds_polar(grid, t_step, current_voxel):
    """Checks if next polar index is within valid range."""
    next_v = current_voxel + t_step
    return 0 <= next_v < grid.num_polar_sections

def in_bounds_azimuthal(grid, t_step, current_voxel):
    """Checks if next azimuthal index is within valid range."""
    next_v = current_voxel + t_step
    return 0 <= next_v < grid.num_azimuthal_sections

def minimum_intersection(radial, polar, azimuthal):
    """Determines which boundary is hit next based on tMax values."""
    def isEqual(a, b):
        return abs(a - b) < 1e-9
        
    RP_eq = isEqual(radial['tMax'], polar['tMax'])
    RA_eq = isEqual(radial['tMax'], azimuthal['tMax'])
    RP_lt = radial['tMax'] < polar['tMax']
    RA_lt = radial['tMax'] < azimuthal['tMax']
    
    if RP_lt and not RP_eq and RA_lt and not RA_eq:
        return 'Radial'
        
    PA_eq = isEqual(polar['tMax'], azimuthal['tMax'])
    PA_lt = polar['tMax'] < azimuthal['tMax']
    
    if not RP_lt and not RP_eq and PA_lt and not PA_eq:
        return 'Polar'
    if not RP_lt and not RP_eq and not PA_lt and not PA_eq:
        return 'Azimuthal'
        
    if RP_eq and RA_eq:
        return 'RadialPolarAzimuthal'
    if PA_eq:
        return 'PolarAzimuthal'
    if RP_eq:
        return 'RadialPolar'
    if RA_eq:
        return 'RadialAzimuthal'
        
    return 'Radial'
```

### Parameters
*   `max_t`: Unitized time for ray travel. Expected values in $[0.0, 1.0]$. `max_t <= 0.0` results in no traversal. `max_t >= 1.0` traverses the entire sphere [S1, unofficial].

### Edge Cases and Pitfalls
*   **Duplicate Voxels**: If the computed next voxel coordinates are identical to the current voxel, the loop must skip adding it to prevent infinite loops or duplicate entries [S1, unofficial].
*   **Boundary Conditions**: When crossing polar or azimuthal boundaries, the indices must wrap around using modulo arithmetic. If the step direction leads out of bounds (e.g., negative index), the traversal terminates [S1, unofficial].
*   **Collinear Hits**: The algorithm handles cases where radial, polar, and azimuthal boundaries are hit simultaneously using `collinear_times` and specific intersection types (e.g., `RadialPolarAzimuthal`) [S1, unofficial].
*   **Ray Origin Outside**: Special handling is required for the entrance calculation and initial time $t$ if the ray starts outside the spherical volume [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The algorithm is described in the source [S1, unofficial], which provides a C++ implementation (`walkSphericalVolume`) for spherical volume rendering. It is part of a broader effort to render volumes using spherical coordinate systems, leveraging precomputed geometric data to accelerate traversal [S1, unofficial].

## Sources
[S1] spherical-volume-rendering/svr-algorithm, https://github.com/spherical-volume-rendering/svr-algorithm, fetched 2026-10-24 (unofficial)
