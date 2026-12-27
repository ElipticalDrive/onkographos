# Ray ID Caching

Also called: Mailbox Technique, Optimized Mailbox Technique, RayID Culling, RayID Technique for Avoiding Multiple Intersections

## Overview
Ray ID Caching is an optimization technique used during grid traversal to prevent a single ray from performing redundant intersection tests with the same geometric object when that object spans multiple voxels [S2, unofficial]. It solves the multiple intersection problem by assigning a unique identifier to each ray and storing the last ray ID that tested each object [S2, unofficial]. Unlike naive implementations that store state directly in the object's geometry (which causes cache invalidation and prevents parallel ray testing), the optimized technique stores intersection results in per-ray hash tables [S1, unofficial]. This allows for efficient culling of redundant tests with negligible overhead [S2, unofficial].

## How it works
### Inputs and Outputs
- **Input**: A ray $\mathbf{r}$ with a unique identifier $\text{rayID}$, and a list of candidate objects $\mathcal{O}$ associated with the current voxel in the grid traversal [S2, unofficial].
- **Output**: A set of valid intersection points, where each object is tested at most once per ray [S1, unofficial][S2, unofficial].

### Data Structures
The method relies on two primary data structures, implemented in a Struct of Arrays (SoA) layout to support parallel execution and cache locality [S1, unofficial]:

1.  **Ray State**: Each ray instance contains:
    -   $\text{rayID}$: An integer unique to the ray [S2, unofficial].
    -   $\mathcal{H}$: A small hash table mapping object IDs to intersection results [S1, unofficial].

2.  **Object State**: Each object instance contains:
    -   $\text{lastRayID}$: An integer initialized to $0$ [S2, unofficial]. This field stores the $\text{rayID}$ of the most recent ray that performed an intersection test with this object [S2, unofficial].

### Numbered Steps
1.  **Ray Initialization**: When a new ray is created, assign it a unique $\text{rayID}$ by incrementing a global counter [S1, unofficial].
2.  **Traversal**: Iterate over candidate objects associated with the current voxel during grid traversal [S2, unofficial].
3.  **Candidate Processing**: For each candidate object $o$ in the voxel:
    a.  Retrieve the object's $\text{lastRayID}$ [S2, unofficial].
    b.  Compare the current ray's $\text{rayID}$ with $o.\text{lastRayID}$ [S2, unofficial].
    c.  **If $\text{rayID} == o.\text{lastRayID}$**: The object has already been intersected by this ray [S2, unofficial]. Skip the geometric intersection test [S2, unofficial].
    d.  **If $\text{rayID} \neq o.\text{lastRayID}$**:
        i.  Perform the geometric intersection test between the ray and object $o$ [S2, unofficial].
        ii. If an intersection occurs, update $o.\text{lastRayID}$ to the current $\text{rayID}$ [S2, unofficial].
        iii. Store the intersection result in the ray's hash table $\mathcal{H}$ mapped by object ID [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global counter for unique ray IDs
global_ray_id_counter = 0

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction
        self.ray_id = global_ray_id_counter
        global_ray_id_counter += 1
        self.mailbox = {}  # object_id -> intersection_result [S1, unofficial]

class Object:
    def __init__(self, id):
        self.id = id
        self.last_ray_id = 0  # Initialized to 0 [S2, unofficial]

def intersect_ray_object(ray, obj):
    """Geometric intersection test. Returns hit point or None [G]."""
    # [G] Standard geometric math for the specific primitive type
    return None

def get_ray_data():
    # [G] Returns list of (origin, direction) tuples for all pixels/samples
    return []

def traverse_grid(ray):
    # [G] Returns list of voxel indices or object lists along the ray
    return []

def get_objects_in_voxel(voxel):
    # [G] Returns list of Object instances in the given voxel
    return []

def process_frame():
    global global_ray_id_counter
    global_ray_id_counter = 0  # Reset per frame [G]
    
    # [G] Standard ray generation for pixels/samples
    rays = [Ray(origin, direction) for origin, direction in get_ray_data()]
    
    for ray in rays:
        # [G] Standard grid traversal returning voxel lists
        voxel_lists = traverse_grid(ray)
        
        for voxel in voxel_lists:
            # [G] Standard voxel-to-object list retrieval
            candidates = get_objects_in_voxel(voxel)
            
            for obj in candidates:
                if ray.ray_id == obj.last_ray_id:
                    continue  # Already tested by this ray [S2, unofficial]
                
                hit = intersect_ray_object(ray, obj)
                if hit is not None:
                    obj.last_ray_id = ray.ray_id
                    ray.mailbox[obj.id] = hit
```

### Parameters
-   **$\text{rayID}$**: Integer. Must be unique for each ray. Ray IDs are initialized by incrementing a global counter [S1, unofficial].
-   **$\text{lastRayID}$**: Integer. Stored in object. Initialized to $0$ [S2, unofficial].
-   **Hash Table Size**: Small. Since a ray hits only a few objects, the hash table fits mostly in L1 cache [S1, unofficial].

### Edge Cases and Pitfalls
-   **Cache Invalidation**: A naive implementation that writes the $\text{rayID}$ directly into the object's geometry data structure causes cache invalidation when multiple rays write to the same object's memory, preventing parallel ray testing [S1, unofficial]. The optimized technique avoids this by storing the cache in the ray's local memory (hash table) [S1, unofficial].
-   **Initialization**: The object's $\text{lastRayID}$ must be initialized to a value that no valid ray ID will ever take (e.g., $0$) to ensure the first test always proceeds [S2, unofficial].
-   **Parallelism**: The optimized technique trivially supports parallel ray testing because the state is distributed across rays rather than shared in the object geometry [S1, unofficial].

## Operating characteristics
-   **Time Complexity**: Adds one integer comparison per potential intersection [S2, unofficial]. This is negligible compared to the cost of a full geometric intersection test, which is typically several orders of magnitude more expensive [S2, unofficial].
-   **Memory Complexity**: Requires storing one integer per object for $\text{lastRayID}$ [S2, unofficial] and a small hash table per ray [S1, unofficial]. The hash table size is proportional to the number of objects hit by a single ray, which is small [S1, unofficial].
-   **Performance**: Significantly reduces the number of objects that must be intersected, especially as grid subdivision increases and objects cover more voxels [S2, unofficial].
-   **Strengths**: Eliminates redundant intersection tests; allows for looser voxel lists (objects do not need to be tightly bound to specific voxels) [S2, unofficial]; cache-friendly when implemented with SoA and per-ray hash tables [S1, unofficial].
-   **Limitations**: Requires additional memory for ray state (hash tables) and object state ($\text{lastRayID}$) [S1, unofficial][S2, unofficial]. Voxel initialization time and memory usage increase with grid subdivision, which can limit the subdivision rate [S2, unofficial].

## Background
-   **Origin**: The technique is described in the context of fast voxel traversal for ray tracing [S2, unofficial]. It is also presented as the "Mailbox Technique" in advanced computer graphics lectures [S1, unofficial].
-   **History**: The method addresses issues identified in earlier voxel traversal algorithms where multiple intersections with the same object were common [S2, unofficial]. It improves upon Glassner's method, which required computing exact voxel occupancy for objects, a non-trivial task for complex geometry [S2, unofficial].
-   **Usage**: Used in ray tracers utilizing grid-based acceleration structures to optimize intersection testing [S1, unofficial][S2, unofficial].

## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S2] Fast Voxel Traversal for Ray Tracing, https://www.scribd.com/document/841721013/Voxel-Traversal-Paper, fetched 2026-10-25 (unofficial)
