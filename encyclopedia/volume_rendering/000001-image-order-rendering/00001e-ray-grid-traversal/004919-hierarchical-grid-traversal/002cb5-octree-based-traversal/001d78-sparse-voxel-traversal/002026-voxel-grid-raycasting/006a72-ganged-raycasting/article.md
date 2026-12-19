# Ganged Raycasting

Also called: Horizontal Ganging, Ganged Tracing, Rectangular Pyramid Tracing

## Overview
Ganged Raycasting is a volume rendering optimization that traces multiple rays simultaneously as a group (gang) to reduce per-ray overhead, specifically by treating a rectangular pyramid of rays as a single unit rather than processing them individually [S1, unofficial]. It distinguishes itself from standard Voxel Grid Raycasting by batching rays that share the same y-coordinate and initial voxel intersection, splitting the group only when the ray set diverges into non-continuous voxel sets [S1, unofficial]. This approach leverages the typical aspect ratio of images (wider than tall) to maximize the number of rays starting in the same voxel, thereby reducing the total number of traversal steps required [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A voxel grid, camera origin, direction vector function, and image dimensions $(W, H)$.
- Output: Rendered image buffer.

**Data Structures:**
- `RayGang`: A structure representing a group of rays.
  - `y`: Integer, the shared y-coordinate of the rays in the gang.
  - `x_start`: Integer, the starting x-coordinate of the first ray in the horizontal span.
  - `x_end`: Integer, the ending x-coordinate of the last ray in the horizontal span.
  - `origin`: Vector3, the camera origin (shared for all rays in the initial trace).
  - `dir_start`: Vector3, the direction vector for the first ray.
  - `dir_end`: Vector3, the direction vector for the last ray.
  - `xnext`, `ynext`, `znext`: Floats, storing the distance to the first voxel face intersection for the boundary rays [S1, unofficial].

**Numbered Steps:**
1. Group rays that share the same y-coordinate, provided their first intersections with the voxel grid occur in the same voxel [S1, unofficial].
2. Calculate the distance to the first voxel face intersection for the rays in the group, storing the intersection points in vectors `xnext`, `ynext`, and `znext` [S1, unofficial].
3. Continue ganged tracing for the group as long as all rays in the group remain within the same voxel or neighboring voxels [S1, unofficial].
4. Split the ray group when the integer coordinates of the boundary rays differ by more than 1 in any axis [S1, unofficial].
5. Use the split point's x-coordinate as the weight to determine the new split ray positions [S1, unofficial].

**Parameters:**
- Typical image aspect ratio: Images are much wider than they are tall, supporting horizontal ganging [S1, unofficial].

**Edge Cases and Pitfalls:**
- The new split ray may not land exactly on a voxel face after splitting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ganged_raytrace(voxel_grid, camera_origin, camera_dir_func, width, height):
    image = [[0.0, 0.0, 0.0] for _ in range(height)]
    gang_queue = []

    # Step 1: Initialize gangs by scanning rows (y) and columns (x)
    for y in range(height):
        x = 0
        while x < width:
            dir_start = camera_dir_func(x, y)
            # Find first voxel for the start ray [G]
            voxel_start = ray_first_voxel(camera_origin, dir_start, voxel_grid)
            if voxel_start is None:
                x += 1
                continue

            # Find continuous range of rays hitting the same initial voxel
            x_end = x
            while x_end + 1 < width:
                dir_next = camera_dir_func(x_end + 1, y)
                voxel_next = ray_first_voxel(camera_origin, dir_next, voxel_grid)
                if voxel_next == voxel_start:
                    x_end += 1
                else:
                    break

            dir_end = camera_dir_func(x_end, y)
            gang = {
                'y': y, 'x_start': x, 'x_end': x_end,
                'origin': camera_origin,
                'dir_start': dir_start, 'dir_end': dir_end,
                'xnext': 0.0, 'ynext': 0.0, 'znext': 0.0
            }
            # Step 2: Calculate initial distances to next voxel faces for boundary rays [G]
            gang['xnext'], gang['ynext'], gang['znext'] = compute_face_distances(gang, voxel_grid)
            gang_queue.append(gang)
            x = x_end + 1

    # Step 3: Process gangs
    while gang_queue:
        gang = gang_queue.pop(0)

        if gang['x_start'] == gang['x_end']:
            # Trace single ray individually [G]
            trace_single_ray(image, gang, voxel_grid)
            continue

        # Advance by the minimum distance to a voxel face
        min_dist = min(gang['xnext'], gang['ynext'], gang['znext'])

        # Update positions of boundary rays
        pos_start = [gang['origin'][i] + gang['dir_start'][i] * min_dist for i in range(3)]
        pos_end = [gang['origin'][i] + gang['dir_end'][i] * min_dist for i in range(3)]

        int_start = [math.floor(c) for c in pos_start]
        int_end = [math.floor(c) for c in pos_end]

        # Step 4: Check split condition
        # Source mentions a dot product condition, but implementation uses coordinate difference [S1, unofficial]
        if max(abs(int_start[i] - int_end[i]) for i in range(3)) > 1:
            # Step 5: Split using x-coordinate as weight [S1, unofficial]
            split_x = (gang['x_start'] + gang['x_end']) // 2
            gang_left = dict(gang)
            gang_left['x_end'] = split_x
            gang_left['xnext'], gang_left['ynext'], gang_left['znext'] = compute_face_distances(gang_left, voxel_grid)

            gang_right = dict(gang)
            gang_right['x_start'] = split_x + 1
            gang_right['xnext'], gang_right['ynext'], gang_right['znext'] = compute_face_distances(gang_right, voxel_grid)

            gang_queue.append(gang_left)
            gang_queue.append(gang_right)
        else:
            # Accumulate color for the gang [G]
            accumulate_gang(image, gang, min_dist, voxel_grid)
            # Update distances for next step [G]
            gang['xnext'], gang['ynext'], gang['znext'] = update_face_distances(gang, min_dist, voxel_grid)
            gang_queue.append(gang)

def ray_first_voxel(origin, direction, grid):
    # Standard ray-box intersection to find first occupied voxel [G]
    # Returns voxel index or None
    pass # Source does not specify the exact intersection calculation; standard ray-box traversal [G]

def compute_face_distances(gang, voxel_grid):
    # Calculate distances to next voxel face for start and end rays [G]
    # Returns (xnext, ynext, znext)
    pass # Source does not specify the exact intersection calculation; standard ray-box traversal [G]

def trace_single_ray(image, gang, voxel_grid):
    # Standard voxel raycasting for a single ray [G]
    pass # Source does not specify the exact intersection calculation; standard ray-box traversal [G]

def accumulate_gang(image, gang, dist, voxel_grid):
    # Accumulate color for the rays in the gang [G]
    pass # Source does not specify the exact intersection calculation; standard ray-box traversal [G]

def update_face_distances(gang, dist, voxel_grid):
    # Update distances after advancing by 'dist' [G]
    pass # Source does not specify the exact intersection calculation; standard ray-box traversal [G]
```

## Operating characteristics
- **Time Complexity**: Theoretically faster than individual tracing because it saves computation by treating many rays starting at the same voxel(s) as a single rectangular pyramid trace [S1, unofficial].
- **Memory Complexity**: Requires storing additional data structures for the gangs (`xnext`, `ynext`, `znext` vectors) and a queue for active gangs [G].
- **Measured Performance**: In a 1920x1080 projection, there are approximately 2,073,600 rays, but they intersect under 200 initial voxels, meaning over 10,000 rays start at the same voxel [S1, unofficial].
- **Strengths**: Reduces per-ray overhead, leverages spatial coherence, and is well-suited for wide images [S1, unofficial].
- **Limitations**: Splitting logic can be complex and may introduce precision errors [S1, unofficial]. Not as effective for tall, narrow images or scenes with high voxel density near the camera [G].

## Background
Ganged Raycasting was discussed in the context of voxel raycasting algorithms on GameDev Stack Exchange in April 2021 [S1, unofficial]. It is presented as a theoretical optimization for horizontal ganging, comparing its potential speedup to individual ray tracing [S1, unofficial]. The method is not associated with a specific peer-reviewed paper in the provided sources but is described as a technique for optimizing ray tracing in voxel grids by grouping rays [S1, unofficial].

## Sources
[S1] Voxel raycasting algorithm not working correctly, https://gamedev.stackexchange.com/questions/191245/voxel-raycasting-algorithm-not-working-correctly, fetched 2026-10-27 (unofficial)
