# Adaptive Image Sampling with Pixel Sharing

Also called: Adaptive Image Sampling, Adaptive image sampling optimization, adaptive sampling with synchronization

## Overview
Adaptive Image Sampling with Pixel Sharing is a parallel volume rendering optimization that reduces computational cost by casting rays only from the corners of square image regions and interpolating untraced pixels, while handling synchronization dependencies between adjacent regions [S1][S2, unofficial]. Unlike non-ray-dependent optimizations such as early ray termination, this method communicates pixel values to avoid redundant computation across processors [S1][S2, unofficial]. It sets itself apart from siblings like [Random Pixel Subsampling](1668-random-pixel-subsampling.md) by using deterministic spatial subdivision based on color variance, and from [Resolution Adaptation](3063-resolution-adaptation.md) by operating on fixed square tiles rather than global resolution changes [S1][S2, unofficial].

## How it works
**Inputs:** Image plane dimensions, volume dataset, user-defined color threshold, maximum sample region size ($w_{max}$) [S1][S2, unofficial].
**Outputs:** Final rendered image [S1].

**Data Structures:**
*   **Sample Region:** A square block of pixels [S1].
    *   `x`, `y`: Top-left pixel coordinates (integer) [G].
    *   `size`: Current side length in pixels (integer) [S1].
    *   `corners_traced`: List of color/opacity values for successfully traced corners [S1].
    *   `corners_pending`: List of corner positions currently being traced by other processors [S1].
    *   `state`: Enum { `UNTRACED`, `WAITING`, `TRACED` } [G].
*   **Task Queue:** Queue of image tiles (blocks of sample regions) assigned to processors [S1].

**Parameters:**
*   $w_{max}$: Initial side length of square sample regions in pixels. Typical value: 3 pixels [S2, unofficial].
*   $T_{color}$: User-selected color difference threshold for subdivision. Typical values: 10 (electric field), 40 (neghip), 30 (brain) [S2, unofficial].
*   $T_{density}$: Threshold for density difference interpolation along rays. Typical values: 30 (electric field), 80 (neghip), 5 (brain) [S2, unofficial].

**Steps:**
1.  **Partitioning:** Divide the image plane into square sample regions of size $w_{max} \times w_{max}$ [S1].
2.  **Corner Ray Casting:** For each sample region, cast rays only from the four corner pixels [S1]. In a parallel environment, before casting a corner ray, check if it has already been traced by an adjacent region or is currently being traced by another processor [S1]. If it is already traced, reuse the value. If it is currently being traced, exclude it from the current complexity measurement [S1].
3.  **Complexity Measurement:** Compute the color difference $D$ among the successfully traced corner pixels [S1]. Formula: $D = \max_{i,j} |C_i - C_j|$, where $C_i$ and $C_j$ are the color vectors of the traced corners [S1]. Pixels currently being traced by other processors are excluded from this calculation [S1].
4.  **Adaptation Decision:** If $D > T_{color}$, subdivide the sample region and recursively ray trace the subregions [S1]. If $D \le T_{color}$, proceed to interpolation [S1].
5.  **Interpolation:** For untraced pixels within the region, bilinearly interpolate values from the traced corner pixels [S1]. In some implementations, density differences along rays are also checked against $T_{density}$ to determine if further interpolation is valid [S2, unofficial].
6.  **Synchronization (Wait Queue):** If subdivision is required but some corner pixels are still being traced by other processors, store the region state in a local wait queue [S1]. If subdivision is not required, proceed to the next region [S1].
7.  **Completion:** After all task queues are empty, process the wait queues [S1]. For each region in the wait queue, re-evaluate complexity [S1]. If corners are still being traced, busy-wait until they are complete [S1]. Re-evaluate subdivision/interpolation logic [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_image_sampling(image_width, image_height, w_max, color_threshold, volume_data):
    # Initialize regions grid
    regions = []
    y = 0
    while y < image_height:
        x = 0
        while x < image_width:
            regions.append({
                'x': x, 'y': y, 'size': w_max,
                'corners_traced': [], 'corners_pending': [],
                'state': 'UNTRACED',
                'color_threshold': color_threshold,
                'volume_data': volume_data
            })
            x += w_max
        y += w_max

    # Process all regions
    for region in regions:
        process_region(region)

    # Handle wait queues until empty
    wait_queue = [r for r in regions if r['state'] == 'WAITING']
    while wait_queue:
        next_queue = []
        for region in wait_queue:
            # Busy wait for pending corners to complete [G]
            while len(region['corners_pending']) > 0:
                pass
            process_region(region)
            if region['state'] == 'WAITING':
                next_queue.append(region)
        wait_queue = next_queue

def process_region(region):
    # Step 2: Cast rays from corners
    for i in range(4):
        corner_pos = get_corner_position(region, i)
        # Check if already traced or being traced by another processor [G]
        if is_already_traced(corner_pos):
            region['corners_traced'].append(get_pixel_value(corner_pos))
        elif is_being_traced_by_other(corner_pos):
            region['corners_pending'].append(corner_pos)
        else:
            value = cast_ray(corner_pos, region['volume_data'])
            region['corners_traced'].append(value)
            mark_traced(corner_pos, value)

    # Step 3: Measure complexity
    if len(region['corners_traced']) < 2:
        region['state'] = 'WAITING'
        return

    color_diff = compute_color_difference(region['corners_traced'])

    # Step 4: Adaptation Decision
    if color_diff > region['color_threshold']:
        subregions = subdivide_region(region)
        for sub in subregions:
            process_region(sub)
    else:
        # Step 5: Interpolation
        interpolate_region(region, region['corners_traced'])

    # Step 6: Handle pending corners
    if region['corners_pending'] and color_diff > region['color_threshold']:
        region['state'] = 'WAITING'

def get_corner_position(region, index):
    x, y, s = region['x'], region['y'], region['size']
    if index == 0: return (x, y)
    if index == 1: return (x + s, y)
    if index == 2: return (x, y + s)
    return (x + s, y + s)

def compute_color_difference(corners):
    max_diff = 0.0
    for i in range(len(corners)):
        for j in range(i + 1, len(corners)):
            diff = abs(corners[i] - corners[j])
            if diff > max_diff:
                max_diff = diff
    return max_diff

def subdivide_region(region):
    x, y, s = region['x'], region['y'], region['size']
    half = s // 2
    return [
        {'x': x, 'y': y, 'size': half, 'corners_traced': [], 'corners_pending': [], 'state': 'UNTRACED', 'color_threshold': region['color_threshold'], 'volume_data': region['volume_data']},
        {'x': x + half, 'y': y, 'size': half, 'corners_traced': [], 'corners_pending': [], 'state': 'UNTRACED', 'color_threshold': region['color_threshold'], 'volume_data': region['volume_data']},
        {'x': x, 'y': y + half, 'size': half, 'corners_traced': [], 'corners_pending': [], 'state': 'UNTRACED', 'color_threshold': region['color_threshold'], 'volume_data': region['volume_data']},
        {'x': x + half, 'y': y + half, 'size': half, 'corners_traced': [], 'corners_pending': [], 'state': 'UNTRACED', 'color_threshold': region['color_threshold'], 'volume_data': region['volume_data']}
    ]

def interpolate_region(region, corners):
    # Bilinear interpolation from traced corners to fill region [G]
    pass

def is_already_traced(pos):
    # Standard lookup in a global traced-pixel cache [G]
    return False

def is_being_traced_by_other(pos):
    # Standard check against a global in-flight-pixel registry [G]
    return False

def get_pixel_value(pos):
    # Standard retrieval from the traced-pixel cache [G]
    return 0.0

def cast_ray(pos, volume_data):
    # Standard volume rendering step [G]
    return 0.0

def mark_traced(pos, value):
    # Standard insertion into the traced-pixel cache [G]
    pass
```

## Subtopics

### [Static Contiguous Image-Based Partitioning](11259-static-contiguous-image-based-partitioning.md)
A parallel volume rendering strategy that distributes the final image plane into disjoint, contiguous blocks (tiles) among processors, where each processor independently renders its assigned section. It solves the load imbalance and communication overhead inherent in adaptive image sampling methods by avoiding the replicated ray casting costs associated with shared pixels at partition boundaries. Unlike its parent method, Adaptive Image Sampling with Pixel Sharing, which requires complex synchronization to handle shared pixels between adaptive regions, this method uses static contiguous partitioning to ensure that shared pixels are computed only once by neighboring processors in a specific order, eliminating synchronization overhead. Choose it when strict real-time constraints prohibit waiting for shared pixels or when synchronization overhead dominates performance.

### Adaptive Sampling via Partial Subdivision
A sampling technique that reduces ray count by partially subdividing square regions based on variance, producing fewer samples than full subdivision while maintaining similar visual results [S3, unofficial]. It initializes square regions with one ray per 16x16 pixels and checks for variance among point pairs within the region [S3, unofficial]. If any points vary, it computes new samples only between the varying point pairs and takes the center sample if any points vary, refining up to one ray per 4x4 pixels [S3, unofficial]. Unlike conventional full subdivision which computes five new samples when any pair of four corner values exhibit variance, this method requires fewer samples (e.g., 31 vs 51 in an illustrated example) [S3, unofficial]. Choose it when minimizing total ray casts is prioritized over uniform adaptive refinement [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Achieved >10 frames per second on 16 processors for 256x256 resolution datasets (electric field, neghip, brain) [S2, unofficial].
*   **Strengths:** Reduces ray casting cost significantly in smooth regions; avoids replicated computation in parallel environments through pixel sharing [S1][S2, unofficial].
*   **Limitations:** Requires synchronization or waiting for shared pixels, which can introduce idle time if not managed well [S1]. Performance degrades if the threshold is set too low, causing excessive subdivision [S2, unofficial].
*   **When to use:** When the volume data has large homogeneous regions and sharp boundaries, and parallel processing is used [S1][S2, unofficial].
*   **When not to use:** When the data is uniformly complex (no smooth regions) or when strict real-time constraints prohibit waiting for shared pixels [S1].

## Background
The method was introduced by Levoy in 1990 in "Volume rendering on scalable shared-memory MIMD architectures" [S1]. It was designed for the DASH (Directory Architecture for SHared memory) Multiprocessor at Stanford University [S1]. The core idea was to avoid the cost of replicated ray tracing in parallel adaptive sampling by communicating pixel values instead [S1]. Later, Nieh and Levoy proposed a dynamic image-based partitioning scheme to reduce costs associated with pixel sharing, while other authors proposed static contiguous partitioning to completely avoid synchronization overhead [S2, unofficial]. Partial subdivision variants were explored to further reduce sample counts [S3, unofficial].

## Sources
[S1] Volume rendering on scalable shared-memory MIMD architectures, https://doi.org/10.1145/147130.147141, fetched 2026-10-25
[S2] NASA Technical Reports Server (NTRS) 19990040407: Time-Critical Volume Rendering, https://archive.org/details/NASA_NTRS_Archive_19990040407, fetched 2026-10-26 (unofficial)
[S3] Interactive Multimodal Volume Visualization for a ..., http://www.cs.unc.edu/techreports/94-040.pdf, fetched 2026-10-29 (unofficial)
