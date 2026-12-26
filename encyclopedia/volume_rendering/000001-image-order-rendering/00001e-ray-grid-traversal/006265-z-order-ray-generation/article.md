# Z-order Ray Generation

Also called: Z-order Ray Scanning, Z-order curve ray generation, ZORG (Z-order Ray Generation)

## Overview
Z-order Ray Generation (ZORG) is a hardware-oriented method that generates pixel coordinates and ray directions by traversing the image plane along a Z-order (Morton) curve rather than in row-major order [S1]. It clusters four adjacent rays into Ray Packets (RPs) to enhance spatial locality, thereby increasing traversal path similarity and data access overlap for occupancy grids and feature vectors compared to row-order scanning [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Image dimensions and the current state of the Z-order counter [S1].
*   **Output:** Four sets of pixel coordinates $(X, Y)$ and their corresponding ray directions (origin and direction vectors) forming a single Ray Packet (RP) [S1].

**Data Structures:**
*   **Z-order Counter:** A 22-bit unsigned integer counter [S1].
*   **Pixel Coordinates:** Two 11-bit binary values, $CX$ (X-coordinate) and $CY$ (Y-coordinate), derived from the counter [S1].

**Steps:**
1.  **Increment Counter:** The 22-bit counter is incremented to generate the next value in the Z-order sequence [S1].
2.  **Bit Partitioning:** The counter output, denoted as $FC$, is partitioned into even and odd bits to form the X and Y coordinates [S1]. $CX$ is formed by the even bits of $FC$ (bits 0, 2, 4, ..., 20) and $CY$ is formed by the odd bits of $FC$ (bits 1, 3, 5, ..., 21) [S1]. This reverses the Morton encoding to retrieve spatial coordinates from the linear Z-order index [S1].
3.  **Ray Direction Computation:** Using the generated $(CX, CY)$ coordinates, the ray origin and direction are computed for each of the four rays in the packet [S1].
4.  **Culling:** The generated rays are passed to an AABB Tester (ABT) to discard rays that fail to intersect objects [S1].
5.  **Packet Assembly:** The remaining rays are assembled into an RP and processed by the Hierarchical Ray Marching (HRM) framework [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def zorder_ray_generation(counter_width=22, packet_size=4):
    """
    Generates ray coordinates for a packet of rays using Z-order traversal.
    """
    counter = 0
    rays = []
    
    for _ in range(packet_size):
        z_index = counter
        
        # Extract even bits for X
        cx = 0
        bit_pos = 0
        temp_z = z_index
        while temp_z > 0:
            if temp_z & 1:
                cx |= (1 << bit_pos)
            temp_z >>= 2
            bit_pos += 1
            
        # Extract odd bits for Y
        cy = 0
        bit_pos = 0
        temp_z = z_index >> 1
        while temp_z > 0:
            if temp_z & 1:
                cy |= (1 << bit_pos)
            temp_z >>= 2
            bit_pos += 1
            
        # Ray direction computation depends on the external camera projection model.
        # The sources do not specify the exact geometric mapping or projection math [G].
        direction = None 
        
        ray = {
            'pixel_x': cx,
            'pixel_y': cy,
            'direction': direction
        }
        rays.append(ray)
        
        counter += 1
        
    return rays
```

**Parameters:**
*   **Counter Width:** 22 bits [S1].
*   **Coordinate Bit Width:** 11 bits per axis [S1].
*   **Packet Size:** 4 rays per Ray Packet (RP) [S1].

**Edge Cases and Pitfalls:**
*   **Non-Power-of-Two Dimensions:** For image dimensions that are not powers of two (e.g., 800x800), the Z-order curve extends beyond valid image boundaries, producing out-of-bounds coordinates before re-entering the valid region [S1]. The hardware analyzes the correlation between out-of-bounds positions and their subsequent re-entry points to preemptively correct coordinates [S1].

## Operating characteristics
*   **Locality:** Z-order scanning provides greater traversal path similarity and increased data access overlap to the occupancy grid, feature vectors, and MLP weights compared to row-order scanning [S1].
*   **Performance:** Z-order ray scanning reduces Estimated Memory Accesses (EMAs) by 65.4% compared to row-order scanning [S1].
*   **Hardware Efficiency:** The method is designed for microarchitectural implementation, utilizing a simple 22-bit counter and bit-partitioning logic, which is efficient for on-chip data reuse [S1].
*   **Limitations:** The irregular pattern of Z-order traversal may complicate simple sequential memory access patterns if not carefully managed by the scheduler [S1].

## Background
Z-order Ray Generation was introduced as part of an energy-efficient edge coprocessor for neural rendering with explicit data reuse strategies [S1]. It was developed to address the inefficiencies of row-order scanning in ray packet processing, specifically targeting spatial locality optimization to enhance on-chip data reuse [S1]. The method is integrated into a scheduler that clusters rays into Ray Packets (RPs) and processes them using a Hierarchical Ray Marching (HRM) framework [S1].

## Sources
[S1] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
