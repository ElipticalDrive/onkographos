# Multi-scale Voxel Hashing

Also called: Multi-scale voxel representation, Voxel hashing with merging

## Overview
Multi-scale Voxel Hashing is a sparse 3D representation algorithm for mobile Augmented Reality (AR) that converts sparse 3D point clouds from Visual-Inertial Odometry (VIO) systems into a hierarchical voxel structure [S1, unofficial]. It solves the problem of high memory footprint and inefficient collision detection inherent in uniform voxel grids by using spatial hashing and bottom-up merging to create variable-sized voxels [S1, unofficial]. It sets itself apart from uniform sparse voxel storage by allowing non-uniform voxel dimensions ($l_x, l_y, l_z$) and from SVO-based methods by relying on a flat hash table with linked lists rather than a tree structure, prioritizing real-time insertion and collision detection over surface reconstruction [S1, unofficial].

## How it works
**Inputs:** A stream of 3D points $(X, Y, Z)$ in world coordinates from a VIO system (e.g., ARKit/ARCore) [S1, unofficial].
**Outputs:** A hash table mapping integer keys to linked lists of voxel entries [S1, unofficial].

**Data Structures:**
1.  **Hash Table:** An array of size $n$. Each slot contains a pointer to a linked list of voxel entries to handle collisions [S1, unofficial].
2.  **Voxel Entry (Non-uniform):** A 7-tuple `{x, y, z, lx, ly, lz, d}` stored in 10 bytes: 3 bytes for integer coordinates $(x, y, z)$, 3 bytes for scale levels $(l_x, l_y, l_z)$, and 4 bytes for density $d$ (point count) [S1, unofficial].
3.  **Voxel Entry (Uniform):** A 5-tuple `{x, y, z, l, d}` where $l_x=l_y=l_z=l$ [S1, unofficial].

**Numbered Steps:**
1.  Scale input 3D point coordinates by multiplying by $S$, then round to obtain integer components [S1, unofficial].
2.  Compute hash key $H(x, y, z)$ for each rounded point [S1, unofficial].
3.  Access the linked list at the computed hash table slot index [S1, unofficial].
4.  Perform a linear search through the list to check if the point is already encompassed by an existing voxel [S1, unofficial].
5.  If a voxel is found, stop processing this point (the point is implicitly represented by the existing voxel) [S1, unofficial].
6.  If not found, create a new voxel entry at the smallest scale level ($l_x=l_y=l_z=0$) and insert it at the end of the linked list [S1, unofficial].
7.  After insertion, perform bottom-up merging of neighboring voxels to reduce total memory footprint [S1, unofficial].

**Formulas:**
*   Hash Key: $H(x, y, z) = (x \cdot p_1 \oplus y \cdot p_2 \oplus z \cdot p_3) \pmod n$, where $x, y, z$ are scaled integer coordinates, $p_1, p_2, p_3$ are large prime numbers, $n$ is the hash table size, and $\oplus$ is the bitwise XOR operator [S1, unofficial].
*   Merged Density: $d_{\text{new}} = \sum d_{\text{constituents}}$ [S1, unofficial].

**Parameters:**
*   $S$: Scaling integer for coordinate conversion. Typical value $S=100$ maps meters to 1cm voxels [S1, unofficial].
*   $n$: Hash table size [G].
*   $p_1, p_2, p_3$: Large prime numbers for hashing [G].
*   $d_{\text{thresh}}$: Density threshold to filter outliers during collision computation. Typical value $d < 50$ [S1, unofficial].
*   $m_v$: Minimum voxel size determined by scene depth $D$: $D < 0.75\text{m} \rightarrow 2\text{cm}$; $0.75\text{m} \le D < 1\text{m} \rightarrow 4\text{cm}$; $D \ge 1\text{m} \rightarrow 8\text{cm}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Hash collisions occur when multiple distinct voxels map to the same hash key; handled by storing a linked list of voxel entries at each hash table slot [S1, unofficial].
*   Uniform merging (requiring all 8 neighbors) is inefficient for surface data where the interior is invisible and is discarded [S1, unofficial].
*   Non-uniform merging is preferred: merge 4 voxels that share the same $z$-level ($l_z$) but differ in $x$ and $y$ levels by 1, forming a $2 \times 2$ block. New voxel has $l_x' = \max(l_x)$, $l_y' = \max(l_y)$, $l_z' = l_z$ [S1, unofficial].
*   Ambiguous merge choices (e.g., at plane intersections) occur when multiple valid merge sets exist; the algorithm chooses one option arbitrarily and ignores others [S1, unofficial].
*   Axis-aligned voxels fail to merge effectively if not aligned with room orientation (e.g., walls not parallel to $X/Y/Z$) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
P1, P2, P3 = 1000003, 1000033, 1000037 # Large primes [G]
N = 1000000                            # Hash table size [G]
S = 100                                # Scaling factor [S1, unofficial]

class Voxel:
    def __init__(self, x, y, z, lx, ly, lz, d):
        self.x, self.y, self.z = x, y, z
        self.lx, self.ly, self.lz = lx, ly, lz
        self.d = d
        self.next = None

def hash_key(x, y, z):
    """Compute hash key using primes and modulo [S1, unofficial]."""
    return ((x * P1) ^ (y * P2) ^ (z * P3)) % N

def voxel_contains(v, px, py, pz):
    """Check if point (px,py,pz) is within voxel bounds [S1, unofficial]."""
    return (v.x <= px < v.x + (1 << v.lx) and
            v.y <= py < v.y + (1 << v.ly) and
            v.z <= pz < v.z + (1 << v.lz))

def lookup_voxel(hash_table, x, y, z, lx, ly, lz):
    """Find voxel with exact coordinates and levels in hash table [G]."""
    key = hash_key(x, y, z)
    curr = hash_table[key]
    while curr:
        if curr.x == x and curr.y == y and curr.z == z and \
           curr.lx == lx and curr.ly == ly and curr.lz == lz:
            return curr
        curr = curr.next
    return None

def remove_voxel(hash_table, voxel):
    """Remove voxel from its linked list [G]."""
    key = hash_key(voxel.x, voxel.y, voxel.z)
    curr = hash_table[key]
    prev = None
    while curr:
        if curr is voxel:
            if prev:
                prev.next = curr.next
            else:
                hash_table[key] = curr.next
            return True
        prev = curr
        curr = curr.next
    return False

def insert_point(hash_table, x, y, z, lx, ly, lz, d):
    """Insert point or return existing voxel [S1, unofficial]."""
    key = hash_key(x, y, z)
    curr = hash_table[key]
    while curr:
        if voxel_contains(curr, x, y, z):
            return curr
        curr = curr.next

    new_voxel = Voxel(x, y, z, lx, ly, lz, d)
    if not hash_table[key]:
        hash_table[key] = new_voxel
    else:
        tail = hash_table[key]
        while tail.next:
            tail = tail.next
        tail.next = new_voxel

    try_merge(hash_table, new_voxel)
    return new_voxel

def try_merge(hash_table, voxel):
    """Attempt non-uniform bottom-up merging [S1, unofficial]."""
    # Locate 3 buddy voxels using integer division and multiplication on coordinates [S1, unofficial]
    # XOR is used here as it is mathematically equivalent for power-of-2 grid buddy allocation
    bx1 = voxel.x ^ (1 << voxel.lx)
    by1 = voxel.y ^ (1 << voxel.ly)

    b1 = lookup_voxel(hash_table, bx1, voxel.y, voxel.z, voxel.lx, voxel.ly, voxel.lz)
    b2 = lookup_voxel(hash_table, voxel.x, by1, voxel.z, voxel.lx, voxel.ly, voxel.lz)
    b3 = lookup_voxel(hash_table, bx1, by1, voxel.z, voxel.lx, voxel.ly, voxel.lz)

    if b1 and b2 and b3:
        # Merge successful: form 2x2 block at next level
        new_lx = voxel.lx + 1
        new_ly = voxel.ly + 1
        new_lz = voxel.lz
        # Align coordinates to new grid
        new_x = voxel.x & ~(1 << voxel.lx)
        new_y = voxel.y & ~(1 << voxel.ly)
        new_z = voxel.z
        new_d = voxel.d + b1.d + b2.d + b3.d

        # Remove old 4 voxels
        remove_voxel(hash_table, voxel)
        remove_voxel(hash_table, b1)
        remove_voxel(hash_table, b2)
        remove_voxel(hash_table, b3)

        # Insert merged voxel
        insert_point(hash_table, new_x, new_y, new_z, new_lx, new_ly, new_lz, new_d)
```

## Subtopics

### Room Orientation Alignment
A preprocessing step that rotates 3D points so that room axes align with voxel axes, improving merging efficiency for planar structures [S1, unofficial]. It guides the user to scan vertical surfaces, uses RANSAC on 3D points to estimate a vertical plane perpendicular to the ground, estimates ground orientation via motion sensing hardware (gravity), and if vertical plane inliers exceed a threshold, uses the plane's normal as the new X-axis while keeping the Y-axis opposite to gravity [S1, unofficial].

### Voxel Collision Detection
A real-time collision detection method between digital objects (represented as bounding boxes/cylinders) and the voxel map [S1, unofficial]. It checks for box-box overlap requiring 6 comparisons per voxel and registers a collision when the count of collided voxels exceeds a threshold (e.g., 10) [S1, unofficial]. It filters out voxels close to the object's support plane to prevent unintended collisions with feature points on the ground or table [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Insertion is $O(1)$ average case for hashing, but linear in the worst case for hash collisions due to linked list traversal [S1, unofficial]. Merging requires constant-time neighbor checks per voxel but depends on hash table lookup costs [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of non-empty voxels [S1, unofficial].
*   **Performance:** Tested on iPhone 8 with ARKit, processing dozens to hundreds of points per frame in real time [S1, unofficial].
*   **Strengths:** Small memory footprint, real-time processing, efficient collision detection [S1, unofficial].
*   **Limitations:** Axis-aligned voxels may fail to merge if not aligned with room orientation; hash collisions require linked lists; interior surfaces are not represented well due to non-uniform merging [S1, unofficial].

## Background
Developed for mobile AR applications (ARKit/ARCore) to address the lack of collision detection and avoidance in early mobile AR systems [S1, unofficial]. It builds on spatial hashing techniques used in prior work [21] and extends them with bottom-up merging to reduce memory footprint [S1, unofficial].

## Sources
[S1] CVPR 2018 Open Access Repository, https://openaccess.thecvf.com/content_cvpr_2018_workshops/w30/html/Xu_Multi-Scale_Voxel_Hashing_CVPR_2018_paper.html, fetched 2026-10-30 (unofficial)
