# Closest Point Propagation

Also called: Breen's algorithm variant, Closest Point Propagation for Signed-Distance Volumes, Distance Transform via FIFO Queue

## Overview
Closest Point Propagation is a heuristic-based algorithm for computing an approximate signed-distance volume and the position of the closest surface point for a voxel grid [S1, S2]. It solves the problem of filling the distance volume by propagating geometric information from an initialized "zero set" (samples known to intersect the surface) to the rest of the volume [S1, S2]. Unlike priority-queue methods that visit each sample once with $O(n \log n)$ time, this FIFO queue method may update a sample multiple times but runs in $O(n)$ time on tested surfaces because updates per sample tend toward one [S1, S2].

## How it works
**Inputs:** A 3D voxel grid of regularly spaced samples $s$ [S2]. A pre-computed zero set of samples intersecting the surface [S1, S2].
**Outputs:** A regular volume where each sample $s$ contains: $d(s)$ (distance value), $CP(s)$ (closest point vector), $sn(s)$ (sign), and $amb(s)$ (ambiguity flag) [S2].

**Data Structures:**
Each distance sample stores the following fields [S2]:
- $d(s)$: Floating-point distance value.
- $CP(s)$: 3D vector $(x, y, z)$ representing the closest point.
- $sn(s)$: Sign value (inside/outside).
- $amb(s)$: Boolean ambiguity flag.

**Algorithm Steps:**
1. **Initialization:** For all distance samples $s$ in the volume, set $d(s) = \infty$ [S1, S2].
2. **Zero Set Setup:** Identify zero set samples and compute initial $CP(s)$, $d(s)$, $sn(s)$, and $amb(s)$ based on local gradient estimates or surface intersection [S1, S2].
3. **Queue Initialization:** Create a FIFO queue $Q$ and place all zero set samples into it [S1, S2].
4. **Propagation Loop:** While $Q$ is not empty:
   a. Let $s = \text{front}(Q)$. Dequeue $s$.
   b. For each 26-neighbor $t$ of $s$:
      i. If $\|CP(s) - t\| < d(t)$: set $CP(t) = CP(s)$, $d(t) = \|t - CP(t)\|$, and enqueue $t$ onto the back of $Q$ [S1, S2].
      ii. If $amb(s) = \text{false}$, set $sn(t) = sn(s)$ [S1, S2].
5. **Post-processing for Ambiguity:** For samples marked ambiguous, examine the 26-neighbors and assign the sign held by the majority of neighbors [S1, S2].

**Formulas:**
- $\|CP(s) - t\| < d(t)$: Checks if the Euclidean distance from neighbor $t$ to the current sample's closest point $CP(s)$ is less than $t$'s current distance $d(t)$ [S1, S2].
- $d(t) = \|t - CP(t)\|$: Updates $t$'s distance to the Euclidean distance between $t$ and its newly assigned closest point $CP(t)$ [S1, S2].

**Parameters:**
- Neighbor Connectivity: 26-connectivity (all adjacent voxels in 3D) [S1, S2].
- Queue Type: Simple array-based FIFO queue [S1, S2].

**Edge Cases and Pitfalls:**
- Multiple Updates: The method may update a sample's distance multiple times, but experiments show the average number of updates per sample is 1.1 to 1.2 [S1, S2].
- Ambiguity: Sign propagation is conditional on $amb(s) = \text{false}$. Ambiguous samples require post-processing to resolve signs via majority voting among 26-neighbors [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def closest_point_propagation(volume, zero_set_indices):
    # 1. Initialization
    for s in volume:
        s.d = float('inf')
        s.CP = None
        s.sn = 0
        s.amb = False

    # 2 & 3. Zero Set Setup & Queue Initialization
    queue = []
    head = 0
    for idx in zero_set_indices:
        s = volume[idx]
        # Zero set initialization (closest point, distance, sign, ambiguity) depends on input type and is not detailed in the propagation section [S1, S2].
        s.CP = compute_closest_point(s)
        s.d = distance(s, s.CP)
        s.sn = compute_sign(s)
        s.amb = False
        queue.append(s)

    # 4. Propagation Loop
    while head < len(queue):
        s = queue[head]
        head += 1
        for t in get_26_neighbors(s):
            if distance(t, s.CP) < t.d:
                t.CP = s.CP
                t.d = distance(t, t.CP)
                queue.append(t)
            if not s.amb:
                t.sn = s.sn

    # 5. Post-processing for Ambiguity
    for s in volume:
        if s.amb:
            neighbor_signs = [t.sn for t in get_26_neighbors(s)]
            s.sn = max(set(neighbor_signs), key=neighbor_signs.count)

def compute_closest_point(s):
    # Not given in the sources.
    return None

def compute_sign(s):
    # Not given in the sources.
    return 0

def distance(a, b):
    return ((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)**0.5

def get_26_neighbors(s):
    # Returns all 26 adjacent voxels in a 3D grid.
    # Not given in the sources.
    return []
```

## Subtopics

### [Hierarchical Flood-Filling](22345-hierarchical-flood-filling.md)
A bottom-up algorithm that assigns correct signed distance values to inactive voxels outside the narrow band by propagating signs from active voxels within the narrow band. It solves the problem of determining the inside/outside topology for voxels not explicitly computed during the narrow-band construction. Unlike methods that propagate signs between nodes at the same level, this approach uses the hierarchical structure to ensure strict bottom-up propagation, avoiding cross-node propagation at the same level and reducing overhead.

## Operating characteristics
- **Time Complexity:** $O(n)$ on tested surfaces, where $n$ is the average size of the zero set according to [S1], or the number of samples in the distance volume according to [S2] [S1, S2]. This contrasts with Breen et al.'s priority-queue method which runs in $O(n \log n)$ time but visits each sample only once [S1, S2].
- **Memory Complexity:** Requires storage for $d(s)$, $CP(s)$, $sn(s)$, and $amb(s)$ per sample [S2].
- **Measured Performance:** In experiments, each distance sample was updated 1.1 times on average [S2].
- **Strengths:** Simple implementation using a standard FIFO queue; constant time access per operation; efficient for high-resolution volumes where update counts converge to 1 [S1, S2].
- **Limitations:** May require multiple passes over a sample (though rare); relies on the heuristic that neighbors share similar closest points, which may fail in highly complex or noisy geometries without sufficient resolution [S1, S2].

## Background
The algorithm is described in the context of multiresolution distance volumes for progressive surface compression [S1, S2]. It was developed as an alternative to priority-queue based distance transforms to achieve linear time complexity on typical surface data [S1, S2]. The method relies on the heuristic that the closest point of a sample will, in most cases, be geometrically close to the closest points of its neighbors [S1, S2].

## Sources
[S1] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409821/?q=volume data compression rendering, fetched 2026-10-28
[S2] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409942/?q=volume data compression rendering, fetched 2026-10-28
