# Interval Table for Isosurface Extraction

Also called: Fast Implementation, TetIndex

## Overview
The Interval Table is a pre-processing data structure that maps scalar value intervals to tetrahedron IDs, enabling the extraction algorithm to skip tetrahedra whose function span does not contain the target isovalue [S1, unofficial]. It replaces exhaustive mesh traversal with a direct lookup based on scalar ranges, drastically reducing the number of visited tetrahedra per extraction [S1, unofficial].

## How it works
**Inputs:** A tetrahedral mesh with scalar values at vertices; a global scalar range $[F_{min}, F_{max}]$; a table resolution $N$ [S1, unofficial].
**Outputs:** A data structure allowing retrieval of candidate tetrahedra for any isovalue $v$ [S1, unofficial].

**Data Structures:**
The structure is implemented as a class `TetIndex` containing protected member variables for bounds (global min/max), resolution (table size), and the table itself, which is a `vector<vector<int>>` (vector of vectors of tetrahedron IDs) [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Call `TetIndex::setBounds()` with the global minimum and maximum of the scalar field [S1, unofficial]. Call `TetIndex::setResolution()` with the desired table size (e.g., 500) [S1, unofficial].
2. **Construction (Pre-processing):** Iterate over all tetrahedra in the input mesh [S1, unofficial]. For each tetrahedron, compute its function span $[t_{min}, t_{max}]$ [S1, unofficial]. Call `TetIndex::addTet()` with the tetrahedron ID and its span to insert the ID into all relevant intervals in the table [S1, unofficial].
3. **Query (Runtime):** Given an isovalue, call `TetIndex::getCandidates(isovalue)` to retrieve a pointer to the vector of tetrahedron IDs that intersect the isovalue [S1, unofficial].
4. **Extraction:** In `IsoSurfacer::FastExtraction()`, iterate only over the tetrahedra returned by `getCandidates()` instead of the entire mesh [S1, unofficial].

**Formulas:**
The interval index $k$ for a scalar value $s$ is calculated as:
$$ k = \left\lfloor \frac{s - F_{min}}{F_{max} - F_{min}} \times N \right\rfloor $$
The result is clamped to the valid range $[0, N-1]$ [G].

**Parameters:**
Resolution $N$: The number of intervals in the table. A reasonable value is 500 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Range:** If $F_{min} == F_{max}$, division by zero occurs in the index calculation. Guard against this by checking if the range is zero and handling it as a special case (e.g., assigning all tetrahedra to bucket 0) [G].
- **Boundary Precision:** Floating-point inaccuracies may cause a scalar exactly equal to $F_{max}$ to map to index $N$. The clamping logic in the index calculation prevents out-of-bounds access [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class TetIndex:
    def __init__(self):
        self.F_min = 0.0
        self.F_max = 0.0
        self.N = 500
        self.table = []

    def setBounds(self, F_min, F_max):
        self.F_min = F_min
        self.F_max = F_max

    def setResolution(self, N):
        self.N = N
        self.table = [[] for _ in range(N)]

    def _get_interval_index(self, scalar):
        if self.F_max == self.F_min:
            return 0
        if scalar <= self.F_min:
            return 0
        if scalar >= self.F_max:
            return self.N - 1
        index = math.floor((scalar - self.F_min) / (self.F_max - self.F_min) * self.N)
        return max(0, min(self.N - 1, index))

    def addTet(self, tet_id, t_min, t_max):
        idx_start = self._get_interval_index(t_min)
        idx_end = self._get_interval_index(t_max)
        for k in range(idx_start, idx_end + 1):
            self.table[k].append(tet_id)

    def getCandidates(self, isovalue):
        idx = self._get_interval_index(isovalue)
        return self.table[idx]

def FastExtraction(tet_index, isovalue):
    candidates = tet_index.getCandidates(isovalue)
    for tet_id in candidates:
        # Process tetrahedron tet_id
        pass
```

## Subtopics

### [Tetrahedron Range Skip Optimization](6982-tetrahedron-range-skip-optimization.md)
A pruning technique that stores range information directly within the multiresolution mesh hierarchy to enable immediate local traversal decisions, skipping subdivision of tetrahedra whose range does not contain the isovalue.

## Operating characteristics
- **Performance:** Drastically reduces the number of visited tetrahedra compared to naive linear search or standard neighbor traversal, yielding faster extraction times than VTK's standard implementation for suitable datasets [S1, unofficial].
- **Strengths:** Simple implementation, fast query time, effective for uniform scalar distributions [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **Complexity:** Time and memory complexity are not given in the sources [S1, unofficial].
- **Out-of-core:** Not given in the sources [S1, unofficial].

## Background
The Interval Table, referred to as "Fast Implementation" or "TetIndex" in educational contexts, was introduced as part of a visualization exercise for isosurface extraction [S1, unofficial]. It was designed to demonstrate how pre-processing scalar ranges can optimize the search space for isosurface algorithms, specifically beating the performance of standard VTK implementations in controlled exercises [S1, unofficial].

## Sources
[S1] Julien Tierny - Visualization Exercise - Isosurface Extraction, https://julien-tierny.github.io/visualizationExerciseIso.html, fetched 2026-10-30 (unofficial)
