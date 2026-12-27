# Greedy Strip Generation Algorithm

Also called: Baseline Greedy Strip Generation, Simple Greedy Algorithm

## Overview
The Greedy Strip Generation Algorithm converts a tetrahedral mesh into a sequence of tetrahedral strips and fans to optimize data transmission over networked systems [S1, unofficial]. It addresses the need to transmit and store large datasets efficiently by reducing the number of vertices required per tetrahedron [S1, unofficial]. Unlike triangle strips, tetrahedral strips require computing a correctly-ordered list of vertex replacements from the tetrahedra in each strip, often involving edge chain analysis [S1, unofficial]. The baseline algorithm is distinguished by its simplicity: it selects the first available unvisited neighbor without complex heuristics, serving as the foundational reference for more advanced variants [S1, unofficial].

## How it works
**Inputs:** A tetrahedral mesh defined by its face connectivity [S1, unofficial].
**Outputs:** A list of tetrahedral strips and fans, where each strip is a sequence of tetrahedra ordered to minimize vertex transmission [S1, unofficial].

**Data Structures:**
1. **Adjacency Array:** An array where the $i$-th row contains four integers identifying the four face neighbors of tetrahedron $i$ [S1, unofficial]. The convention is that the tetrahedron referred to by the first element in the $i$-th row is the tetrahedron opposite the first vertex of tetrahedron $i$ [S1, unofficial].
2. **Visit Flags:** Each tetrahedron is marked with a flag indicating whether it has been visited [S1, unofficial].
3. **Unvisited Neighbor Count:** Each tetrahedron stores an integer indicating the number of its neighbors that have not yet been visited [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Mark all tetrahedra as unvisited, and assign an integer to each indicating its number of unvisited neighbors [S1, unofficial].
2. **Start Selection:** Select the first unvisited tetrahedron from the adjacency array to serve as the start of the current strip [S1, unofficial].
3. **Greedy Extension:** Let $T_{current}$ be the last tetrahedron added to the strip [G]. Identify its unvisited neighbors [G]. If unvisited neighbors exist, choose one of them as the next member $T_{next}$ of the strip [S1, unofficial]. Mark $T_{next}$ as visited [G]. Update the unvisited neighbor counts for all neighbors of $T_{next}$ by decrementing them by one [G]. Append $T_{next}$ to the strip and set $T_{current} = T_{next}$ [G]. Repeat until $T_{current}$ has no unvisited neighbors [S1, unofficial].
4. **Reverse and Extend:** Once no unvisited neighbors remain, reverse the order of the tetrahedra in the current strip [S1, unofficial]. Seek to extend the strip by starting again at the very first tetrahedron of the reversed strip (which corresponds to the original start) [S1, unofficial]. Attempt to add new unvisited neighbors to this end [G]. If successful, continue extending [G]. If not, finalize the strip and return to Step 2 to find a new start for the next strip from the remaining unvisited tetrahedra [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_strips(adj, num_tets):
    visited = [False] * num_tets
    unvisited_neighbors = [0] * num_tets
    for i in range(num_tets):
        unvisited_neighbors[i] = len(adj[i])
    
    strips = []
    while not all(visited):
        start_idx = next(i for i, v in enumerate(visited) if not v)
        visited[start_idx] = True
        strip = [start_idx]
        current = start_idx
        
        # Forward extension
        while True:
            neighbors = [n for n in adj[current] if not visited[n]]
            if not neighbors:
                break
            nxt = neighbors[0]
            visited[nxt] = True
            for n in adj[nxt]:
                unvisited_neighbors[n] -= 1
            strip.append(nxt)
            current = nxt
            
        # Reverse and extend from the original start
        strip.reverse()
        current = strip[-1]
        while True:
            neighbors = [n for n in adj[current] if not visited[n]]
            if not neighbors:
                break
            nxt = neighbors[0]
            visited[nxt] = True
            for n in adj[nxt]:
                unvisited_neighbors[n] -= 1
            strip.append(nxt)
            current = nxt
            
        strips.append(strip)
    return strips
```

**Parameters and Performance:**
* On sample meshes, this baseline algorithm produces mean strip sizes of 9–14 tetrahedra [S1, unofficial].
* This corresponds to a transmission rate of 1.20–1.33 vertices per tetrahedron [S1, unofficial].

## Subtopics

### Edge Chain Analysis
A method for determining the correct vertex transmission order for a generated strip by analyzing the geometry of shared edges [S1, unofficial]. It distinguishes between fans (single shared edge, vertices ordered around it), sequential strips (no branches, edge chain visits intermediate vertices in order), and generalized strips (branches or shared edges indicate deviations from LRU order) [S1, unofficial].

### Heuristic Strip Generation
An improved variant of the greedy algorithm that changes the selection criterion for the next tetrahedron [S1, unofficial]. Instead of choosing the first unvisited neighbor, it selects the neighbor with the fewest unvisited neighbors [S1, unofficial]. This heuristic boosts the average strip length up to 49 tetrahedra and is typically more effective than the baseline because it helps avoid leaving isolated singleton strips in the mesh [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Performance:** The baseline algorithm yields modest compression (1.20–1.33 vertices/tetrahedron) [S1, unofficial]. Heuristic variants can significantly improve strip length (up to 49 tetrahedra) but require more complex neighbor selection logic [S1, unofficial].
* **Strengths:** Simple to implement; serves as the tetrahedral equivalent of the greedy algorithm for triangle strip generation [S1, unofficial].
* **Limitations:** Baseline performance is limited by the "first available" selection strategy, which can lead to fragmented strips and isolated singletons [S1, unofficial].

## Background
The algorithm is described as the tetrahedral equivalent of the greedy algorithm for triangle strip generation used by Akeley et al. and Evans et al. [S1, unofficial]. It was developed as part of an architecture for interactive tetrahedral volume rendering, motivated by the need to transmit and store large datasets efficiently over the Internet and other networked systems [S1, unofficial]. The work leverages tetrahedral strips and fans to eliminate the need for software sorting passes [S1, unofficial].

## Sources
[S1] An Architecture For Interactive Tetrahedral Volume Rendering, https://www.researchgate.net/publication/221257851_An_Architecture_For_Interactive_Tetrahedral_Volume_Rendering, fetched 2026-11-01 (unofficial)
