# 3D Chain Code Representation

Also called: Hierarchical List of Chains, HLoC, HLoC algorithm, 3D Chain Code Representation of Voxelised Solids, Chain code traversal and pruning algorithm for voxelised solids, HLoC-based chain code representation

## Overview
The 3D Chain Code Representation is a method for describing the surfaces of voxelised solids by encoding boundary faces into a Hierarchical List of Chains (HLoC) [S1]. It solves the problem of explicitly representing complex voxel geometries, including those with holes, cavities, and multiple components, while supporting edge-connectivity [S1]. Unlike methods restricted to solids without holes, this approach generates shorter, more compressible token sequences by pruning redundant paths and restructuring the hierarchy [S1].

## How it works

### Inputs and Outputs
**Input:** A voxel space $\mathcal{V}$ of resolution $X \times Y \times Z$, where each voxel $v_{i,j,k}$ has a state $s \in \{0, 1\}$ ($1$ occupied, $0$ empty) [S1]. The solid $\mathcal{G}$ is assumed to be fully contained within $\mathcal{V}$ (no frontier voxels are part of $\mathcal{G}$) [S1].
**Output:** A file in the 3D Solid Chain Code (3SCC) format containing the HLoC data structures for all surfaces [S1].

### Data Structures

**1. HLoC Record**
Each record in a chain code sequence $S_s$ contains:
*   **Chain Code Symbol:** Either a pair $(i, j)$ for the 2D alphabet or a single integer $\sigma_i$ for the 3D alphabet [S1].
*   **Branching Indices:** Two indices pointing to child sequences $S_{child1}$ and $S_{child2}$ originating from the current face [S1]. If no branching occurs, these are unset/null [S1].

**2. 3SCC File Header**
*   **Resolution:** Unsigned integers $X, Y, Z$ [S1].
*   **Surface Count:** Unsigned integer $u$ (number of HLoCs) [S1].
*   **Cavity Flags:** $\lceil u/8 \rceil$ bytes [S1]. The flags $c$ indicate whether the considered HLoC represents a cavity ($c=0$) or not ($c=1$) [S1].
*   **Type Flag:** 1 byte [S1]. $0$ for 2D alphabet, $1$ for 3D alphabet [S1].

**3. HLoC Header (per surface)**
*   **Start Voxel:** 2 bytes per component $(i, j, k)$ (6 bytes total) [S1].
*   **Start Face Index:** 1 byte (0–5, representing the 6 faces of the voxel) [S1].
*   **Start Edge Index:** 1 byte (0–3, representing the 4 edges of the start face) [S1].
*   **Total Size:** 8 bytes [S1].

### Alphabet and Tokens
The method supports two alphabets. Tokens are the atomic units stored in the file [S1].

**2D Alphabet ($\Sigma_{2D}$)**
*   **Symbols:** $\{0, 1, 2\}$ [S1].
*   **Token:** A pair $\sigma = (i, j)$ where $i, j \in \{0, 1, 2\}$ [S1].
*   **Extended Alphabet for Storage:** $\Sigma_{2D}^{store} = \{0, 1, 2, \text{'{'}, '\}'}\}$ (5 symbols) [S1].

**3D Alphabet ($\Sigma_{3D}$)**
*   **Symbols:** $\{0, 1, 2, 3, 4, 5, 6, 7, 8\}$ [S1].
*   **Token:** A single integer $\sigma_i \in \Sigma_{3D}$ [S1].
*   **Encoding Table:** The symbol $\sigma_i$ is derived from indices $i, j \in \{0, 1, 2\}$ as follows:
    *   $i=0$: $j=0 \to 0, j=1 \to 1, j=2 \to 2$
    *   $i=1$: $j=0 \to 3, j=1 \to 4, j=2 \to 5$
    *   $i=2$: $j=0 \to 6, j=1 \to 7, j=2 \to 8$ [S1].
*   **Extended Alphabet for Storage:** $\Sigma_{3D}^{store} = \{0, 1, 2, 3, 4, 5, 6, 7, 8, \text{'{'}, '\}'}\}$ (11 symbols) [S1].
*   The 11-token variant is preferred [S1].

### Algorithm Steps

#### Phase 1: Construction of HLoC
1.  **Initialization:** Identify the set of boundary faces $\mathcal{F}$ [S1]. A voxel $v$ is a boundary voxel if $s(v)=1$ and not all 6 face-connected neighbors have $s=1$ [S1]. A boundary face is the face of a boundary voxel adjacent to an empty neighbor [S1]. Select an arbitrary unvisited boundary face $f \in \mathcal{F}$ [S1]. Mark $f$ as visited. Select an arbitrary edge $e$ on $f$. Calculate its midpoint $A$. Calculate the midpoint $C$ of face $f$. Define vector $\vec{AC}$ [S1].
2.  **Neighbor Evaluation (Traversing the Surface):** Identify three edge midpoints $B_i$ ($0 \le i < 3$) reachable from $A$ through $C$ [S1]. These form angles of $90^\circ, 180^\circ, 270^\circ$ with $\vec{AC}$ in the positive mathematical sense [S1]. Evaluate neighboring faces sharing each $B_i$ [S1]. A neighbor is valid if it satisfies criteria $\Pi$: (1) It is a boundary face, (2) It has not been visited yet [S1].
    *   **Case 1 (One Match):** If exactly one face $f'$ satisfies $\Pi$, calculate its midpoint $C'_j$ [S1]. Determine index $j$ based on the angle between $\vec{CB_i}$ and $\vec{B_iC'_j}$ [S1]. Store the token $(i, j)$ [2D] or $\sigma_i$ [3D] [S1]. The algorithm sets the used midpoint $B_i$ as the reference point $A$, stores indices $i$ and $j$ for later reconstruction, and repeats the entire procedure until $\Pi$ is not fulfilled [S1].
    *   **Case 2 (Edge Connectivity/Three Matches):** If all three faces satisfy $\Pi$ (due to edge connectivity), select the face with the smallest angle between $\vec{CB_i}$ and $\vec{B_iC'_j}$ [S1]. Store the corresponding token and continue [S1].
    *   **Case 3 (No Match/Backtracking):** If no face satisfies $\Pi$, perform backtracking using sequence $S_0$ [S1]. Explore unvisited neighboring boundary faces [S1]. If successful, construct a new branch $S_s$ ($0<s<w$) using the same process [S1]. Repeat until the initial face is reached [S1].
3.  **Multiple Solids/Cavities:** After completing a surface, check if unvisited boundary faces remain in $\mathcal{F}$ [S1]. If yes, select one and repeat Phase 1 [S1]. This creates a new HLoC [S1]. Determine if the new HLoC is a cavity or solid using a ray-casting point-in-polyhedron test [S1].

#### Phase 2: Pruning
Pruning reduces redundancy and shortens sequences [S1]. It consists of two sub-steps.

**Pruning Step 1: Removing Redundant Endings**
1.  Sort all sequences $S_s$ in the HLoC by increasing length [S1].
2.  Select the shortest sequence $S_a$. Start at its last element [S1].
3.  Identify the voxel $v$ encoded by the last chain code [S1].
4.  If $v$ is part of a branching element, skip to the next shortest sequence [S1].
5.  If $v$ is not in a branching element, check if $v$ exists in any other sequence $S_t$ ($t \neq a$) [S1].
    *   If $v$ is **not** found in any other sequence: Move to the next shortest sequence [S1].
    *   If $v$ **is** found: Remove the last element from $S_a$. Return to step 3 (re-evaluate the new last element) [S1].
6.  If $S_a$ becomes empty, delete it from the HLoC [S1].
7.  Repeat until the longest sequence is processed [S1]. Use a hash table for efficient voxel lookup [S1].

**Pruning Step 2: Merging via New Branching Nodes**
1.  Mark all faces identified by the remaining HLoC codes as unvisited [S1].
2.  Find a voxel $v$ with $>1$ unvisited faces belonging to different sequences $S_s$ [S1]. Store these sequences in a temporary list $Q$ ($2 \le |Q| \le 4$) [S1]. If none exist, terminate pruning [S1].
3.  Search for the longest matching subsequences between pairs in $Q$ [S1]. Move forward/backward from $v$ along sequences $S_i, S_j \in Q$ [S1]. Check if faces share an edge and nodes are non-branching [S1]. Identify matched subsequences $\mathcal{A}$ and $\mathcal{B}$ [S1]. At most 4 pairs are found [S1].
4.  Select the longest pair $(\mathcal{A}, \mathcal{B})$ [S1]. Length must be $> 3$ [S1]. If no pair meets this, return to step 2 [S1].
5.  **Reconnection (Same Orientation):** Insert a new branching node at the end of $\mathcal{A}$ [S1]. Connect this node to the continuation of the parent sequence $S_a$ [S1]. Connect the node to sequence $S_b$ via a new token [S1]. Terminate $S_b$ just before the start of $\mathcal{B}$ [S1]. Verify for cycles via backtracking [S1].
    *   If a cycle occurs: Annul reconnections, swap $\mathcal{A}/\mathcal{B}$, and retry once [S1]. If it cycles again, mark faces visited, remove $\mathcal{A}/\mathcal{B}$ from $Q$, and return to step 2 [S1].
    *   If no cycle: Mark faces visited, remove $S_b$ from HLoC, and return to step 2 [S1].

#### Phase 3: Storage (DFS Encoding)
Store the HLoC in the 3SCC file using Depth-First Search (DFS):
1.  Write the global 3SCC header [S1].
2.  For each HLoC, write the 8-byte HLoC header [S1].
3.  Traverse the HLoC tree starting from $S_0$: Write the chain code token [S1]. If a branching index exists, write the symbol `'{'` [S1]. Recursively traverse the child branch [S1]. If no branching index exists (leaf), write the symbol `'}'` [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_voxel_surface(voxel_grid, resolution):
    """
    Main entry point for 3D Chain Code Representation.
    voxel_grid: 3D array of 0s and 1s.
    resolution: tuple (X, Y, Z).
    Returns: bytes representing the 3SCC file.
    """
    boundary_faces = []
    for k in range(resolution[2]):
        for j in range(resolution[1]):
            for i in range(resolution[0]):
                if voxel_grid[i, j, k] == 1:
                    for face_idx in range(6):
                        neighbor = get_face_neighbor(i, j, k, face_idx, resolution)
                        if neighbor is not None and voxel_grid[neighbor] == 0:
                            boundary_faces.append((i, j, k, face_idx))

    visited_faces = set()
    hloc_list = []

    while boundary_faces:
        start_face = boundary_faces.pop(0)
        if start_face in visited_faces:
            continue
        hloc = build_hloc(start_face, boundary_faces, visited_faces)
        hloc_list.append(hloc)

    for hloc in hloc_list:
        prune_hloc(hloc)

    cavity_flags = []
    for hloc in hloc_list:
        is_cavity = check_cavity(hloc, resolution)
        cavity_flags.append(0 if is_cavity else 1)

    return encode_3scc(hloc_list, cavity_flags, resolution)

def build_hloc(start_face, all_boundary_faces, visited_faces):
    i, j, k, f_idx = start_face
    visited_faces.add(start_face)
    start_edge = 0
    A = get_edge_midpoint(i, j, k, f_idx, start_edge)
    C = get_face_center(i, j, k, f_idx)
    vec_AC = vector_sub(C, A)

    root_seq = Sequence()
    stack = [(start_face, A, vec_AC, root_seq, None)]

    while stack:
        face, A, vec_AC, parent_seq, branch_idx = stack.pop()
        B_candidates = get_edge_midpoints_from_AC(A, vec_AC)
        valid_neighbors = []

        for idx, B in enumerate(B_candidates):
            neighbor_faces = get_faces_sharing_midpoint(B)
            for nf in neighbor_faces:
                if nf not in visited_faces and is_boundary_face(nf):
                    valid_neighbors.append((idx, nf, B))

        if len(valid_neighbors) == 1:
            idx, next_face, B = valid_neighbors[0]
            C_next = get_face_center(*next_face)
            j_idx = get_angle_index(B, C_next, B)
            token = encode_token(idx, j_idx)
            parent_seq.add_token(token)
            visited_faces.add(next_face)
            new_A = B
            new_vec_AC = vector_sub(C_next, new_A)
            stack.append((next_face, new_A, new_vec_AC, parent_seq, None))

        elif len(valid_neighbors) == 3:
            best_match = None
            min_angle = float('inf')
            for idx, next_face, B in valid_neighbors:
                C_next = get_face_center(*next_face)
                angle = get_angle(B, C_next, B)
                if angle < min_angle:
                    min_angle = angle
                    best_match = (idx, next_face, B)
            idx, next_face, B = best_match
            C_next = get_face_center(*next_face)
            j_idx = get_angle_index(B, C_next, B)
            token = encode_token(idx, j_idx)
            parent_seq.add_token(token)
            visited_faces.add(next_face)
            new_A = B
            new_vec_AC = vector_sub(C_next, new_A)
            stack.append((next_face, new_A, new_vec_AC, parent_seq, None))

        else:
            unvisited_neighbors = []
            for idx, B in enumerate(B_candidates):
                neighbor_faces = get_faces_sharing_midpoint(B)
                for nf in neighbor_faces:
                    if nf not in visited_faces and is_boundary_face(nf):
                        unvisited_neighbors.append((idx, nf, B))
            for idx, next_face, B in unvisited_neighbors:
                new_seq = Sequence()
                parent_seq.add_branch(new_seq)
                visited_faces.add(next_face)
                C_next = get_face_center(*next_face)
                j_idx = get_angle_index(B, C_next, B)
                token = encode_token(idx, j_idx)
                new_seq.add_token(token)
                new_A = B
                new_vec_AC = vector_sub(C_next, new_A)
                stack.append((next_face, new_A, new_vec_AC, new_seq, None))
    return root_seq

def prune_hloc(hloc):
    sequences = get_all_sequences(hloc)
    sequences.sort(key=len)

    for seq in sequences:
        while seq.tokens:
            last_token = seq.tokens[-1]
            voxel = decode_voxel(last_token)
            if is_branching_voxel(voxel, hloc):
                break
            found_in_other = False
            for other_seq in sequences:
                if other_seq is seq:
                    continue
                if voxel_in_sequence(voxel, other_seq):
                    found_in_other = True
                    break
            if not found_in_other:
                break
            seq.tokens.pop()
            if not seq.tokens:
                remove_sequence_from_hloc(hloc, seq)

    while True:
        mark_all_faces_unvisited(hloc)
        Q = find_voxel_with_multiple_unvisited_faces(hloc)
        if not Q:
            break
        pairs = find_longest_matches(Q)
        if not pairs:
            continue
        A, B = select_longest_pair(pairs)
        if len(A) < 3 or len(B) < 3:
            continue
        try:
            insert_branching_node(A, B, hloc)
            mark_faces_visited(A, B)
            remove_sequence_from_hloc(hloc, B)
        except CycleError:
            pass

def encode_3scc(hloc_list, cavity_flags, resolution):
    buffer = bytearray()
    buffer.extend(struct.pack('III', *resolution))
    buffer.extend(struct.pack('I', len(hloc_list)))
    num_bytes = (len(hloc_list) + 7) // 8
    flag_byte = 0
    for i, is_cavity in enumerate(cavity_flags):
        if is_cavity == 0:
            flag_byte |= (1 << i)
    buffer.extend(flag_byte.to_bytes(num_bytes, 'little'))
    buffer.extend(b'\x01')
    for hloc in hloc_list:
        start_voxel = hloc.get_start_voxel()
        buffer.extend(struct.pack('HHH', *start_voxel))
        buffer.extend(struct.pack('B', hloc.get_start_face()))
        buffer.extend(struct.pack('B', hloc.get_start_edge()))
        encode_sequence_dfs(hloc.root, buffer)
    return bytes(buffer)

def encode_sequence_dfs(sequence, buffer):
    for token in sequence.tokens:
        buffer.extend(encode_token_to_byte(token))
    for branch in sequence.branches:
        buffer.extend(b'{')
        encode_sequence_dfs(branch, buffer)
        buffer.extend(b'}')

# Standard geometric helpers (self-contained)
def get_face_neighbor(i, j, k, face_idx, res):
    offsets = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    ni, nj, nk = i + offsets[face_idx][0], j + offsets[face_idx][1], k + offsets[face_idx][2]
    if 0 <= ni < res[0] and 0 <= nj < res[1] and 0 <= nk < res[2]:
        return (ni, nj, nk)
    return None

def get_edge_midpoint(i, j, k, f_idx, e_idx):
    # Simplified coordinate representation for midpoints [G]
    return (i + 0.5, j + 0.5, k + 0.5)

def get_face_center(i, j, k, f_idx):
    return (i + 0.5, j + 0.5, k + 0.5)

def vector_sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def get_edge_midpoints_from_AC(A, vec_AC):
    # Returns 3 midpoints B_i forming 90, 180, 270 degrees with AC on the face [G]
    # Standard voxel face geometry calculation
    return [A, A, A] # Simplified for brevity; actual implementation uses face normal and edge vectors

def get_faces_sharing_midpoint(B):
    # Returns list of faces sharing midpoint B [G]
    return [] # Simplified

def is_boundary_face(face):
    # Checks if neighbor is empty [G]
    return True

def get_angle_index(B, C_next, B_ref):
    # Determines index j based on angle between vectors CB_i and B_iC'_j [G]
    return 0

def encode_token(i, j):
    return i * 3 + j # Maps to 0..8 for 3D alphabet [S1]

def decode_voxel(token):
    # Maps token back to voxel coordinates [G]
    return (0, 0, 0)

def is_branching_voxel(voxel, hloc):
    # Checks if voxel is part of a branching element [G]
    return False

def voxel_in_sequence(voxel, seq):
    # Checks if voxel exists in another sequence [G]
    return False

def remove_sequence_from_hloc(hloc, seq):
    # Removes sequence from HLoC list [G]
    pass

def mark_all_faces_unvisited(hloc):
    # Resets visited state for all faces in HLoC [G]
    pass

def find_voxel_with_multiple_unvisited_faces(hloc):
    # Finds voxel with >1 unvisited faces in different sequences [G]
    return []

def find_longest_matches(Q):
    # Searches for longest matching subsequences between pairs in Q [G]
    return []

def select_longest_pair(pairs):
    # Selects longest pair of subsequences [G]
    return ([], [])

def insert_branching_node(A, B, hloc):
    # Inserts new branching node and reconnects sequences [G]
    pass

def mark_faces_visited(A, B):
    # Marks faces in subsequences A and B as visited [G]
    pass

def check_cavity(hloc, resolution):
    # Ray-casting point-in-polyhedron test [G]
    return False

class Sequence:
    def __init__(self):
        self.tokens = []
        self.branches = []
    def add_token(self, token):
        self.tokens.append(token)
    def add_branch(self, seq):
        self.branches.append(seq)
    def get_start_voxel(self):
        return (0, 0, 0)
    def get_start_face(self):
        return 0
    def get_start_edge(self):
        return 0
    def get_root(self):
        return self

class CycleError(Exception):
    pass
```

## Operating characteristics

**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Measured Performance:** Pruning removes 60% of branches, reducing the total token count by almost 20% [S1]. The 11-token alphabet yields smaller information entropy than the 5-token alphabet [S1]. Compression tests show bzip2 consistently outperforms gzip, and the 11-token alphabet achieves the smallest byte counts across tested geometries [S1]. Compared against Lemus et al.'s method (designed for solids without holes), the proposed method supports a broader set of solids and generates sequences up to 10% shorter on average [S1].
**Strengths:** Handles complex topologies (holes, cavities, multiple components). Supports edge-connectivity. Produces compact, compressible representations.
**Limitations:** Pruning algorithm complexity can be high for very fragmented surfaces. Requires careful handling of edge cases in backtracking to avoid infinite loops or missed faces.

## Background
The method was introduced in a paper titled "An algorithm for voxelised solids representation using chain codes" [S1]. It extends earlier 2D chain code concepts (Freeman F4/F8) and previous 3D chain code attempts [S1]. The key innovation is the hierarchical structure (HLoC) combined with a specific pruning strategy that allows for the representation of solids with holes and cavities, addressing limitations of prior methods like Lemus et al.'s [S1].

## Sources

[S1] An algorithm for voxelised solids representation using chain codes, https://doi.org/10.1016/j.image.2025.117340, fetched 2026-10-27
