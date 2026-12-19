# Transition Cell Equivalence Class Enumeration

Also called: 73 equivalence classes, Transition cell case classification

## Overview
Transition Cell Equivalence Class Enumeration is a method to classify the 512 possible inside/outside states of a transition cell's sample values into 73 distinct equivalence classes using group theory to reduce triangulation cases [S1, unofficial]. It reduces the number of distinct triangulation configurations required for transition cells by grouping symmetric and inverted states together [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The inside/outside state of the 9 sample values in a transition cell [S1, unofficial].
- Output: An equivalence class index and the corresponding triangulation configuration [S1, unofficial].

**Data Structures:**
The transition cell state is represented as a binary vector of length 9 [S1, unofficial]. The method applies a symmetry group $G$ to these states:
- For cases without ambiguous half-resolution faces and without ambiguous quadrants on the full-resolution face, $G \cong D_8 \times \mathbb{Z}_2$ (order 16) [S1, unofficial].
- For all other cases, $G \cong D_8$ (order 8) [S1, unofficial].
- $D_8$ is the dihedral group of order 8, representing combinations of rotations and reflections [S1, unofficial].
- $\mathbb{Z}_2$ represents the inversion operation that reverses the inside/outside state of all nine sample values [S1, unofficial].

**Steps:**
1. **Determine Ambiguity:** Check if the transition cell has an ambiguous half-resolution face or ambiguous quadrants on its full-resolution face [S1, unofficial].
2. **Select Group:** If no ambiguous half-resolution face and no ambiguous quadrants, use $G = D_8 \times \mathbb{Z}_2$; otherwise, use $G = D_8$ [S1, unofficial].
3. **Compute Stabilizer:** For a given case $x$, compute the stabilizer subgroup $H = \{g \in G \mid g \cdot x = x\}$ [S1, unofficial].
4. **Calculate Class Size:** The size of the equivalence class containing $x$ is the index of the stabilizer subgroup $H$ in $G$:
   $$ |G:H| = \frac{|G|}{|H|} $$
   For $G = D_8 \times \mathbb{Z}_2$, class sizes are divisors of 16; for $G = D_8$, class sizes are divisors of 8 [S1, unofficial].
5. **Enumerate Classes:** Apply the group action to all 512 cases to identify the 73 distinct orbits (equivalence classes) [S1, unofficial].

**Parameters and Values:**
- Total cases: 512 [S1, unofficial].
- Total equivalence classes: 73 (1 trivial class where all 9 samples share the same state, and 72 nontrivial classes) [S1, unofficial].
- Distribution of classes by number of inside samples:
  - 3 classes with exactly 1 inside sample (18 cases) [S1, unofficial].
  - 8 classes with exactly 2 inside samples (62 cases) [S1, unofficial].
  - 16 classes with exactly 3 inside samples (130 cases) [S1, unofficial].
  - 23 classes with exactly 4 inside samples (187 cases) [S1, unofficial].
  - 18 classes (inverses of Tables 4.3-4.5 with ambiguous quadrants) (95 cases) [S1, unofficial].
  - 4 classes (inverses of Tables 4.3-4.5 with ambiguous half-resolution face but no ambiguous full-resolution quadrants) (18 cases) [S1, unofficial].
  - Stabilizer subgroups for each representative case are listed in Table 4.8 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_equivalence_class(case_state):
    """
    case_state: list of 9 booleans, True if inside, False if outside.
    Returns: (class_size, group_order)
    """
    # Not given in the sources.
    has_ambiguous_half_res_face = False
    has_ambiguous_quadrants = False

    # 2. Determine Group Order
    if not has_ambiguous_half_res_face and not has_ambiguous_quadrants:
        group_order = 16  # D8 x Z2
    else:
        group_order = 8   # D8

    # 3. Compute Stabilizer Size
    stabilizer_size = 0
    for g in generate_group_elements(group_order):
        if apply_group_action(g, case_state) == case_state:
            stabilizer_size += 1

    # 4. Calculate Class Size
    class_size = group_order // stabilizer_size

    # 5. Return Class Size and Group Order
    # In practice, a precomputed lookup table maps case_state to class_index.
    return (class_size, group_order)

def generate_group_elements(order):
    """Generates D8 or D8 x Z2 transformations for a 3x3 grid."""
    # D8 permutations for 3x3 grid (indices 0-8) [G]
    rotations = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8],  # 0°
        [6, 3, 0, 7, 4, 1, 8, 5, 2],  # 90°
        [8, 7, 6, 5, 4, 3, 2, 1, 0],  # 180°
        [2, 5, 8, 1, 4, 7, 0, 3, 6]   # 270°
    ]
    reflections = [
        [6, 7, 8, 3, 4, 5, 0, 1, 2],  # Horizontal flip
        [2, 1, 0, 5, 4, 3, 8, 7, 6],  # Vertical flip
        [0, 3, 6, 1, 4, 7, 2, 5, 8],  # Main diagonal flip
        [8, 5, 2, 7, 4, 1, 0, 3, 6]   # Anti-diagonal flip
    ]
    d8_perms = rotations + reflections

    if order == 16:
        # D8 x Z2: D8 permutations + D8 permutations with inverted bits
        elements = []
        for p in d8_perms:
            elements.append(('perm', p))
            elements.append(('inv', p))
        return elements
    else:
        return [('perm', p) for p in d8_perms]

def apply_group_action(element, state):
    """Applies a group transformation to the 3x3 grid state."""
    op, perm = element
    new_state = [state[perm[i]] for i in range(9)]
    if op == 'inv':
        return [not x for x in new_state]
    return new_state
```

## Operating characteristics
- **Complexity:** The enumeration is a one-time offline process. Runtime lookup is $O(1)$ using a precomputed table of 512 entries mapping to 73 classes [S1, unofficial].
- **Memory:** Requires storing the 73 equivalence classes and their associated triangulations. The table size is small (512 entries) [S1, unofficial].
- **Strengths:** Reduces the number of triangulation cases from 512 to 73, simplifying the implementation of the transition cell triangulation [S1, unofficial].
- **Limitations:** Requires careful handling of the group actions and ambiguity checks [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
