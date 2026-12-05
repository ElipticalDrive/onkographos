# Hand-rail cut gesture
## Overview
The hand-rail cut gesture is a whole-hand interaction technique that partitions volume data along a plane defined by the orientation and movement direction of the user's hand rail [S1, unofficial]. It builds on [Selective Cutting](14293-selective-cutting.md) by translating a sliding hand trajectory into a planar cut, similar to a surgical knife motion [S1, unofficial]. It sets itself apart from static clipping methods by providing immediate visual feedback through a drawn line that updates as the hand slides [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: 2D touch coordinates of the hand rail on a tabletop surface, defined by the user's hand orientation and sliding trajectory [S1, unofficial].
- Output: A partitioned volume object, split into separate pieces along the detected cutting plane [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1. The user touches and slides a hand rail over the tabletop surface [S1, unofficial].
2. The interface detects the orientation and movement direction of the hand rail [S1, unofficial].
3. The interface draws a red line as visual feedback indicating the detected cutting direction [S1, unofficial].
4. Upon lifting the hand, the volume object is partitioned according to the plane defined by the red line [S1, unofficial].
5. Successive cuts can be applied by repeating the gesture to add additional cutting planes [S1, unofficial].

**Pitfalls:**
- If a cut trajectory crosses multiple existing volume pieces, only the first piece crossed is partitioned to prevent unintentional cuts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def handle_hand_rail_cut(hand_trajectory, volume_pieces):
    if not hand_trajectory:
        return volume_pieces

    # Step 2 & 3: Detect direction and draw feedback
    cut_line = (hand_trajectory[0], hand_trajectory[-1])
    draw_red_line(cut_line)

    # Step 4 & 5: Partition volume upon hand lift
    new_pieces = []
    cut_applied = False

    for piece in volume_pieces:
        # Standard 3D line-box intersection test
        if intersects_line_with_bounding_box(piece.bounding_box, cut_line):
            if not cut_applied:
                # Standard constructive solid geometry or voxel slicing operation
                p1, p2 = split_volume_along_plane(piece, cut_line)
                new_pieces.append(p1)
                new_pieces.append(p2)
                cut_applied = True
            else:
                new_pieces.append(piece)
        else:
            new_pieces.append(piece)

    return new_pieces

def draw_red_line(line):
    """Renders the detected cut line as red visual feedback on the tabletop surface."""
    pass

def intersects_line_with_bounding_box(box, line):
    """Standard 3D line-box intersection test."""
    # The sources do not specify the exact intersection algorithm.
    pass

def split_volume_along_plane(piece, line):
    """Standard constructive solid geometry or voxel slicing operation."""
    # The sources do not specify the exact splitting algorithm.
    pass
```

## Subtopics

### Bimanual 'V'-shape cut
A gesture allowing simultaneous use of two hand rails to create a 'V'-shaped cut, centering on internal structure while retaining surroundings [S1, unofficial]. It is chosen when the user wants to focus on internal details while keeping context visible, a style often appearing in exploded-view visualization [S1, unofficial]. The cut locations are directly defined by hand positions, allowing flexible control over the angular opening [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
- Strengths: Natural interaction mimicking a surgical knife; immediate visual feedback; allows flexible control over cut angles and positions [S1, unofficial].
- Limitations: Only cuts the first intersected piece per gesture, which may limit complex multi-layer cuts in a single motion [S1, unofficial].

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
The hand-rail cut gesture was proposed in the paper "Exploring Volume Visualization with Whole-hand Multitouch Gestures" [S1, unofficial]. It is part of a whole-hand multitouch interface designed for tabletop surfaces. The gesture is inspired by the natural motion of a surgical knife [S1, unofficial]. It is used in conjunction with other gestures such as the open palm gesture (to nullify cuts) and the hand-rail explode gesture (to create exploded views) [S1, unofficial].

## Sources
[S1] Exploring Volume Visualization with Whole-hand Multitouch Gestures, https://doi.org/10.2312/pe.pg.pg2013short.007-010, fetched 2026-10-26 (unofficial)
