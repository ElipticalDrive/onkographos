# SLIC Parallel Image Compositing

Also called: Direct Pixel Forwarding, Direct Send Compositing (Base), Lee's method, Sort-Last Compositing

## Overview
SLIC (Sort-Last Image Compositing) is an optimized parallel image compositing algorithm for sort-last rendering that minimizes the number of messages exchanged among processors using a view-dependent precomputed compositing schedule [S1]. It distinguishes itself from standard Direct Send compositing by minimizing total data volume through this schedule, making it particularly effective for high-resolution images where communication overhead is significant [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Sub-images rendered by $n$ processors in a sort-last pipeline [S1].
*   **Output:** The final composited image [S1].

**Data Structures:**
*   **Non-blank Pixel Record:** Each non-blank pixel is represented as a tuple containing Red ($R$), Green ($G$), Blue ($B$), Depth ($Z$), X coordinate ($x$), and Y coordinate ($y$) [S2, unofficial].
*   **Compositing Schedule:** A precomputed structure that determines the order and destination of pixel transfers to minimize network traffic [S1].

**Steps:**
1.  **Preprocessing (Schedule Generation):** For each new view, compute a compositing schedule [S1]. This step is view-dependent and introduces low overhead, generally under 10 milliseconds [S1]. The schedule is designed to minimize the total amount of data sent over the network [S1].
2.  **Pixel Extraction:** Identify all non-blank pixels in each processor's sub-image [S2, unofficial]. Represent each non-blank pixel using the record format defined above ($R, G, B, Z, x, y$) [S2, unofficial].
3.  **Transmission:** Send the extracted non-blank pixel records to the processor responsible for compositing them, following the precomputed schedule [S1][S2, unofficial].
4.  **Compositing:** The target processor receives the pixel records and composites only the non-blank pixels [S2, unofficial].
5.  **Storage:** Store the result pixels in the correct positions in the final image buffer according to the $x$ and $y$ coordinates provided in the pixel records [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def slic_compositing(sub_images, schedule):
    """
    sub_images: List of lists of non-blank pixel records.
                Each record is a tuple (R, G, B, Z, x, y).
    schedule: Dictionary mapping (source_processor, pixel_index) -> target_processor
    """
    # Initialize image buffer with None (background)
    final_image = {}

    for source_proc_idx, pixel_list in enumerate(sub_images):
        for pixel in pixel_list:
            R, G, B, Z, x, y = pixel

            # Determine target processor from schedule
            target_proc = schedule.get((source_proc_idx, pixel))

            # Compositing step: compare depth and store if visible
            current = final_image.get((x, y))

            if current is None:
                final_image[(x, y)] = (R, G, B, Z)
            else:
                # Standard front-to-back compositing assumes lower Z is in front [G]
                if Z < current[3]:
                    final_image[(x, y)] = (R, G, B, Z)

    return final_image
```

**Parameters:**
*   **Preprocessing Overhead:** < 10 ms [S1].
*   **Resolution:** Performance benefits are most notable for images $\ge 1024 \times 1024$ pixels [S1].

**Edge Cases and Pitfalls:**
*   **Load Imbalance:** If one processor sends significantly more non-blank pixels than others, load imbalance occurs during compositing [S2, unofficial].
*   **Network Bottleneck:** On low-bandwidth networks, care must be taken to avoid many-to-one or many-to-many communication patterns inherent in direct send methods [S1].

## Subtopics

### [Tiling Compositing](12057-tiling-compositing.md)
Divides the image into tiles and composites them independently or in stages. Choose when memory per node is limited.

### [Parallel Compositing](16580-parallel-compositing.md)
General term for compositing in parallel environments. Choose when generic parallel strategies are sufficient.

### [Sequential Image Composition with Bounding Box and Chunking](20817-sequential-image-composition-with-bounding-box-and-chunking.md)
Uses bounding boxes to limit data transfer. Choose when scene sparsity is high and bounding boxes are accurate.

## Operating characteristics
*   **Time Complexity:** The compositing phase has a worst-case time complexity of $O(n)$ and a best-case of $O(1)$, where $n$ is the number of non-blank pixels processed [S2, unofficial].
*   **Communication Complexity:** Standard Direct Send can require up to $n(n-1)$ messages among $n$ nodes [S1]. SLIC minimizes this number via the schedule [S1].
*   **Performance:** SLIC outperforms previous algorithms, especially for high-resolution images (1024x1024 pixels or larger) [S1].
*   **Strengths:** Minimizes communication overhead; view-dependent optimization; low preprocessing overhead [S1].
*   **Limitations:** Vulnerable to load imbalance if non-blank pixel distribution is uneven [S2, unofficial]; communication cost remains a factor on low-bandwidth networks [S1].
*   **When to use:** High-resolution sort-last rendering where communication is the bottleneck and non-blank pixels are sparse or structured [G].
*   **When not to use:** Low-resolution rendering where overhead dominates; highly dense scenes where nearly all pixels are non-blank (reducing the benefit of sparse representation) [G].

## Background
SLIC was proposed by Lee [S2, unofficial] as a direct pixel forwarding method applied to parallel pipeline compositing for sort-last-sparse polygon rendering. It was later adopted and optimized by Molnar et al. [S1] as an optimized version of the direct send compositing method [SML* 03] for parallel image compositing. The method addresses the inefficiency of standard direct send compositing, which requires many messages [S1]. It is used in parallel rendering systems to reduce parallelization overheads [S1].

## Sources
[S1] I/O Strategies for Parallel Rendering of Large Time-Varying Volume Data, https://doi.org/10.2312/egpgv/egpgv04/031-040, fetched 2026-10-26
[S2] PDF Ef cient Compositing Methods for the Sort-Last-Sparse Parallel Volume ..., https://mypage.cuhk.edu.cn/ychung/Journal/2001-TJS.pdf, fetched 2026-10-29 (unofficial)
