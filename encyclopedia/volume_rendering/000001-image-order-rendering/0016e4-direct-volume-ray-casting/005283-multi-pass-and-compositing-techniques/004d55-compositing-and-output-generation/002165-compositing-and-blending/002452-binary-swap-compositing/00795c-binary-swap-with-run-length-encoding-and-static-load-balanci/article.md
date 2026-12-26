# Binary-Swap with Run-Length Encoding and Static Load-Balancing (BSLC) Method
## Overview
The Binary-Swap with Run-Length Encoding and Static Load-Balancing (BSLC) method is a compositing technique for sort-last-sparse parallel volume rendering that reduces communication overhead by compressing non-blank pixels using run-length encoding (RLE) and mitigates load imbalance through static interleaved array distribution [S1, unofficial]. It distinguishes itself from standard binary-swap compositing by transmitting only encoded run-length codes and opaque pixel data rather than full subimage blocks, and from the Binary-Swap with Bounding Rectangle (BSBR) method by avoiding the per-stage overhead of calculating bounding rectangles [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Local subimage data (opacity and intensity values) from the previous ray-casting stage [S1, unofficial].
- Output: Composited pixel values (color and opacity) for the local subimage, ready for the next binary-swap stage or final display [G].

**Data Structures:**
1. **Run-Length Codes:** A sequence of integers representing the count of consecutive blank (zero opacity) or non-blank (non-zero opacity) pixels [S1, unofficial]. Each element is stored as a 2-byte value [S1, unofficial].
2. **Sending Buffer:** Contains the packed run-length codes followed by the actual pixel values for non-blank pixels only [S1, unofficial].
3. **Receiving Buffer:** The local subimage memory where compositing occurs [G].

**Numbered Steps:**
1. **Interleaved Distribution:** At each stage $k$, the local subimage is treated as an interleaved array [S1, unofficial]. The half of the subimage to be sent to the paired processor consists of interleaved sections rather than a contiguous block [S1, unofficial].
2. **Run-Length Encoding (RLE):** Iterate through the pixels of the sending subimage using an interleaved traversal order [S1, unofficial]. For each pixel, check if it is blank (opacity/intensity is zero) or non-blank [S1, unofficial]. Record the count of continuous blank pixels and continuous non-blank pixels [S1, unofficial]. Unlike surface rendering which encodes pixel values, BSLC encodes the background/foreground status (blank/non-blank) to avoid inefficiency with floating-point opacity/intensity values [S1, unofficial].
3. **Buffer Packing:** Pack the generated run-length codes and the actual pixel values of the non-blank pixels into the sending buffer [S1, unofficial].
4. **Data Exchange:** Send the packed buffer to the paired processor according to the standard binary-swap data exchange rule [S1, unofficial].
5. **Decoding and Compositing:** Upon receiving the data from the paired processor: decode the run-length codes to identify the positions of non-blank pixels in the receiving subimage [S1, unofficial]. Composite only the non-blank pixels from the received data into the corresponding positions in the local receiving buffer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bslc_stage(local_subimage, stage_k, paired_processor):
    # 1. Interleaved traversal for sending
    def interleaved_indices(w, h, stride=2):
        for y in range(h):
            for x in range(0, w, stride):
                yield (x, y)

    rle_codes = []  # List of (is_blank: bool, count: int)
    sending_pixels = []

    # 2. RLE Encoding on interleaved pixels
    current_run = None
    for x, y in interleaved_indices(local_subimage.width, local_subimage.height):
        pixel = local_subimage.get_pixel(x, y)
        is_blank = (pixel.opacity == 0.0 and pixel.intensity == 0.0)

        if current_run is None or current_run[0] != is_blank:
            current_run = [is_blank, 1]
            rle_codes.append(current_run)
        else:
            current_run[1] += 1

        if not is_blank:
            sending_pixels.append(pixel)

    # 3. Pack buffer: RLE codes (2 bytes per count) + pixel values
    buffer = bytearray()
    for is_blank, count in rle_codes:
        buffer.append(1 if is_blank else 0)
        buffer.extend(count.to_bytes(2, 'little'))
    for pixel in sending_pixels:
        buffer.extend(pixel.serialize())

    # 4. Data Exchange
    send_to(paired_processor, buffer)
    received_buffer = receive_from(paired_processor)

    # 5. Unpack and Composite
    buf_idx = 0
    pixel_idx = 0
    for x, y in interleaved_indices(local_subimage.width, local_subimage.height):
        flag = received_buffer[buf_idx]
        count = int.from_bytes(received_buffer[buf_idx+1:buf_idx+3], 'little')
        buf_idx += 3
        if flag == 0:  # Non-blank
            for _ in range(count):
                pixel = Pixel.deserialize(received_buffer[pixel_idx:pixel_idx+16])
                local_subimage.set_pixel(x, y, pixel)
                pixel_idx += 16
    return local_subimage

def send_to(proc, buf): pass  # Network send stub
def receive_from(proc): return bytearray()  # Network receive stub
class Pixel:
    def serialize(self): return b'\x00'*16
    @staticmethod
    def deserialize(data): return Pixel()
```

**Formulas:**
- **Computation Time:**
  $$T_{comp}(BSLC) = \sum_{k=1}^{\log P} \left( T_{encode} \times \frac{A}{2^k} + T_o \times A_{opaque}^k \right)$$
  Where:
  - $P$ is the number of processors [S1, unofficial].
  - $A$ is the total number of pixels in the image [S1, unofficial].
  - $T_{encode}$ is the computation time of run-length encoding per pixel [S1, unofficial].
  - $T_o$ is the time for compositing one opaque pixel [G].
  - $A_{opaque}^k$ is the number of non-blank pixels in a receiving subimage at stage $k$ [S1, unofficial].

- **Communication Time:**
  $$T_{comm}(BSLC) = \sum_{k=1}^{\log P} \left( T_s + \left( 2 \cdot R_{code}^k + 16 \cdot A_{opaque}^k \right) \times T_c \right)$$
  Where:
  - $T_s$ is the startup latency for communication [G].
  - $R_{code}^k$ is the size (number of elements) of run-length codes at stage $k$ [S1, unofficial].
  - Each element of run-length codes is 2 bytes [S1, unofficial].
  - $16 \cdot A_{opaque}^k$ accounts for the pixel data size [S1, unofficial].
  - $T_c$ is the time to transmit one byte [G].

**Parameters:**
- $P$: Number of processors. Not given in the sources.
- $A$: Image resolution (width $\times$ height) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Inefficient Encoding for Volume Data:** Using pixel values (opacity/intensity) for RLE is inefficient in volume rendering because floating-point values rarely repeat consecutively, leading to no compression and increased message size due to the count field [S1, unofficial]. The method must use blank/non-blank status instead [S1, unofficial].
- **Worst-Case RLE Size:** If blank and non-blank pixels appear in an alternating pattern, the size of run-length codes equals the scheme of explicit $x$ and $y$ coordinates, negating compression benefits [S1, unofficial].
- **Iteration Overhead:** The method requires iterating through all pixels of the sending subimage to perform RLE, even if most are blank, which can be a bottleneck for very sparse images [S1, unofficial].
## Operating characteristics
- **Time Complexity:** The run-length encoding phase has a complexity of $O(A/2^k)$ at the $k$-th stage. The compositing time is $O(A_{opaque}^k)$ [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** The BSLC method reduces communication time by sending only non-blank pixel data and their positions [S1, unofficial]. However, it is generally outperformed by the Binary-Swap with Bounding Rectangle and Run-Length Encoding (BSBRC) method, which further optimizes by avoiding iteration over blank pixels using bounding rectangles [S1, unofficial].
- **Strengths:** Effective for sparse volume data where non-blank pixels are clustered, reducing communication volume [S1, unofficial]. Static load balancing via interleaved distribution helps mitigate load imbalance issues inherent in sparse merging [S1, unofficial].
- **Limitations:** The need to iterate over all pixels for RLE can be costly for extremely sparse images [S1, unofficial]. The compression ratio depends heavily on the spatial coherence of blank/non-blank regions [S1, unofficial].
- **When to Use:** Suitable for parallel volume rendering on distributed memory machines (e.g., SP2) with sparse data where communication bandwidth is a bottleneck [S1, unofficial].
## Background
The BSLC method was proposed in a paper by Y. Chung et al. for efficient compositing in parallel volume rendering on the SP2 parallel machine [S1, unofficial]. It is part of a family of binary-swap compositing methods designed to address the bottleneck of image compositing time in sort-last-sparse parallel volume rendering [S1, unofficial]. The method builds on the binary-swap compositing technique, incorporating RLE and static load balancing to improve performance over the basic binary-swap method [S1, unofficial].
## Sources
[S1] Efficient Compositing Methods for the Sort-Last-Sparse Parallel Volume Rendering, https://mypage.cuhk.edu.cn/ychung/Journal/2001-TJS.pdf, fetched 2026-10-29 (unofficial)
