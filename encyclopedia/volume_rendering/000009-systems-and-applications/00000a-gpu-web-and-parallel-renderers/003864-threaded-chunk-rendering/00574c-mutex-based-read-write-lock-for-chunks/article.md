# Mutex-based Read/Write Lock for Chunks
Also called: Chunk RW Lock, Reader-Writer Mutex

## Overview
This method implements a reader-writer lock to synchronize access to individual volume rendering chunks, allowing multiple concurrent readers while ensuring exclusive access for writers [S1, unofficial]. It builds on [Threaded Chunk Rendering](8234-threaded-chunk-rendering.md) by providing the fine-grained synchronization primitive required for parallel chunk processing [G]. It differs from standard mutexes by permitting concurrent read access, which is critical when multiple threads need to sample or render the same static chunk simultaneously without blocking [G].

## How it works
The lock is implemented using two POSIX pthread mutexes (`mutex_read`, `mutex_write`) and an integer counter (`readers`) tracking the number of active readers [S1, unofficial].

**Data Structures:**
*   `mutex_read`: pthread_mutex_t. Protects the `readers` counter [S1, unofficial].
*   `mutex_write`: pthread_mutex_t. Ensures exclusive access for writers [S1, unofficial].
*   `readers`: Integer. Initialized to 0 [S1, unofficial].

**Steps:**
1.  **Acquire Read Lock (`chunk_open_ro`):** Lock `mutex_read`, increment `readers` [S1, unofficial]. If `readers` becomes 1, lock `mutex_write` [S1, unofficial]. Unlock `mutex_read` [S1, unofficial].
2.  **Release Read Lock (`chunk_close_ro`):** Lock `mutex_read`, decrement `readers` [S1, unofficial]. If `readers` becomes 0, unlock `mutex_write` [S1, unofficial]. Unlock `mutex_read` [S1, unofficial].
3.  **Acquire Write Lock (`chunk_open_rw`):** Directly lock `mutex_write` [S1, unofficial]. No readers counter manipulation is needed as write locks are exclusive [S1, unofficial].
4.  **Release Write Lock (`chunk_close_rw`):** Directly unlock `mutex_write` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading

class ChunkRWLock:
    def __init__(self):
        self.mutex_read = threading.Lock()
        self.mutex_write = threading.Lock()
        self.readers = 0

    def chunk_open_ro(self):
        self.mutex_read.acquire()
        self.readers += 1
        if self.readers == 1:
            self.mutex_write.acquire()
        self.mutex_read.release()

    def chunk_close_ro(self):
        self.mutex_read.acquire()
        self.readers -= 1
        if self.readers == 0:
            self.mutex_write.release()
        self.mutex_read.release()

    def chunk_open_rw(self):
        self.mutex_write.acquire()

    def chunk_close_rw(self):
        self.mutex_write.release()
```

**Parameters:**
*   `readers`: Must be initialized to 0 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Deadlock:** Ensure that `mutex_read` is always unlocked before `mutex_write` is locked in the read path, and vice versa [G]. The standard implementation avoids this by releasing `mutex_read` before acquiring `mutex_write` in `chunk_open_ro` [S1, unofficial].
*   **Starvation:** This implementation may starve writers if readers are continuously arriving, as `mutex_write` is only locked when the first reader arrives and unlocked when the last reader leaves [G].
*   **Precision:** The `readers` counter must be accessed under `mutex_read` protection to avoid race conditions [G].

## Subtopics

### Mutex-Protected Resource Cache
A variant where the lock protects a cache of resources (textures, framebuffers) rather than volume chunks [S2, unofficial]. It constructs a cache key from resource properties (e.g., texture hash, format, dimensions, or framebuffer width/height) [S2, unofficial]. It acquires a shared lock on `RenderFactory::mutex`, searches `texCache`/`idxCache`/`fbCache` for the key, and returns the existing resource if found and valid (via `weak_ptr`) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Allows high concurrency for read-heavy workloads, which is common in volume rendering where multiple threads may sample the same static chunk [G].
*   **Limitations:** Potential writer starvation. Not suitable for write-heavy workloads where exclusive access is frequently required [G].
*   **When to use:** When multiple threads need to read chunk data concurrently, and writes are infrequent or can be serialized [G].
*   **When not to use:** When writes are frequent, or when the overhead of managing the reader counter outweighs the benefits of concurrent reads [G].

## Background
This method is a standard implementation of a reader-writer lock using pthreads, as seen in the VoxPlat project [S1, unofficial]. It is a fundamental synchronization primitive in parallel computing, adapted here for chunk-based volume rendering [G]. Specific origin details and historical development are Not given in the sources [S1, unofficial].

## Sources
[S1] kosshi-net/voxplat, https://github.com/kosshi-net/voxplat, fetched 2026-10-27 (unofficial)
[S2] CDevJoud/Damascene, https://github.com/CDevJoud/Damascene, fetched 2026-10-27 (unofficial)
