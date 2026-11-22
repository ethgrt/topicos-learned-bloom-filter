import hashlib
import math


class BloomFilter:
    def __init__(self, n, target_fpr=0.01):
        """
        Initialize a Bloom Filter.

        Args:
            n: Expected number of unique elements.
            target_fpr: Target false positive rate.
        """
        if n <= 0:
            raise ValueError("n must be positive")

        if not 0 < target_fpr < 1:
            raise ValueError("target_fpr must be between 0 and 1")

        self.n = n
        self.target_fpr = target_fpr

        # Calculate the optimal number of bits
        self.m = math.ceil(
            -(n * math.log(target_fpr)) / (math.log(2) ** 2)
        )

        # Calculate the optimal number of hash functions
        self.k = max(1, round((self.m / n) * math.log(2)))

        # Allocate the bit array using packed bytes
        self.bit_array = bytearray(math.ceil(self.m / 8))

        # Count inserted elements
        self.count = 0

    def _hashes(self, item):
        """Generate k hash positions using double hashing."""

        # Convert the URL into bytes
        data = item.encode("utf-8")

        # Generate a stable 256-bit hash
        digest = hashlib.sha256(data).digest()

        # Extract two 128-bit values
        h1 = int.from_bytes(digest[:16], "big")
        h2 = int.from_bytes(digest[16:], "big")

        # Ensure the second hash is not zero
        if h2 == 0:
            h2 = 1

        # Generate k positions
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, item):
        """Insert an item into the Bloom Filter."""

        for position in self._hashes(item):
            byte_index = position // 8
            bit_index = position % 8

            # Set the corresponding bit to 1
            self.bit_array[byte_index] |= 1 << bit_index

        self.count += 1

    def contains(self, item):
        """Check whether an item may belong to the set."""

        for position in self._hashes(item):
            byte_index = position // 8
            bit_index = position % 8

            # Return False if any required bit is zero
            if not (
                self.bit_array[byte_index] & (1 << bit_index)
            ):
                return False

        # All required bits are set
        return True

    def theoretical_fpr(self):
        """Estimate the FPR using the insertion count."""

        return (
            1 - math.exp(-self.k * self.count / self.m)
        ) ** self.k

    def memory_bytes(self):
        """Return the allocated size of the packed bit array."""

        return len(self.bit_array)