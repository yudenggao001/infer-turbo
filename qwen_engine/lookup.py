"""Request-local greedy speculation from previously observed token IDs."""


def continuation(prefix, limit):
    """Take the most recent occurrence of the longest suffix of length 1..16.

    One Unicode code point stores one token ID, without decoding or normalizing
    text. This keeps the search in str.rfind and storage linear in prefix length.
    The -1 search end excludes the current suffix. If the previous occurrence
    ends fewer than limit tokens ago, the observed interval between these
    occurrences forms a candidate period. The target verifies every token.
    """
    for n in range(min(16, len(prefix) - 1), 0, -1):
        pos = prefix.rfind(prefix[-n:], 0, -1)
        if pos >= 0:
            pattern = prefix[pos + n : pos + n + limit]
            if len(pattern) < limit:
                repeats = (limit + len(pattern) - 1) // len(pattern)
                pattern = (pattern * repeats)[:limit]
            return list(map(ord, pattern))
    return []


class Lookup:
    def __init__(self, slots, width):
        self.prefix = [""] * slots
        self.lengths = [0] * slots
        self.width = width

    def prefill(self, rows, starts, chunks):
        for row, start, chunk in zip(rows, starts, chunks, strict=True):
            # Slot reuse after completion or cancellation always starts at zero.
            if start == 0:
                self.prefix[row] = ""
                self.lengths[row] = 0
            if start != len(self.prefix[row]):
                raise ValueError("Non-contiguous lookup prompt")
            self.prefix[row] += "".join(map(chr, chunk))

    def propose(self, rows, outputs, counts, lead=None):
        packets = []
        if lead is None:
            lead = [[]] * len(rows)
        for row, tokens, count, mtp in zip(rows, outputs, counts, lead, strict=True):
            # The remaining target predictions include rejected positions.
            self.prefix[row] += "".join(map(chr, tokens[:count]))
            # Tentative MTP IDs influence this search only. Their values may
            # enter prefix on the next iteration strictly via accepted tokens.
            query = self.prefix[row] + "".join(map(chr, mtp))
            draft = mtp + continuation(query, self.width - len(mtp))
            self.lengths[row] = len(draft)
            # Preserve the fixed target graph width. Padding is never accepted.
            packets.append([tokens[count - 1], *draft] + [0] * (self.width - len(draft)))
        return packets
