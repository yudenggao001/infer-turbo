"""Request-local greedy speculation from previously observed token IDs."""

import os
from itertools import chain


def continuation(prefix, limit, window=0, *, minimum=1):
    """Optionally probe one long suffix before falling back to lengths 16..1.

    One Unicode code point stores one token ID, without decoding or normalizing
    text. This keeps the search in str.rfind and storage linear in prefix length.
    A matching long context disambiguates passages sharing a shorter ending.
    A miss costs one extra search regardless of the configured window.
    The -1 search end excludes the current suffix. If the previous occurrence
    ends fewer than limit tokens ago, the observed interval between these
    occurrences forms a candidate period. The target verifies every token.
    """
    sizes = range(min(16, len(prefix) - 1), minimum - 1, -1)
    if 16 < window < len(prefix):
        sizes = chain((window,), sizes)
    for n in sizes:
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
        self.leads = [0] * slots
        # None = no lead-aware query, [] = a real miss. Never concatenate
        # these guesses onto committed history, even for an all-hit batch.
        self.post = [None] * slots
        self.anchor = int(os.getenv("QWEN_LOOKUP_ANCHOR", "0"))
        if self.anchor < 0:
            raise ValueError("QWEN_LOOKUP_ANCHOR must be nonnegative")
        self.width = width
        self.window = int(os.getenv("QWEN_LOOKUP_WINDOW", "0"))
        if self.window and self.window <= 16:
            raise ValueError("QWEN_LOOKUP_WINDOW must be zero or greater than 16")

    def prefill(self, rows, starts, chunks):
        for row, start, chunk in zip(rows, starts, chunks, strict=True):
            # Slot reuse after completion or cancellation always starts at zero.
            if start == 0:
                self.prefix[row] = ""
                self.lengths[row] = 0
                self.leads[row] = 0
                self.post[row] = None
            if start != len(self.prefix[row]):
                raise ValueError("Non-contiguous lookup prompt")
            self.prefix[row] += "".join(map(chr, chunk))

    def commit(self, rows, outputs, counts):
        for row, tokens, count in zip(rows, outputs, counts, strict=True):
            self.post[row] = None
            self.prefix[row] += "".join(map(chr, tokens[:count]))

    def lead_tail(self, row, packet, steps, minimum, limit):
        """Query with the genuine MTP lead, excluding the anchor and graph padding."""
        query = self.prefix[row] + "".join(map(chr, packet[1 : steps + 1]))
        if len(query) <= minimum or query.rfind(query[-minimum:], 0, -1) < 0:
            return []
        return continuation(query, limit, self.window, minimum=minimum)

    def stage_post(self, rows, packets, steps, minimum):
        """Use the global MTP top-1s only for querying the next optional tail."""
        for row, packet in zip(rows, packets, strict=True):
            self.post[row] = self.lead_tail(row, packet, steps, minimum, self.width - steps)

    def repeated(self, row):
        # A tentative lead can only affect verification width and guesses.
        # The direct MTP-skip decision still uses committed history alone.
        if self.post[row] is not None:
            return bool(self.post[row])
        return self.matches(row, 8)

    def matches(self, row, minimum):
        """Long context votes and row copies require committed history."""
        prefix = self.prefix[row]
        return len(prefix) > minimum and prefix.rfind(prefix[-minimum:], 0, -1) >= 0

    def row_proposal(self, row, minimum, limit):
        if not self.matches(row, minimum):
            return []
        return continuation(self.prefix[row], limit, self.window, minimum=minimum)

    def tail(self, row, steps):
        if self.post[row] is not None:
            return self.post[row]
        # Leave all MTP positions intact. Only a prediction at the same
        # absolute offset in an earlier continuation may fill the extension.
        return continuation(self.prefix[row], self.width, self.window, minimum=8)[steps:]

    def direct(self, rows, minimum):
        """All-or-nothing rollout from the just-committed, row-private history."""
        packets = []
        for row in rows:
            draft = self.row_proposal(row, minimum, self.width)
            if not draft:
                return None
            packets.append([ord(self.prefix[row][-1]), *draft])
        return packets

    def propose(self, rows, outputs, counts, lead=None):
        self.commit(rows, outputs, counts)
        return self.propose_committed(rows, outputs, counts, lead)

    def propose_committed(self, rows, outputs, counts, lead, *, prefer_history=0):
        packets = []
        if lead is None:
            lead = [[]] * len(rows)
        for row, tokens, count, mtp in zip(rows, outputs, counts, lead, strict=True):
            # DSpark can miss a recurrent first token, including tokens
            # outside its reduced vocabulary. A strong committed match on
            # just one row need not wait for every other row to repeat.
            if prefer_history:
                history = self.row_proposal(row, prefer_history, self.width)
                if history:
                    self.leads[row] = 0
                    self.lengths[row] = self.width
                    packets.append([tokens[count - 1], *history])
                    continue
            # The remaining target predictions include rejected positions.
            # Tentative MTP IDs influence this search only. Their values may
            # enter prefix on the next iteration strictly via accepted tokens.
            query = self.prefix[row] + "".join(map(chr, mtp))
            # Keep at least one MTP token. A long repeated suffix can replace
            # trailing guesses, always subject to full target verification.
            if self.anchor and len(mtp) > 1:
                for drop in range(len(mtp)):
                    end = len(query) - drop
                    if end <= self.anchor:
                        break
                    if query.rfind(query[end - self.anchor : end], 0, end - 1) >= 0:
                        if drop:
                            query = query[:end]
                            mtp = mtp[:-drop]
                        break
            self.leads[row] = len(mtp)
            draft = mtp + continuation(query, self.width - len(mtp), self.window)
            self.lengths[row] = len(draft)
            # Preserve the fixed target graph width. Padding is never accepted.
            packets.append([tokens[count - 1], *draft] + [0] * (self.width - len(draft)))
        return packets
