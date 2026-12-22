"""Localize differences on an S4 replay. Only print aggregate counts and offsets."""

import json


def packet_runner(model, log):
    import torch

    from tests.mm22_ab import AuditRunner

    class Packet(AuditRunner):
        def decode(self, rows, *, width=None):
            import hashlib

            starts = [self.positions[i] for i in rows]
            accepted = super().decode(rows, width=width)
            graph = self.model.graphs["target", len(rows), self.last_width]
            h, _ = graph.result
            if not self.model.rank:
                h = h.reshape(len(rows), 8, -1).cpu().view(torch.uint8).numpy()
                bits = [[hashlib.sha256(v).digest() for v in row] for row in h]
                targets, drafts = graph.verification.tolist()
                log.append(
                    {
                        "rows": list(rows),
                        "starts": starts,
                        "accepted": accepted,
                        "targets": targets,
                        "drafts": drafts,
                        "hidden": bits,
                    }
                )
            return accepted

    return Packet(model)


def compare_records(a, b):
    keys = ("drafts", "targets", "hidden")
    delta = {k: 0 for k in keys}
    affected = {k: 0 for k in keys}
    first = {}
    changes = good = checked = diffcounts = 0
    shapes = True
    for i, (x, y) in enumerate(zip(a, b)):
        if x["rows"] != y["rows"] or x["starts"] != y["starts"]:
            shapes = False
            break
        checked += 1
        for r, (u, v) in enumerate(zip(x["accepted"], y["accepted"], strict=True)):
            diffcounts += int(len(u) != len(v))
            changes += int(u != v)
            good += min(len(u), len(v))
            for k in keys:
                for c, (left, right) in enumerate(zip(x[k][r], y[k][r], strict=True)):
                    if left != right:
                        if k not in first:
                            first[k] = [i + 1, r + 1, c + 1, len(u), len(v)]
                        delta[k] += 1
                        affected[k] += int(c < min(len(u), len(v)))
    return {
        "prefix_packets": checked,
        "all_shapes": shapes and len(a) == len(b),
        "accepted_positions": good,
        "changed_counts": diffcounts,
        "changed_accepted_rows": changes,
        "delta": delta,
        "delta_in_accepted": affected,
        "first_change": first,
    }


def trace(model, rows, warm, flow, tokenizer):
    import torch

    from tests.pace44_ab import memory
    from tests.s4group47_ab import evaluate, play, select
    from tests.s4pack_ab import score_and_keep

    prev = reference = first = orig = None
    identical = True
    for i, g in enumerate(["base", "repeat", "pad", "pad", "base"]):
        select(model, None, g)
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_stats()["num_alloc_retries"]
        log = []
        result, check = play(model, rows, warm, flow, True, packets=log)
        allocated = memory(model, before)
        if not model.rank:
            ref, eq, stats = evaluate(
                rows,
                tokenizer,
                (result[0], [v.copy() for v in result[1]], result[2]),
                check,
                reference,
            )
            if reference is None:
                first, reference, orig = log, ref, check
            _, prior, match = score_and_keep(rows, tokenizer, result, prev)
            if prev is None:
                prev = prior
            identical &= all(eq.values())
            print(
                json.dumps(
                    dict(
                        phase="audit",
                        mode=g,
                        index=i,
                        packets=check["packets"],
                        positions=check["positions"],
                        matching_requests=match["matching_requests"],
                        output_tokens=stats["output_tokens"],
                        quality_pct=stats["quality_pct"],
                        equal=eq,
                        per_rank={
                            k: [u == v for u, v in zip(orig[k], check[k])]
                            for k in ("target_hidden_bf16", "verification_and_acceptance")
                        },
                        compare=compare_records(first, log),
                        **allocated,
                    )
                ),
                flush=True,
            )

    if not model.rank and not identical:
        raise ValueError("Packet trace changed, inspect per-field aggregates")
