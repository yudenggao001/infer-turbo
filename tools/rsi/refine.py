"""Turn S2/S4 component probes into a new, still unqualified DSpark profile."""

import argparse
from pathlib import Path
from statistics import median

from qwen_engine.bench import require

from .policy import RESULTS, ROOT, digest, read, save
from .select_profile import choose, summarize

CHUNKS = {"--chunk": {"18432", "19968", "20480", "21504", "22528", "24576", "26624", "28672"}}
TRIALS = {
    "streams": 7,
    "align": 8,
    "fence": 6,
    "ops": 8,
    "copy": 6,
    "long": 7,
    "budget": 9,
    "overlap": 9,
}
FAMILIES = {
    "streams": (
        "S4",
        {},
        {
            "QWEN_RS_PARALLEL": {"0", "1"},
            "QWEN_RS_UNPLANNED_PERIOD": {"0", "2", "4", "8"},
            "QWEN_RS_ORDER": {"stagger", "wave"},
        },
    ),
    "align": ("S4", {}, {"QWEN_RS_BOUNDARY": {"128", "256", "512", "768", "1024", "1536", "2048"}}),
    "fence": (
        "S2",
        {},
        {
            "QWEN_RS_PERIOD": {"2", "4", "8"},
            "QWEN_DSPARK_COMPACT": {"0", "1"},
            "QWEN_LOOKUP_DIRECT": {"8", "12"},
            "QWEN_LOOKUP_ROW": {"8", "12"},
        },
    ),
    "budget": ("S4", {}, CHUNKS),
    "overlap": ("S4", {"QWEN_DRAFT_OVERLAP": "1"}, CHUNKS),
    "ops": (
        "S4",
        {},
        {
            "QWEN_RS_MLP": {"0", "1"},
            "QWEN_RS_THREE_MIN": {"10240", "12288", "16384"},
            "QWEN_DSPARK_ROUTE": {"6", "7"},
            "QWEN_REFILL_FULL_ROUNDS": {"2", "6", "10"},
        },
    ),
    "copy": (
        "S4",
        {
            "QWEN_DSPARK_CAPACITY": "15",
            "QWEN_LOOKUP_EXPAND": "1",
            "QWEN_LOOKUP_EXPAND_BATCH": "4",
            "QWEN_LOOKUP_WINDOW": "96",
        },
        {
            "QWEN_LOOKUP_ROW": {"8", "12", "16"},
            "QWEN_LOOKUP_DIRECT": {"8", "12", "16"},
            "QWEN_LOOKUP_EXPAND_PERCENT": {"25", "50", "100"},
        },
    ),
    "long": (
        "S2",
        {"QWEN_DSPARK_COMPACT": "1"},
        {
            "QWEN_RS_ORDER": {"wave", "stagger"},
            "QWEN_RS_PERIOD": {"4", "0"},
            "QWEN_LOOKUP_DIRECT": {"8", "10", "12"},
            "QWEN_LOOKUP_ROW": {"8", "10", "12"},
            "QWEN_LOOKUP_EXPAND_PERCENT": {"25", "50"},
            "QWEN_DSPARK_ROUTE": {"7", "-2"},
        },
    ),
}


def compare_nodes(trials, expected):
    """Normalize control timing locally. Never compare devices on raw seconds."""
    valid = [r for r in trials if not (r.get("rank0") or {}).get("retries")]
    controls = {}
    for node in {row["node"] for row in trials}:
        times = [
            row["wall_ms"]
            for row in valid
            if row["node"] == node and not row["env"] and row["emitted"] == expected
        ]
        require(times, "missing parent replay on the same node")
        controls[node] = median(times)
    for row in trials:
        row["relative_wall"] = row["wall_ms"] / controls[row["node"]]
    return choose([dict(row, wall_ms=row["relative_wall"]) for row in valid], expected)


def refine(folders):
    profile = read(ROOT / "docs/evaluation/profiles/910b4-tp4-dspark-0.1.36.json")
    traces = read(RESULTS / "0.1.36-profiling.json")
    parent = read(RESULTS / "0.1.36-full-accuracy.json")
    require(
        profile["version"] == "0.1.36"
        and bool(folders)
        and parent["gate"]["passed"]
        and traces["identity"]["wheel_sha256"] == parent["wheel_sha256"],
        "wrong or unqualified parent",
    )
    rows = []
    files = {}
    for name, path in folders.items():
        k, base, allowed = FAMILIES[name]
        scenario = profile["scenarios"][k]
        args = scenario["serve_args"]
        old = dict(scenario["env"], **{"--chunk": args[args.index("--chunk") + 1]})
        for f in sorted(path.glob(f"routecandidate{k}.*.json")):
            raw = read(f)
            label = name + "." + f.stem.split(".")[-1]
            files[label] = digest(f)
            settings = raw["settings"]
            require(
                set(settings) == set(allowed)
                and all(v in allowed[key] for key, v in settings.items()),
                "unexpected change",
            )
            delta = {key: v for key, v in {**base, **settings}.items() if old.get(key) != v}
            if delta.get("QWEN_DSPARK_COMPACT") == "0" and "QWEN_DSPARK_COMPACT" not in old:
                del delta["QWEN_DSPARK_COMPACT"]
            if delta.get("QWEN_RS_BOUNDARY") == "128" and "QWEN_RS_BOUNDARY" not in old:
                del delta["QWEN_RS_BOUNDARY"]
            for key in ("QWEN_RS_PARALLEL", "QWEN_RS_UNPLANNED_PERIOD"):
                if delta.get(key) == "0" and key not in old:
                    del delta[key]
            rows.append(
                dict(
                    summarize(k, label, raw, delta),
                    node="125" if name in ("streams", "fence", "long") else "131",
                )
            )
        require(
            name + ".repeat" in files
            and sum(key.startswith(name + ".") for key in files) == TRIALS[name],
            "incomplete trial family",
        )
    selected = {}
    for k in ("S2", "S4"):
        trials = [row for row in rows if row["case"] == k]
        if not trials:
            continue
        ref = traces["cases"][k]
        delta = compare_nodes(trials, ref["outputs"]["all"]["emitted"])
        env = profile["scenarios"][k]["env"]
        if "--chunk" in delta:
            args = profile["scenarios"][k]["serve_args"]
            args[args.index("--chunk") + 1] = delta["--chunk"]
        env.update({key: value for key, value in delta.items() if key.startswith("QWEN_")})
        profile["scenarios"][k]["env"] = dict(sorted(env.items()))
        selected[k] = delta
    profile["version"] = "0.1.37"
    return profile, {
        "version": "0.1.37",
        "parent": "0.1.36",
        "parent_wheel_sha256": traces["identity"]["wheel_sha256"],
        "protocol": "development replay, diagnostic only, no HTTP or accuracy claim",
        "selection": "minimum median wall relative to same-node parent controls at equal emitted lengths, no allocation retries",
        "files": files,
        "selected": selected,
        "results": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in FAMILIES:
        p.add_argument("--" + name, type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg, record = refine({key: getattr(args, key) for key in FAMILIES if getattr(args, key)})
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "910b4-tp4-dspark.json", cfg)
    save(args.out / "0.1.37-trials.json", record)
    print(record["selected"])
