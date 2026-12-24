"""Regenerate the numerical source CSV for MXRot Figure 15 from frozen inputs."""
import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
KEYS = ("olive", "ant", "mant", "micro", "M2XFP", "MXRot")
LABELS = ("MX-OliVe", "MX-ANT", "MX-M-ANT", "MicroScopiQ", "M²XFP", "MXRot")
PARTS = ("Core", "Buffer", "DRAM", "Static")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reproduce():
    workload = load(ROOT / "inputs/workloads.json")
    delta = load(ROOT / "inputs/shape_energy.json")
    base = load(ROOT / "inputs/baseline_304kib.json")
    baseline_cycles = load(ROOT / "inputs/baseline_cycles.json")
    assert workload["mode"] == delta["mode"] == "cap224mid1024"
    assert base["capacity_KiB"] == 304
    assert workload["changed"].keys() == delta["changed"].keys()
    models, ledgers, direct, counts = {}, {}, {}, {}
    for model, phases in workload["plans"].items():
        original_cycles = replay_cycles = 0
        original_reads = replay_reads = 0
        corrections = {part: [] for part in PARTS}
        for operations in phases.values():
            for m, n, k, repeat in operations:
                shape = f"{m}x{n}x{k}"
                old = workload["original"][shape]
                original_cycles += repeat * (old["total_cycles"] + 1)
                original_reads += repeat * old["read_requests"]
                pair = delta["changed"].get(shape)
                if pair is None:
                    replay_cycles += repeat * (old["total_cycles"] + 1)
                    replay_reads += repeat * old["read_requests"]
                    continue
                before, after = pair["before"], pair["after"]
                clock = workload["changed"][shape]["after"]
                assert before["cycles"] == old["total_cycles"] + 1
                assert before["read_requests"] == old["read_requests"]
                assert after["cycles"] == clock["total_cycles"] + 1
                assert after["read_requests"] == clock["read_requests"]
                assert before["write_requests"] == after["write_requests"]
                replay_cycles += repeat * after["cycles"]
                replay_reads += repeat * after["read_requests"]
                for part in PARTS:
                    corrections[part].append(repeat * (after["energy_J"][part] - before["energy_J"][part]))
        energy = deepcopy(base["energy_J"][model])
        for part in PARTS:
            energy["MXRot"][part] += math.fsum(corrections[part])
        totals = {key: math.fsum(energy[key].values()) for key in KEYS}
        frozen = baseline_cycles["models"][model]
        cycles = {
            key: sum(repeat * baseline_cycles["shape_counters"][design][f"{m}x{n}x{k}"]["cycles"]
                     for operations in phases.values()
                     for design, m, n, k, repeat in operations)
            for key, phases in frozen["operations"].items()
        }
        cycles["M2XFP"] = frozen["M2XFP_cycles"]
        cycles["MXRot"] = replay_cycles
        speed = {key: cycles["olive"] / cycles[key] for key in KEYS}
        efficiency = {key: totals["olive"] / totals[key] for key in KEYS}
        models[model] = {"speed": speed, "efficiency": efficiency}
        ledgers[model] = energy
        direct[model] = {"speed": speed["MXRot"] / speed["M2XFP"],
                         "efficiency": totals["M2XFP"] / totals["MXRot"]}
        counts[model] = {"original_cycles": original_cycles, "cycles": replay_cycles,
                         "original_reads": original_reads, "reads": replay_reads, "design_cycles":cycles}
    avg = {metric: {key: mean(row[metric][key] for row in models.values()) for key in KEYS}
           for metric in ("speed", "efficiency")}
    direct_avg = {"mxrot_vs_m2_speed": mean(v["speed"] for v in direct.values()),
                  "mxrot_vs_m2_energy": mean(v["efficiency"] for v in direct.values())}
    return {"models": models, "energy_J": ledgers, "avg": avg, "direct": direct_avg, "counts": counts}


def verify(actual, expected):
    # Reference archive is used only here, never as a computational input.
    def walk(a, b, path):
        if isinstance(b, dict):
            for key, value in b.items():
                walk(a[key], value, path + "/" + key)
        else:
            if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
                raise RuntimeError(f"Mismatch {path}: {a} != {b}")
    for key in ("models", "energy_J", "avg", "direct"):
        walk(actual[key], expected[key], key)


def source_rows(result):
    rows = []
    for m, values in result["models"].items():
        for k, label in zip(KEYS, LABELS):
            energy = result["energy_J"][m][k]
            total = math.fsum(energy.values())
            row = {"model": m, "method": label, "speedup": values["speed"][k],
                   "energy_efficiency": values["efficiency"][k], "total_energy_J": total}
            for part in PARTS:
                row[f"{part.lower()}_energy_J"] = energy[part]
                row[f"{part.lower()}_efficiency_stack"] = values["efficiency"][k] * energy[part] / total
            rows.append(row)
    for k, label in zip(KEYS, LABELS):
        group = [r for r in rows if r["method"] == label and r["model"] != "Average"]
        avg = {"model": "Average", "method": label,
               "speedup": result["avg"]["speed"][k], "energy_efficiency": result["avg"]["efficiency"][k]}
        for part in PARTS:
            field = f"{part.lower()}_efficiency_stack"
            avg[field] = mean(r[field] for r in group)
        rows.append(avg)
    return rows


def plot(result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = source_rows(result)
    groups = list(result["models"]) + ["Average"]
    styles = dict(zip(PARTS, ("#477DB3", "#E6AD51", "#86A8A2", "#9B9BA2")))
    width, gap = .76, 1.0
    x = [i*(len(KEYS)+gap)+j for i in range(len(groups)) for j in range(len(KEYS))]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(12,5.6))
    top.bar(x, [r["speedup"] for r in rows], width=width, color="#3A73A7", label="Speedup")
    accumulated = [0.0] * len(rows)
    for part in reversed(PARTS):
        values = [r[f"{part.lower()}_efficiency_stack"] for r in rows]
        bottom.bar(x, values, bottom=accumulated, width=width, color=styles[part], label=part)
        accumulated = [a+b for a,b in zip(accumulated,values)]
    for axis,ylabel in [(top,"Speedup"),(bottom,"Energy efficiency")]:
        axis.axhline(1, linestyle="--", color="gray", linewidth=.7)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y",alpha=.2)
        axis.set_axisbelow(True)
    bottom.set_xticks([i*(len(KEYS)+gap)+2.5 for i in range(len(groups))],
                      [m.replace("Llama-3","LLaMA-3").replace("-v0.3","") for m in groups],rotation=15)
    # Method order is identical in each group and stated in the caption.
    bottom.set_xlabel("Left to right per model: " + " / ".join(LABELS))
    bottom.legend(ncol=4, loc="upper left",fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"figure15.pdf",bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT/"outputs")
    p.add_argument("--plot", action="store_true", help="Also render a PDF (requires matplotlib)")
    args = p.parse_args()
    result = reproduce()
    verify(result, load(ROOT/"reference/fig15_expected.json"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = source_rows(result)
    path = args.output_dir/"figure15_source.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.output_dir/"figure15_reproduced.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if args.plot:
        plot(result,args.output_dir)
    print("Verified against archived Figure 15 source data.")
    print(f"MXRot / MX-OliVe: {result['avg']['speed']['MXRot']:.4f}x speed, {result['avg']['efficiency']['MXRot']:.4f}x energy efficiency")
    print(f"MXRot / M2XFP: {result['direct']['mxrot_vs_m2_speed']:.4f}x speed, {result['direct']['mxrot_vs_m2_energy']:.4f}x energy efficiency")
    print(f"CSV: {path}")


if __name__ == "__main__":
    main()
