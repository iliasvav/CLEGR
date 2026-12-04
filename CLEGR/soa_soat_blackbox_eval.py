"""Combined SOA/SOAT black-box evaluation via the original CLEGR training.py.

Place next to training.py in CLEGR/CLEGR.

    python soa_soat_blackbox_eval.py all
    python soa_soat_blackbox_eval.py summary

For individual conditions, use 'all' (recommended). It runs 400 held-out
questions once per condition and automatically derives separate SOA, SOAT,
and combined metrics and prediction CSVs.

Uses seed=0, generation mode, and the existing checkpoint/LoRA loader.
Does not train or modify model weights.
"""

import csv
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MODES = ("adjacency", "local", "distance")
TOKEN_MODES = ("no_graph", "with_graph")
OUTPUT_DIR = Path("logs/soa_soat_blackbox")
TASKS = ("StationOneApart", "StationOneApartTrue")
TASK_COUNTS = {"StationOneApart": 200, "StationOneApartTrue": 200}
TOTAL_COUNT = sum(TASK_COUNTS.values())



def clean_bool(value):
    s = str(value).strip().lower()
    if s == "true":
        return 1
    if s == "false":
        return 0
    return None


def summarize_runs():
    """Produce metrics and paired predictions by template and on all 400 QAs."""
    import pandas as pd
    from sklearn.metrics import (
        balanced_accuracy_score, f1_score, matthews_corrcoef, confusion_matrix,
    )

    records = []
    for mode in MODES:
        for tokens in TOKEN_MODES:
            stem = f"soa_soat_{mode}_{tokens}_seed0"
            csv_path = OUTPUT_DIR / (stem + ".csv")
            manifest_path = OUTPUT_DIR / (stem + "_manifest.csv")
            if not (csv_path.exists() and manifest_path.exists()):
                raise FileNotFoundError(f"Missing {csv_path} or {manifest_path}")

            pred = pd.read_csv(csv_path, keep_default_na=False)
            manifest = pd.read_csv(manifest_path, keep_default_na=False)
            if len(pred) != TOTAL_COUNT or len(manifest) != TOTAL_COUNT:
                raise AssertionError(f"{stem}: expected {TOTAL_COUNT} rows; got "
                                     f"{len(pred)} predictions and {len(manifest)} manifest rows")
            if "Question Type" not in pred or "Question Type" not in manifest:
                raise AssertionError(f"{stem}: missing Question Type column")
            if not pred["Question Type"].astype(str).equals(manifest["Question Type"].astype(str)):
                raise AssertionError(f"{stem}: question-type/order mismatch")
            if set(pred["Question Type"].unique()) != set(TASKS):
                raise AssertionError(f"{stem}: unexpected task(s)")
            for task, count in TASK_COUNTS.items():
                if (pred["Question Type"] == task).sum() != count:
                    raise AssertionError(f"{stem}: expected {count} {task} rows")

            gt = pred["Ground Truth"].map(clean_bool)
            expected_gt = manifest["Ground Truth"].map(clean_bool)
            if gt.isna().any() or not gt.equals(expected_gt):
                raise AssertionError(f"{stem}: ground-truth/order mismatch")

            output = pred["Prediction"].map(clean_bool)
            valid = output.notna()
            strict_correct = valid & output.eq(gt)

            paired = manifest.copy()
            paired["Prediction"] = pred["Prediction"].to_numpy()
            paired["Valid Prediction"] = valid.to_numpy()
            paired["Correct"] = strict_correct.to_numpy()
            paired.to_csv(OUTPUT_DIR / (stem + "_paired.csv"), index=False)

            for label, selection in [
                ("SOA", pred["Question Type"] == TASKS[0]),
                ("SOAT", pred["Question Type"] == TASKS[1]),
                ("Combined", pd.Series(True, index=pred.index)),
            ]:
                subgroup = paired.loc[selection].copy()
                group_csv = OUTPUT_DIR / (stem + "_" + label.lower() + ".csv")
                subgroup.to_csv(group_csv, index=False)

                g = gt.loc[selection]
                p = output.loc[selection]
                v = valid.loc[selection]
                strict = strict_correct.loc[selection]
                if v.any():
                    y = g.loc[v].astype(int).to_numpy()
                    yh = p.loc[v].astype(int).to_numpy()
                    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
                    # If a class has no support among valid rows, balanced
                    # accuracy is not meaningful for this comparison.
                    bal = float(balanced_accuracy_score(y, yh)) if len(set(y)) == 2 else float("nan")
                    macro = float(f1_score(y, yh, labels=[0, 1], average="macro", zero_division=0))
                    mcc = float(matthews_corrcoef(y, yh))
                else:
                    tn = fp = fn = tp = 0
                    bal = macro = mcc = float("nan")

                records.append({
                    "Subset": label,
                    "Condition": mode,
                    "Graph tokens": tokens == "with_graph",
                    "Questions": len(subgroup),
                    "Ground Truth True": int(g.sum()),
                    "Ground Truth False": int((1 - g).sum()),
                    "Valid predictions": int(v.sum()),
                    "Valid rate": round(float(v.mean()), 6),
                    "Strict accuracy (invalid=wrong)": round(float(strict.mean()), 6),
                    "Balanced accuracy (valid-only)": bal,
                    "Macro F1 (valid-only)": macro,
                    "MCC (valid-only)": mcc,
                    "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
                    "TPR (valid-only)": float(tp/(tp+fn)) if tp+fn else float("nan"),
                    "TNR (valid-only)": float(tn/(tn+fp)) if tn+fp else float("nan"),
                    "Output CSV": str(group_csv),
                })

    summary = pd.DataFrame(records)
    all_path = OUTPUT_DIR / "soa_soat_18_results_summary.csv"
    summary.to_csv(all_path, index=False)
    for name in ("SOA", "SOAT", "Combined"):
        summary[summary["Subset"] == name].to_csv(
            OUTPUT_DIR / f"soa_soat_{name.lower()}_six_experiments_summary.csv", index=False
        )
    print("\nSIX CONDITIONS COMPLETE: SOA / SOAT / COMBINED (18 result rows)\n")
    print(summary.drop(columns="Output CSV").to_string(index=False))
    print(f"\nFull summary: {all_path}")

def run_all():
    assert Path("training.py").is_file(), "Run from CLEGR/CLEGR (next to training.py)."
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        for token_mode in TOKEN_MODES:
            stem = f"soa_soat_{mode}_{token_mode}_seed0"
            output = OUTPUT_DIR / (stem + ".csv")
            # Only skip outputs that have both an intact 400-row prediction
            # file and a matching manifest. A partial CSV must be rerun.
            manifest_path = OUTPUT_DIR / (stem + "_manifest.csv")
            if output.exists() and manifest_path.exists():
                try:
                    with output.open(newline="", encoding="utf-8") as f:
                        count_pred = sum(1 for _ in csv.DictReader(f))
                    with manifest_path.open(newline="", encoding="utf-8") as f:
                        count_manifest = sum(1 for _ in csv.DictReader(f))
                    if count_pred == count_manifest == TOTAL_COUNT:
                        print(f"Skipping completed output {output}", flush=True)
                        continue
                except (OSError, csv.Error):
                    pass
                print(f"Incomplete output detected; rerunning {stem}", flush=True)
            cmd = [
                sys.executable, __file__, mode, token_mode,
                "--method=tea-glm",
                "--dataset=clegr-reasoning",
                "--compact_dataset=True",
                "--llm_model_name=qwen2.5-1.5b",
                "--use_lora=True",
                "--evaluate=True",
                "--eval_split=test",
                "--eval_mode=generation",
                "--context_mode=full",
                f"--no_graph_token={'True' if token_mode == 'no_graph' else 'False'}",
                "--num_workers=0",
                "--num_gpus=1",
                "--batch_size=1",
                "--use_wandb=False",
                "--seed=0",
            ]
            print("\nRUN:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
    summarize_runs()


def parse_stations(question):
    match = re.search(
        r"Are\s+(.+?)\s+and\s+(.+?)\s+connected by the same station\?",
        str(question), flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        raise ValueError(f"Unrecognized SOA question: {question!r}")
    return match.group(1).strip(), match.group(2).strip()


def names_from_context(context):
    match = re.search(
        r"--- Nodes ---\s*\n(.*?)\n\s*--- Edges ---",
        str(context), flags=re.DOTALL,
    )
    if match is None:
        raise ValueError("Missing '--- Nodes ---' CSV section in CLEGR context")
    rows = csv.DictReader(io.StringIO(match.group(1).strip()))
    names = {int(row["id"]): row["name"].strip() for row in rows}
    if len(set(names.values())) != len(names):
        raise ValueError("Duplicate station names: ambiguous SOA queries")
    return names


def prepare_graph(data):
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(data.x.shape[0]))
    graph.add_edges_from(
        (int(u), int(v)) for u, v in data.edge_index.t().tolist()
    )
    names = names_from_context(data.context)
    assert set(graph.nodes) == set(names), "Graph IDs and context node IDs differ"
    return graph, names, {name: idx for idx, name in names.items()}


def make_context(mode, graph, names, reverse, station_a, station_b):
    import networkx as nx

    a, b = reverse[station_a], reverse[station_b]
    if mode == "adjacency":
        rows = []
        for name in sorted(reverse):
            idx = reverse[name]
            adjacent = sorted(names[v] for v in graph.neighbors(idx))
            rows.append(f"{name}: {', '.join(adjacent) if adjacent else '(none)'}")
        return (
            "Graph information:\n"
            "This is an undirected, unweighted graph. Every station is "
            "listed with all of its directly adjacent stations.\n"
            "Adjacency list:\n" + "\n".join(rows)
        )

    if mode == "local":
        na = sorted(names[v] for v in graph.neighbors(a))
        nb = sorted(names[v] for v in graph.neighbors(b))
        connected = "Yes" if graph.has_edge(a, b) else "No"
        return (
            "Graph information:\n"
            "This is an undirected, unweighted graph. The following are "
            "the complete immediate neighborhoods of the queried stations.\n"
            f"Direct neighbors of {station_a}: {', '.join(na) if na else '(none)'}\n"
            f"Direct neighbors of {station_b}: {', '.join(nb) if nb else '(none)'}\n"
            f"Are {station_a} and {station_b} directly adjacent? {connected}"
        )

    if mode == "distance":
        try:
            distance = nx.shortest_path_length(graph, a, b)
            fact = f"{distance} edges (hops)"
        except nx.NetworkXNoPath:
            fact = "undefined because there is no connecting path"
        return (
            "Graph information:\n"
            "The graph is undirected and unweighted.\n"
            f"The shortest-path distance between {station_a} "
            f"and {station_b} is {fact}."
        )
    raise ValueError(f"Unknown condition: {mode}")


def run_one(mode, token_mode):
    # Import the original training.py so its checkpoint and LoRA checks,
    # generation procedure, and evaluator remain unchanged.
    from absl import app, flags
    import training
    from torch.utils.data import Dataset

    FLAGS = flags.FLAGS
    original_split = training.split_dataset
    stem = f"soa_soat_{mode}_{token_mode}_seed0"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    class SOATestOnly(Dataset):
        def __init__(self, base, indices):
            self.base = base
            self.indices = indices
            self.cache = {}
            self.manifest = []
            for i in indices:
                record = base.qa_records[i]
                self.manifest.append({
                    "Original QA Index": i,
                    "Graph ID": record["graph_id"],
                    "Question": record["question"],
                    "Ground Truth": record["label"],
                    "Question Type": record["question_type"],
                })

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            data = self.base[self.indices[index]]
            assert data.question_type in TASKS, data.question_type
            a_name, b_name = parse_stations(data.question)
            gid = self.base.qa_records[self.indices[index]]["graph_id"]
            if gid not in self.cache:
                self.cache[gid] = prepare_graph(data)
            graph, names, reverse = self.cache[gid]
            if a_name not in reverse or b_name not in reverse:
                raise ValueError("SOA/SOAT query refers to an unknown station")
            from networkx import shortest_path_length, NetworkXNoPath
            try:
                distance = shortest_path_length(graph, reverse[a_name], reverse[b_name])
            except NetworkXNoPath:
                distance = None
            expected = distance == 2
            observed = clean_bool(data.label)
            if observed is None or expected != bool(observed):
                raise AssertionError(
                    f"{data.question_type} graph/label mismatch at QA {self.indices[index]}: "
                    f"d={distance}, label={data.label}"
                )
            data.context = make_context(mode, graph, names, reverse, a_name, b_name)
            return data

    def soa_split(dataset, seed):
        train, val, test = original_split(dataset, seed)
        assert seed == 0, "Use seed 0 for comparable 400-question test set"
        assert len(test) == 6430, "Unexpected test split"
        indices = [
            i for i in test.indices
            if dataset.qa_records[i]["question_type"] in TASKS
        ]
        assert len(indices) == TOTAL_COUNT, f"Expected {TOTAL_COUNT} SOA+SOATs, got {len(indices)}"
        for task, expected_count in TASK_COUNTS.items():
            observed_count = sum(dataset.qa_records[i]["question_type"] == task for i in indices)
            assert observed_count == expected_count, (task, observed_count)
        assert len({dataset.qa_records[i]["graph_id"] for i in indices}) == 100
        only_soas = SOATestOnly(dataset, indices)
        with open(OUTPUT_DIR / (stem + "_manifest.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=only_soas.manifest[0].keys())
            writer.writeheader()
            writer.writerows(only_soas.manifest)
        print(
            f"[SOA+SOAT] {mode=} {token_mode=} | ",
            f"{len(indices)} questions, 100 held-out graphs",
            flush=True,
        )
        # The exact input question text is left untouched.
        example = only_soas[0]
        print("\n[SOA+SOAT] FIRST REPLACEMENT CONTEXT:\n", example.context[:2200], flush=True)
        print("\n[SOA+SOAT] ORIGINAL QUESTION:\n", example.question, flush=True)
        return train, val, only_soas

    training.split_dataset = soa_split
    training.build_output_csv_path = lambda: str(OUTPUT_DIR / (stem + ".csv"))

    def guarded_main(argv):
        if FLAGS.seed != 0 or FLAGS.eval_split != "test":
            raise ValueError("This script requires --seed=0 --eval_split=test")
        if FLAGS.context_mode != "full":
            raise ValueError("Replacement contexts require --context_mode=full")
        if not FLAGS.evaluate or FLAGS.eval_mode != "generation":
            raise ValueError("SOA/SOAT script only supports generation evaluation")
        if FLAGS.no_graph_token != (token_mode == "no_graph"):
            raise ValueError("Token-mode flag disagrees with experiment name")
        return training.main(argv)

    app.run(guarded_main)


if __name__ == "__main__":
    if not Path("training.py").is_file():
        raise SystemExit("Run from the CLEGR/CLEGR directory containing training.py")
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python soa_soat_blackbox_eval.py all | <adjacency|local|distance> <no_graph|with_graph> [flags]")
    action = sys.argv[1]
    if action == "all":
        if len(sys.argv) != 2:
            raise SystemExit("Use 'python soa_soat_blackbox_eval.py all' with no extra flags")
        run_all()
    elif action == "summary":
        summarize_runs()
    else:
        if action not in MODES or len(sys.argv) < 3 or sys.argv[2] not in TOKEN_MODES:
            raise SystemExit("Invalid mode. Use adjacency/local/distance and no_graph/with_graph")
        token_mode = sys.argv[2]
        del sys.argv[1:3]  # Leave standard training.py flags for absl.
        run_one(action, token_mode)
