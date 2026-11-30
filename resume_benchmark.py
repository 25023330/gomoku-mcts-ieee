"""Resume benchmark_variants.py in a NEW folder; never modify the source run.

Usage:
    python resume_benchmark.py --input data/variants/20261129_235613_978785

Requires the benchmark_variants.py supplied in this conversation. Uses its
existing make_ai()/play_match() functions and reconstructs the original schedule.
"""

import argparse
import csv
import itertools
import json
import math
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path


GROUP_FIELDS = "mode param iterations c minimax_depth agent opponent".split()
COUNT_FIELDS = (
    "attempts completed wins draws losses errors turn_limits "
    "search_calls total_search_ms lost_turns"
).split()
SUMMARY_FIELDS = GROUP_FIELDS + COUNT_FIELDS + [
    "win_rate", "score_rate", "mean_search_ms", "mean_lost_turns"
]
MATCH_FIELDS = (
    "match_id pair_id mode param iterations c minimax_depth seed "
    "agent_x agent_o status winner turns placed_moves lost_x lost_o "
    "match_time_sec error"
).split()
MOVE_FIELDS = (
    "match_id turn player agent row col event time_ms tree_depth "
    "nodes_created nodes_visited root_visits"
).split()
ROOT_FIELDS = (
    "match_id turn player agent row col W N mean_reward selected"
).split()


def schedule(config):
    agents = config["agents"]
    pairs = list(itertools.combinations(agents, 2))
    match_id = pair_id = 0
    cases = itertools.product(
        config["modes"], config["iters"],
        range(len(pairs)), range(config["games"]),
    )
    for mode, iterations, pair_index, repeat in cases:
        pair_id += 1
        a, b = pairs[pair_index]
        seed = config["seed"] + pair_index * 100000 + repeat
        for agent_x, agent_o in ((a, b), (b, a)):
            match_id += 1
            yield {
                "match_id": match_id, "pair_id": pair_id,
                "mode": mode, "param": 0 if mode == "basic" else config[mode],
                "iterations": iterations, "c": config["c"],
                "minimax_depth": config["depth"], "seed": seed,
                "agent_x": agent_x, "agent_o": agent_o,
            }


def reader_for(stream, required, label):
    reader = csv.DictReader(stream)
    missing = set(required) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    return reader


def valid_row_shape(row, fields):
    return None not in row and all(row.get(field) is not None for field in fields)


def read_results(folder, jobs):
    results = {}
    ignored_tail = False
    with (folder / "match_results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        reader = reader_for(stream, MATCH_FIELDS, "match_results.csv")
        for row in reader:
            if not valid_row_shape(row, MATCH_FIELDS):
                ignored_tail = True
                continue
            if ignored_tail:
                raise ValueError("Malformed match record in the middle of the file.")
            match_id = int(row["match_id"])
            if match_id in results or match_id not in jobs:
                raise ValueError(f"Duplicate/unknown match_id: {match_id}")
            for field, expected in jobs[match_id].items():
                actual = row[field]
                same = (
                    math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
                    if isinstance(expected, (int, float)) else actual == expected
                )
                if not same:
                    raise ValueError(f"Match {match_id}: {field} differs from config.json.")
            if row["status"] not in ("completed", "error", "turn_limit"):
                raise ValueError(f"Match {match_id}: invalid status.")
            if row["status"] == "completed" and row["winner"] not in ("-1", "0", "1"):
                raise ValueError(f"Match {match_id}: invalid winner.")
            results[match_id] = row
    return results


def scan_moves(path, results):
    """Validate committed turns; ignore orphan turns from unfinished matches."""
    statistics = defaultdict(lambda: {"calls": 0, "time_ms": 0.0, "lost": 0})
    turn_counts = defaultdict(int)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = reader_for(stream, MOVE_FIELDS, "move_metrics.csv")
        for row in reader:
            try:
                match_id = int(row.get("match_id") or "")
            except ValueError:
                continue  # A crash may leave an incomplete uncommitted tail.
            if match_id not in results:
                continue
            if not valid_row_shape(row, MOVE_FIELDS):
                raise ValueError(f"Incomplete move row for recorded match {match_id}.")
            player, turn = int(row["player"]), int(row["turn"])
            elapsed = float(row["time_ms"])
            if player not in (1, -1) or row["event"] not in ("move", "lost"):
                raise ValueError(f"Invalid move event in match {match_id}.")
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"Invalid time in match {match_id}.")
            expected_agent = results[match_id]["agent_x" if player == 1 else "agent_o"]
            if row["agent"] != expected_agent or (match_id, turn) in seen:
                raise ValueError(f"Duplicate/mismatched move in match {match_id}.")
            seen.add((match_id, turn))
            turn_counts[match_id] += 1
            stat = statistics[match_id, player]
            stat["calls"] += 1
            stat["time_ms"] += elapsed
            stat["lost"] += row["event"] == "lost"
    for match_id, result in results.items():
        if result["status"] != "completed":
            continue
        turns = int(result["turns"])
        if turn_counts[match_id] != turns:
            raise ValueError(f"Match {match_id}: move log incomplete; source untouched.")
        if int(result["placed_moves"]) + int(result["lost_x"]) + int(result["lost_o"]) != turns:
            raise ValueError(f"Match {match_id}: inconsistent turn totals.")
        for player, field in ((1, "lost_x"), (-1, "lost_o")):
            if statistics[match_id, player]["lost"] != int(result[field]):
                raise ValueError(f"Match {match_id}: {field} differs from move log.")
    return statistics


def check_backend(bench, config):
    if list(bench.AGENTS) != config["agents"]:
        raise ValueError("AGENTS/order changed since the original run.")
    for name in config["agents"]:
        bot = bench.make_ai(name, config["depth"], config["seed"], config["c"])
        expected = {"branch": config.get("branch", 12)}
        if name.startswith("mcts"):
            expected.update({
                "c_param": config["c"],
                "mode": config.get("mcts_mode", "std"),
                "tactics": config.get("tactics", True),
                "final_move": config.get("final_move", "visits"),
                "variation": config.get("variation", 0.8),
                "variation_plies": config.get("variation_plies", 10),
                "rollout_type": name.removeprefix("mcts_"),
            })
            if name == "mcts_eval" and bot.rollout_kw.get("eval_scale") != config.get("eval_scale", 3000):
                raise ValueError("eval_scale changed since the original run.")
        else:
            expected.update({
                "max_depth": config["depth"],
                "use_alpha_beta": True, "heuristics": True,
            })
        for attribute, value in expected.items():
            current = getattr(bot, attribute, None)
            if current != value:
                raise ValueError(
                    f"{name}.{attribute}: current={current!r}, original={value!r}. "
                    "Restore the original settings before resuming; do not relabel config.json."
                )


def copy_committed_log(source, destination, fields, keep):
    with source.open(encoding="utf-8-sig", newline="") as src, destination.open(
        "w", encoding="utf-8-sig", newline=""
    ) as dst:
        reader = reader_for(src, fields, source.name)
        writer = csv.DictWriter(dst, fieldnames=fields)
        writer.writeheader()
        for row in reader:
            try:
                match_id = int(row.get("match_id") or "")
            except ValueError:
                continue
            if match_id not in keep:
                continue
            if not valid_row_shape(row, fields):
                raise ValueError(f"Incomplete committed row in {source.name}.")
            writer.writerow({field: row[field] for field in fields})


def write_summary(folder, results, metrics):
    buckets = defaultdict(lambda: {field: 0 for field in COUNT_FIELDS})
    for match_id, row in sorted(results.items()):
        for player, agent, opponent in (
            (1, row["agent_x"], row["agent_o"]),
            (-1, row["agent_o"], row["agent_x"]),
        ):
            key = (
                row["mode"], int(row["param"]), int(row["iterations"]),
                float(row["c"]), int(row["minimax_depth"]), agent, opponent,
            )
            bucket = buckets[key]
            bucket["attempts"] += 1
            if row["status"] != "completed":
                bucket["errors" if row["status"] == "error" else "turn_limits"] += 1
                continue
            winner = int(row["winner"])
            bucket["completed"] += 1
            bucket["wins"] += winner == player
            bucket["draws"] += winner == 0
            bucket["losses"] += winner == -player
            bucket["search_calls"] += metrics[match_id, player]["calls"]
            bucket["total_search_ms"] += metrics[match_id, player]["time_ms"]
            bucket["lost_turns"] += int(row["lost_x" if player == 1 else "lost_o"])
    temporary = folder / "summary.pending.csv"
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for key, bucket in sorted(buckets.items()):
            completed, calls = bucket["completed"], bucket["search_calls"]
            writer.writerow({
                **dict(zip(GROUP_FIELDS, key)), **bucket,
                "win_rate": bucket["wins"] / completed if completed else None,
                "score_rate": (bucket["wins"] + 0.5 * bucket["draws"]) / completed if completed else None,
                "mean_search_ms": bucket["total_search_ms"] / calls if calls else None,
                "mean_lost_turns": bucket["lost_turns"] / completed if completed else None,
            })
    temporary.replace(folder / "summary.csv")


def resume(source, bench):
    source = Path(source).resolve()
    config = json.loads((source / "config.json").read_text(encoding="utf-8-sig"))
    required = {"agents", "modes", "iters", "games", "seed", "depth", "c", "max_turns"}
    if required - config.keys():
        raise ValueError("config.json is not from the expected benchmark version.")
    check_backend(bench, config)
    jobs = {job["match_id"]: job for job in schedule(config)}
    results = read_results(source, jobs)
    scan_moves(source / "move_metrics.csv", results)
    pending = [job for mid, job in jobs.items() if mid not in results]
    print(f"Recorded: {len(results)}/{len(jobs)}; remaining: {len(pending)}", flush=True)
    if not pending:
        print("All scheduled matches are already recorded; no games restarted.")
        return source

    output = source.parent / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # Prepare outside data/variants so the plotter cannot select a half-copied run.
    with tempfile.TemporaryDirectory(prefix="resume_setup_", dir=source.parent.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        print("Copying recorded matches and removing orphan move/root rows...", flush=True)
        for filename, fields in (
            ("match_results.csv", MATCH_FIELDS),
            ("move_metrics.csv", MOVE_FIELDS),
            ("root_stats.csv", ROOT_FIELDS),
        ):
            copy_committed_log(source / filename, stage / filename, fields, results)
        metadata = {
            **config,
            "resumed_from": str(source),
            "resumed_at": datetime.now().isoformat(timespec="seconds"),
            "matches_reused": len(results),
        }
        (stage / "config.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        stage.rename(output)

    print(f"New output: {output}\nOriginal source is unchanged.", flush=True)
    args = argparse.Namespace(**config)
    with ExitStack() as stack:
        writers, streams = {}, []
        for filename, fields in (
            ("match_results.csv", MATCH_FIELDS),
            ("move_metrics.csv", MOVE_FIELDS),
            ("root_stats.csv", ROOT_FIELDS),
        ):
            stream = stack.enter_context((output / filename).open(
                "a", encoding="utf-8", newline=""
            ))
            writers[filename] = csv.DictWriter(stream, fieldnames=fields)
            streams.append(stream)
        for job in pending:
            mid = job["match_id"]
            print(
                f"[{mid}/{len(jobs)}] {job['mode']} | "
                f"X={job['agent_x']} vs O={job['agent_o']} | I={job['iterations']}",
                flush=True,
            )
            result, _ = bench.play_match(
                job, args, writers["move_metrics.csv"], writers["root_stats.csv"]
            )
            writers["match_results.csv"].writerow(result)
            for stream in streams:
                stream.flush()
            print(f"  -> {result['status']}; winner={result['winner']}", flush=True)

    combined = read_results(output, jobs)
    metrics = scan_moves(output / "move_metrics.csv", combined)
    write_summary(output, combined, metrics)
    statuses = defaultdict(int)
    for result in combined.values():
        statuses[result["status"]] += 1
    print(f"\nFinished: {len(combined)}/{len(jobs)}; {dict(statuses)}", flush=True)
    print(f"Output: {output}", flush=True)
    print(f'Next: python plot_variants.py --input "{output}"', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Folder of the interrupted run")
    args = parser.parse_args()
    import benchmark_variants as bench
    resume(args.input, bench)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Resume again using --input with the NEW output folder printed above.")
        raise SystemExit(130)
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        raise SystemExit(f"Resume error: {exc}")
