"""Resume benchmark_variants.py in a NEW folder; never modify the source run.

Usage:
    python resume_benchmark.py --input data/variants/20261129_235613_978785

Uses benchmark_variants.py's make_ai()/play_match() functions and reconstructs
the original schedule for both legacy and extended benchmark_variants.py runs.
"""

import argparse
import csv
import itertools
import json
import math
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path


LEGACY_MATCH_FIELDS = (
    "match_id pair_id mode param iterations c minimax_depth seed "
    "agent_x agent_o status winner turns placed_moves lost_x lost_o "
    "match_time_sec error"
).split()
LEGACY_MOVE_FIELDS = (
    "match_id turn player agent row col event time_ms tree_depth "
    "nodes_created nodes_visited root_visits"
).split()
LEGACY_ROOT_FIELDS = (
    "match_id turn player agent row col W N mean_reward selected"
).split()

COUNT_FIELDS = (
    "attempts completed wins draws losses errors turn_limits "
    "search_calls total_search_ms lost_turns"
).split()


def read_header(path, required, label):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
    missing = set(required) - set(fields)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    return fields


def schedule(config, has_uct_mode=False):
    agents = config["agents"]
    if config.get("match_mode") == "vs_minimax":
        pairs = [(a, "minimax") for a in agents if a != "minimax"]
    else:
        pairs = list(itertools.combinations(agents, 2))
    if "env_configs" in config:
        env_configs = [(item["mode"], item["param"]) for item in config["env_configs"]]
    else:
        env_configs = [
            (mode, 0 if mode == "basic" else config[mode])
            for mode in config["modes"]
        ]

    shared_seed = config.get("seed_strategy") == "shared_per_repeat"
    uct_mode = config.get("uct_mode", config.get("mcts_mode", "std"))

    match_id = pair_id = 0
    cases = itertools.product(
        env_configs, config["iters"],
        range(len(pairs)), range(config["games"]),
    )
    for (mode, param), iterations, pair_index, repeat in cases:
        pair_id += 1
        a, b = pairs[pair_index]
        seed = (
            config["seed"] + repeat
            if shared_seed
            else config["seed"] + pair_index * 100000 + repeat
        )
        for agent_x, agent_o in ((a, b), (b, a)):
            match_id += 1
            job = {
                "match_id": match_id,
                "pair_id": pair_id,
                "mode": mode,
                "param": param,
                "iterations": iterations,
                "c": config["c"],
                "minimax_depth": config["depth"],
                "seed": seed,
                "agent_x": agent_x,
                "agent_o": agent_o,
            }
            if has_uct_mode:
                job["uct_mode"] = uct_mode
            yield job


def reader_for(stream, required, label):
    reader = csv.DictReader(stream)
    missing = set(required) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    return reader


def valid_row_shape(row, fields):
    return None not in row and all(row.get(field) is not None for field in fields)


def read_results(folder, jobs, match_fields):
    results = {}
    ignored_tail = False
    with (folder / "match_results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        reader = reader_for(stream, match_fields, "match_results.csv")
        for row in reader:
            if not valid_row_shape(row, match_fields):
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


def scan_moves(path, results, move_fields):
    """Validate committed turns; ignore orphan turns from unfinished matches."""
    statistics = defaultdict(lambda: {"calls": 0, "time_ms": 0.0, "lost": 0})
    turn_counts = defaultdict(int)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = reader_for(stream, move_fields, "move_metrics.csv")
        for row in reader:
            try:
                match_id = int(row.get("match_id") or "")
            except ValueError:
                continue  # A crash may leave an incomplete uncommitted tail.
            if match_id not in results:
                continue
            if not valid_row_shape(row, move_fields):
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
    uct_mode = config.get("uct_mode", config.get("mcts_mode", "std"))
    q = config.get("q", 0.4)
    variation = config.get("variation", 0.8)
    ablation_rollout = config.get("ablation_rollout", "adv_heuristic")
    tactics = config.get("tactics", True)
    branch = config.get("branch", 12)
    for name in config["agents"]:
        bot = bench.make_ai(
            name,
            config["depth"],
            config["seed"],
            config["c"],
            uct_mode=uct_mode,
            q=q,
            variation=variation,
            ablation_rollout=ablation_rollout,
            tactics=tactics,
            branch=branch,
        )
        if bench.is_mcts_family(name):
            exp_branch = branch
            exp_tactics = tactics
            if name == "mcts_pure":
                exp_mode = uct_mode
                exp_rollout = "random"
                exp_branch = None
                exp_tactics = False
            elif name.startswith("uct_"):
                exp_mode = name.removeprefix("uct_")
                exp_rollout = ablation_rollout
            elif bench.is_so_ismcts_agent(name):
                exp_mode = uct_mode
                exp_rollout = "adv_heuristic" if name == "so_ismcts" else name.removeprefix("so_ismcts_")
            else:
                exp_mode = uct_mode
                body = name.removeprefix("mcts_")
                if body.endswith("_noheur"):
                    body = body.removesuffix("_noheur")
                    exp_tactics = False
                exp_rollout = body
            expected = {
                "branch": exp_branch,
                "c_param": config["c"],
                "mode": exp_mode,
                "tactics": exp_tactics,
                "final_move": config.get("final_move", "visits"),
                "variation": variation,
                "variation_plies": config.get("variation_plies", 10),
                "rollout_type": exp_rollout,
            }
            if exp_rollout == "eval" and bot.rollout_kw.get("eval_scale") != config.get("eval_scale", 3000):
                raise ValueError("eval_scale changed since the original run.")
        else:
            expected = {
                "branch": 12,
                "max_depth": config["depth"],
                "use_alpha_beta": True, "heuristics": True,
            }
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


def write_summary(folder, results, metrics, has_uct_mode=False):
    group_fields = (
        "mode param iterations uct_mode c minimax_depth agent opponent".split()
        if has_uct_mode
        else "mode param iterations c minimax_depth agent opponent".split()
    )
    summary_fields = group_fields + COUNT_FIELDS + [
        "win_rate", "score_rate", "mean_search_ms", "mean_lost_turns"
    ]
    buckets = defaultdict(lambda: {field: 0 for field in COUNT_FIELDS})
    for match_id, row in sorted(results.items()):
        for player, agent, opponent in (
            (1, row["agent_x"], row["agent_o"]),
            (-1, row["agent_o"], row["agent_x"]),
        ):
            if has_uct_mode:
                key = (
                    row["mode"], int(row["param"]), int(row["iterations"]),
                    row["uct_mode"], float(row["c"]), int(row["minimax_depth"]), agent, opponent,
                )
            else:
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
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        for key, bucket in sorted(buckets.items()):
            completed, calls = bucket["completed"], bucket["search_calls"]
            writer.writerow({
                **dict(zip(group_fields, key)), **bucket,
                "win_rate": bucket["wins"] / completed if completed else None,
                "score_rate": (bucket["wins"] + 0.5 * bucket["draws"]) / completed if completed else None,
                "mean_search_ms": bucket["total_search_ms"] / calls if calls else None,
                "mean_lost_turns": bucket["lost_turns"] / completed if completed else None,
            })
    temporary.replace(folder / "summary.csv")


def resume(source, bench, workers=1):
    source = Path(source).resolve()
    config = json.loads((source / "config.json").read_text(encoding="utf-8-sig"))
    required = {"agents", "modes", "iters", "games", "seed", "depth", "c", "max_turns"}
    if required - config.keys():
        raise ValueError("config.json is not from the expected benchmark version.")

    match_fields = read_header(source / "match_results.csv", LEGACY_MATCH_FIELDS, "match_results.csv")
    move_fields = read_header(source / "move_metrics.csv", LEGACY_MOVE_FIELDS, "move_metrics.csv")
    root_fields = read_header(source / "root_stats.csv", LEGACY_ROOT_FIELDS, "root_stats.csv")
    has_uct_mode = "uct_mode" in match_fields

    check_backend(bench, config)
    jobs = {job["match_id"]: job for job in schedule(config, has_uct_mode=has_uct_mode)}
    results = read_results(source, jobs, match_fields)
    scan_moves(source / "move_metrics.csv", results, move_fields)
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
            ("match_results.csv", match_fields),
            ("move_metrics.csv", move_fields),
            ("root_stats.csv", root_fields),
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
    # Legacy config (không có khóa include_known) từng chạy với Match.view mặc định (include_known=True).
    args_cfg = {
        "uct_mode": config.get("uct_mode", config.get("mcts_mode", "std")),
        "q": config.get("q", 0.4),
        "variation": config.get("variation", 0.8),
        "ablation_rollout": config.get("ablation_rollout", "adv_heuristic"),
        "tactics": config.get("tactics", True),
        "branch": config.get("branch", 12),
        "include_known": config.get("include_known", True),
        "log_obs": config.get("log_obs", "observation" in move_fields),
        **config,
    }
    args = argparse.Namespace(**args_cfg)
    with ExitStack() as stack:
        writers, streams = {}, []
        for filename, fields in (
            ("match_results.csv", match_fields),
            ("move_metrics.csv", move_fields),
            ("root_stats.csv", root_fields),
        ):
            stream = stack.enter_context((output / filename).open(
                "a", encoding="utf-8", newline=""
            ))
            writers[filename] = csv.DictWriter(stream, fieldnames=fields)
            streams.append(stream)

        def write_job_result(job, result, move_rows, root_rows):
            for row in move_rows:
                writers["move_metrics.csv"].writerow({k: row.get(k) for k in move_fields})
            for row in root_rows:
                writers["root_stats.csv"].writerow({k: row.get(k) for k in root_fields})
            writers["match_results.csv"].writerow({k: result.get(k) for k in match_fields})
            for stream in streams:
                stream.flush()
            print(
                f"[{job['match_id']}/{len(jobs)}] {job['mode']}(N={job['param']}) | "
                f"X={job['agent_x']} vs O={job['agent_o']} | I={job['iterations']} "
                f"-> {result['status']}; winner={result['winner']}",
                flush=True,
            )

        if workers <= 1:
            for job in pending:
                result, _, move_rows, root_rows = bench.run_match_record(job, args)
                write_job_result(job, result, move_rows, root_rows)
        else:
            payloads = [(job, args_cfg) for job in pending]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for job, (result, _, move_rows, root_rows) in zip(
                    pending, pool.map(bench._worker_run, payloads)
                ):
                    write_job_result(job, result, move_rows, root_rows)

    combined = read_results(output, jobs, match_fields)
    metrics = scan_moves(output / "move_metrics.csv", combined, move_fields)
    write_summary(output, combined, metrics, has_uct_mode=has_uct_mode)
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
    parser.add_argument("--workers", type=int, default=4, help="Số tiến trình song song khi resume (mặc định 4)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers phải >= 1")
    import benchmark_variants as bench
    resume(args.input, bench, workers=args.workers)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Resume again using --input with the NEW output folder printed above.")
        raise SystemExit(130)
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        raise SystemExit(f"Resume error: {exc}")
