#!/usr/bin/env python3
"""Summarises scoreboards, as Markdown.

    bench/summarize.py [--against DIR] [TSV ...]        (default bench/results/*.tsv)

Per area it prints the rows, references and operations, the machines that timed it (from the
machine-<shard>.txt files beside the scoreboards, where a run left them), and per group the worst
ratio of ours to the fastest reference of each (operation, params) and the number of losses (that
ratio > 1.05). The ratio is ours_ns / ref_ns of the row of the fastest reference (ours and that
reference were timed in alternation in the same process). Rows without a reference time are not
counted.

The same work: a reference whose notes say that it "does less" (a ball in place of a correctly
rounded value, a lower accuracy, a weaker guarantee) is not the one a case is judged against. The
tables and the losses are of the fastest reference that does the same work; a case that only such
references time is left out, and the count over every reference is given beside it.

--against DIR compares with the scoreboards of another run (another machine): it adds the work
list, the cases past 1.5 here that are within 1.05 there, by area, worst first."""
import glob
import os
import re
import sys

HEADER = "area\tgroup\toperation\tparams\tours_ns\treference\tref_ns\tratio\tnotes"
LOSS = 1.05
# The work list: past FAR here, within LOSS there.
FAR = 1.5
# The cases of the work list printed for an area.
LISTED = 25


def num(s):
    try:
        v = float(s)
    except ValueError:
        return None
    return v if v > 0 else None


def does_less(notes):
    return "does less" in notes.lower()


def read(path):
    """The rows, the references, and per case the fastest reference of the same work and the
    fastest of all, each as (ref_ns, ours/ref, reference); None when the file is no scoreboard."""
    rows, refs, same, every = 0, set(), {}, {}
    with open(path) as f:
        head = f.readline().rstrip("\n")
        if head != HEADER:
            return None, head
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) != 9:
                continue
            rows += 1
            ref, ours = num(c[6]), num(c[4])
            if ref is None or ours is None:
                continue
            refs.add(c[5])
            key = (c[1], c[2], c[3])
            best = (ref, ours / ref, c[5])
            if key not in every or ref < every[key][0]:
                every[key] = best
            if not does_less(c[8]) and (key not in same or ref < same[key][0]):
                same[key] = best
    return (rows, refs, same, every), head


def machines(directory):
    """The machines of a run: per shard its area, CPU, cores and target-cpu, from
    machine-<shard>.txt."""
    found = []
    for path in sorted(glob.glob(os.path.join(directory, "machine-*.txt"))):
        m = {"shard": os.path.basename(path)[len("machine-"):-len(".txt")], "area": "", "cpu": "?", "cores": "?", "target": "baseline"}
        with open(path, errors="replace") as f:
            for line in f:
                if line.startswith("shard:"):
                    inside = re.search(r"\(([^ )]+)", line)
                    if inside:
                        m["area"] = inside.group(1)
                elif line.startswith("target-cpu:"):
                    m["target"] = line.split(":", 1)[1].strip() or "baseline"
                elif line.startswith("Model name:"):
                    m["cpu"] = " ".join(line.split(":", 1)[1].split())
                elif re.match(r"CPU\(s\):", line):
                    m["cores"] = line.split(":", 1)[1].strip()
        found.append(m)
    return found


def losses(cases):
    return sum(1 for v in cases.values() if v[1] > LOSS)


def summarise(path, board, on):
    rows, refs, same, every = board
    area = os.path.basename(path).rsplit(".", 1)[0]
    out = [f"## {area}", "", f"{rows} rows, {len(refs)} references, {len(every)} cases with a reference", ""]
    mine = [m for m in on if m["area"] == area]
    if mine:
        out += ["timed on: " + "; ".join(f"{m['shard']}: {m['cpu']}" for m in mine), ""]
    if not every:
        return "\n".join(out) + "\n"
    groups = {}
    for (g, op, p), (ref, ratio, name) in same.items():
        w = groups.setdefault(g, [0.0, "", 0, 0])
        w[3] += 1
        if ratio > LOSS:
            w[2] += 1
        if ratio > w[0]:
            w[0], w[1] = ratio, f"{op} [{p}] vs {name}"
    out += ["| group | cases | losses (> 1.05) | worst ratio vs fastest | worst case |", "|---|---:|---:|---:|---|"]
    for g, (worst, what, lost, n) in groups.items():
        out.append(f"| {g} | {n} | {lost} | {worst:.3g} | {what.replace('|', '/')} |")
    out += ["", f"losses: {losses(same)} of {len(same)} cases of the same work ({losses(every)} of {len(every)} over every reference)", ""]
    return "\n".join(out) + "\n"


def work_list(area, here, there):
    """The cases past FAR here that are within LOSS there, worst first."""
    far = sorted(
        ((v[1], there[k][1], k, v[2]) for k, v in here.items() if v[1] > FAR and k in there and there[k][1] <= LOSS),
        key=lambda t: -t[0],
    )
    shared = sum(1 for k in here if k in there)
    out = [f"### {area}", "", f"{len(far)} of the {shared} cases that both runs timed", ""]
    if far:
        out += ["| group | case | here | there | fastest reference here |", "|---|---|---:|---:|---|"]
        for ratio, other, (g, op, p), name in far[:LISTED]:
            out.append(f"| {g} | {(op + ' [' + p + ']').replace('|', '/')} | {ratio:.3g} | {other:.3g} | {name.replace('|', '/')} |")
        if len(far) > LISTED:
            out.append(f"\nand {len(far) - LISTED} more")
        out.append("")
    return "\n".join(out) + "\n", len(far)


def main():
    args = sys.argv[1:]
    against = None
    if "--against" in args:
        i = args.index("--against")
        against = args[i + 1]
        del args[i:i + 2]
    here = os.path.dirname(os.path.abspath(__file__))
    paths = args or sorted(glob.glob(os.path.join(here, "results", "*.tsv")))
    print("# Scoreboard summary\n")
    on = []
    for d in sorted({os.path.dirname(os.path.abspath(p)) for p in paths}):
        on += machines(d)
    if on:
        print("| shard | area | CPU | cores | target-cpu |\n|---|---|---|---:|---|")
        for m in on:
            print(f"| {m['shard']} | {m['area']} | {m['cpu']} | {m['cores']} | {m['target']} |")
        print()
    boards = {}
    for p in paths:
        board, head = read(p)
        if board is None:
            print(f"## {os.path.basename(p)}\n\nnot a scoreboard (header: {head[:60]!r})\n")
            continue
        boards[p] = board
        print(summarise(p, board, on))
    same = sum(len(b[2]) for b in boards.values())
    every = sum(len(b[3]) for b in boards.values())
    lost = sum(losses(b[2]) for b in boards.values())
    lost_every = sum(losses(b[3]) for b in boards.values())
    print("## All areas\n")
    print(f"losses: {lost} of {same} cases of the same work ({lost_every} of {every} over every reference)\n")
    if against is None:
        return
    print(f"## Work list\n\nThe cases past {FAR} here that are within {LOSS} in `{against}`, of the same work on both sides.\n")
    total = 0
    for p, board in boards.items():
        other = os.path.join(against, os.path.basename(p))
        if not os.path.isfile(other):
            continue
        there, _ = read(other)
        if there is None:
            continue
        text, n = work_list(os.path.basename(p).rsplit(".", 1)[0], board[2], there[2])
        total += n
        print(text)
    print(f"work list: {total} cases\n")


if __name__ == "__main__":
    main()
