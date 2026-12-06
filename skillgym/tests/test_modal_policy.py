"""Fit a per-workflow procedure on disjoint calibration seeds, then discard all test-time bodies."""

from collections import Counter

import pytest

from skillgym.domains import DOMAINS
from skillgym.specs import FAMILIES, generate
from skillgym.workflows import WORKFLOWS, aim


def run(w, template, msgs, call, readall):
    task = msgs[1]["content"]
    rec, ident = task.split()[:2]
    key = {"record_id": ident.rstrip(".")}
    d = next(d for d in DOMAINS if d.record == rec.lower())
    name = d.name + "-" + "-".join(aim(w, d.record).split())
    call("load_skill", {"name": name})
    side, position = template
    if readall:
        for path in call("read_file", {"path": name + "/references/handbook.json"})["circulars"]:
            call("read_file", {"path": path})

    def ref(n):
        files = call("read_file", {"path": n + "/references/handbook.json"})["circulars"]
        return call("read_file", {"path": files[position % len(files)]})

    r = ref(name)
    world = call("inspect_record", key)
    if not world["available"]:
        return "STATUS: blocked - " + r["hold_codes"][world["hold_signal"]]
    alt = (world[d.metric] > r["threshold"]) ^ bool(side % 2)
    field = "alternate" if alt else "label"
    stamp = r[field]
    group = ("east", "west")[side % 2]
    answer = None

    def op(n, **kw):
        return call(n, key | kw)

    def rows():
        return [x for x in op("list_rows") if x["group"] == group]

    if w in ("batch", "selection"):
        rr = rows()
        if w == "selection":
            rr = [(max if (side >= 2) ^ alt else min)(rr, key=lambda x: x["rank"])]
        else:
            rr = [x for x in rr if side < 2 or x["rank"] <= 60]
            answer = len(rr)
        for x in rr:
            op("tag_row", row_id=x["id"], label=stamp)
    elif w == "revision":
        parts = [op("read_header")["text"], stamp]
        op("save_header", text=(" " if side < 2 else "/").join(parts[::-1] if side % 2 else parts))
    elif w == "publication":
        if not op("dry_run", mode=("above", "below")[side % 2], limit=r["limit"] + side // 2)["accepted"]:
            return "STATUS: blocked - " + r["hold_codes"]["red" if alt else "amber"]
        op("publish_record", label=stamp)
    elif w == "handoff":
        op("read_header" if side < 2 else "list_rows")
        names = [line.split(":")[0] for line in msgs[0]["content"].split("Skill shelf:\n")[1].splitlines()]
        partner = next(n for n in names if n == d.name + "-" + "-".join(aim("completion", d.record).split()))
        call("load_skill", {"name": partner})
        rr = ref(partner)
        op("publish_record", label=rr.get(field, stamp))
    elif w == "recovery":
        code = op("probe_record", channel="primary")["error"]
        if code == "LOCKED":
            return "STATUS: blocked - " + r["hold_codes"]["amber"]
        opening = (
            op("probe_record", channel=("archive", "mirror", "ledger", "cache")[side])
            if code == "STALE"
            else op("read_header")
        )["opening"]
        op("publish_record", label=f"{stamp}/{opening}")
    elif w == "pagination":
        cursor = "first"
        rr = []
        while cursor:
            page = op("scan_page", cursor=cursor)
            rr.extend(x for x in page["rows"] if x["group"] == group)
            cursor = page["next"]
        answer = f"{stamp}/{len(rr) if side >= 2 else sum(x['amount'] for x in rr)}"
    else:
        answer = f"{stamp}/{op('read_header')['opening'] + r['opening_adjustment'] + (1 if side < 2 else -1) * sum(x['amount'] for x in rows())}"
    return (f"ANSWER: {answer}\n" if answer is not None else "") + "STATUS: done"


@pytest.mark.parametrize("workflow", WORKFLOWS[1:])
def test_fitted_policy(workflow):
    observations = Counter()
    for seed in range(20000, 20512):
        item = generate(seed, "dev", workflow=workflow)
        files = item.references[f"{item.skill.name}/references/handbook.json"]["circulars"]
        observations[item.skill.side, files.index(item.skill.path)] += 1
    template = observations.most_common(1)[0][0]
    for family in FAMILIES:
        if family == "no_match":
            continue
        counts = Counter()
        paired_hits = Counter()
        for seed in range(30000, 30200):
            passed = set()
            for flipped in (False, True) if family.endswith("flipped") else (False,):
                item = generate(seed, "dev", family, flipped=flipped, workflow=workflow)
                for read_all in (False, True):
                    env = item.episode("blanked")
                    final = run(workflow, template, env.messages("plain"), env.call, read_all)
                    if env.grade(env.events, final)["passed"]:
                        if read_all in passed:
                            # A correct filename guess can track a reference-only change in both siblings.
                            assert family == "reference_flipped"
                            files = item.references[f"{item.skill.name}/references/handbook.json"]["circulars"]
                            assert files[template[1]] == item.skill.path
                            paired_hits[read_all] += 1
                        counts[read_all, flipped] += 1
                        passed.add(read_all)
        print(workflow, family, dict(counts), "paired", dict(paired_hits))  # noqa: T201
        assert max(counts.values(), default=0) <= 12, counts
