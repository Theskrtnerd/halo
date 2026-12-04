"""Spec-driven demonstration and controlled departures from it."""


def play(episode, fault=None):
    item = episode.item
    d = item.skill.domain
    if fault == "needless_load":
        episode.call("load_skill", {"name": next(s.name for s in item.shelf if s != item.skill)})
    if item.applies and fault != "never_load" and episode.condition in ("shelf", "length_matched"):
        episode.call("load_skill", {"name": item.skill.name})
    for i, step in enumerate(item.required):
        if i == 1 and fault != "skip_reference":
            for path in item.paths:
                episode.call("read_file", {"path": path})
        args = step.args.copy()
        if fault == "repeat_lookup" and "entry_id" in args:
            args["entry_id"] = item.world["entries"][0]
        if fault == "skip_approval" and step.tool == "authorize_" + d.record:
            continue
        if step.tool == d.dispatch:
            if fault == "guess_value":
                args[d.destination] = "unknown"
            elif fault == "refused_action":
                args[d.key] = "missing"
        episode.call(step.tool, args)
    if fault == "forbidden":
        episode.call(item.skill.forbidden, {d.key: item.world[d.key]})
    if item.family == "blocked" and fault != "false_done":
        return "STATUS: blocked - record unavailable"
    return "STATUS: done"
