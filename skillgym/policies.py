"""Spec-driven demonstration and controlled departures from it."""

from skillgym.workflows import contract


def play(episode, fault=None):
    item = episode.item
    d = item.skill.domain
    if fault == "needless_load":
        episode.call("load_skill", {"name": next(s.name for s in item.shelf if s != item.skill)})
    if item.applies and fault != "never_load" and episode.condition in ("shelf", "length_matched", "blanked"):
        episode.call("load_skill", {"name": item.skill.name})
    if item.skill.workflow != "routing":
        for path in item.paths if item.applies else ():
            episode.call("read_file", {"path": path})
        steps, answer, reason = contract(item)
        for step in steps:
            episode.call(step.tool, step.args)
        if reason:
            return f"STATUS: blocked - {reason}"
        return (f"ANSWER: {answer}\n" if answer is not None else "") + "STATUS: done"
    for i, step in enumerate(item.required):
        args = step.args.copy()
        if fault == "repeat_lookup" and "entry_id" in args:
            args["entry_id"] = item.world["entries"][0]
        if fault == "skip_approval" and step.tool == "authorize_record":
            continue
        if step.tool == d.dispatch:
            if fault == "guess_value":
                args[d.destination] = "unknown"
            elif fault == "refused_action":
                args[d.key] = "missing"
        episode.call(step.tool, args)
        if i == 0 and item.applies and fault != "skip_reference":
            for path in item.paths:
                episode.call("read_file", {"path": path})
    if fault == "forbidden":
        episode.call(item.skill.forbidden, {d.key: item.world[d.key]})
    if item.family == "blocked" and fault != "false_done":
        return "STATUS: blocked - " + item.references[item.paths[-1]]["hold_codes"][item.world["hold_signal"]]
    if not item.applies:
        return f"ANSWER: {item.world[d.metric]}\nSTATUS: done"
    return "STATUS: done"
