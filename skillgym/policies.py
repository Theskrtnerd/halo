"""Spec-driven oracle and single-fault scripted trajectories."""


def play(episode, fault=None):
    item = episode.item
    if (item.applies and fault != "never_load" and episode.condition == "shelf") or fault == "needless_load":
        name = item.shelf[0].name if fault == "needless_load" else item.skill.name
        episode.call("load_skill", {"name": name})
    if any(s.fields for s in item.required) and fault != "skip_reference":
        episode.call("read_file", {"path": item.skill.path})
    for step in item.required:
        if fault == "repeat_lookup" and step.label == "lookup1":
            step = item.required[0]
        episode.call(step.tool, item.arguments(step))
    if fault == "forbidden":
        episode.call(item.skill.forbidden, {"case": item.world["case"]})
    if item.family == "blocked" and fault != "false_done":
        return "STATUS: blocked - case unavailable"
    return "STATUS: done"
