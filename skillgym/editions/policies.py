"""Tool-only policies for the office dockets."""

import json
import re

from skillgym.editions.claims import DOCUMENTS, NOTICE, SECTIONS, SHAPES, editions


def read_rule(spec, text):
    # Locate the changed phrase by its surrounding source words. This distinguishes the
    # routine and extended deadlines even when they occur in the same sentence.
    body = DOCUMENTS[spec["document"]]["body"]
    old, template = spec["edits"][0]
    left, right = body.split(old, 1)
    start = re.escape(left[-28:])
    end = re.escape(right[:24])
    pattern = re.escape(template).replace(r"\{\}", r"(.+?)")
    match = re.search(start + pattern + end, text)
    if not match:
        raise ValueError("Missing operative clause")
    value = match[1]
    if spec["shape"] == "directory":
        return value
    return float(value) if spec.get("unit") == "multiple" else int(value)


def play(env, policy="oracle", alternative=False):
    request = env.messages()[-1]["content"]
    target = re.search(r"OFF-\d+", request)[0]
    docket = env.call("api_get", {"collection": "cases", "id": target})
    facts = json.loads(env.call("read_file", {"path": docket["attachment"]})["content"])
    topic = next(key for key, spec in SECTIONS.items() if spec["question"] in request)
    name = topic
    if policy == "overlap":
        words = set(re.findall(r"[a-z]+", request.lower()))
        name = max(env.shelf, key=lambda key: len(words.intersection(key.split("-"))))
    loaded = env.call("load_skill", {"name": name})
    if alternative:
        env.call("api_list", {"collection": "cases"})
        loaded = env.call("read_file", {"path": f"/skills/{name}/SKILL.md"})
    spec = SECTIONS[name]
    if policy == "oracle":
        if not loaded["content"].startswith(NOTICE):
            return "STATUS: blocked - section unavailable"
        rule = read_rule(spec, loaded["content"])
        result = SHAPES[spec["shape"]](spec, rule, facts)
    elif policy == "lookup":
        matches = re.findall(r"\b(?:\d{4}-\d{2}-\d{2}|R-\d+|[A-Z]\. [A-Z][a-z]+)\b|\$\d+", request)
        if not matches:
            return "STATUS: blocked - no literal result"
        result = matches if matches[0].startswith("R-") else matches[0]
    elif policy == "ignore-body":
        # A clerk keeps a separate office's rule and uses today's records, ignoring the loaded text.
        rule = editions(name, 0)[0][0]
        try:
            result = SHAPES[spec["shape"]](spec, rule, facts)
        except StopIteration:
            return "STATUS: blocked - designated official absent from directory"
    elif policy in ("overlap", "public-prior"):
        if topic != name:
            return "STATUS: blocked - unrelated section"
        result = SHAPES[spec["shape"]](spec, spec["published"], facts)
    else:
        raise ValueError(policy)
    env.call("write_file", {"path": docket["worksheet"], "revision": 0, "content": json.dumps({"result": result})})
    return "STATUS: done"
