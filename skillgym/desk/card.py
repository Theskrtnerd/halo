"""Print the machine-readable desk data card for the White Circle Halo Competition."""

import json
from pathlib import Path

from skillgym import desk


def data_card():
    sources = json.loads(Path(__file__).with_name("provenance.json").read_text())
    return {
        "name": "SkillGym desk for the White Circle Halo Competition",
        "suite_version": desk.VERSION,
        "families": [
            {
                "name": family,
                "splits": ["train", "dev", "test"],
                "sources": [row for row in sources if row["family"] == family],
            }
            for family in desk.FAMILIES
        ],
        "procedure_text": "Original local operating guides adapt workflow concepts from the pinned sources. "
        "The exercises do not reproduce upstream SKILL.md files.",
        "fixtures": "The requests, records, thresholds, routing tables, timestamps and tool responses are generated. "
        "Each twin changes the reference policy while preserving the request and starting business records.",
        "collection": "The generator produces prompts and a deterministic checker. Teachers supply training "
        "conversations on training families. Export replays trajectories against the checker.",
        "desk_teacher_models": ["zai-org/GLM-5.4", "z-ai/glm-5.3", "deepseek/deepseek-v4-pro-0813"],
        "released_row_counts": {"train": None, "dev": None, "test": None},
        "all_family_sft_export": {"optimizer": 5274, "validation": 277, "other_splits": 0},
        "split_design": "Train, dev and test reserve request wording, world seeds and active policy profiles. Dev and test use evaluation-only routing teams, components, case numbers and amount ranges. Owners are split-specific. "
        "The default train generator excludes five families. The all-family recipe opts into train fixtures for them. "
        "Each cross-validation fold excludes its target procedures. Test generation requires explicit opt-in.",
        "limitations": [
            "Skill prose, shelf descriptions, tool schemas, workflow semantics and guide layouts are shared across splits. Inactive guide references use the common default policy. Those materials define the task. The text audit compares requests separately from the full opening and starting world.",
            "Synthetic bounded records and nine tools approximate office work. The scores measure these local procedures.",
            "Several families share routing rules and a case-review API. Family transfer can reuse those mechanics.",
            "Twins share a fixture. Report paired outcomes and treat seeds as the sampling units.",
            "Blanked removes guide and reference text. Owner lookups do not need a guide and are excluded from the blanked diagnostic.",
            "Fresh dev seeds change the fixtures within the same hand-authored families. They do not introduce new procedures.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(data_card(), indent=2))  # noqa: T201
