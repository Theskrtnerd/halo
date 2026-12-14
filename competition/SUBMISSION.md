# Following service-desk procedures with GPT-OSS

Team lead: @Theskrtnerd. Track: ft-gpt-oss.

Halo fine-tuned `openai/gpt-oss-20b` on checked teacher conversations. Rank-32 LoRA updated attention and expert projections. The pretrained attention sinks stayed frozen. Each pair of desk cases shares a request and starting records. Changing the procedure changes the action the case requires.

Across three runs on the same 264 shelf episodes, the base averaged 149 passes and the selected checkpoint averaged 220⅔. The paired gain was +27.15 percentage points (95% interval +15.03 to +42.05). Both models ran on one H100 at medium reasoning effort and temperature zero.

MCP triggers scored 41/80 for base and 78/80 for the selected model. SOPBench shelf scored 14/189 for base and 50/189 for the selected model.

Serve the [merged checkpoint](https://huggingface.co/theskrtnerd/skillgym-gpt-oss-20b) or the BF16 base using the [recorded settings](evidence/serving.txt), then run the scorer from the checkout.

```bash
python3 -m skillgym.desk.score
```

The dev requests use separate wording and fixture values. The selected checkpoint passed 247/264 on these seed IDs in the earlier suite. Its errors on the revised cases included incorrect calculations and reviews filed on owner lookups. Held-out extract-validation regressed in the earlier family folds. Modal ran training and evaluation. Nebius and OpenRouter supplied teachers and pilots. The [data card](desk-data-card.json) identifies the procedure sources. The final code is on the [public `work` branch](https://github.com/Theskrtnerd/halo/tree/work).

[Full training dataset](https://huggingface.co/datasets/theskrtnerd/skillgym-desk) · [Competition writeup](https://huggingface.co/spaces/theskrtnerd/skillgym-halo)

## Acknowledgment

Rules read and accepted by: @Theskrtnerd, 2026-12-05
