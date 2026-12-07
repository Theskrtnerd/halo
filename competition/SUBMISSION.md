# Following service-desk procedures with GPT-OSS

Team lead: @Theskrtnerd. Proposed track: ft-gpt-oss. Public branch pending.

Halo fine-tuned `openai/gpt-oss-20b` on checked teacher conversations. Rank-32 LoRA updated attention and expert projections. The pretrained attention sinks stayed frozen. Each pair of desk cases shares a request and starting records. Changing the procedure changes the action the case requires.

On one H100 with medium reasoning effort and temperature 0, the selected model passed 498/528 shelf episodes. The base passed 324/528 and 317/528 on the same items. The second training seed passed 466/528. The selected model passed both twins in 202/220 applicable pairs. Removing the procedures gave 0/440 applicable passes for every model.

Serve the merged model or the pinned BF16 base using [the recorded settings](evidence/serving.txt), then run this command from the checkout.

```bash
python3 -m skillgym.desk.score --fresh-seed 2177400 --pairs 24 --workers 48 --reasoning-effort medium
```

Extract-validation fell below base when its family was held out. Fresh requests share training templates. GRPO after SFT gave no measurable gain. Modal ran training and evaluation. Nebius and OpenRouter supplied teachers and pilots. White Circle credits were unused. The [data card](desk-data-card.json) lists the adapted procedure sources. MCP Servers and SOPBench supplied external evaluations.

## Acknowledgment

Rules read and accepted by: @Theskrtnerd, 2026-12-05
