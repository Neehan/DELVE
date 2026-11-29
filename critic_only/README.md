# Critic-only experiments

Predict correctness at 2×–5× from an approximately 1× solver prefix, where 1× = 4,096 tokens. Training defaults to seeds 0–7 from unaided and oracle-at-zero runs: 1,000 training problems give 16,000 histories. Cached data may contain more seeds. Validation uses the remaining pre-2026 problems; test uses 2026 onward. Labels grade the last complete solve/revise box, excluding critique. The matching reference solution is visible only to the critic; future reasoning and labels never enter its input.

All critics apply a width-512 GELU MLP to every solver token’s final-layer hidden state. Training averages BCE over four checkpoints and solver tokens, then across trajectories. Instructions, references and padding receive no loss. Validation and standalone evaluation use only unaided seeds 0–7 and measure the 1× endpoint; 5× `terminal_nll` selects the best checkpoint.

PPO predicts four unrestricted logits. DE uses continuous discovery times: `V(r) = ∫₀ʳ λ exp(-λu) ε(r-u) du`, where `λ = softplus(discovery score)`. Execution probabilities at times 0–H are linearly interpolated and may decrease after revisions; oracle histories use `ε(r)` directly. The convolution is integrated analytically in log space. Generated-token counts estimate fractional elapsed blocks, with the saved 1× endpoint anchored exactly; prompts and references consume no solver budget.

Existing tokenized inputs remain usable. Continuous DE requires fresh training; older discrete-DE checkpoints have a different execution-head shape and must be evaluated with their original code revision.

`de-residual-critic` inherits DE and adds a zero-initialized correction to each checkpoint logit. Its trainer adds `λ × residual²` to BCE using the same token masks and trajectory weights. `--residual-penalty` sets λ (untuned default `0.01`; `0` disables the penalty). Reported NLL/Brier and checkpoint selection use corrected predictions without adding the penalty.

Start from exported trajectory Parquet files (`discovery_execution.scripts.export_outputs`), or use `--outputs-repo REPO --revision COMMIT` instead of `--outputs-directory`. HF downloads are temporary; setup retains split trajectory shards for reprocessing and separate tokenized training inputs. User-supplied local exports are untouched.

```bash
uv sync --locked --extra frozen
uv run --extra frozen python -m critic_only.cli.setup --outputs-directory data/outputs/published --solver-model qwen3-4b-instruct-2507 --destination data/outputs/processed-curves
DATA=data/outputs/processed-curves/qwen3-4b-instruct-2507
RUN=output/critic_only/curve-full-8
uv run --extra frozen torchrun --standalone --nproc_per_node=2 -m critic_only.cli.train --data "$DATA" --output "$RUN" --variant ppo-oracle-critic
uv run --extra frozen python -m critic_only.cli.evaluate --data "$DATA" --checkpoint "$RUN/best" --split validation --destination "$RUN/validation"
```

Defaults: one epoch, random head, full tuning of eight Qwen blocks, LR 1e-5, batch 1 per GPU and accumulation 16. Two GPUs give effective batch 32 and 500 updates, with validation/checkpoints every 125 updates. AdamW uses 5% warm-up, linear decay and weight decay 0.01. GPU runs require FlashAttention-2. Resume with `--resume RUN/checkpoint-N`.

`ppo-critic` trains on unaided histories; the other variants also use oracle histories. All supervise the same solver tokens and checkpoint labels. Training modes: `head` freezes Qwen, `lora` trains adapters, and `full` trains selected Qwen layers.

Generation still uses 8,192-token blocks. Setup splits each into roughly equal halves of retokenized text, preserving original boundaries and reviewed grades; all ten analysis checkpoints are saved. Export does not re-grade legacy audits. To rebuild derived inputs, stop training and run setup with `--reprocess --destination data/outputs/processed-curves --solver-model qwen3-4b-instruct-2507`. Splits and source trajectories are retained; changed inputs require a new training run.

Seed selection is explicit: setup's `--trajectory-seeds` controls what is cached; training's `--unaided-seeds` and `--oracle-seeds` independently control what is used (both default to 0–7). `training.json` records these selections and the ordered input IDs. Missing or duplicate requested trajectories fail before model loading. To compare equal history counts, train PPO with unaided 0–15 and OraclePPO with the default 8+8; validation stays identical.

To extend an existing cache, stop training and run setup with the same outputs source and destination, adding `--extend-seeds --trajectory-seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15`. This prepares only the new seeds, requires complete coverage of existing problem/condition groups, and retains the original splits, tokenizer, prompts, budgets and token shards. It changes the cache signature, so start fresh training runs. For the PPO comparison, add `--variant ppo-critic --unaided-seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15` to training; OraclePPO needs no seed override.
