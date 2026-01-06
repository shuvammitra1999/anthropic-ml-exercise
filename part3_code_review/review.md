# Part 3 Code Review: TransformerModel

## Correctness Issues
- Input shape mismatch: `nn.TransformerEncoderLayer` defaults to `batch_first=False`, but embeddings are shaped `(batch, seq, d_model)`. This will silently swap dimensions unless you transpose or set `batch_first=True`.
- No positional encoding: Transformers need positional information; without it, token order is lost.
- No attention or padding masks: Padding tokens will attend to real tokens, corrupting representations. For language modeling, you also need a causal mask to prevent attending to future tokens.
- Training loop missing `optimizer.zero_grad()`: gradients accumulate across steps, leading to incorrect updates.
- Not setting `model.train()`: dropout/layernorm behave differently in train vs eval mode.
- Loss targets are misaligned for language modeling: if `outputs` predicts tokens for each position, you typically shift inputs/targets by one step (`x[:, :-1]` -> predict `x[:, 1:]`).
- No device placement: model/data never moved to GPU/accelerator.
- No handling for variable-length sequences: assumes uniform length, no padding support.

## Performance & Efficiency
- No gradient clipping; transformers can suffer from exploding gradients.
- No mixed precision or gradient accumulation; slow on limited hardware.
- No data loader or batch prefetching; assumes in-memory iterable with no shuffling.
- No checkpointing or metric logging; training progress is not traceable.

## Best Practices
- Missing type hints and docstrings.
- No input validation or shape checks.
- No reproducibility controls (seed, deterministic flags).
- No evaluation loop or validation split.
- No learning rate schedule or weight decay.

## Refactored Implementation Notes
The refactor below:
- Uses `batch_first=True` and adds positional encodings.
- Adds padding masks and a causal mask for autoregressive language modeling.
- Shifts targets for next-token prediction.
- Adds `model.train()`, `zero_grad`, gradient clipping, and device placement.
- Includes minimal configuration and clear training/eval steps.

## Most Critical Changes
- Fix the tensor shape mismatch by enabling `batch_first=True`.
- Add positional encodings and masking (padding + causal).
- Reset gradients each step and shift targets for language modeling.
