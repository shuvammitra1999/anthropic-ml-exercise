# Scaling Law Analysis (Bonus)

## Methodology
- Fit a log-linear scaling law: `log(L) = a + b log(N) + c log(D)` using least squares.
- Use the fitted model to predict loss for `N=10B`, `D=1T`.
- For compute allocation with a fixed budget, assume `C ≈ k * N * D` and keep the observed data ratio `D/N ≈ 100` as a heuristic for balancing model size and data.

## Results (from the notebook)
- Predicted loss for 10B params / 1T tokens: computed in `scaling_analysis.ipynb`.
- Compute allocation for 20 PF-days: recommended `N` and `D` values are computed in the notebook, based on the empirical `D/N` ratio and compute proxy.

## Assumptions and Limitations
- Only four data points; results are sensitive to noise and model choice.
- The log-linear form ignores irreducible loss and additive scaling terms.
- Compute proxy `C ∝ N * D` is a simplification; real FLOPs depend on architecture and implementation.
- Using a fixed `D/N` ratio is a heuristic, not a theoretically optimal allocation.

## Recommendations
- Collect more experiments with independently varied `N` and `D`.
- Fit a two-term scaling law with an irreducible loss term.
- Use actual FLOP estimates to align compute across runs.
