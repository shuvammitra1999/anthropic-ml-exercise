# Part 1 Report: Sentiment Analysis with Attention Visualization

## Setup
- Dataset: SST-2 (GLUE)
- Model: DistilBERT fine-tuning for binary classification
- Tokenization: WordPiece, max length 64
- Regularization: word dropout (masking) + dropout in model
- Training budget: 2 epochs on 10k training samples (fast run on CPU)
- Split strategy: train = SST-2 train split, validation = SST-2 validation split; SST-2 test split is held out (labels hidden).

## Design Decisions
- Chose a pretrained transformer (DistilBERT) to maximize accuracy with minimal training time.
- Implemented data augmentation via random word masking to improve robustness.
- Used early stopping on validation accuracy to prevent overfitting.
- Used a smaller max length (64) and subset sampling to keep runtime under ~20 minutes on CPU.

## Training Infrastructure
- Logging: TensorBoard scalars for train loss, val loss, val metrics, and epoch time.
- Checkpoints: `best.pt` (best val accuracy) and `last.pt` (resume support).
- Resume: `python part1_implementation/train.py --resume`.
- Regularization: word dropout + weight decay + model dropout.

## Results
- Validation accuracy (from training summary): 0.8830
- Validation/test accuracy (SST-2 validation used as proxy test due to hidden test labels): 0.8979
- F1/Precision/Recall: 0.9008 / 0.8918 / 0.9099
- Confusion matrix: [[379, 49], [40, 404]]

## Checkpoints
- External link: https://drive.google.com/drive/folders/1z3wtab_ZQo57gonG2w17XwID5O7Dw8oo?usp=sharing

## Attention Visualization
- Attention heatmaps for representative samples are saved to `part1_implementation/outputs/attn/`.
- Observed attention focus on sentiment-bearing tokens and negations (e.g., "not", "never"), with [CLS]/[SEP] receiving broad attention as expected for classification.

## Edge Case Analysis
- Edge cases evaluated and saved to `part1_implementation/outputs/edge_cases.json`.
- Observations:
  - Clear polarity statements are classified confidently (\"I loved the movie.\" positive; \"I hated the movie.\" negative).
  - Mixed sentiment is handled reasonably (\"The plot was good, but the acting was terrible.\" predicted negative).
  - Mildly positive phrasing such as \"This was fine.\" is predicted positive with high confidence, which may reflect dataset bias toward polarity rather than neutrality.

## Error Analysis
- Misclassified examples saved to `part1_implementation/outputs/error_analysis.json`.
- Common error types:
  - Sarcasm or contrastive phrasing (\"... as exciting as a sunburn\") misread as positive.
  - Complex sentiment with negation or mixed framing (\"anything but fun\") misclassified with high confidence.
  - Subtle criticism or backhanded praise triggers incorrect polarity.

## Ablation Study
- Compared baseline vs. no word dropout (set `ablation.disable_word_dropout: true`).
- Result:
  - Baseline (word dropout on): accuracy 0.8979, F1 0.9008.
  - Ablation (word dropout off): accuracy 0.8888, F1 0.8926.
  - Impact: ~0.9 percentage point drop in accuracy, indicating mild regularization benefit from word dropout.

## Potential Improvements
- Try larger models (BERT-base), longer max length, or task-specific pretraining.
- Add calibration (temperature scaling) for more reliable confidence scores.
