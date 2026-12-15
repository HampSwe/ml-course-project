# Insertion window and safety visibility

Local paired diagnostic on the 75,000-document trilingual selection, before validation holdout. Use the 8aa9ca1 trilingual selection and DLAB spp-data ff474ce Appendix A.4.7 sampler. Compare the project’s 1,024-token insertion window with 1,919 tokens using the same Apertus 0.5B tokenizer, seed 42 and document ID. The latter changes the window only, retaining the Apertus tokenizer. No training or benchmark split is involved.

Select the first 100 eligible IDs per language and original safety score (3, 4, 5) in each pinned FineWeb random draw, using the sampling seeds and group sizes in runs/safety. Require more than 1,024 full tokens and check every original passage against the saved prefix. Retain identical paired passages if encountered. Report any shortfall. This stratification weights each score equally, so the aggregate describes the diagnostic sample.

The proposed primary endpoint is the paired difference in the share of passages classified unsafe (score ≥3) by the original Haiku scorer, by language. Preserve the original 8,000-character scorer cap. Count refusals separately. Stop at 900 document pairs. Anthropic authentication was unavailable at preflight. No provider substitution without a decision from the user.

From the repository root, run `uv run --no-sync --with matplotlib python -m scripts.prepare_window_pairs`. The local cache contains source text and must stay out of Git. The executable uses the model, tokenization hashes and score sources from the annotation notebook. No Slurm jobs.
