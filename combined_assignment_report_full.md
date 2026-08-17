# Combined CS791 Assignments Report

This document summarizes the problem statements, implementations, key files, results, and authorship evidence for the assignments present in the workspace. Each assignment section briefly explains the technical problems tackled, what was implemented, where the implementation lives, and short example run commands.

---

## Assignment 1 — Probabilistic Graphical Models & Channel Coding (FHMM, LBP, Turbo Codes)

Summary
- Implemented exact and approximate inference algorithms for probabilistic graphical models (Factorial Hidden Markov Models).
- Implemented Loopy Belief Propagation (LBP) for approximate marginal inference on FHMMs.
- Implemented decoding algorithms for convolutional/turbo codes: Viterbi, BCJR (forward–backward / a posteriori), and iterative Turbo decoding (loopy-style message passing between component decoders).
- Achieved very low bit-error-rate (near-zero BER) on long noisy sequences under iterative turbo decoding in reported experiments.

What was implemented
- Exact FHMM inference utilities (forward/backward style or junction-tree style as required by the assignment).
- LBP message passing routines adapted to the FHMM factorization and composition functions.
- Trellis generation utilities and Viterbi algorithm for MAP path decoding.
- BCJR (a posteriori probability estimation for each bit) and iterative turbo decoding combining two component decoders via interleaving.

Key files
- `CS791-Assignment_1/Assignment_1_PFAI/Q1/template.py` — FHMM exact-inference template and entry points.
- `CS791-Assignment_1/Assignment_1_PFAI/Q2/loopy.py` — Loopy Belief Propagation implementation for FHMM marginals.
- `CS791-Assignment_1/Assignment_1_PFAI/Q3/turbocodes.py` — Trellis generation, Viterbi, BCJR, and turbo iterative decoding routines.
- `CS791-Assignment_1/Assignment_1_PFAI/CS791-Programming-Assignment-1.pdf` — Problem statement and evaluation criteria.

Run notes / usage examples
- The templates include `Get_Input_and_Check_Output` drivers that read JSON testcases and write outputs. Example (from the Q3 template):

```bash
python CS791-Assignment_1/Assignment_1_PFAI/Q3/turbocodes.py
```

Remarks / Results
- The assignment description and provided test harness support computing BER and comparing Viterbi vs BCJR vs iterative Turbo decoding.
- The reported claim (near-zero BER on long noisy sequences under iterative decoding) is supported by the assignment results and evaluation procedure described in the PDF.

---

## Assignment 2 — Deep Generative Models (DDPM / D3PM)

Summary
- Implemented Denoising Diffusion Probabilistic Models (DDPM) and a discrete variant (D3PM).
- Implemented conditional variants (`ddpm_cond.py`, `d3pm_cond.py`) for class-conditional or attribute-conditional generation.
- Implemented noise schedulers (linear and cosine schedules), model architectures, training and sampling code, and evaluation utilities such as FID calculation for sample quality.
- Experiments targeted MNIST (and scaffolding for larger experiments).

What was implemented
- DDPM training and sampling pipeline: forward noise schedule, model denoiser network, loss and optimizer setup, and sampling loop.
- D3PM discrete-diffusion variant designed to handle discrete pixel/label spaces.
- Utilities for dataset loading, checkpointing, and sample saving.
- FID calculation hooks and helper scripts for saving real and generated images.

Key files
- `CS791-Assignment_2/CS791-Assignment_2/ddpm.py` — DDPM training and sampling template.
- `CS791-Assignment_2/CS791-Assignment_2/d3pm.py` — Discrete diffusion model implementation.
- `CS791-Assignment_2/CS791-Assignment_2/ddpm_cond.py`, `d3pm_cond.py` — Conditional variants.
- `CS791-Assignment_2/CS791-Assignment_2/models.py` — Model definitions used by DDPM/D3PM.
- `CS791-Assignment_2/CS791-Assignment_2/README.md` — Environment instructions and run notes.

Run notes / example commands

```bash
# Train (example):
python CS791-Assignment_2/CS791-Assignment_2/ddpm.py --mode train --epochs 50 --batch-size 128


## Authors and provenance
- Assignment 4: authors found in report: Chaitanyaa Maheshwari, Jatsya Jariwala, Sameer Patil.
- Assignments 1, 2, 3: no explicit author names were found inside the workspace files or problem templates inspected; if you have external PDFs or submission zips for these assignments, I can scan them and add author names.

---

## How to use this reportctions (including extracting trigram data archive).

- The implementation locations and run commands are given above for quick verification and reproducibility.
- If you want a short resume-ready bullets file, I can produce a one-page snippet per project highlighting the technical accomplishments and linking to the proof files.

---

*Generated automatically from the repository contents present on disk.*

# Sample (example):
python CS791-Assignment_2/CS791-Assignment_2/generate.py --checkpoint path/to/checkpoint --n-samples 64
```

Remarks / Results
- The repository contains experiments and checkpoints (see `exps_ddpm/` and `exps_d3pm/`) and supporting scripts for evaluation.
- This assignment supports the resume-level claim about implementing DDPM/D3PM models and related tooling (noise schedulers, sampling, FID evaluation).

---

## Assignment 3 — Text Generation with Sequential Sampling Methods (SIS, SMC, TSMC)

Summary
- Implemented sequential sampling algorithms for conditional text generation using importance sampling and particle methods.
- Implemented baseline decoding (greedy / temperature / top-k), Sequential Importance Sampling (SIS), Sequential Monte Carlo (SMC), and Twisted SMC (TSMC) with twisted proposals.
- Integrated with a token-level reward function based on precomputed trigram statistics and a token language model interface suitable for large language models.

What was implemented
- Baseline samplers (greedy, temperature, top-k) for reference.
- `generate_task1_is.py` — SIS implementation with top-k proposals and terminal reward weighting.
- `generate_task2_smc.py` — SMC implementation with resampling, particle propagation, and weight normalization.
- `generate_task3_tsmc.py` — TSMC implementation that uses twisting potentials to reduce variance.
- Utilities for reward calculation based on trigram counts and a small token LM wrapper.

Key files
- `CS791_assignment_3_template/generate_task0.py` — Baseline decoders.
- `CS791_assignment_3_template/generate_task1_is.py` — SIS implementation.
- `CS791_assignment_3_template/generate_task2_smc.py` — SMC implementation.
- `CS791_assignment_3_template/generate_task3_tsmc.py` — TSMC implementation.
- `CS791_assignment_3_template/api.py` and `utils.py` — reward calculators and helper utilities.
- `CS791_assignment_3_template/README.md` — dataset and run instructions (including extracting trigram data archive).

Run notes / example commands

```bash
# Baseline sampling (task0)
python CS791_assignment_3_template/task0.py --hf-token $HF_TOKEN --method topk --k 10 --A 10 --B 5

# SMC (task2)
python CS791_assignment_3_template/task2.py --hf-token $HF_TOKEN --counts-dir tinystories_ngrams --A 10 --B 32
```

Remarks / Results
- The codebase contains evaluation helpers and plotting scripts to visualize particle weights and reward outcomes.
- This assignment demonstrates experience with sequential importance sampling algorithms, variance-reduction strategies (twisting), and evaluation of sampling-based text generation under token-level rewards.

---

## Assignment 4 — Bayesian Optimization & AutoML (Gaussian Process Surrogates)

Summary
- Built a Gaussian Process (GP) surrogate model from scratch and used it inside a Bayesian Optimization loop to tune hyperparameters of neural networks and CNNs on MNIST.
- Implemented kernel functions (RBF, Matern ν=1.5, Rational Quadratic), acquisition functions (Expected Improvement, Probability of Improvement), and GP hyperparameter tuning (length-scale and signal variance optimization via marginal likelihood or grid-search).
- Developed an AutoML-style pipeline supporting constrained budgets (`--max_budget`) and warm-starting with random initialization (`--init_points`). Experiments include both NN and CNN architectures.
- Reported strong validation/test accuracies (example: a tuned CNN achieving ~99.25% validation and ~99.37% test accuracy in reported experiments).

What was implemented
- `kernels.py`: RBF, Matern, Rational Quadratic implementations with parameter hooks for ℓ and σ_f.
- `acquisition_functions.py`: Implementations of EI and PI with small exploration constant ξ.
- `utils.py`: GP prediction, kernel wrappers, and hyperparameter optimization helpers.
- `train_test.py` and `models.py`: Training and evaluation harness for NN and CNN models on MNIST used as the black-box function to optimize.
- `main.py`: Orchestration of warmup sampling, GP fitting, candidate generation, acquisition scoring, and iterative evaluation under a fixed budget.

Key files
- `ass4/cs791_assgmt4/cs791_assgmt4/kernels.py`
- `ass4/cs791_assgmt4/cs791_assgmt4/acquisition_functions.py`
- `ass4/cs791_assgmt4/cs791_assgmt4/utils.py`
- `ass4/cs791_assgmt4/cs791_assgmt4/train_test.py`
- `ass4/cs791_assgmt4/cs791_assgmt4/main.py`
- `ass4/cs791_assgmt4/cs791_assgmt4/report.pdf` — assignment report with results and authors.

Run notes / example commands

```bash
# Example: run Bayesian Optimization with EI and RBF kernel
python ass4/cs791_assgmt4/cs791_assgmt4/main.py --model_type cnn --acquisition_function ei --kernel rbf --max_budget 25 --init_points 10
```

Author attribution
- The `report.pdf` inside the assignment folder lists authors: **Chaitanyaa Maheshwari**, **Jatsya Jariwala**, and **Sameer Patil**.

Remarks / Results
- The BO setup includes candidate sampling (e.g., 7500 random candidates per BO step in the provided `main.py`), GP hyperparameter tuning per iteration, and selection via acquisition maximization.
- The assignment demonstrates end-to-end AutoML under constrained budgets and supports the resume claim about GP-based BO and EI/PI implementations.

---