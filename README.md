# Reinforcement Learning for LLMs as Biomedical Relation Extractors

This project trains Qwen3-4B on BioRED to decide whether a relation exists between two given
entities of a PubMed abstract. It compares supervised fine-tuning (SFT) with reinforcement
learning (GRPO) under a matched supervised control, for a model that writes a reasoning before
its decision and for a model that answers with the decision alone.

This repository contains only the code of the experiments. It does not contain data, model
weights or run outputs.

## Contents

| Path | What it is |
|---|---|
| `fresh_reasoning/` | Shared code: candidate pairs and labels (`data.py`), prompts, targets and parsing of completions (`targets.py`), scoring and the paired document bootstrap (`evaluation.py`), supervised training (`gpu.py`) |
| `fresh_reasoning/full_pipeline/` | The experiments: stages (`run.py`), job submission (`submit.py`, `worker.sh`), and one settings file per experiment (`*_policy.json`) |
| `fresh_reasoning/bender/` | Submission of the round-1 test evaluation on the second cluster |
| `marked_refresh_4b/reference.py` | Reconciliation of the candidate pairs with the released BioRED scorer |
| `figures/` | Scripts for the loop diagram and the result figures, and the scores they plot |

## Experiments and where they are implemented

| Experiment | Module in `fresh_reasoning/full_pipeline/` | Settings | Submission mode |
|---|---|---|---|
| Round 1: traces of the base model, SFT 1, signal probe | `reason_stages.py`, `reason_sft.py`, `train.py` | `reason_policy.json`, `reason_sft_policy.json` | `reason1` |
| Round 1: GRPO and its matched control (seed 3407) | `rltrain.py`, `rlcore.py`, `grpo_fix.py` | `reason_loop2_policy.json` | `reason_grpo2` |
| Continued GRPO and control, both seeds; round 1 of seed 3408 | `plateau.py` | `reason_plateau_policy.json` | `plateau` |
| Round 2 (distillation, SFT 2, GRPO 2, control) | `loop3.py`, `loop2.py` | `reason_loop3_policy.json` | `loop3` |
| Round 3 and the rule for further rounds | `loopn.py` | `reason_loopn_policy.json` | `loopn` |
| Test and BioCreative VIII scores of the round-1 models | `round1.py` | `reason_round1_policy.json` | `round1` |
| Output formats under SFT, untrained base model | `formats.py` | `reason_formats_policy.json` | `formats` |
| GRPO in the direct format with its control | `split.py`, `split_stages.py`, `rltrain.py` | `split_policy.json`, `rl_policy.json` | `split` |
| Direct models and their vote | `train.py`, `vote1.py` | `vote1_policy.json` | `baseline`, `vote1` |

GRPO itself (sampling, reward, class weights, advantage scaling, behaviour stop) is in
`rltrain.py` and `rlcore.py`. The split of the training documents into half A and half B is in
`split.py`. The outcome check and the F1 score are in `fresh_reasoning/evaluation.py`.

`run.py` and `submit.py` are the common entry points of the project. They also name stages and
modes of experiments that are not part of this repository; the modules of those experiments are not
included here, so only the modes listed above can be run from this repository.

## Requirements

Python 3 with the versions used for the runs (see `requirements.txt`): PyTorch 2.9.0,
transformers 4.57.6, peft 0.19.1, TRL 0.28.0 and vLLM 0.12.0. Training and evaluation ran on
single NVIDIA H100 or H200 GPUs, submitted through HTCondor (`submit.py`) or SLURM
(`fresh_reasoning/bender/`).

## Data and model

Not included. The runs expect, in the repository root:

- the official BioRED release (training, development and test set in PubTator format) and the
  test set of the BioCreative VIII BioRED track,
- the released BioRED evaluation code (`biored_re_source_code.tar`),
- a local copy of `Qwen/Qwen3-4B`.

## Figures

`figures/fig_results_make.py` rebuilds the result figures from the report archives of the runs,
which are not part of this repository; `figures/fig_results_data.json` holds the scores it
plotted. `figures/fig_loop_rounds_make.py` draws the loop diagram and needs no input.
