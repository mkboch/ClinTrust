# ClinTrust

ClinTrust is a section-grounded benchmark pipeline for evaluating local large language models on structured clinical discharge-summary reasoning.

This repository contains reproducibility code only. It does **not** include MIMIC-IV-Note data, processed benchmark JSONL files, model outputs, paper figures, paper tables, or generated result artifacts.

## Why data and results are not included

ClinTrust was constructed from de-identified discharge summaries from MIMIC-IV-Note. Access to MIMIC-IV-Note requires the appropriate PhysioNet credentialing and data-use agreement. For that reason, raw clinical notes, processed task files, and model outputs derived from clinical text are not included in this public repository.

## Main tasks

ClinTrust contains five benchmark tasks:

- Task A: discharge endpoint prediction from Brief Hospital Course
- Task B: medication reconciliation
- Task C: longitudinal diagnosis and medication tracking
- Task D: follow-up and transitional issue extraction
- Task E: discharge condition extraction

## Repository contents

```text
codes/      Python scripts for dataset construction, inference, evaluation, and auditing
scripts/    Optional shell scripts used during experiments
docs/       Reproducibility notes
```

## Reproducibility overview

Expected local project structure after obtaining MIMIC-IV-Note access:

```text
clintrust_mimic/
  data/
    processed/
      task_a_n1000/
      task_b_n1000/
      task_c_n1000/
      task_d_n1000/
      task_e_n1000/
  results/
  codes/
```

The original experiments used local inference only. Most models were run with vLLM. Gemma4-31B was run with the Hugging Face Transformers backend because the available vLLM/CUDA configuration on the experiment server was not compatible with Gemma4 at the time of the run.

## Important note

The code is provided for research reproducibility. It is not a medical device and must not be used for patient care, diagnosis, treatment, or clinical decision-making.
