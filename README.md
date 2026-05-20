# ClinTrust

ClinTrust is a section-grounded benchmark pipeline for evaluating local large language models on structured clinical discharge-summary reasoning.

This repository contains reproducibility code only. It does not include MIMIC-IV-Note data, processed benchmark JSONL files, model outputs, paper figures, paper tables, or generated result artifacts.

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

## Data access

To reproduce the full benchmark construction pipeline, users must independently obtain access to MIMIC-IV-Note through PhysioNet and comply with its credentialing and data-use requirements.

This repository does not redistribute:

- raw MIMIC-IV-Note files
- extracted discharge-summary sections
- processed task JSONL files
- model outputs derived from clinical notes
- generated paper tables or figures

## Code organization

The `codes/` folder contains scripts used during benchmark development, task construction, inference, evaluation, auditing, and result summarization. The main scripts include:

- `01_inspect_discharge.py` and `01_inspect_and_extract_sections.py`: inspect discharge-note structure and section availability
- `08_build_task_b_n1000.py`: build the Task B medication reconciliation dataset
- `08_eval_task_b_any_file.py` and `08b_eval_task_b_any_file_robust.py`: evaluate Task B medication reconciliation outputs
- `15_build_task_a_c_n1000.py`: build Task A and Task C datasets
- `16_run_task_ac_file_vllm_strict.py`: run Tasks A and C with vLLM
- `16b_audit_task_ac_n1000_strict.py`: audit Tasks A and C structured outputs
- `17_build_task_de_n1000.py`: build Tasks D and E datasets
- `18_run_task_de_file_vllm_strict.py`: run Tasks D and E with vLLM
- `19_audit_task_de_outputs.py`: audit Tasks D and E structured outputs
- `17_run_gemma4_transformers_json_tasks.py`: run Gemma4 using the Hugging Face Transformers backend
- `19_build_final_combined_tables.py`: combine final evaluation and audit outputs into summary tables

Some scripts are historical or intermediate development scripts. The final paper results were generated from the n=1000 task files and final audit/evaluation scripts.

## Models evaluated

The experiments evaluated local or open-weight models, including:

- Qwen2.5-7B
- Qwen3-14B
- DeepSeek-R1-Distill-Qwen-32B
- Phi-4 Mini Instruct
- Phi-4 Reasoning
- BioMistral-7B
- Gemma4-31B

No external commercial API was used for inference.

## Evaluation summary

ClinTrust uses two complementary evaluation approaches:

1. Task B content evaluation:
   - continued medication precision, recall, and F1
   - started medication precision, recall, and F1
   - stopped medication precision, recall, and F1
   - bootstrap 95% confidence intervals

2. Structured-output reliability auditing:
   - JSON parse success
   - exact schema-key match
   - empty-output rows
   - model-path or model-tag consistency where applicable

## Important clinical note

The code is provided for research reproducibility. It is not a medical device and must not be used for patient care, diagnosis, treatment, medication reconciliation in real patients, or clinical decision-making.

## Citation

If you use this repository, please cite the associated ClinTrust paper when available.

## License

This repository is released under the MIT License for code only. The license does not apply to MIMIC-IV-Note data or any derived clinical data artifacts.
