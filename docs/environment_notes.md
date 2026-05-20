# Environment notes

The experiments used two local inference environments.

## Main vLLM environment

Used for most models:
- Python 3.10
- vLLM 0.8.5.post1
- Transformers 4.51.3
- PyTorch with CUDA support

## Gemma4 Transformers environment

Used for Gemma4-31B:
- Python 3.11
- PyTorch 2.6.0+cu124
- Transformers 5.8.1
- Hugging Face Transformers generation backend

Exact package resolution may depend on local CUDA driver and server configuration.
