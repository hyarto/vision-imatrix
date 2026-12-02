"""vision-imatrix: importance-matrix generation for Vision-Language Models.

Runs a HF Transformers VLM on real (image, text) samples, records
``sum_t x_{t,j}^2`` for the input of every LLM ``nn.Linear`` through
``forward_pre_hook`` and exports a llama.cpp compatible ``imatrix.gguf``.
"""

__version__ = "0.1.0"
