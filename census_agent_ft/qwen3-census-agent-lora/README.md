---
base_model: Qwen/Qwen3-0.6B
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen3-0.6B
- lora
- tool-use
---

# qwen3-census-agent-lora

LoRA adapter (r=16, alpha=32) on **Qwen/Qwen3-0.6B** that teaches the model to call the five tools of
`census_mcp_server.py` (`list_topics`, `query_census`, `run_linear_regression`, `run_kmeans`, `plot_chart`).

- Training data: 64 recorded tool-use conversations (178 train / 18 validation examples), see `tools/step8_training_conversations.py`
- 2 epochs, learning rate 2e-4, CPU only (about 12 h)
- Validation loss 0.72 -> 0.04; agent eval tasks solved 1/12 -> 10/12

All settings are in `training_info.json`. Load it with:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("census_agent_ft/qwen3-census-agent-lora")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
model = PeftModel.from_pretrained(base, "census_agent_ft/qwen3-census-agent-lora").merge_and_unload()
```
