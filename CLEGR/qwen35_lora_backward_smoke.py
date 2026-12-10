"""One 4-bit Qwen3.5 PEFT + differentiable graph-projector step on GPU 0.
Run in a fresh Kaggle Python process. Does not touch CLEGR checkpoints.
"""
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

torch.manual_seed(0)
assert torch.cuda.is_available(), 'Enable Kaggle GPU'
name = 'Qwen/Qwen3.5-2B'
tokenizer = AutoTokenizer.from_pretrained(name)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    name, quantization_config=quant, device_map={'': 0},
    dtype=torch.float16, low_cpu_mem_usage=True)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
# The preflight confirmed these are present in text attention layers.
# Full hybrid-architecture LoRA targeting should be reviewed separately.
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                    target_modules=['q_proj','v_proj'], bias='none', task_type='CAUSAL_LM')
model = get_peft_model(model, config)
model.train()
model.print_trainable_parameters()

# Simulate 10 graph tokens from a pooled 1536-dimensional GraphSAGE vector.
# This projector is intentionally throwaway, not the actual CLEGR projector.
dev = model.get_input_embeddings().weight.device
proj = torch.nn.Linear(1536, 10 * 2048).to(device=dev, dtype=torch.float32)
optim = torch.optim.AdamW([p for p in list(model.parameters()) + list(proj.parameters()) if p.requires_grad], lr=1e-4)

prompt = 'Are station A and station B on the same line? Answer with True or False: '
answer = 'True'
prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(dev)
answer_ids = tokenizer(answer, add_special_tokens=False, return_tensors='pt').input_ids.to(dev)
assert answer_ids.numel() >= 1
emb = model.get_input_embeddings()
# Use a single trainable 'bridge' representation that stands in for h_G.
pooled = torch.randn(1, 1536, device=dev, dtype=torch.float32)
projected = proj(pooled).reshape(1, 10, 2048).to(emb.weight.dtype)
inputs_embeds = torch.cat([emb(prompt_ids), projected, emb(answer_ids)], dim=1)
attention_mask = torch.ones(inputs_embeds.shape[:2], device=dev, dtype=torch.long)
# Label only the answer tokens; graph tokens and prompt are not prediction targets.
labels = torch.full((1, inputs_embeds.size(1)), -100, device=dev, dtype=torch.long)
labels[0, -answer_ids.size(1):] = answer_ids[0]

optim.zero_grad(set_to_none=True)
output = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
               labels=labels, use_cache=False)
loss = output.loss
assert torch.isfinite(loss), f'Non-finite loss: {loss}'
print('Loss:', float(loss.detach()))
loss.backward()

proj_grads = [p.grad for p in proj.parameters() if p.grad is not None]
lora_grads = [p.grad for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None]
assert proj_grads, 'No projector gradients'
assert lora_grads, 'No LoRA gradients'
assert all(torch.isfinite(g).all() for g in proj_grads + lora_grads), 'Non-finite gradients'
print('Projector grad norm:', float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in proj_grads]))))
print('LoRA gradient tensors:', len(lora_grads))
print('LoRA grad norm:', float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in lora_grads]))))
optim.step()
print('PEFT + projector backward and optimizer step: PASS')
print('Peak allocated CUDA GiB:', round(torch.cuda.max_memory_allocated(dev)/2**30,3))
