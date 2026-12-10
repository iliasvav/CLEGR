"""Qwen3.5-2B + CLEGR preflight. Run inside your Kaggle CLEGR/CLEGR folder.
Does not edit the repository or train a model.
"""
import argparse
import importlib.metadata
import os
import re
from pathlib import Path


def repo_audit(root):
    terms = [
        'qwen2.5', 'qwen2_5', 'phi-3', 'llm_model_name',
        'AutoModelForCausalLM', 'get_input_embeddings', 'inputs_embeds',
        'get_peft_model', 'LoraConfig', 'target_modules',
        'projector', 'hidden_size', 'n_embd', 'model_dim',
        'max_tok_len', 'num_gpus', 'ckpt_path', 'checkpoint_path',
    ]
    print('\n=== CLEGR CODE LOCATIONS TO MODIFY ===')
    for path in sorted(root.rglob('*.py')):
        if any(part in {'.git', '__pycache__', '.venv', 'venv'} for part in path.parts):
            continue
        try:
            lines = path.read_text(encoding='utf-8').splitlines()
        except (OSError, UnicodeError):
            continue
        hits = [(i + 1, line.strip()) for i, line in enumerate(lines)
                if any(term.lower() in line.lower() for term in terms)]
        if not hits:
            continue
        print(f'\n{path.relative_to(root)}')
        for n, line in hits[:35]:
            print(f'  {n:4}  {line[:175]}')
        if len(hits) > 35:
            print(f'  ... {len(hits)-35} additional matches')


def smoke():
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from transformers import Qwen3_5ForConditionalGeneration
    print('\n=== SOFTWARE AND HARDWARE ===')
    for name in ['torch','transformers','peft','accelerate','bitsandbytes']:
        try: print(name, importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError: print(name, 'NOT INSTALLED')
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU enabled in Kaggle notebook settings')
    for i in range(torch.cuda.device_count()):
        print('GPU', i, torch.cuda.get_device_name(i),
              'total memory GiB', round(torch.cuda.get_device_properties(i).total_memory/2**30, 2))
    name = 'Qwen/Qwen3.5-2B'
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True,
                                bnb_4bit_quant_type='nf4',
                                bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.float16)
    print('\n=== LOADING 4-BIT MODEL ===')
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        name, quantization_config=quant, device_map={'': 0},
        dtype=torch.float16, low_cpu_mem_usage=True)
    model.eval()
    model.config.use_cache = False
    try: model.gradient_checkpointing_enable()
    except (AttributeError, ValueError) as e:
        print('Gradient checkpointing not enabled:', e)
    embeddings = model.get_input_embeddings()
    hidden = embeddings.embedding_dim
    print('Model class:', model.__class__.__name__)
    print('Input embedding size:', hidden)
    assert hidden == 2048, f'Unexpected hidden size: {hidden}'
    print('Input embedding weights:', embeddings.weight.shape)
    print('Quantized:', any('Params4bit' in type(p).__name__ for p in model.parameters()))
    print('CUDA allocated GiB:', round(torch.cuda.memory_allocated(0)/2**30, 3))
    print('CUDA reserved GiB:', round(torch.cuda.memory_reserved(0)/2**30, 3))
    print('Language LoRA candidate examples:')
    matches=[n for n,mod in model.named_modules() if re.search(r'(q_proj|v_proj)$',n) and 'language_model' in n]
    for n in matches[:12]: print(' ',n)
    if not matches:
        print('WARNING: No q_proj or v_proj found beneath language_model')
    ids = tok('Answer with True or False: Is 2 greater than 1? Answer:',
              return_tensors='pt').input_ids.to('cuda:0')
    with torch.inference_mode():
        embeds = embeddings(ids)
        # Simulated graph-token splice to ensure inputs_embeds is accepted
        graph_token = torch.zeros((1, 1, hidden),device=embeds.device,dtype=embeds.dtype)
        merged = torch.cat([embeds[:, :2],graph_token,embeds[:, 2:]],dim=1)
        mask = torch.ones(merged.shape[:2],device=merged.device,dtype=torch.long)
        out = model(inputs_embeds=merged, attention_mask=mask, use_cache=False)
        print('Forward with injected graph token: PASS; logits',tuple(out.logits.shape))
    print('\nPRE-FLIGHT PASSED: architecture loads and accepts graph-style inputs_embeds.')
    print('NOT TESTED: PEFT, backward pass, Lightning, actual CLEGR projector or checkpointing.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='.',help='CLEGR/CLEGR repository directory')
    parser.add_argument('--smoke',action='store_true',help='Load the official 4-bit model and test a forward pass')
    args=parser.parse_args()
    repo_audit(Path(args.root).resolve())
    if args.smoke:
        smoke()
