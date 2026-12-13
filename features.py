import csv
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
from laya.train import load_checkpoint

ROOT = Path(__file__).resolve().parent
MAPPING = ROOT/'teacher/topic3_banking77_two_level_mapping.json'

def read(path):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def load_encoder(device):
    torch.set_num_threads(int(os.getenv('BANK_THREADS', '5')))
    model, tokenizer, _ = load_checkpoint(str(ROOT/'base'))
    encoder = model.encoder.eval().requires_grad_(False).to(device)
    return encoder, tokenizer

@torch.inference_mode()
def embed(encoder, tokenizer, texts, device, with_ids=False):
    inputs = tokenizer(texts, return_tensors='pt', padding=True, truncation=True,
                       max_length=512, return_token_type_ids=False).to(device)
    states = encoder(**inputs, output_hidden_states=True).hidden_states
    mask = inputs.attention_mask.unsqueeze(-1)
    vectors=torch.cat([(states[layer]*mask).sum(1)/mask.sum(1) for layer in (8, 15, 22)], dim=1).float().cpu().numpy()
    return (vectors,[ids[valid.bool()].tolist() for ids,valid in zip(inputs.input_ids.cpu(),inputs.attention_mask.cpu())]) if with_ids else vectors

def cache(directory, device='cpu'):
    directory.mkdir(parents=True, exist_ok=True)
    encoder, tokenizer = load_encoder(device)
    for name in ('train',):
        path = ROOT/f'data/{name}.csv'
        rows = read(path)
        blocks = []
        for start in range(0,len(rows),200):
            block = directory/f'{name}-{digest(path)[:12]}-{start}.npy'
            if not block.exists():
                parts = [embed(encoder, tokenizer, [row['text'] for row in rows[idx:idx+2]], device) for idx in range(start,min(start+200,len(rows)),2)]
                np.save(block, np.concatenate(parts))
            blocks.append(np.load(block))
            print(name, start+len(blocks[-1]), '/', len(rows), flush=True)
        np.save(directory/f'{name}.npy', np.concatenate(blocks))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    args = parser.parse_args()
    cache(args.cache, args.device)
