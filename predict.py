import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse
import csv
import time
from pathlib import Path
import torch
from threadpoolctl import threadpool_limits
from features import embed,load_encoder
from experiment import Head,table,dump
from token_kernel import sparse_counts

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--topic',type=int,choices=[3],required=True); parser.add_argument('--input',type=Path,required=True); parser.add_argument('--mapping',type=Path,required=True); parser.add_argument('--output',type=Path,required=True); parser.add_argument('--batch_size',type=int,choices=[1,2],default=1); parser.add_argument('--device',choices=['cpu','cuda'],default='cpu'); args=parser.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available(): parser.error('CUDA unavailable; choose --device cpu or install CUDA PyTorch')
    with args.input.open(encoding='utf-8-sig', newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=['id','text']: parser.error('Expected exactly id,text')
        rows=list(reader)
    if not rows or len({row['id'] for row in rows})!=len(rows) or any(None in row or not row['id'] or not (row['text'] or '').strip() for row in rows): parser.error('Invalid/empty input, or duplicate id')
    start=time.perf_counter(); encoder,tok=load_encoder(args.device); head=Head(mapping=args.mapping); labels=sum(head.branches,[])
    if args.device=='cuda':torch.cuda.synchronize()
    load_sec=time.perf_counter()-start; output=[]
    with threadpool_limits(limits=2,user_api='blas'):
        start=time.perf_counter()
        for idx in range(0,len(rows),args.batch_size):
            batch=rows[idx:idx+args.batch_size]; before=time.perf_counter(); vectors,ids=embed(encoder,tok,[row['text'] for row in batch],args.device,with_ids=True); pred,conf,_=head.score(vectors,sparse_counts(ids))
            if args.device=='cuda':torch.cuda.synchronize()
            ms=1000*(time.perf_counter()-before)/len(batch)
            output.extend(dict(id=row['id'],pred_label=labels[lab],confidence=f'{prob:.8f}',latency_ms=f'{ms:.4f}') for row,lab,prob in zip(batch,pred,conf,strict=True))
        sec=time.perf_counter()-start
    args.output.parent.mkdir(parents=True,exist_ok=True); table(args.output,output); dump(str(args.output)+'.meta.json',dict(topic=3,num_samples=len(rows),batch_size=args.batch_size,device=args.device,model_load_sec=load_sec,inference_sec=sec,avg_inference_ms=1000*sec/len(rows)))

if __name__=='__main__': main()
