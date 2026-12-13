import argparse
from pathlib import Path
import subprocess
import sys
import time
import csv
import json
import joblib
import numpy as np
from scipy.special import softmax
from experiment import MODEL,RESULT,ROOT,MAPPING,groups,read,table,dump,metrics

def check(input_path, output_path,mapping):
    inp = read(input_path); out = read(output_path)
    if not inp or not out or list(out[0])!=['id','pred_label','confidence','latency_ms']:raise ValueError('Output format')
    ids=[row['id'] for row in inp]; allowed=set(sum(groups(mapping),[]))
    if len(ids)!=len(set(ids)) or ids!=[row['id'] for row in out]:raise ValueError('Output IDs/order')
    for row in out:
        if row['pred_label'] not in allowed or not 0<=float(row['confidence'])<=1 or not np.isfinite(float(row['latency_ms'])) or float(row['latency_ms'])<=0:raise ValueError(f'Invalid prediction: {row}')
    meta=json.loads(Path(str(output_path)+'.meta.json').read_text())
    if (meta['topic']!=3 or meta['num_samples']!=len(out) or meta['batch_size'] not in (1,2) or meta['device'] not in ('cpu','cuda') or any(not np.isfinite(meta[key]) or meta[key]<=0 for key in ('inference_sec','model_load_sec','avg_inference_ms')) or not np.isclose(meta['avg_inference_ms'],1000*meta['inference_sec']/len(out),rtol=.002,atol=.02)):
        raise ValueError('Invalid timing metadata')
    return out

def ci(target, first, second):
    rng=np.random.default_rng(2026); inds=[np.flatnonzero(target==idx) for idx in range(77)]; scores=[]
    def macro(selected,pred):
        truth=target[selected]; predicted=pred[selected]; hits=np.bincount(truth[truth==predicted],minlength=77); denom=np.bincount(truth,minlength=77)+np.bincount(predicted,minlength=77)
        return np.mean(2*hits/denom)
    for _ in range(1000):
        selected=np.concatenate([rng.choice(idx,len(idx),replace=True) for idx in inds]); scores.append(macro(selected,first)-macro(selected,second))
    return np.quantile(scores,[.025,.975]).tolist()

def predict_set(path,dest,device):
    subprocess.run([sys.executable,str(ROOT/'predict.py'),'--topic','3','--input',str(path),'--output',str(dest),'--mapping',str(MAPPING),'--device',device,'--batch_size','1'],check=True)
    return check(path,dest,MAPPING)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--device',default='cpu'); args=parser.parse_args(); branches=groups(); labels=sum(branches,[]); parents={label:idx for idx,branch in enumerate(branches) for label in branch};
    test=read(ROOT/'data/test.csv'); inp=RESULT/'public_input.csv'; table(inp,[{'id':f'PUB_{idx:04d}','text':row['text']} for idx,row in enumerate(test)]); public=predict_set(inp,RESULT/'public_prediction.csv',args.device)
    baseline_vec,baseline,temperature=joblib.load(MODEL/'baseline.joblib'); comparison=[]
    for row, predicted in zip(test,public,strict=True):
        start=time.perf_counter(); logits=baseline.decision_function(baseline_vec.transform([row['text']]))[0]; prob=softmax(logits/temperature); best=int(np.argmax(logits)); latency=(time.perf_counter()-start)*1000
        comparison.append(dict(id=predicted['id'],text=row['text'],truth=row['category'],laya=predicted['pred_label'],laya_conf=float(predicted['confidence']),laya_ms=float(predicted['latency_ms']),baseline=labels[best],baseline_conf=float(prob[best]),baseline_ms=latency,stage=('correct' if row['category']==predicted['pred_label'] else 'level2' if parents[row['category']]==parents[predicted['pred_label']] else 'level1')))
    table(RESULT/'public_paired.csv',comparison); table(RESULT/'public_errors.csv',[row for row in comparison if row['stage']!='correct']); target=np.array([labels.index(row['truth']) for row in comparison]); summary={}; preds={}
    for name in ('laya','baseline'):
        pred=np.array([labels.index(row[name]) for row in comparison]); preds[name]=pred; stats=metrics(target,pred,np.array([row[name+'_conf'] for row in comparison])); latency=[row[name+'_ms'] for row in comparison]; stats.update(mean_ms=float(np.mean(latency)),p95_ms=float(np.quantile(latency,.95)),route_accuracy=float(np.mean([parents[labels[a]]==parents[labels[b]] for a,b in zip(target,pred)]))); summary[name]=stats
    summary['delta_ci95']=ci(target,preds['laya'],preds['baseline']); summary['macro_f1_gain']=summary['laya']['macro_f1']-summary['baseline']['macro_f1']; summary['n']=len(test); dump(RESULT/'public_metrics.json',summary); table(RESULT/'class_recall.csv',[{'label':label,'count':int((target==idx).sum()),'laya_recall':summary['laya']['recall'][idx],'baseline_recall':summary['baseline']['recall'][idx]} for idx,label in enumerate(labels)])
    sample=predict_set(ROOT/'teacher/topic3_sample_input.csv',RESULT/'sample_prediction.csv',args.device); answers={row['id']:row['label'] for row in read(ROOT/'teacher/topic3_sample_answer.csv')}; hit=sum(row['pred_label']==answers[row['id']] for row in sample); dump(RESULT/'sample_check.json',{'format':'PASS (local replica, not teacher script)','correct':hit,'n':len(sample),'wrong':[{'id':row['id'],'prediction':row['pred_label'],'label':answers[row['id']]} for row in sample if row['pred_label']!=answers[row['id']]]}); print('macro F1 gain',summary['macro_f1_gain'],'sample',hit,len(sample))

if __name__=='__main__': main()
