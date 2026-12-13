import csv
import json
from pathlib import Path

import numpy as np
from token_kernel import restore_tokens, weighting, combined_kernel
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

from features import ROOT, MAPPING, read, digest

RESULT = ROOT/'results'
MODEL = ROOT/'model'

def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def table(path, rows, fields=None):
    with open(path, 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def groups(path=MAPPING):
    mapping = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    branches = [group['intents'] for group in mapping['groups']]
    labels = sum(branches, [])
    if len(branches)!=8 or len(set(labels))!=77 or len(labels)!=77 or max(map(len,branches))>20 or set(labels)!=set(mapping['official_label_to_id']):
        raise ValueError('Invalid two-level mapping')
    return branches

def corpus():
    rows = read(ROOT/'data/train.csv')
    test = read(ROOT/'data/test.csv')
    norm = lambda text: ' '.join(text.casefold().split())
    seen = {norm(row['text']) for row in test}
    pool = []
    for idx, row in enumerate(rows):
        key = norm(row['text'])
        if key not in seen:
            pool.append(idx)
            seen.add(key)
    branches = groups(); labels = sum(branches, [])
    target = np.array([labels.index(row['category']) for row in rows])
    train, hold = train_test_split(pool, test_size=0.16, stratify=target[pool],random_state=20261214)
    valid, calib = train_test_split(hold, test_size=.5, stratify=target[hold],random_state=77)
    return rows, target, np.array(train), np.array(valid), np.array(calib)

def calibrate(scores, target):
    def cost(log_temp):
        scaled = scores/np.exp(log_temp)
        return np.mean(logsumexp(scaled, axis=1)-scaled[np.arange(len(target)),target])
    return float(np.exp(minimize_scalar(cost, bounds=(-7,5), method='bounded').x))

def metrics(target, pred, conf):
    labels = np.arange(77)
    good = target==pred
    bins = np.minimum((np.asarray(conf)*15).astype(int),14)
    calibration = []
    for idx in range(15):
        mask = bins==idx
        calibration.append({'bin':idx,'n':int(mask.sum()),'accuracy':float(good[mask].mean()) if mask.any() else 0.,'confidence':float(np.mean(conf[mask])) if mask.any() else 0.})
    return {'accuracy':float(accuracy_score(target,pred)), 'macro_f1':float(f1_score(target,pred,labels=labels,average='macro',zero_division=0)), 'ece15':sum(row['n']*abs(row['accuracy']-row['confidence']) for row in calibration)/len(good), 'bins':calibration, 'recall':recall_score(target,pred,labels=labels,average=None,zero_division=0).tolist()}

def normalized(features,center,scale):
    shaped = ((features-center)/scale).reshape(len(features),3,768)
    shaped = shaped/np.maximum(np.linalg.norm(shaped,axis=2,keepdims=True),1e-8)
    return np.ascontiguousarray(shaped.reshape(len(features),-1)/np.sqrt(np.float32(3)))

def kernel(left, right, gamma):
    return np.exp(gamma*(left @ right.T-1))

class Head:
    def __init__(self, path=MODEL/'head.npz', mapping=MAPPING):
        self.state = dict(np.load(path, allow_pickle=False))
        self.branches = groups(mapping)
        if sum(self.branches,[]) != self.state['labels'].tolist() or list(map(len,self.branches))!=self.state['sizes'].tolist():
            raise ValueError('Mapping/head mismatch')

    def score(self, features, counts=None):
        embed = normalized(features,self.state['center'], self.state['scale'])
        similarity = kernel(embed,self.state['basis'], self.state['gamma'])
        if 'alpha' in self.state:
            if counts is None: raise ValueError('Missing frozen tokenizer signatures')
            if not hasattr(self,'token_transpose'): self.token_transpose=restore_tokens(self.state).T.tocsr()
            tokens,_=weighting(counts,self.state['idf'])
            similarity=combined_kernel(similarity,tokens @ self.token_transpose,self.state['alpha'])
        route_score = similarity @ self.state['root']
        route_prob = softmax(route_score/self.state['temp_root'],axis=1)
        route = route_score.argmax(1)
        ids, confidence = np.empty(len(route),int), np.empty(len(route))
        for branch in np.unique(route):
            mask = route==branch
            local = similarity[mask][:,self.state[f'index{branch}']] @ self.state[f'leaf{branch}']
            leaf = local.argmax(1)
            ids[mask] = leaf+sum(map(len,self.branches[:branch]))
            confidence[mask] = route_prob[mask,branch]*softmax(local/self.state['temp_leaf'],axis=1).max(1)
        return ids, confidence,route
