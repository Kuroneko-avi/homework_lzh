import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import f1_score
from experiment import (ROOT,MODEL,RESULT,MAPPING,digest,groups,corpus,dump,normalized,kernel,calibrate,Head,metrics)
from token_kernel import token_counts,weighting,combined_kernel,restore_tokens

def fit_head(gram, target, size, penalty):
    expected = np.eye(size,dtype=np.float32)[target]
    regularized = gram.copy(); regularized.flat[::len(gram)+1] += penalty
    weights = solve(regularized,expected,assume_a='pos',check_finite=False)
    fitted = expected-penalty*weights
    loss = {'initial_mse':float((expected**2).mean()),'fitted_mse':float(np.square(fitted-expected).mean()),'regularized_objective':float((np.square(fitted-expected).sum()+penalty*(weights*fitted).sum())/expected.size)}
    return weights,loss

def fit(train_x,train_y,groups_list,gamma,penalty,counts=None,alpha=0.):
    center = train_x.mean(0); scale = np.maximum(train_x.std(0),1e-4)**.5
    basis = normalized(train_x,center,scale)
    gram = kernel(basis,basis,gamma)
    if alpha:
        weighted,idf=weighting(counts)
        gram=combined_kernel(gram,weighted @ weighted.T,alpha)
    sizes = list(map(len,groups_list)); edges = np.cumsum([0]+sizes)
    route_y = np.searchsorted(edges[1:],train_y,side='right')
    root, root_loss = fit_head(gram,route_y,len(sizes),penalty)
    state = dict(center=center,scale=scale,basis=basis, gamma=np.float32(gamma),root=root,labels=np.array(sum(groups_list,[])),sizes=sizes,temp_root=1.,temp_leaf=1.)
    if alpha: state.update(alpha=np.float32(alpha),idf=idf,token_values=weighted.data,token_indices=weighted.indices,token_ptr=weighted.indptr)
    losses = [root_loss]
    for branch, size in enumerate(sizes):
        idx = np.flatnonzero(route_y==branch)
        state[f'index{branch}']=idx
        state[f'leaf{branch}'],loss = fit_head(gram[np.ix_(idx,idx)], train_y[idx]-edges[branch],size,penalty)
        losses.append(loss)
    return state,losses

def with_state(state, branches):
    head = object.__new__(Head); head.state=state; head.branches=branches
    return head

def temperatures(state,features,target,counts=None):
    sim = kernel(normalized(features,state['center'],state['scale']),state['basis'],state['gamma'])
    if 'alpha' in state:sim=combined_kernel(sim,weighting(counts,state['idf'])[0] @ restore_tokens(state).T,state['alpha'])
    edges = np.cumsum([0]+list(state['sizes']))
    parent = np.searchsorted(edges[1:],target,side='right')
    state['temp_root'] = calibrate(sim @ state['root'],parent)
    records = []
    for branch in range(len(edges)-1):
        mask = parent==branch
        local = sim[mask][:,state[f'index{branch}']] @ state[f'leaf{branch}']
        records.append((local,target[mask]-edges[branch]))
    def cost(log_temp):
        return sum((logsumexp(local/np.exp(log_temp),axis=1)-local[np.arange(len(actual)),actual]/np.exp(log_temp)).sum() for local,actual in records)/len(target)
    state['temp_leaf']=float(np.exp(minimize_scalar(cost,bounds=(-7,5),method='bounded').x))

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--cache',required=True,type=Path); args=parser.parse_args()
    rows,target,train,valid,calib=corpus(); branches=groups(); features=np.load(args.cache/'train.npy')
    if len(features)!=len(rows): raise ValueError('Wrong feature cache')
    split={'fit':train.tolist(),'select':valid.tolist(),'calibrate':calib.tolist(),'excluded':sorted(set(range(len(rows)))-set(train)-set(valid)-set(calib)), 'data_sha256':{name:digest(ROOT/f'data/{name}.csv') for name in ('train','test')},'mapping_sha256':digest(MAPPING)}
    dump(RESULT/'split.json',split)
    records=[]; best=-1.
    counts=token_counts([row['text'] for row in rows]); gamma,penalty=1.,.1
    for alpha in (.2,.4,.6):
        state,losses=fit(features[train],target[train],branches,gamma,penalty,counts[train],alpha)
        pred,_,_=with_state(state,branches).score(features[valid],counts[valid]); score=float(f1_score(target[valid],pred,average='macro'))
        records.append({'gamma':gamma,'penalty':penalty,'alpha':alpha,'selection_macro_f1':score,'head_losses':losses}); print(score,gamma,penalty,alpha,flush=True)
        if score>best: best=score; winner=state; chosen=[gamma,penalty,alpha]
    temperatures(winner,features[calib],target[calib],counts[calib]); np.savez(MODEL/'head.npz',**winner)
    dump(RESULT/'training.json',{'candidates':records,'selected':chosen,'temperature_root':float(winner['temp_root']),'temperature_leaf':float(winner['temp_leaf']),'selection_metrics':metrics(target[valid],*with_state(winner,branches).score(features[valid],counts[valid])[:2])})

if __name__=='__main__': main()
