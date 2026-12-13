"""Out-of-fold predictions on original fit rows; no public/selection rows."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from evaluate import ci
from experiment import RESULT, corpus, dump, groups, table
from token_kernel import token_counts
from train import fit, with_state


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,required=True); args=parser.parse_args()
    rows,target,fit_rows,_,_=corpus(); split=StratifiedKFold(3,shuffle=True,random_state=314159)
    texts=[row['text'] for row in rows]; counts=token_counts(texts); features=np.load(args.cache/'train.npy',mmap_mode='r'); branches=groups()
    gamma,penalty,alpha=json.loads((RESULT/'training.json').read_text())['selected']; svm_c=json.loads((RESULT/'baseline_train.json').read_text())['selected_C']
    oof=np.full((2,len(fit_rows)),-1,dtype=int); folds=[]
    for fold,(indices,held) in enumerate(split.split(fit_rows,target[fit_rows]),1):
        train=fit_rows[indices]; test=fit_rows[held]; state,_=fit(features[train],target[train],branches,gamma,penalty,counts[train],alpha)
        pred=with_state(state,branches).score(features[test],counts[test])[0]
        vec=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))]); fit_text=[texts[idx] for idx in train]; test_text=[texts[idx] for idx in test]
        svm=LinearSVC(C=svm_c,random_state=77,max_iter=5000).fit(vec.fit_transform(fit_text),target[train]); base=svm.predict(vec.transform(test_text)); oof[:,held]=[pred,base]
        folds.append({'fold':fold,'n':len(test),'laya':float(f1_score(target[test],pred,average='macro')),'baseline':float(f1_score(target[test],base,average='macro'))}); print(folds[-1],flush=True)
    assert (oof>=0).all(); truth=target[fit_rows]; scores=[float(f1_score(truth,pred,average='macro')) for pred in oof]
    dump(RESULT/'oof_metrics.json',dict(folds=folds,laya=scores[0],baseline=scores[1],gain=scores[0]-scores[1],ci95=ci(truth,*oof),n=len(truth),scope='Three folds within original fit rows; hyperparameters preselected on separate validation data.'))
    labels=sum(branches,[]);table(RESULT/'oof_predictions.csv',[dict(train_row=int(idx),truth=labels[truth[pos]],laya=labels[oof[0,pos]],baseline=labels[oof[1,pos]]) for pos,idx in enumerate(fit_rows)])


if __name__=='__main__':main()
