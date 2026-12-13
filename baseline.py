import joblib
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from experiment import MODEL,RESULT,corpus,calibrate,metrics,dump

def main():
    rows,target,train,valid,calib = corpus()
    text = [row['text'] for row in rows]
    vectorizer = FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))])
    vectorizer.fit([text[idx] for idx in train]); features=vectorizer.transform(text)
    best=-1; results=[]
    for penalty in (.3,1,3,10):
        model=LinearSVC(C=penalty,random_state=77,max_iter=5000).fit(features[train],target[train])
        scores=model.decision_function(features[valid]); score=metrics(target[valid],scores.argmax(1),softmax(scores,axis=1).max(1))['macro_f1']; results.append({'C':penalty,'selection_macro_f1':score})
        if score>best: best=score; chosen=model
    temp=calibrate(chosen.decision_function(features[calib]),target[calib]); joblib.dump((vectorizer,chosen,temp),MODEL/'baseline.joblib',compress=3)
    scores=chosen.decision_function(features[valid]); dump(RESULT/'baseline_train.json',{'grid':results,'selected_C':chosen.C,'temperature':temp,'selection_metrics':metrics(target[valid],scores.argmax(1),softmax(scores/temp,axis=1).max(1))}); print('baseline validation',best,flush=True)

if __name__=='__main__': main()
