import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from tokenizers import Tokenizer
from features import ROOT

WIDTH = 2**19

def token_counts(texts):
    tokenizer = Tokenizer.from_file(str(ROOT/'base/tokenizer/tokenizer.json'))
    tokenizer.no_padding(); tokenizer.enable_truncation(max_length=512)
    return sparse_counts([item.ids for item in tokenizer.encode_batch(texts)])

def sparse_counts(sequences):
    indptr=[0]; indices=[]; counts=[]
    for sequence in sequences:
        ids=np.asarray(sequence,dtype=np.int64)
        pairs=2**18+(ids[:-1]*1000003+ids[1:])%(2**18)
        keys, frequency=np.unique(np.concatenate([ids,pairs]),return_counts=True)
        indices.extend(keys); counts.extend(frequency); indptr.append(len(indices))
    return csr_matrix((np.asarray(counts,np.float32),indices,indptr),shape=(len(sequences),WIDTH))

def weighting(counts, idf=None):
    if idf is None:
        occurrences=np.bincount(counts.indices,minlength=WIDTH)
        idf=np.minimum(5.,1.+np.log((len(counts.indptr))/(occurrences+1))).astype(np.float32)
    weighted=counts.copy(); weighted.data=(1+np.log(weighted.data))*idf[weighted.indices]
    return normalize(weighted,copy=False),idf

def restore_tokens(state):
    return csr_matrix((state['token_values'],state['token_indices'],state['token_ptr']),shape=(len(state['basis']),WIDTH))

def combined_kernel(dense,token,alpha):
    return (1-alpha)*dense + alpha*token.toarray()
