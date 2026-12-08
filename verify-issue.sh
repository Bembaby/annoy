set -euxo pipefail
git worktree add --detach ../source 379f744667aba6b40ba3db8a07678df173a88f74
cd ../source
python -m pip install 'setuptools<81' wheel nose pytest numpy h5py pybind11
python setup.py build_ext --inplace
python - <<'PY'
from annoy import AnnoyIndex
for s in (1e-25,1e20,1.):
    a=AnnoyIndex(2,'euclidean')
    for i,x in enumerate([2*s,s,0.]): a.add_item(i,[x,0.])
    a.build(1,n_jobs=1)
    print(s,a.get_distance(1,2),a.get_nns_by_item(2,3,include_distances=True))
    assert (a.get_nns_by_item(2,3)==[2,1,0]) == (s==1.)
PY
git clone --depth 1 --branch develop https://github.com/nmslib/hnswlib.git ../hnsw
cd ../hnsw
git rev-parse HEAD
python setup.py build_ext --inplace
python - <<'PY'
import hnswlib, numpy as np, pickle
rng=np.random.default_rng(89)
x=rng.normal(size=(60,8)).astype(np.float32)
ids=np.r_[100:130,1000:1030]
live=hnswlib.Index(space="l2",dim=8)
live.init_index(max_elements=70,M=4,ef_construction=20,random_seed=89)
live.add_items(x[:30],ids[:30],num_threads=1)
clone=pickle.loads(pickle.dumps(live))
for idx in (live,clone):
    idx.add_items(x[30:],ids[30:],num_threads=1)
    idx.set_ef(1000)
    print(idx.knn_query(x[36:37],k=1,num_threads=1))
a,b=[t.__getstate__()[0]['element_levels'] for t in (live,clone)]
print('Different appended levels:',np.flatnonzero(a[30:60]!=b[30:60]))
assert np.any(a[30:60]!=b[30:60])
PY
