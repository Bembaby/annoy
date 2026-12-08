set -euxo pipefail
git worktree add --detach ../original 379f744667aba6b40ba3db8a07678df173a88f74
git worktree add --detach ../source b9d2dcbf3fb28e4c5be06ff87833d702e0844864
python -m pip install 'setuptools<81' wheel nose pytest numpy h5py
for dir in ../original ../source; do (cd "$dir" && python setup.py build_ext --inplace); done
cd ../source
git diff --check 379f744667aba6b40ba3db8a07678df173a88f74 HEAD
python -m pytest -q test/euclidean_index_test.py
cat >/tmp/bench.py <<'PY'
from annoy import AnnoyIndex
import sys, tempfile, os, time, statistics
import numpy as np
root = tempfile.gettempdir()
prefix = os.path.join(root, "annoy-benchmark")
rng = np.random.default_rng(42)
mode, dim = sys.argv[1], 40
idx = AnnoyIndex(dim,"euclidean")
if mode == "create":
    for i,vec in enumerate(rng.uniform(-1,1,(20000,dim))):
        idx.add_item(i,vec)
    idx.set_seed(42)
    idx.build(12,n_jobs=1)
    idx.save(prefix+".ann")
elif mode == "query":
    idx.load(prefix+".ann")
    queries = rng.uniform(-1,1,(2000,dim)).tolist()
    def run():
        start = time.perf_counter()
        for q in queries:
            idx.get_nns_by_vector(q,10,search_k=400)
        return len(queries)/(time.perf_counter()-start)
    run()
    print("QPS", os.getcwd(), statistics.median(run() for _ in range(5)),flush=True)
else:
    path=os.path.join(root,sys.argv[2]+".ann")
    if mode == "write":
        for i,vec in enumerate(([0,0],[3,4],[6,8])):
            idx.add_item(i,list(vec)+[0]*(dim-2))
        idx.build(2,n_jobs=1)
        idx.save(path)
    else:
        idx.load(path)
        assert idx.get_nns_by_item(0,3,include_distances=True)==([0,1,2],[0.,5.,10.])
        print("Loaded",path,"with",os.getcwd())
PY
(cd ../original && PYTHONPATH=. python /tmp/bench.py create && PYTHONPATH=. python /tmp/bench.py write original)
PYTHONPATH=. python /tmp/bench.py read original
PYTHONPATH=. python /tmp/bench.py write patched
(cd ../original && PYTHONPATH=. python /tmp/bench.py read patched)
for dir in ../original . . ../original; do (cd "$dir" && PYTHONPATH=. python /tmp/bench.py query); done
for variant in scalar avx avx512; do
  case "$variant" in
    scalar) flag=-DNO_MANUAL_VECTORIZATION ;;
    avx) grep -qw avx /proc/cpuinfo || continue; flag=-mavx ;;
    avx512) grep -qw avx512f /proc/cpuinfo || continue; flag=-mavx512f ;;
  esac
  export ANNOY_COMPILER_ARGS="-O3,-std=c++14,-ffast-math,-fno-associative-math,-DANNOYLIB_MULTITHREADED_BUILD,$flag"
  python setup.py build_ext --force --inplace
  python -m pytest -q test/euclidean_index_test.py -k 'distance_range or rounding_error or distance_consistency'
done
