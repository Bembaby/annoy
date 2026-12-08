set -euxo pipefail
git worktree add --detach ../source b9d2dcbf3fb28e4c5be06ff87833d702e0844864
cd ../source
python -m pip install 'setuptools<81' wheel nose pytest numpy h5py
python setup.py build_ext --inplace
ls test
python -m pytest -q test/angular_index_test.py test/manhattan_index_test.py test/hamming_index_test.py 
cat >/tmp/compat.cpp <<'CPP'
#include "annoylib.h"
#include "kissrandom.h"
int main() {
  Annoy::AnnoyIndex<int, float, Annoy::Euclidean, Annoy::Kiss64Random, Annoy::AnnoyIndexSingleThreadedBuildPolicy> index(2);
  float a[2] = {1e-25f, 0}, b[2] = {0, 0};
  index.add_item(0,a); index.add_item(1,b);
  return index.get_distance(0,1) > 0 ? 0 : 1;
}
CPP
g++ -std=c++98 -I src -O3 /tmp/compat.cpp -o /tmp/compat
/tmp/compat
