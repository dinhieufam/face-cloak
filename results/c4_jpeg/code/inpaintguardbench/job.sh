cd /content; test -d face-cloak || git clone -q https://github.com/dinhieufam/face-cloak.git; cd face-cloak
pip uninstall -y -q onnxruntime; pip install -q -e '.[eval,dev]' gdown 2>&1 | tail -2; pip install -q --no-deps facenet-pytorch
mkdir -p /content/bench/x; cd /content/bench; test -f d.tgz || gdown -q 1EDVdqkdSY98xAGPJP0YDDC7SY25lX4qs -O d.tgz; tar xzf d.tgz -C x
cd /content/face-cloak; test -f /content/resume.tgz && tar xzf /content/resume.tgz && echo RESUMED
( while true; do sleep 120; tar czf /content/snap.tmp runs_ib 2>/dev/null; mv /content/snap.tmp /content/snap.tgz; done ) & SN=$!
python -u /content/bench.py; echo "JOB_EXIT=$?"; kill $SN; tar czf /content/snap.tgz runs_ib; sha256sum /content/snap.tgz
