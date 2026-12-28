cd /content; test -d face-cloak || git clone -q https://github.com/dinhieufam/face-cloak.git; cd face-cloak
pip uninstall -y -q onnxruntime; pip install -q -e '.[eval,dev]' 2>&1 | tail -2; pip install -q --no-deps facenet-pytorch
cat /content/part.* > /content/resume.tgz && rm /content/part.*
test "$(sha256sum /content/resume.tgz | cut -d' ' -f1)" = "$(cat /content/resume.sha)" || { echo "BAD_UPLOAD"; echo "JOB_EXIT=9"; exit 9; }
tar xzf /content/resume.tgz && echo INPUTS_READY
( exec >/dev/null 2>&1; while true; do sleep 150; tar czf /content/snap.tmp runs runs_ib 2>/dev/null; mv /content/snap.tmp /content/snap.tgz; done ) & SN=$!
python -u /content/drive.py; echo "JOB_EXIT=$?"; kill $SN; tar czf /content/snap.tgz runs runs_ib; sha256sum /content/snap.tgz
