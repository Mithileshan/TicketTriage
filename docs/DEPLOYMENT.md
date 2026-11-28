# TicketTriage deployment

The production entrypoint uses Waitress to serve the Flask application on CPU. Each process loads one model bundle and reuses it for requests. Application-level inference is serialized. The image pins Python 3.10.20 slim by official image digest, locks the runtime dependency versions, and uses the CPU-only PyTorch wheel. The Compose service targets Linux amd64 and binds port 5000 to the host's loopback interface. The app uses a non-root user, a read-only root filesystem, and a read-only model mount. Temporary files use the container's `/tmp` mount.

## Prepare the isolated bundle

Follow [model reproduction](MODEL_EVALUATION.md#reproduction) to obtain and train the verified MiniLM bundle locally. The deployment needs the selection receipt, tuned checkpoint and manifest, and pinned public encoder files. Copy only those files into the dedicated mount from the repository root:

```powershell
$bundle = '.runtime/deploy-bundle'
New-Item -ItemType Directory -Force "$bundle/comparison","$bundle/transformer","$bundle/encoder" | Out-Null
Copy-Item .runtime/comparison/selection.json "$bundle/comparison/"
Copy-Item .runtime/transformer/manifest.json,.runtime/transformer/tuned.safetensors "$bundle/transformer/"
$encoderFiles = @('config.json','model.safetensors','sentencepiece.bpe.model','special_tokens_map.json','tokenizer.json','tokenizer_config.json')
foreach ($file in $encoderFiles) { Copy-Item ".runtime/encoder/$file" "$bundle/encoder/" }
```

Keep this directory limited to the listed serving assets. The CSVs, split records, evaluation reports, and unused candidate models remain in the training workspace. Install only trusted baseline artifacts when using a baseline bundle because its joblib deserialization can execute code. The checked MiniLM path uses safetensors and verifies all encoder file digests before loading.

## Start and check the service

```powershell
docker compose config
docker compose up -d --build --wait --wait-timeout 60
Invoke-RestMethod http://127.0.0.1:5000/readyz
Invoke-RestMethod http://127.0.0.1:5000/v1/predict -Method Post -ContentType application/json -Body '{"text":"I cannot open a shared folder."}'
docker compose down
```

The default mount is `./.runtime/deploy-bundle`. Copy [.env.example](../.env.example) to `.env` to override `TICKETTRIAGE_BUNDLE_DIR` or the loopback host port `TICKETTRIAGE_PORT`. A missing host directory fails the bind mount. When an existing bundle cannot load, the process exposes liveness while readiness returns 503. Inspect `docker compose logs`, verify the mounted files and their digests, replace the bundle, and restart. Health checks poll readiness inside the container.

For Windows host testing without Docker, start the same WSGI entrypoint with the installed locked dependencies:

```powershell
./.venv/Scripts/python.exe -m tickettriage.serve --runtime .runtime/deploy-bundle --port 5000
```

Waitress caps incoming request bodies at 1 MiB. The application enforces its documented 512 KiB limit and returns JSON for requests rejected at the application boundary. Requests above the transport cap can receive a server-level response. This configuration exposes an unauthenticated local service. Add network access controls before routing traffic from other hosts.

## CI coverage and evidence

[GitHub Actions](../.github/workflows/ci.yml) runs on a standard public-repository Ubuntu runner. It installs the exact runtime and test dependencies into a fresh image, verifies dependency metadata, runs the regression suite, builds the runtime image, and starts Compose against a disposable read-only synthetic baseline bundle. HTTP checks cover health, readiness, ordered predictions, and null urgency. The workflow needs no external inference credentials and uploads no model or dataset artifacts.

The real MiniLM checkpoint passed native Windows localhost smoke through the Waitress production entrypoint using the nine-file isolated serving bundle. Health, readiness, a single prediction, and ordered batch prediction all passed. The regression suite passed all 22 tests, dependency metadata passed pip check, and the Linux amd64 lock resolved against available CPython 3.10 wheels. The hosted container smoke is designed around the synthetic baseline fixture. [Hosted run 46101045434](https://github.com/Mithileshan/TicketTriage/actions/runs/46101045434) passed the clean container regression suite, production build, readiness, and ordered HTTP predictions. The first hosted run found a missing Linux Hugging Face dependency, which was pinned before the successful rerun. The original model-quality evidence remains in the [frozen evaluation report](MODEL_EVALUATION.md).
