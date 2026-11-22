# AGENTS.md

Federated-averaging demo: 3 Python/PyTorch nodes train on equal shards of a binary
diabetes dataset and sync weight matrices through a C++ central server over TCP.
Node and server processes must run **concurrently**; there is no orchestration script.

Code, comments, log messages, and docs are in Spanish. Match that style.

Current architecture: `8 -> 777 -> 333 -> 100 -> 50 -> 1`, ReLU on hidden layers,
sigmoid/BCE at the output, no biases, 5 weight matrices. Shapes are configurable;
the defaults are only defaults.

## Setup and build

```bash
source .venv/bin/activate        # existing venv is Python 3.14
pip install -r requirements.txt
./scripts/build.sh               # activates .venv itself, configures + builds CMake
```

- `nnbridge.*.so` is written to the **repo root**, so Python must run from the root
  (or have the root on `PYTHONPATH`). The `.so` is gitignored: rebuild after cloning.
- Server binary: `build/bin/servidor_central`.
- Do not compile `bridge.cpp` by hand; it needs pybind11's CMake config.
- The real dataset is `data/synthetic_diabetes_dataset_10000-v2.csv`: header, comma,
  10 000 rows, 8 features + `Diagnosis`. `data/pima.csv` is only a smoke-test fixture.
- The label has essentially no learnable signal (correlations ~0.03; models stay at
  the majority-class baseline, ~0.64-0.69 depending on the subset). Do not chase
  accuracy; the point is send/receive.

## Prepare data

```bash
python scripts/dividir_datos.py \
  --csv data/synthetic_diabetes_dataset_10000-v2.csv \
  --skiprows 1 --entradas 8 --label -1 --test-frac 0.10 --nodos 3 --seed 42 \
  --limite 1000
```

`--limite 1000` uses a reproducible random subset for the demo: 1000 rows ->
100 test, 900 train, 300 per node, 300 rounds/node. Omit `--limite` to use all
10 000 rows (1000 test, 3000 per node, 3000 rounds/node, ~44 GB of traffic total).
This writes `data/shards/nodo_{0,1,2}.csv`, `data/test.csv`,
`data/split_info.json` (including `rondas_por_epoca`), and
`data/normalizacion.npz`. Shards are raw, headerless, label last, and exactly equal
in size; leftovers are discarded. Normalization stats come only from the training
shards and are shared by all nodes.

## Generate shared initial weights

```bash
python generar_init.py --entradas 8 --ocultas 777,333,100,50 --salidas 1
```

Writes `pesos_iniciales.npz` (`w0..wN`) and `resultados/arquitectura.json`.
All nodes must use the same file; do not rely on PyTorch's RNG matching across laptops.

## Run training

```bash
./build/bin/servidor_central 5050 3 <rondas> 5   # <puerto> <num_nodos> <rondas> <num_capas>
```

`<rondas>` is `rondas_por_epoca` from `data/split_info.json` (shard size, since
batch=1 and epochs=1). Then one client per node, all at the same time:

```bash
python entrenar_nodo.py --node 0 --nodos 3 --puerto 5050 \
  --csv data/shards/nodo_0.csv --init pesos_iniciales.npz \
  --entradas 8 --ocultas 777,333,100,50 --salidas 1 \
  --batch-size 1 --epocas 1
```

- Use **5050**, not 5000: on macOS AirPlay occupies 5000. Server and clients now
  default to 5050, but pass the port explicitly in runbooks.
- Server and every client must agree on node count, rounds, and layer count. Each
  client needs a distinct `--node`. Otherwise the server blocks or aborts.
- `entrenar_nodo.py` validates its computed rounds against `--rondas` and fails with
  the expected value. Start the server with that value; `num_capas = len(ocultas)+1`.
- After any failed run, kill all processes and restart the server; a missing client
  can leave the server waiting for up to 300 s.
- Sync happens after **every sample** (batch=1), layer by layer. Do not send all
  layers before receiving; the server processes strictly per `(ronda, capa)`.

## Evaluate on one node

```bash
python evaluar.py --pesos resultados/nodo_0.npz \
  --arquitectura resultados/arquitectura.json --test data/test.csv \
  --normalizacion data/normalizacion.npz
```

Prints Loss (BCEWithLogits), Accuracy, Precision, Recall and F1, and writes
`resultados/metricas.json`. `--todos --nodos 3` evaluates all nodes and checks that
their final weights match.

The `resultados/nodo_*.npz` files checked into the repo are from the previous
3-matrix model. Regenerate them with a real run before evaluating; do not mix them
with the current `resultados/arquitectura.json`.

## Tests

There is no pytest config or CI. Tests are standalone scripts, not a suite:

```bash
python test_step1.py             # pybind11/numpy round-trip, no server
python test_step4_model.py       # model, 5 matrices, dynamic NPZ, flexible layers
python test_datos.py             # split sizes, discard, normalization
python test_metricas.py          # accuracy/precision/recall/F1, BCE loss
```

`test_step2_cliente.py` (raw sockets) and `test_step3_bridge.py` (`nnbridge`) need a
running server and **3 concurrent clients**, one per node:

```bash
./build/bin/servidor_central 5050 3 1 5
python test_step3_bridge.py --node 0 --puerto 5050   # x3, node 0/1/2
python test_step2_cliente.py --node 0 --puerto 5050 # x3, node 0/1/2
```

Their defaults are now port 5050, 3 nodes, 5 layers, 1 round. The server must be
started with `num_capas 5`.

## Architecture and invariants

- `cpp/protocol.hpp` — wire format shared by bridge and server. Packed structs;
  `Hello` is 12 bytes, `MsgHeader` 32 bytes (enforced by `static_assert`). Integers
  are native little-endian, no `htonl`. Do not change this protocol.
- `cpp/bridge.cpp` — pybind11 module `nnbridge`: `conectar`, `enviar_matriz`,
  `recibir_matriz`, `sincronizar_matriz`, `cerrar`, `eco_matriz`. Holds one global
  socket, so one connection per process.
- `cpp/servidor_central.cpp` — accepts exactly `num_nodos`, then for each
  `(ronda, capa)` receives from nodes in fixed order 0..N-1, averages cell-by-cell,
  and sends the mean back to each. It is shape-agnostic; only `num_capas` must match.
- `model.py` — builds `len(ocultas)` hidden `Linear` layers plus one output layer,
  all `bias=False`, ReLU between hidden layers, logits at the output. Weight matrix
  order is `w0..wN`. Default shapes: `(777,8)`, `(333,777)`, `(100,333)`, `(50,100)`,
  `(1,50)`. Use `--ocultas` to change the architecture; do not hardcode layer counts.
- `data.py` — CSV loading, `dividir_manual` (equal shards, discard remainder),
  shared normalization, and a synthetic 8-feature generator for tests.
- `entrenar_nodo.py` — per sample: zero_grad, forward, BCE loss, backward, SGD step,
  then send/receive every layer in order and update the model. Saves dynamic
  `w0..wN` plus `resultados/arquitectura.json`.
- `evaluar.py` — loads weights + architecture + test + normalization, applies sigmoid,
  threshold 0.5, and computes metrics with NumPy (no scikit-learn).

## Protocol change checklist

The binary layout is duplicated in Python. If you ever touch `protocol.hpp`, also
update `cpp/bridge.cpp`, `cpp/servidor_central.cpp`, and the `struct.Struct` formats
(`<IHHHH`, `<IHHIHHIIQ`) in `test_step2_cliente.py`.

## Docs

- `GUIA_CODIGO_DEFENSA_40.md` — detailed file-by-file walkthrough (Spanish) of the
  previous 3-layer version. It has a 2026 update note at the top; trust the code and
  this file for the current architecture.
- `INFORME_FINAL_REDES.md` — **stale**: describes an older ASCII `H/W/w/Q` protocol
  that the code no longer implements. Trust `cpp/protocol.hpp`.
- `InformeFinalFinal.tex` — write-up with the binary `NNW1` protocol.
