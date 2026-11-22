import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

RAIZ = os.path.dirname(os.path.abspath(__file__))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from data import datos_sinteticos, escribir_csv

SCRIPT = os.path.join(RAIZ, "scripts", "dividir_datos.py")


def _hash_filas(x, y):
    filas = np.column_stack([x, y])
    return {hashlib.sha256(fila.tobytes()).hexdigest() for fila in filas}


def _leer(ruta):
    datos = np.loadtxt(ruta, delimiter=",")
    if datos.ndim == 1:
        datos = datos.reshape(1, -1)
    return datos


def _correr_split(tmp, n):
    x, y = datos_sinteticos(n=n, seed=7, entradas=8)
    ruta_original = os.path.join(tmp, "original.csv")
    escribir_csv(ruta_original, x, y)

    salida = os.path.join(tmp, "salida")
    resultado = subprocess.run(
        [sys.executable, SCRIPT, "--csv", ruta_original, "--entradas", "8",
         "--test-frac", "0.10", "--nodos", "3", "--seed", "42",
         "--salida", salida],
        capture_output=True, text=True)
    if resultado.returncode != 0:
        raise AssertionError(
            f"dividir_datos.py fallo:\nSTDOUT:\n{resultado.stdout}\n"
            f"STDERR:\n{resultado.stderr}")

    with open(os.path.join(salida, "split_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    shards = [_leer(os.path.join(salida, "shards", f"nodo_{i}.csv"))
              for i in range(3)]
    test = _leer(os.path.join(salida, "test.csv"))
    return x, y, info, shards, test, salida


def test_split_igual_y_descarte():
    with tempfile.TemporaryDirectory() as tmp:
        x, y, info, shards, test, salida = _correr_split(tmp, 101)

    assert info["n_total"] == 101
    assert info["n_test"] == 10
    assert info["n_train"] == 91
    assert info["n_usadas"] == 90
    assert info["n_por_nodo"] == 30
    assert info["descartadas"] == 1
    assert info["rondas_por_epoca"] == 30
    assert info["entradas"] == 8
    assert info["normalizado"] is True

    assert [len(s) for s in shards] == [30, 30, 30]
    assert len(test) == 10
    assert all(s.shape[1] == 9 for s in shards)  # 8 features + etiqueta
    assert test.shape[1] == 9

    # 10 test + 90 de shards = 100 filas distintas de las 101 originales
    hashes_original = _hash_filas(x, y)
    hashes_salida = set()
    for s in shards:
        hashes_salida |= _hash_filas(s[:, :-1], s[:, -1])
    hashes_salida |= _hash_filas(test[:, :-1], test[:, -1])
    assert len(hashes_salida) == 100
    assert hashes_salida <= hashes_original
    print("split igual + descarte OK")


def test_normalizacion_solo_train():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, info, shards, test, salida = _correr_split(tmp, 101)
        norm = np.load(os.path.join(salida, "normalizacion.npz"))

    train = np.vstack(shards)
    mu = train[:, :-1].mean(axis=0)
    sigma = train[:, :-1].std(axis=0)
    sigma[sigma == 0] = 1.0

    assert np.allclose(norm["mu"], mu)
    assert np.allclose(norm["sigma"], sigma)
    assert norm["mu"].shape == (8,) and norm["sigma"].shape == (8,)
    print("normalizacion calculada solo con training OK")


if __name__ == "__main__":
    test_split_igual_y_descarte()
    test_normalizacion_solo_train()
    print("Datos OK")
