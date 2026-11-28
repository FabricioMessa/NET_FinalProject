import os
import tempfile

import numpy as np
import torch

from model import (
    DTYPE,
    actualizar_matrices,
    cargar_matrices_npz,
    crear_modelo,
    extraer_matrices,
    guardar_matrices_npz,
    resumen_modelo,
)

SHAPES_DEFAULT = [(777, 8), (333, 777), (100, 333), (50, 100), (1, 50)]


def test_forma_y_forward():
    modelo = crear_modelo(seed=42)
    x = torch.randn(5, 8, dtype=DTYPE)
    y = modelo(x)
    assert y.shape == (5, 1), y.shape
    assert all(p.dtype == torch.float64 for p in modelo.parameters())
    prob = torch.sigmoid(y)
    assert torch.all(prob >= 0) and torch.all(prob <= 1)
    resumen_modelo(modelo)
    print("forward OK: salida (5, 1)")


def test_misma_semilla():
    a = crear_modelo(seed=123)
    b = crear_modelo(seed=123)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    print("misma semilla -> pesos iniciales identicos")


def test_extraer_actualizar():
    modelo = crear_modelo(seed=7)
    antes = extraer_matrices(modelo)

    assert [m.shape for m in antes] == SHAPES_DEFAULT
    assert all(m.dtype == np.float64 for m in antes)

    nuevas = [m + 1.0 for m in antes]
    actualizar_matrices(modelo, nuevas)
    despues = extraer_matrices(modelo)

    for a, d in zip(antes, despues):
        assert np.allclose(d, a + 1.0)
    print("extraer/actualizar OK (5 matrices)")


def test_media_estilo_servidor():
    modelos = [crear_modelo(seed=99) for _ in range(3)]

    for i, m in enumerate(modelos):
        actualizar_matrices(m, [w + float(i) for w in extraer_matrices(m)])

    mats = [extraer_matrices(m) for m in modelos]
    media = [np.mean([m[c] for m in mats], axis=0) for c in range(len(mats[0]))]

    actualizar_matrices(modelos[0], media)
    for c in range(len(media)):
        assert np.allclose(extraer_matrices(modelos[0])[c], media[c])
    print("media de 3 modelos OK (5 matrices)")


def test_arquitectura_flexible():
    modelo = crear_modelo(seed=1, ocultas=(777, 333, 100, 50, 25))
    shapes = [m.shape for m in extraer_matrices(modelo)]
    assert shapes == [(777, 8), (333, 777), (100, 333), (50, 100), (25, 50), (1, 25)]
    print("arquitectura flexible OK (6 matrices)")


def test_npz_dinamico():
    modelo = crear_modelo(seed=3)
    with tempfile.TemporaryDirectory() as tmp:
        ruta = os.path.join(tmp, "pesos.npz")
        guardar_matrices_npz(ruta, modelo)
        cargadas = cargar_matrices_npz(ruta)
    assert len(cargadas) == 5
    for a, b in zip(extraer_matrices(modelo), cargadas):
        assert np.array_equal(a, b)
    print("npz dinamico OK (w0..w4)")


if __name__ == "__main__":
    test_forma_y_forward()
    test_misma_semilla()
    test_extraer_actualizar()
    test_media_estilo_servidor()
    test_arquitectura_flexible()
    test_npz_dinamico()
    print("Paso 4 OK")
