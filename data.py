import numpy as np


def leer_csv(ruta, delimiter=",", skiprows=0):
    """Lee un CSV numerico sin cabecera (o saltando skiprows filas)."""
    if not ruta:
        raise ValueError("debes indicar la ruta del CSV")
    datos = np.loadtxt(ruta, delimiter=delimiter, skiprows=skiprows)
    if datos.ndim == 1:
        datos = datos.reshape(1, -1)
    return datos.astype(np.float64)


def separar_xy(datos, label=-1, features=None):
    """Separa features y etiqueta. label=-1 significa ultima columna."""
    if datos.ndim != 2 or datos.shape[1] < 2:
        raise ValueError(f"el CSV debe tener al menos 2 columnas, tiene {datos.shape}")

    n_columnas = datos.shape[1]
    if label < 0:
        label = n_columnas + label
    if not 0 <= label < n_columnas:
        raise ValueError(f"columna de etiqueta invalida: {label}")

    if features is None:
        features = [i for i in range(n_columnas) if i != label]
    features = [int(v) for v in features]
    if label in features:
        raise ValueError("la columna de etiqueta no puede estar tambien en features")
    if not features:
        raise ValueError("no hay columnas de features")

    x = datos[:, features].astype(np.float64)
    y = datos[:, label].astype(np.int64)
    return x, y


def validar_datos(x, y, entradas=None):
    if x.ndim != 2:
        raise ValueError(f"X debe ser 2-D, tiene shape {x.shape}")
    if y.ndim != 1:
        raise ValueError(f"y debe ser 1-D, tiene shape {y.shape}")
    if len(x) != len(y):
        raise ValueError(f"X tiene {len(x)} filas y y tiene {len(y)}")
    if len(x) == 0:
        raise ValueError("el dataset esta vacio")
    if not np.all(np.isfinite(x)):
        raise ValueError("X contiene NaN o infinitos")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("las etiquetas deben ser 0 o 1")
    if entradas is not None and x.shape[1] != entradas:
        raise ValueError(
            f"el dataset tiene {x.shape[1]} features, se esperaban {entradas}")


def dividir_manual(x, y, nodos=3, test_frac=0.10, seed=42):
    """Aparta test y reparte el resto en shards exactamente iguales.

    Las muestras que no alcanzan para completar los shards se descartan.
    Devuelve (lista_de_indices_por_nodo, indices_test, n_descartadas).
    """
    if nodos <= 0:
        raise ValueError("nodos debe ser > 0")
    if not 0.0 < test_frac < 1.0:
        raise ValueError("test_frac debe estar entre 0 y 1")

    n = len(y)
    n_test = max(1, int(round(n * test_frac)))
    if n_test >= n:
        raise ValueError("el test dejaria el training vacio")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    n_por_nodo = len(train_idx) // nodos
    if n_por_nodo == 0:
        raise ValueError(
            f"no alcanzan las muestras: {len(train_idx)} training para {nodos} nodos")

    shards = [
        train_idx[i * n_por_nodo:(i + 1) * n_por_nodo]
        for i in range(nodos)
    ]
    descartadas = len(train_idx) - n_por_nodo * nodos
    return shards, test_idx, descartadas


def calcular_normalizacion(x):
    mu = np.asarray(x, dtype=np.float64).mean(axis=0)
    sigma = np.asarray(x, dtype=np.float64).std(axis=0)
    sigma = np.where(sigma == 0.0, 1.0, sigma)
    return mu.astype(np.float64), sigma.astype(np.float64)


def aplicar_normalizacion(x, mu=None, sigma=None):
    if mu is None or sigma is None:
        return np.asarray(x, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    if mu.shape != sigma.shape or mu.shape[0] != x.shape[1]:
        raise ValueError(
            f"normalizacion incompatible: mu={mu.shape}, X={x.shape}")
    return (np.asarray(x, dtype=np.float64) - mu) / sigma


def guardar_normalizacion(ruta, mu, sigma):
    np.savez(ruta, mu=np.asarray(mu, dtype=np.float64),
             sigma=np.asarray(sigma, dtype=np.float64))


def cargar_normalizacion(ruta):
    with np.load(ruta) as datos:
        return datos["mu"].astype(np.float64), datos["sigma"].astype(np.float64)


def cargar_shard(ruta, label=-1, normalizacion=None, entradas=None):
    x, y = separar_xy(leer_csv(ruta), label=label)
    if normalizacion is not None:
        mu, sigma = normalizacion
        x = aplicar_normalizacion(x, mu, sigma)
    validar_datos(x, y, entradas=entradas)
    return x, y


def cargar_test(ruta, label=-1, normalizacion=None, entradas=None):
    return cargar_shard(ruta, label=label, normalizacion=normalizacion,
                        entradas=entradas)


def escribir_csv(ruta, x, y):
    datos = np.column_stack([np.asarray(x, dtype=np.float64),
                             np.asarray(y, dtype=np.float64)])
    np.savetxt(ruta, datos, delimiter=",", fmt="%.17g")


def datos_sinteticos(n=600, seed=0, entradas=8):
    """Dataset 0/1 separable, util para pruebas sin el CSV real."""
    if n < 10 or entradas <= 0:
        raise ValueError("n y entradas deben ser razonables")
    rng = np.random.default_rng(seed)
    n0 = n // 2
    x0 = rng.normal(0.0, 1.0, size=(n0, entradas))
    x1 = rng.normal(1.5, 1.0, size=(n - n0, entradas))
    x = np.vstack([x0, x1]).astype(np.float64)
    y = np.concatenate([
        np.zeros(n0, dtype=np.int64),
        np.ones(n - n0, dtype=np.int64),
    ])
    perm = rng.permutation(n)
    return x[perm], y[perm]
