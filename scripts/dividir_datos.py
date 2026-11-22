#!/usr/bin/env python3
"""Divide el CSV en 3 shards iguales + test y guarda la normalizacion compartida."""

import argparse
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

import numpy as np

from data import (
    calcular_normalizacion,
    dividir_manual,
    escribir_csv,
    guardar_normalizacion,
    leer_csv,
    separar_xy,
    validar_datos,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="CSV original con features + etiqueta")
    p.add_argument("--delimiter", default=",")
    p.add_argument("--skiprows", type=int, default=0,
                   help="1 si el CSV original tiene cabecera")
    p.add_argument("--label", type=int, default=-1,
                   help="indice de la etiqueta; -1 = ultima columna")
    p.add_argument("--features", default=None,
                   help="indices de features separados por coma; default: todas menos label")
    p.add_argument("--entradas", type=int, default=8)
    p.add_argument("--test-frac", type=float, default=0.10)
    p.add_argument("--nodos", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limite", type=int, default=0,
                   help="usar una muestra aleatoria de N filas (0 = todas)")
    p.add_argument("--salida", default="data")
    p.add_argument("--sin-normalizar", action="store_true",
                   help="no normalizar; guarda mu=0 y sigma=1")
    args = p.parse_args()

    if args.limite < 0:
        raise SystemExit("--limite debe ser >= 0")

    features = None
    if args.features:
        features = [int(v) for v in args.features.split(",") if v.strip()]

    datos = leer_csv(args.csv, delimiter=args.delimiter, skiprows=args.skiprows)
    n_original = len(datos)
    if args.limite > n_original:
        raise SystemExit(
            f"--limite={args.limite} supera las filas disponibles ({n_original})")
    if 0 < args.limite < n_original:
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(n_original, size=args.limite, replace=False)
        indices.sort()
        datos = datos[indices]

    label = args.label if args.label >= 0 else datos.shape[1] + args.label

    x, y = separar_xy(datos, label=label, features=features)
    validar_datos(x, y, entradas=args.entradas)

    shards, test_idx, descartadas = dividir_manual(
        x, y, nodos=args.nodos, test_frac=args.test_frac, seed=args.seed)

    idx_train = np.concatenate(shards)
    if args.sin_normalizar:
        mu = np.zeros(x.shape[1], dtype=np.float64)
        sigma = np.ones(x.shape[1], dtype=np.float64)
        normalizado = False
    else:
        mu, sigma = calcular_normalizacion(x[idx_train])
        normalizado = True

    carpeta_shards = os.path.join(args.salida, "shards")
    os.makedirs(carpeta_shards, exist_ok=True)

    for i, idx in enumerate(shards):
        escribir_csv(os.path.join(carpeta_shards, f"nodo_{i}.csv"), x[idx], y[idx])
    escribir_csv(os.path.join(args.salida, "test.csv"), x[test_idx], y[test_idx])

    ruta_normalizacion = os.path.join(args.salida, "normalizacion.npz")
    guardar_normalizacion(ruta_normalizacion, mu, sigma)

    info = {
        "n_original": int(n_original),
        "limite": int(args.limite),
        "n_total": int(len(y)),
        "n_test": int(len(test_idx)),
        "n_train": int(len(y) - len(test_idx)),
        "n_usadas": int(len(idx_train)),
        "n_por_nodo": int(len(shards[0])),
        "descartadas": int(descartadas),
        "rondas_por_epoca": int(len(shards[0])),
        "entradas": int(x.shape[1]),
        "label_original": int(label),
        "features": features if features is not None else [
            int(i) for i in range(datos.shape[1]) if i != label
        ],
        "seed": int(args.seed),
        "test_frac": float(args.test_frac),
        "nodos": int(args.nodos),
        "normalizado": normalizado,
        "normalizacion": ruta_normalizacion,
    }
    ruta_info = os.path.join(args.salida, "split_info.json")
    with open(ruta_info, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"[split] total={info['n_total']} test={info['n_test']} "
          f"train={info['n_train']} por_nodo={info['n_por_nodo']} "
          f"descartadas={info['descartadas']}")
    print(f"[split] rondas_por_epoca={info['rondas_por_epoca']} "
          f"capas={info['entradas']} normalizado={normalizado}")
    print(f"[split] shards en {carpeta_shards}/ y test en {args.salida}/test.csv")


if __name__ == "__main__":
    main()
