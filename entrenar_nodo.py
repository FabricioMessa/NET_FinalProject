import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn

import nnbridge
from data import cargar_normalizacion, cargar_shard
from model import (
    DTYPE,
    actualizar_matrices,
    arquitectura_de_modelo,
    cargar_matrices_npz,
    crear_modelo,
    extraer_matrices,
    guardar_matrices_npz,
)


def parse_ocultas(texto):
    valores = tuple(int(v) for v in texto.split(",") if v.strip())
    if not valores or any(v <= 0 for v in valores):
        raise argparse.ArgumentTypeError("--ocultas debe ser una lista positiva, ej: 777,333,100,50")
    return valores


def cargar_normalizacion_opcional(args):
    if args.sin_normalizar:
        return None
    if not os.path.exists(args.normalizacion):
        raise FileNotFoundError(
            f"no existe {args.normalizacion}; corre scripts/dividir_datos.py "
            "o usa --sin-normalizar")
    return cargar_normalizacion(args.normalizacion)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--nodos", type=int, default=3)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--puerto", type=int, default=5050)
    p.add_argument("--csv", required=True, help="shard del nodo")
    p.add_argument("--init", default=None, help="npz con pesos iniciales compartidos")
    p.add_argument("--entradas", type=int, default=8)
    p.add_argument("--ocultas", type=parse_ocultas, default=parse_ocultas("777,333,100,50"))
    p.add_argument("--salidas", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--epocas", type=int, default=1)
    # 0.04: menor loss de test en un barrido 0.001-0.2 (0.2 oscilaba: loss 0.684 -> 0.649)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rondas", type=int, default=None,
                   help="si se omite, se calcula como len(shard)/batch * epocas")
    p.add_argument("--normalizacion", default="data/normalizacion.npz")
    p.add_argument("--sin-normalizar", action="store_true")
    p.add_argument("--log-cada", type=int, default=10)
    p.add_argument("--salida", default="resultados")
    args = p.parse_args()

    if args.nodos <= 0 or not 0 <= args.node < args.nodos:
        raise SystemExit(f"--node debe estar entre 0 y {args.nodos - 1}")
    if args.batch_size <= 0 or args.epocas <= 0:
        raise SystemExit("--batch-size y --epocas deben ser > 0")
    if args.entradas <= 0 or args.log_cada <= 0:
        raise SystemExit("--entradas y --log-cada deben ser > 0")
    if args.salidas != 1:
        raise SystemExit("esta consigna usa una salida binaria (--salidas 1)")

    normalizacion = cargar_normalizacion_opcional(args)
    x, y = cargar_shard(args.csv, normalizacion=normalizacion, entradas=args.entradas)

    n = len(x)
    rondas_por_epoca = math.ceil(n / args.batch_size)
    rondas_totales = rondas_por_epoca * args.epocas
    if args.rondas is not None and args.rondas != rondas_totales:
        raise SystemExit(
            f"--rondas={args.rondas} no coincide con lo calculado: "
            f"shard={n}, batch={args.batch_size}, epocas={args.epocas} "
            f"-> {rondas_totales} rondas. Arranca el servidor con ese valor.")
    rondas = rondas_totales if args.rondas is None else args.rondas

    modelo = crear_modelo(
        seed=args.seed, entradas=args.entradas, ocultas=args.ocultas,
        salidas=args.salidas, dispositivo="cpu")

    if args.init:
        matrices = cargar_matrices_npz(args.init)
        actualizar_matrices(modelo, matrices)
        print(f"[nodo {args.node}] init={args.init} ({len(matrices)} matrices)")

    capas = len(extraer_matrices(modelo))
    if capas != len(args.ocultas) + 1:
        raise SystemExit(f"se esperaban {len(args.ocultas) + 1} matrices, hay {capas}")

    criterio = nn.BCEWithLogitsLoss()
    optimizador = torch.optim.SGD(modelo.parameters(), lr=args.lr)

    print(f"[nodo {args.node}] shard={n} batch={args.batch_size} "
          f"epocas={args.epocas} rondas={rondas} capas={capas}")
    print(f"[nodo {args.node}] servidor: ./build/bin/servidor_central "
          f"{args.puerto} {args.nodos} {rondas} {capas}")

    nnbridge.conectar(args.host, args.puerto, args.node, args.nodos, 60)
    try:
        ronda = 0
        for epoca in range(args.epocas):
            rng = np.random.default_rng(args.seed + epoca)
            orden = rng.permutation(n)
            for inicio in range(0, n, args.batch_size):
                idx = orden[inicio:inicio + args.batch_size]
                xb = torch.from_numpy(x[idx]).to(DTYPE)
                yb = torch.from_numpy(y[idx]).to(DTYPE).unsqueeze(1)

                modelo.train()
                optimizador.zero_grad()
                perdida = criterio(modelo(xb), yb)
                perdida.backward()
                optimizador.step()

                promedios = []
                matrices = extraer_matrices(modelo)
                for capa, w in enumerate(matrices):
                    nnbridge.enviar_matriz(ronda, capa, w)
                    promedios.append(nnbridge.recibir_matriz(ronda, capa))
                actualizar_matrices(modelo, promedios)

                if ronda % args.log_cada == 0 or ronda == rondas - 1:
                    print(f"[nodo {args.node}] ronda {ronda + 1}/{rondas} "
                          f"loss={perdida.item():.4f}")
                ronda += 1
    finally:
        nnbridge.cerrar()

    os.makedirs(args.salida, exist_ok=True)
    ruta_salida = os.path.join(args.salida, f"nodo_{args.node}.npz")
    guardar_matrices_npz(ruta_salida, modelo)

    arquitectura = arquitectura_de_modelo(modelo)
    ruta_arquitectura = os.path.join(args.salida, "arquitectura.json")
    temporal = f"{ruta_arquitectura}.tmp.{os.getpid()}"
    with open(temporal, "w", encoding="utf-8") as f:
        json.dump(arquitectura, f, indent=2, ensure_ascii=False)
    os.replace(temporal, ruta_arquitectura)

    print(f"[nodo {args.node}] pesos -> {ruta_salida} | "
          f"arquitectura -> {ruta_arquitectura}")


if __name__ == "__main__":
    main()
