import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from data import cargar_normalizacion, cargar_test
from model import actualizar_matrices, cargar_matrices_npz, crear_modelo


def calcular_metricas(y_true, y_pred):
    """Metricas binarias con umbral ya aplicado. Devuelve floats de Python."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    y_pred = np.asarray(y_pred).astype(np.int64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shapes distintas: {y_true.shape} vs {y_pred.shape}")

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = int(len(y_true))

    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": n,
    }


def calcular_loss(logits, y_true):
    logits = torch.as_tensor(logits, dtype=torch.float32).reshape(-1, 1)
    objetivos = torch.as_tensor(y_true, dtype=torch.float32).reshape(-1, 1)
    return float(F.binary_cross_entropy_with_logits(logits, objetivos).item())


def cargar_arquitectura(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        arq = json.load(f)
    for clave in ("entradas", "ocultas", "salidas"):
        if clave not in arq:
            raise ValueError(f"{ruta} no tiene la clave '{clave}'")
    return arq


def evaluar_pesos(ruta_pesos, ruta_arquitectura, ruta_test, normalizacion, umbral=0.5):
    arq = cargar_arquitectura(ruta_arquitectura)
    modelo = crear_modelo(
        seed=0, entradas=arq["entradas"], ocultas=tuple(arq["ocultas"]),
        salidas=arq["salidas"], dispositivo="cpu")
    actualizar_matrices(modelo, cargar_matrices_npz(ruta_pesos))

    x, y = cargar_test(ruta_test, normalizacion=normalizacion,
                       entradas=arq["entradas"])
    modelo.eval()
    with torch.no_grad():
        logits = modelo(torch.from_numpy(x).float()).cpu().numpy()
    probabilidades = torch.sigmoid(torch.from_numpy(logits)).cpu().numpy()
    predicciones = (probabilidades.ravel() >= umbral).astype(np.int64)

    metricas = calcular_metricas(y, predicciones)
    metricas["loss"] = calcular_loss(logits, y)
    return metricas, arq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pesos", default="resultados/nodo_0.npz")
    p.add_argument("--arquitectura", default="resultados/arquitectura.json")
    p.add_argument("--test", default="data/test.csv")
    p.add_argument("--normalizacion", default="data/normalizacion.npz")
    p.add_argument("--sin-normalizar", action="store_true")
    p.add_argument("--umbral", type=float, default=0.5)
    p.add_argument("--salida", default="resultados/metricas.json")
    p.add_argument("--todos", action="store_true",
                   help="evaluar nodo_0..nodo_N-1 y comparar pesos")
    p.add_argument("--nodos", type=int, default=3)
    args = p.parse_args()

    normalizacion = None
    if not args.sin_normalizar:
        if not os.path.exists(args.normalizacion):
            raise FileNotFoundError(
                f"no existe {args.normalizacion}; usa --sin-normalizar si corresponde")
        normalizacion = cargar_normalizacion(args.normalizacion)

    if args.todos:
        carpeta = os.path.dirname(args.pesos) or "."
        resultados = []
        matrices_base = None
        pesos_iguales = True
        for i in range(args.nodos):
            ruta = os.path.join(carpeta, f"nodo_{i}.npz")
            metricas, arq = evaluar_pesos(
                ruta, args.arquitectura, args.test, normalizacion, args.umbral)
            resultados.append({"pesos": ruta, "metricas": metricas})
            matrices = cargar_matrices_npz(ruta)
            if matrices_base is None:
                matrices_base = matrices
            elif len(matrices) != len(matrices_base) or any(
                    not np.allclose(a, b, atol=1e-8, rtol=1e-6)
                    for a, b in zip(matrices, matrices_base)):
                pesos_iguales = False
            print(f"[eval] nodo {i}: loss={metricas['loss']:.4f} "
                  f"acc={metricas['accuracy']:.4f} "
                  f"prec={metricas['precision']:.4f} "
                  f"recall={metricas['recall']:.4f} f1={metricas['f1']:.4f}")
        salida = {"arquitectura": arq, "nodos": resultados,
                  "pesos_iguales": bool(pesos_iguales)}
        print(f"[eval] pesos de los {args.nodos} nodos iguales: {pesos_iguales}")
    else:
        metricas, arq = evaluar_pesos(
            args.pesos, args.arquitectura, args.test, normalizacion, args.umbral)
        salida = {"arquitectura": arq, "pesos": args.pesos, "metricas": metricas}
        print(f"[eval] {args.pesos}")
        print(f"  loss={metricas['loss']:.4f} acc={metricas['accuracy']:.4f} "
              f"prec={metricas['precision']:.4f} "
              f"recall={metricas['recall']:.4f} f1={metricas['f1']:.4f}")
        print(f"  tp={metricas['tp']} tn={metricas['tn']} "
              f"fp={metricas['fp']} fn={metricas['fn']} n={metricas['n']}")

    carpeta_salida = os.path.dirname(args.salida)
    if carpeta_salida:
        os.makedirs(carpeta_salida, exist_ok=True)
    with open(args.salida, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print(f"[eval] metricas -> {args.salida}")


if __name__ == "__main__":
    main()
