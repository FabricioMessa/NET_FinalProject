import argparse
import json
import os

from model import arquitectura_de_modelo, crear_modelo, guardar_matrices_npz


def parse_ocultas(texto):
    valores = tuple(int(v) for v in texto.split(",") if v.strip())
    if not valores or any(v <= 0 for v in valores):
        raise argparse.ArgumentTypeError(
            "--ocultas debe ser una lista positiva, ej: 777,333,100,50")
    return valores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entradas", type=int, default=8)
    p.add_argument("--ocultas", type=parse_ocultas, default=parse_ocultas("777,333,100,50"))
    p.add_argument("--salidas", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--salida", default="pesos_iniciales.npz")
    p.add_argument("--resultados", default="resultados")
    args = p.parse_args()

    modelo = crear_modelo(
        seed=args.seed, entradas=args.entradas, ocultas=args.ocultas,
        salidas=args.salidas, dispositivo="cpu")

    os.makedirs(args.resultados, exist_ok=True)
    matrices = guardar_matrices_npz(args.salida, modelo)

    arquitectura = arquitectura_de_modelo(modelo)
    with open(os.path.join(args.resultados, "arquitectura.json"), "w",
              encoding="utf-8") as f:
        json.dump(arquitectura, f, indent=2, ensure_ascii=False)

    print(f"[init] {args.salida}: {len(matrices)} matrices")
    for i, m in enumerate(matrices):
        print(f"  w{i}: {m.shape} {m.dtype}")
    print(f"[init] arquitectura -> {os.path.join(args.resultados, 'arquitectura.json')}")


if __name__ == "__main__":
    main()
