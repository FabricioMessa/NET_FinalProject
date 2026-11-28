import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """Red fully-connected sin bias y con ReLU en las capas ocultas."""

    def __init__(self, entradas=8, ocultas=(777, 333, 100, 50), salidas=1):
        super().__init__()
        if isinstance(ocultas, int):
            ocultas = (ocultas,)
        ocultas = tuple(int(v) for v in ocultas)
        if entradas <= 0 or salidas <= 0 or not ocultas or any(v <= 0 for v in ocultas):
            raise ValueError("entradas, ocultas y salidas deben ser positivas")

        dims = [int(entradas), *ocultas, int(salidas)]
        self.capas = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(len(dims) - 1)]
        )

    def forward(self, x):
        for i, capa in enumerate(self.capas):
            x = capa(x)
            if i < len(self.capas) - 1:
                x = F.relu(x)
        return x


DTYPE = torch.float64  # misma precision que el protocolo (DTYPE_FLOAT64) y el servidor (double)


def crear_modelo(seed=42, entradas=8, ocultas=(777, 333, 100, 50), salidas=1, dispositivo="cpu"):
    torch.manual_seed(seed)
    modelo = Net(entradas=entradas, ocultas=ocultas, salidas=salidas)
    # float64 de punta a punta: al recibir la matriz de promedios no se truncan
    # decimales (float32 solo guarda ~7 digitos significativos, float64 ~16).
    modelo.to(device=dispositivo, dtype=DTYPE)
    return modelo


def matrices_de_pesos(modelo):
    return [capa.weight for capa in modelo.capas]


def extraer_matrices(modelo):
    return [
        p.detach().cpu().numpy().astype(np.float64, copy=True)
        for p in matrices_de_pesos(modelo)
    ]


def actualizar_matrices(modelo, matrices):
    pesos = matrices_de_pesos(modelo)
    if len(matrices) != len(pesos):
        raise ValueError(
            f"se esperaban {len(pesos)} matrices, llegaron {len(matrices)}")

    with torch.no_grad():
        for i, (param, nueva) in enumerate(zip(pesos, matrices)):
            arr = np.ascontiguousarray(nueva, dtype=np.float64)
            if tuple(arr.shape) != tuple(param.shape):
                raise ValueError(
                    f"matriz {i}: shape {arr.shape} != {tuple(param.shape)}")
            param.copy_(
                torch.from_numpy(arr).to(dtype=param.dtype, device=param.device))


def guardar_matrices_npz(ruta, modelo):
    """Guarda w0..wN en orden, sin asumir una cantidad fija de capas."""
    matrices = extraer_matrices(modelo)
    np.savez(ruta, **{f"w{i}": m for i, m in enumerate(matrices)})
    return matrices


def cargar_matrices_npz(ruta):
    """Carga w0..wN ordenadas numericamente."""
    with np.load(ruta) as datos:
        claves = sorted(
            (k for k in datos.files if k.startswith("w") and k[1:].isdigit()),
            key=lambda k: int(k[1:]))
        if not claves:
            raise ValueError(f"{ruta} no contiene matrices w0..wN")
        return [datos[k] for k in claves]


def arquitectura_de_modelo(modelo):
    dims = [capa.in_features for capa in modelo.capas]
    dims.append(modelo.capas[-1].out_features)
    return {
        "entradas": int(dims[0]),
        "ocultas": [int(v) for v in dims[1:-1]],
        "salidas": int(dims[-1]),
    }


def resumen_modelo(modelo):
    for i, p in enumerate(matrices_de_pesos(modelo)):
        print(f"matriz {i}: {tuple(p.shape)} | dtype={p.dtype} | "
              f"dispositivo={p.device}")
