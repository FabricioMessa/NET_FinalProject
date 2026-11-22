# Informe del Trabajo Final

## Entrenamiento Distribuido de una Red Neuronal con Python/PyTorch y C++

**Curso:** Networks and Communications  
**Semestre:** 2026-14  
**Integrantes:** `<NOMBRE 1>`, `<NOMBRE 2>`, `<NOMBRE 3>`  
**Docente:** `<NOMBRE DEL PROFESOR>`  
**Fecha:** `<FECHA>`  
**Repositorio:** https://github.com/FabricioMessa/NET_FinalProject  
**Commit de referencia:** `c080e20`

---

## 1. Resumen

El trabajo implementa el entrenamiento distribuido de una red neuronal pequeña
(`3 → 6 → 6 → 2`) usando **Python/PyTorch** para el modelo y **C++** para la
comunicación y el cálculo de la media de los pesos.

Tres nodos entrenan con particiones distintas del dataset. Después de un grupo
de pasos locales, cada nodo extrae las matrices de pesos de sus capas ocultas y
las envía por **TCP** al **ServidorCentral**, escrito en C++. El servidor espera
las tres copias de cada matriz, calcula la **media celda por celda** y devuelve
la matriz promediada. Cada nodo actualiza sus pesos con esa media y continúa con
la siguiente ronda.

La integración Python ↔ C++ se realiza con **pybind11**. El módulo C++ se llama
`nnbridge` y expone las funciones `conectar`, `enviar_matriz`, `recibir_matriz`,
`sincronizar_matriz` y `cerrar`.

**Resultado principal:** con 3 nodos, 200 rondas, 5 pasos locales, `lr=0.2` y
`batch=32`, los tres nodos alcanzan una accuracy de **0.7532** y terminan con
**pesos idénticos**.

---

## 2. Protocolo del trabajo final

### 2.1 Transporte y topología

| Elemento | Valor |
|---|---|
| Protocolo de transporte | TCP |
| Familia | IPv4 |
| Puerto del servidor | 5050 |
| Nodos | 3 (`node_id` 0, 1 y 2) |
| Formato de datos | Binario, `float64` little-endian |
| Sincronización | El servidor espera a los 3 nodos por cada `(ronda, capa)` |

El puerto 5050 se eligió porque en macOS el puerto 5000 suele estar ocupado por
AirPlay Receiver.

### 2.2 Formato general de mensajes

Todos los mensajes comienzan con un comando de una letra. Los campos de tamaño
tienen ancho fijo y los datos variables van al final. El cliente envía comandos
en mayúscula y el servidor responde con el mismo comando en minúscula, igual
que en el ejemplo de laboratorio.

```text
[H] [1B node_id] [1B num_nodos]                                      <- client - server
[h] [1B node_id] [1B num_nodos]                                      <- server - client
[W] [1B node_id] [4B ronda] [1B capa] [4B filas] [4B columnas] [8B nbytes] [matriz] <- client - server
[w] [1B node_id] [4B ronda] [1B capa] [4B filas] [4B columnas] [8B nbytes] [matriz] <- server - client
[Q]                                                                  <- client - server
```

### 2.3 Ejemplo concreto

Para el nodo 0, ronda 0, capa 0 (`fc1.weight`), con una matriz de `6 × 3`:

```text
[H] [0] [3]                                                          <- client - server
[h] [0] [3]                                                          <- server - client
[W] [0] [0000] [0] [0006] [0003] [00000090] [18 doubles]             <- client - server
[w] [0] [0000] [0] [0006] [0003] [00000090] [18 doubles]             <- server - client
[Q]                                                                  <- client - server
```

El campo `00000090` es el tamaño en bytes: `144 = 18 × 8`. Para `fc2` sería
`288` bytes y para `fc3` `96` bytes.

### 2.4 Comandos del protocolo

| Comando | Dirección | Significado | Campos |
|---|---|---|---|
| `H` | cliente → servidor | handshake | `node_id`, `num_nodos` |
| `h` | servidor → cliente | aceptación | `node_id`, `num_nodos` |
| `W` | cliente → servidor | subir matriz de pesos | `node_id`, `ronda`, `capa`, `filas`, `columnas`, `nbytes`, matriz |
| `w` | servidor → cliente | bajar matriz promediada | los mismos campos |
| `Q` | cliente → servidor | cerrar la conexión | — |

### 2.5 Regla de sincronización

Por cada ronda `r`:

1. Cada nodo hace sus pasos locales de entrenamiento.
2. Extrae `[W1, W2, W3]`.
3. Para `capa = 0, 1, 2` (es decir, `W1`, `W2`, `W3`):
   - cada nodo envía su matriz de esa capa con `W`;
   - el servidor espera las 3;
   - el servidor calcula la media celda por celda;
   - el servidor devuelve la media a los 3 nodos con `w`.
4. Cada nodo actualiza su modelo con las 3 medias.

El servidor usa un **orden fijo**: recibe del nodo 0, luego del 1 y luego del 2,
y responde en el mismo orden. Esto evita hilos y condiciones de carrera.

### 2.6 Timeouts y errores

El handshake tiene un timeout de 30 s y el entrenamiento de 60 s por operación
de socket. Si un nodo se desconecta, la recepción falla con "conexión cerrada";
un timeout produce "Resource temporarily unavailable". Un `node_id` duplicado se
rechaza, y una ronda/capa inesperada o shapes distintas abortan el servidor con
error.

### 2.7 Correspondencia con la implementación

En el código C++, el comando `H` se representa con la estructura `Hello`
(12 bytes) y los comandos `W`/`w` con `MsgHeader` (32 bytes) más el payload. El
comando `Q` se implementa cerrando el socket. Los campos y el orden son los
mismos que en el formato lógico mostrado arriba.

---

## 3. Arquitectura

La arquitectura tiene dos partes: la **red neuronal local** que entrena cada
nodo y la **red de la Universidad**, donde vive el servidor central que promedia
las matrices.

### 3.1 Red neuronal local

Cada nodo ejecuta la misma red `3 → 6 → 6 → 2`: tres neuronas de entrada, dos
capas ocultas de seis neuronas cada una y dos neuronas de salida.

```text
Entrada (3)          Oculta 1 (6)         Oculta 2 (6)         Salida (2)

  x1 ─┐
  x2 ─┼── W1 (6×3) ──► 6 neuronas ── W2 (6×6) ──► 6 neuronas ── W3 (2×6) ──► y1
  x3 ─┘                                                                       y2
```

El cálculo local es:

```text
h1 = ReLU(W1 · x)
h2 = ReLU(W2 · h1)
y  = softmax(W3 · h2)
```

donde `x` es un vector de 3 elementos, `h1` y `h2` de 6, e `y` de 2. El modelo
usa `bias=False`, por lo que los únicos parámetros son las tres matrices `W1`,
`W2` y `W3`.

### 3.2 Matrices de pesos

| Matriz | Entre | Shape | Elementos | Bytes |
|---|---|---|---:|---:|
| `W1` | entrada → capa oculta 1 | `(6,3)` | 18 | 144 |
| `W2` | capa oculta 1 → capa oculta 2 | `(6,6)` | 36 | 288 |
| `W3` | capa oculta 2 → salida | `(2,6)` | 12 | 96 |

Cada nodo tiene su propia copia de `W1`, `W2` y `W3`. Lo que se comparte con la
Universidad son estas matrices, no los datos ni las activaciones.

### 3.3 Envío de las capas ocultas a la red de la Universidad

Las capas ocultas 1 y 2 se representan por sus matrices de pesos `W1` y `W2`.
Después del entrenamiento local, cada nodo extrae esas matrices y las envía al
servidor de la Universidad; el servidor las promedia y las devuelve.

```text
Nodo 0 (W1,W2,W3) --\
Nodo 1 (W1,W2,W3) ----> Red de la Universidad (ServidorCentral) ----> W1',W2',W3' ----> Nodos
Nodo 2 (W1,W2,W3) --/
```

El proceso es:

1. Cada nodo entrena localmente con su shard.
2. Extrae `W1` (entrada → oculta 1), `W2` (oculta 1 → oculta 2) y `W3`
   (oculta 2 → salida).
3. Envía las tres matrices al servidor de la Universidad por TCP.
4. El servidor recibe las tres copias de cada matriz y calcula la media celda
   por celda.
5. Devuelve `W1'`, `W2'` y `W3'` a cada nodo.
6. Cada nodo reemplaza sus matrices por las promediadas y continúa con la
   siguiente ronda.

Las activaciones `h1` y `h2` no se transmiten: se recalculan localmente a partir
de las matrices actualizadas. Lo que viaja por la red son las matrices de pesos
que definen las capas ocultas.

### 3.4 Sincronización y actualización

Para cada matriz `Wi`, el servidor calcula:

```text
Wi' = (Wi(0) + Wi(1) + Wi(2)) / 3,   i = 1, 2, 3
```

donde `Wi(j)` es la matriz del nodo `j`. La operación es celda por celda, no una
multiplicación de matrices.

Como los tres nodos parten de los mismos pesos iniciales
(`pesos_iniciales.npz`) y actualizan con la misma media, al final de las 200
rondas los tres modelos quedan idénticos.

---

## 4. Structure + example

Esta sección presenta el **diccionario de variables** del protocolo y del
modelo, y un **ejemplo concreto** de un mensaje y de la media.

### 4.1 Diccionario de variables del protocolo

| Variable | Mensaje | Tipo | Bytes | Descripción | Ejemplo |
|---|---|---|---:|---|---|
| `comando` | H/W | `char` | 1 | `H` handshake, `W` subir, `w` bajar, `Q` cerrar | `W` |
| `magic` | H/W | `uint32` | 4 | Identificador del protocolo | `0x4E4E5731` |
| `version` | H/W | `uint16` | 2 | Versión del protocolo | 1 |
| `node_id` | H/W | `uint8` | 1 | Nodo que envía: 0, 1 o 2 | 0 |
| `num_nodos` | H | `uint8` | 1 | Total de nodos | 3 |
| `reservado` | H | `uint16` | 2 | Reservado para futuras extensiones | 0 |
| `ronda` | W | `uint32` | 4 | Ronda de sincronización | 0 |
| `capa` | W | `uint8` | 1 | 0 = `W1`, 1 = `W2`, 2 = `W3` | 0 |
| `dtype` | W | `uint16` | 2 | 0 = `float64` | 0 |
| `filas` | W | `uint32` | 4 | Filas de la matriz | 6 |
| `columnas` | W | `uint32` | 4 | Columnas de la matriz | 3 |
| `nbytes` | W | `uint64` | 8 | `filas × columnas × 8` | 144 |
| `matriz` | W | `double[]` | `nbytes` | Payload con los valores | 18 doubles |

Los campos `magic`, `version`, `dtype` y `reservado` pertenecen a la
implementación binaria (`Hello`/`MsgHeader`); el formato lógico de la sección 2
los omite por claridad. Además, en C++ los campos `node_id`, `num_nodos` y
`capa` se almacenan como `uint16_t` (2 bytes); en la tabla se muestran con 1 byte
para simplificar.

### 4.2 Diccionario de variables del modelo

| Variable | Tipo/Shape | Elementos | Descripción | Ejemplo |
|---|---|---:|---|---|
| `x` | `(3,)` | 3 | Vector de entrada | 3 features |
| `h1` | `(6,)` | 6 | Activación de la capa oculta 1 | 6 valores |
| `h2` | `(6,)` | 6 | Activación de la capa oculta 2 | 6 valores |
| `y` | `(2,)` | 2 | Salida softmax | 2 probabilidades |
| `W1` | `(6,3)` | 18 | Pesos entrada → oculta 1 | 18 valores |
| `W2` | `(6,6)` | 36 | Pesos oculta 1 → oculta 2 | 36 valores |
| `W3` | `(2,6)` | 12 | Pesos oculta 2 → salida | 12 valores |

### 4.3 Ejemplo: mensaje de `fc1.weight`

Para el nodo 0, ronda 0, capa 0, el mensaje `W` contiene:

| Campo | Valor |
|---|---|
| `comando` | `W` |
| `node_id` | 0 |
| `ronda` | 0 |
| `capa` | 0 |
| `filas` | 6 |
| `columnas` | 3 |
| `nbytes` | 144 |

- Cabecera: **32 bytes**.
- Payload: **144 bytes** (18 valores `double`).
- Total del mensaje: **176 bytes**.

Cada ronda, cada nodo envía 3 mensajes (176 + 320 + 128 bytes) y recibe 3
mensajes con las medias.

### 4.4 Ejemplo de la media

Si en una celda los tres nodos tienen los valores 3, 2 y 10:

```text
media = (3 + 2 + 10) / 3 = 5
```

Con matrices completas:

```text
M0    = [[3, 0], [0, 0]]
M1    = [[2, 0], [0, 0]]
M2    = [[10, 0], [0, 0]]
--------------------------
media = [[5, 0], [0, 0]]
```

El servidor hace esto para **cada celda** de **cada capa**.

### 4.5 Ejemplo de uso del bridge

```python
nnbridge.conectar("127.0.0.1", 5050, 0, 3, 60)
for capa, w in enumerate(extraer_matrices(modelo)):
    nnbridge.enviar_matriz(ronda, capa, w)
    promedios.append(nnbridge.recibir_matriz(ronda, capa))
actualizar_matrices(modelo, promedios)
nnbridge.cerrar()
```

---

## 5. Sequence diagram

```mermaid
sequenceDiagram
    participant P0 as Python nodo 0
    participant B0 as nnbridge C++
    participant S as ServidorCentral
    participant B1 as nnbridge nodo 1
    participant B2 as nnbridge nodo 2

    Note over P0,B2: Handshake inicial (una sola vez)
    P0->>B0: conectar(host, puerto, 0, 3)
    B0->>S: Hello(node_id=0, num_nodos=3)
    B1->>S: Hello(node_id=1, num_nodos=3)
    B2->>S: Hello(node_id=2, num_nodos=3)
    S-->>B0: nodo 0 aceptado
    S-->>B1: nodo 1 aceptado
    S-->>B2: nodo 2 aceptado

    Note over P0,B2: Cada ronda
    loop 5 pasos locales
        P0->>P0: forward + backward + optimizer.step()
    end
    P0->>B0: extraer_matrices() = [W1, W2, W3]
    B0->>S: W + W1 (capa 1)
    B1->>S: W + W1 (capa 1)
    B2->>S: W + W1 (capa 1)
    S->>S: media de las 3 W1
    S-->>B0: w + W1 media
    S-->>B1: w + W1 media
    S-->>B2: w + W1 media

    Note over P0,B2: Se repite para capa 2 y capa 3
    P0->>P0: actualizar_matrices([W1, W2, W3])
```

**Respaldo ASCII (para impresión):**

```text
Nodo 0        Nodo 1        Nodo 2        Servidor
  |             |             |              |
  |--H--------->|             |              |
  |             |--H--------->|              |
  |             |             |--H---------->|
  |<------------ h aceptado -----------------|
  |             |             |              |
  |--5 pasos locales----------|--------------|
  |--W1-------->|--W1-------->|--W1--------->|
  |<------------ w1 media -------------------|
  |--W2-------->|--W2-------->|--W2--------->|
  |<------------ w2 media -------------------|
  |--W3-------->|--W3-------->|--W3--------->|
  |<------------ w3 media -------------------|
  |--actualizar_matrices()----|--------------|
```

El handshake ocurre una sola vez. Después, cada ronda repite: 5 pasos locales,
envío de `W1`, `W2` y `W3`, cálculo de la media en el servidor, recepción de las
medias y actualización del modelo local.

---

## 6. Resultados

### 6.1 Configuración de la corrida

| Parámetro | Valor |
|---|---|
| Nodos | 3 |
| Rondas | 200 |
| Pasos locales por ronda | 5 |
| Batch size | 32 |
| Learning rate | 0.2 |
| Optimizador | SGD |
| Semilla | 42 |
| Dataset | Pima Indians Diabetes (3 features, 2 clases) |
| Train / test | 614 / 154 |
| Shards | 205, 205, 204 |

### 6.2 Accuracy y matriz de confusión

La accuracy final es **0.7532** en los 3 nodos. La matriz de confusión
(filas = real, columnas = predicho) es:

| | Predicho 0 | Predicho 1 |
|---|---:|---:|
| **Real 0** | 86 | 14 |
| **Real 1** | 24 | 30 |

De ella se obtiene precisión 0.682, recall 0.556 y especificidad 0.860 para la
clase positiva.

### 6.3 Sincronización de pesos

Los archivos `resultados/nodo_0.npz`, `nodo_1.npz` y `nodo_2.npz` contienen los
mismos valores:

```text
nodo 1: identicos -> True
nodo 2: identicos -> True
```

Esto confirma que la media del servidor se aplicó correctamente y que los tres
modelos terminaron iguales.

> **Nota:** la corrida se validó en localhost con tres procesos. La prueba en
> tres laptops por LAN está pendiente de ejecución con el grupo.

---

## 7. Conclusiones

- La integración **Python/PyTorch ↔ C++** con pybind11 y el protocolo binario
  funcionan y permiten transmitir matrices de forma segura.
- El promedio de pesos celda por celda mantiene los tres modelos sincronizados;
  al final, los tres nodos tienen exactamente los mismos pesos.
- El esquema de 5 pasos locales por ronda fue necesario para que el entrenamiento
  convergiera; sincronizar después de cada batch producía un promedio demasiado
  ruidoso.

**Limitaciones:** solo 3 features, entrenamiento en CPU, dataset Pima temporal y
prueba LAN pendiente.
