import numpy as np

from evaluar import calcular_loss, calcular_metricas


def test_metricas_conocidas():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    m = calcular_metricas(y_true, y_pred)

    assert m["tp"] == 1 and m["tn"] == 1
    assert m["fp"] == 1 and m["fn"] == 1
    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    print("metricas conocidas OK")


def test_metricas_perfectas():
    y_true = np.array([0, 0, 1, 1])
    m = calcular_metricas(y_true, y_true)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    print("metricas perfectas OK")


def test_denominadores_cero():
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 0, 0])
    m = calcular_metricas(y_true, y_pred)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    print("denominadores cero OK")


def test_loss_logits_cero():
    logits = np.zeros((4, 1))
    y = np.array([0, 1, 0, 1])
    loss = calcular_loss(logits, y)
    assert np.isclose(loss, np.log(2.0), atol=1e-6)
    print("loss BCE OK")


if __name__ == "__main__":
    test_metricas_conocidas()
    test_metricas_perfectas()
    test_denominadores_cero()
    test_loss_logits_cero()
    print("Metricas OK")
