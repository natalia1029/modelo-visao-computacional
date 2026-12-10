import numpy as np
import tensorflow as tf
from PIL import Image

CLASSES = ["DOCS BRASILEIROS", "DOCS ESTRANGEIROS", "DOCS INVALIDOS"]


def carregar_modelo(caminho):
    return tf.keras.models.load_model(caminho, compile=False)


def preprocessar(imagem):
    """Recebe uma imagem PIL e devolve o array (1, 224, 224, 3)."""
    img = imagem.convert("RGB").resize((224, 224))
    x = np.array(img, dtype=np.float32)
    return np.expand_dims(x, axis=0)


def prever(modelo, x):
    probs = modelo.predict(x, verbose=0)[0]
    indice = int(np.argmax(probs))
    return {
        "classe": CLASSES[indice],
        "confianca": round(float(probs[indice]), 4),
        "probabilidades": {
            CLASSES[i]: round(float(p), 4) for i, p in enumerate(probs)
        },
    }