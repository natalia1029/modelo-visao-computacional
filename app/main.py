import io

from fastapi import FastAPI, File, UploadFile
from PIL import Image

from app.modelos import CLASSES, carregar_modelo, preprocessar, prever
from app.texto import carregar_modelo_texto, prever_texto

app = FastAPI(title="API de classificação de documentos")

# Carregados uma única vez, quando a API liga
modelo_imagem = carregar_modelo("modelos/modelo_mobilenet.keras")
modelo_texto = carregar_modelo_texto(
    "modelos/modelo_xgboost.json",
    "modelos/colunas_xgboost.json",
)


def abrir_imagem(arquivo: UploadFile):
    conteudo = arquivo.file.read()
    return Image.open(io.BytesIO(conteudo))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/texto")
def predict_texto(imagem: UploadFile = File(...)):
    """Modo 1: somente o modelo de texto (OCR + XGBoost)."""
    img = abrir_imagem(imagem)
    return {"modo": "texto", "resultado": prever_texto(modelo_texto, img)}


@app.post("/predict/imagem")
def predict_imagem(imagem: UploadFile = File(...)):
    """Modo 2: somente o modelo de imagem (MobileNetV2)."""
    img = abrir_imagem(imagem)
    x = preprocessar(img)
    return {"modo": "imagem", "resultado": prever(modelo_imagem, x)}


@app.post("/predict/ambos")
def predict_ambos(imagem: UploadFile = File(...)):
    """Modo 3: os dois modelos, com o resultado de cada um e o conjunto."""
    img = abrir_imagem(imagem)
    res_texto = prever_texto(modelo_texto, img)
    res_imagem = prever(modelo_imagem, preprocessar(img))

    # Resultado conjunto: média das probabilidades dos dois modelos
    media = {
        c: round(
            (res_texto["probabilidades"][c] + res_imagem["probabilidades"][c]) / 2, 4
        )
        for c in CLASSES
    }
    classe = max(media, key=media.get)

    return {
        "modo": "ambos",
        "texto": res_texto,
        "imagem": res_imagem,
        "conjunto": {
            "classe": classe,
            "confianca": media[classe],
            "probabilidades": media,
            "concordam": res_texto["classe"] == res_imagem["classe"],
        },
    }