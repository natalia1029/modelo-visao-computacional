from PIL import Image
from app.texto import carregar_modelo_texto, prever_texto

artefato = carregar_modelo_texto(
    "modelos/modelo_xgboost.json",
    "modelos/colunas_xgboost.json",
)
print(prever_texto(artefato, Image.open("teste.png")))