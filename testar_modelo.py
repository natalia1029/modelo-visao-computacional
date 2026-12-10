from PIL import Image
from app.modelos import carregar_modelo, preprocessar, prever

modelo = carregar_modelo("modelos/modelo_efficientnet.keras")
x = preprocessar(Image.open("teste.png"))
print(prever(modelo, x))