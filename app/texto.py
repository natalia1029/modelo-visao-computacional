import json
import re
import shutil

import pandas as pd
import pytesseract
from PIL import ImageOps
from xgboost import XGBClassifier
import os



CLASSES = ["DOCS BRASILEIROS", "DOCS ESTRANGEIROS", "DOCS INVALIDOS"]


_win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.name == "nt" and os.path.exists(_win):
    pytesseract.pytesseract.tesseract_cmd = _win
elif shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")

def corrigir_orientacao(imagem):
    """Mesma lógica do notebook do OCR: EXIF + detecção de rotação (OSD)."""
    imagem = ImageOps.exif_transpose(imagem)
    dados_osd = pytesseract.image_to_osd(imagem, config="--psm 0")
    rotacao = int(dados_osd.split("Rotate:")[1].split("\n")[0].strip())
    if rotacao != 0:
        imagem = imagem.rotate(rotacao, expand=True)
    return imagem


def extrair_texto(imagem):
    """Imagem PIL -> texto do OCR, igual ao usado para treinar o XGBoost."""
    imagem = imagem.convert("RGB")
    try:
        imagem = corrigir_orientacao(imagem)
    except Exception:
        pass  # o notebook também seguia sem rotacionar quando o OSD falhava
    texto = pytesseract.image_to_string(imagem, lang="por+eng")
    return texto.strip()

def carregar_modelo_texto(caminho_modelo, caminho_colunas):
    """Carrega o XGBoost (formato JSON) e a ordem das colunas do treino."""
    modelo = XGBClassifier()
    modelo.load_model(caminho_modelo)
    with open(caminho_colunas, encoding="utf-8") as f:
        colunas = json.load(f)
    return {"modelo": modelo, "colunas": colunas}


def extrair_features(texto):
    """Texto do OCR -> as 8 características (mesmas regras do notebook)."""
    return {
        "republica_brasil": int(
            re.search(r"REPUBLICA|FEDERATIVA|BRASIL", texto, re.IGNORECASE) is not None
        ),
        "quantidade_texto": len(texto),
        "presenca_mrz": int(texto.count("<") > 10),
        "presenca_passaporte": int(
            re.search(r"\b(PASSAPORTE|PASSPORT)\b", texto, re.IGNORECASE) is not None
        ),
        "quantidade_linhas": sum(1 for l in texto.splitlines() if l.strip()),
        "quantidade_digitos": len(re.findall(r"\d", texto)),
        "quantidade_mrz": texto.count("<"),
        "presenca_p_bra": int("p<bra" in texto.lower()),
    }


def prever_texto(artefato, imagem):
    texto = extrair_texto(imagem)
    features = extrair_features(texto)
    # mesma ordem de colunas do treino
    entrada = pd.DataFrame([features])[artefato["colunas"]]
    probs = artefato["modelo"].predict_proba(entrada)[0]
    indice = int(probs.argmax())
    return {
        "classe": CLASSES[indice],
        "confianca": round(float(probs[indice]), 4),
        "probabilidades": {CLASSES[i]: round(float(p), 4) for i, p in enumerate(probs)},
        "features": features,
        "tamanho_texto_ocr": len(texto),
    }