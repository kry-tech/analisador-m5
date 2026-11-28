from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import cv2
import io

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def classificar_cor(rgb):
    r, g, b = [int(v) for v in rgb]

    if g > r * 1.15 and g > b * 1.10:
        direcao = "ALTA"
    elif r > g * 1.20 and r > b * 1.10:
        direcao = "BAIXA"
    else:
        direcao = "NAO_DEFINIDA"

    hexadecimal = "#{:02X}{:02X}{:02X}".format(r, g, b)

    return hexadecimal, direcao






def detectar_velas(imagem):
    altura, largura = imagem.shape[:2]

    # Região do gráfico, evitando a faixa superior da interface.
    x1 = int(largura * 0.09)
    x2 = int(largura * 0.88)
    y1 = int(altura * 0.29)
    y2 = int(altura * 0.815)

    grafico = imagem[y1:y2, x1:x2]

    hsv = cv2.cvtColor(grafico, cv2.COLOR_RGB2HSV)

    mascara = cv2.inRange(
        hsv,
        np.array([0, 35, 50]),
        np.array([179, 255, 255])
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (2, 2)
    )
    mascara = cv2.morphologyEx(
        mascara, cv2.MORPH_OPEN, kernel
    )

    altura_g, largura_g = mascara.shape

    # Localiza grupos de colunas que formam corpos de velas.
    projecao = np.count_nonzero(mascara, axis=0)
    colunas_ativas = projecao >= 12

    bordas = np.diff(
        np.pad(colunas_ativas.astype(np.int8), (1, 1))
    )
    inicios = np.where(bordas == 1)[0]
    finais = np.where(bordas == -1)[0]

    velas = []

    for xa, xb in zip(inicios, finais):
        w = int(xb - xa)

        # Evita pequenos elementos da interface e objetos largos.
        if w < 40 or w > 90:
            continue

        regiao = mascara[:, xa:xb]
        contagem_linhas = np.count_nonzero(regiao, axis=1)

        # O corpo precisa ocupar boa parte da largura.
        limite = max(15, int(w * 0.45))
        linhas_corpo = contagem_linhas >= limite

        indices = np.where(linhas_corpo)[0]

        if len(indices) == 0:
            continue

        # Separa possíveis segmentos verticais.
        divisores = np.where(np.diff(indices) > 1)[0] + 1
        segmentos = np.split(indices, divisores)

        candidatos = [
            (int(s[0]), int(s[-1]) + 1)
            for s in segmentos
            if len(s) >= 35
        ]

        if not candidatos:
            continue

        topo, base = max(
            candidatos,
            key=lambda s: s[1] - s[0]
        )

        altura_corpo = base - topo

        centro = (xa + xb) // 2
        esquerda = max(0, centro - 2)
        direita = min(largura_g, centro + 3)

        # Mede o pavio superior alinhado ao centro.
        superior = 0
        falhas = 0

        for yy in range(topo - 1, -1, -1):
            if mascara[yy, esquerda:direita].any():
                superior += 1
                falhas = 0
            else:
                falhas += 1
                if falhas >= 3:
                    break

        # Mede o pavio inferior alinhado ao centro.
        inferior = 0
        falhas = 0

        for yy in range(base, altura_g):
            if mascara[yy, esquerda:direita].any():
                inferior += 1
                falhas = 0
            else:
                falhas += 1
                if falhas >= 3:
                    break

        recorte = grafico[topo:base, xa:xb]
        mascara_corpo = mascara[topo:base, xa:xb]
        pixels = recorte[mascara_corpo > 0]

        if len(pixels) == 0:
            continue

        cor_media = np.median(pixels, axis=0)
        cor_hex, direcao = classificar_cor(cor_media)

        velas.append({
            "x": int(x1 + xa),
            "y": int(y1 + topo),
            "largura": w,
            "altura": altura_corpo,
            "cor": cor_hex,
            "direcao": direcao,
            "pavio_superior": superior,
            "pavio_inferior": inferior
        })

    velas.sort(key=lambda v: v["x"])
    return velas


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analisar", methods=["POST"])
def analisar():
    arquivo = request.files.get("imagem")

    if not arquivo:
        return jsonify({"erro": "Envie uma imagem."}), 400

    try:
        imagem = Image.open(
            io.BytesIO(arquivo.read())
        ).convert("RGB")

        imagem_array = np.array(imagem)
        altura, largura = imagem_array.shape[:2]

        if largura < 300 or altura < 200:
            return jsonify({
                "erro": "Imagem com resolução insuficiente."
            }), 400

        velas = detectar_velas(imagem_array)

        return jsonify({
            "status": "ANALISE_CONCLUIDA",
            "timeframe": "M5",
            "resolucao": {
                "largura": largura,
                "altura": altura
            },
            "total_velas_detectadas": len(velas),
            "velas": velas,
            "mensagem": (
                "Velas detectadas."
                if velas
                else "Nenhuma vela reconhecida com segurança."
            )
        })

    except Exception as erro:
        return jsonify({
            "erro": "Não foi possível processar a imagem.",
            "detalhe": str(erro)
        }), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
