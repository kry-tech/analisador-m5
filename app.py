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

    x1 = int(largura * 0.09)
    x2 = int(largura * 0.88)
    y1 = int(altura * 0.235)
    y2 = int(altura * 0.815)

    grafico = imagem[y1:y2, x1:x2]

    hsv = cv2.cvtColor(grafico, cv2.COLOR_RGB2HSV)

    # Detecta pixels coloridos sem fixar verde ou vermelho.
    mascara = cv2.inRange(
        hsv,
        np.array([0, 35, 65]),
        np.array([179, 255, 255])
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (3, 3)
    )

    mascara = cv2.morphologyEx(
        mascara, cv2.MORPH_CLOSE, kernel
    )

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    velas = []

    for contorno in contornos:
        xa, ya, w, h = cv2.boundingRect(contorno)

        if w < 8 or w > 120 or h < 6 or h > 700:
            continue

        area = cv2.contourArea(contorno)
        preenchimento = area / max(1, w * h)

        if preenchimento < 0.30:
            continue

        # Mede a cor predominante do objeto.
        recorte = grafico[ya:ya+h, xa:xa+w]
        hsv_recorte = hsv[ya:ya+h, xa:xa+w]
        pixels = recorte[mascara[ya:ya+h, xa:xa+w] > 0]

        if len(pixels) == 0:
            continue

        cor_media = np.median(pixels, axis=0)
        cor_hex, direcao = classificar_cor(cor_media)

        # Procura o corpo mais largo dentro do contorno.
        linhas = mascara[ya:ya+h, xa:xa+w]
        contagem = np.count_nonzero(linhas, axis=1)

        limite = max(3, int(w * 0.30))
        linhas_corpo = np.where(contagem >= limite)[0]

        if len(linhas_corpo) == 0:
            continue

        topo_corpo = int(linhas_corpo[0])
        base_corpo = int(linhas_corpo[-1]) + 1

        centro = xa + w // 2
        pavio_superior = topo_corpo
        pavio_inferior = h - base_corpo

        velas.append({
            "x": int(x1 + xa),
            "y": int(y1 + ya),
            "largura": int(w),
            "altura": int(base_corpo - topo_corpo),
            "cor": cor_hex,
            "direcao": direcao,
            "pavio_superior": int(pavio_superior),
            "pavio_inferior": int(pavio_inferior)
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
