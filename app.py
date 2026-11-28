from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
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

    maior = grafico.max(axis=2).astype(int)
    menor = grafico.min(axis=2).astype(int)

    mascara = (maior - menor >= 45) & (maior >= 90)

    altura_g, largura_g = mascara.shape

    # Cada sequência horizontal colorida vira um segmento.
    segmentos = []
    anteriores = []

    pais = []
    dados = []

    def criar_segmento(xa, xb, y):
        indice = len(pais)
        pais.append(indice)
        dados.append({
            "x1": xa, "x2": xb,
            "y1": y, "y2": y + 1,
            "area": xb - xa
        })
        return indice

    def raiz(i):
        while pais[i] != i:
            pais[i] = pais[pais[i]]
            i = pais[i]
        return i

    def unir(a, b):
        ra, rb = raiz(a), raiz(b)
        if ra != rb:
            pais[rb] = ra

    # Varredura linha por linha e união dos pixels conectados.
    for y in range(altura_g):
        linha = mascara[y]
        bordas = np.diff(
            np.pad(linha.astype(np.int8), (1, 1))
        )

        inicios = np.where(bordas == 1)[0]
        finais = np.where(bordas == -1)[0]

        atuais = []

        for xa, xb in zip(inicios, finais):
            idx = criar_segmento(int(xa), int(xb), y)
            atuais.append((int(xa), int(xb), idx))

            for pa, pb, pi in anteriores:
                if pb < xa - 1:
                    continue
                if pa > xb:
                    break
                unir(idx, pi)

        anteriores = atuais

    # Reúne os segmentos que pertencem ao mesmo objeto.
    componentes = {}

    for i, d in enumerate(dados):
        r = raiz(i)

        if r not in componentes:
            componentes[r] = {
                "x1": d["x1"], "x2": d["x2"],
                "y1": d["y1"], "y2": d["y2"],
                "area": 0
            }

        c = componentes[r]
        c["x1"] = min(c["x1"], d["x1"])
        c["x2"] = max(c["x2"], d["x2"])
        c["y1"] = min(c["y1"], d["y1"])
        c["y2"] = max(c["y2"], d["y2"])
        c["area"] += d["area"]

    velas = []

    for c in componentes.values():
        xa, xb = c["x1"], c["x2"]
        ya, yb = c["y1"], c["y2"]

        w = xb - xa
        h = yb - ya

        if w < 8 or w > 120 or h < 6 or h > 700:
            continue

        preenchimento = c["area"] / (w * h)

        # Corpo precisa ter preenchimento consistente.
        if preenchimento < 0.48:
            continue

        recorte = grafico[ya:yb, xa:xb]
        pixels = recorte[mascara[ya:yb, xa:xb]]

        if len(pixels) == 0:
            continue

        cor_media = np.median(pixels, axis=0)
        cor_hex, direcao = classificar_cor(cor_media)

        # Procura pavios próximos ao centro do corpo.
        centro = (xa + xb) // 2
        margem = max(2, w // 5)
        esquerda = max(0, centro - margem)
        direita = min(largura_g, centro + margem + 1)

        superior = 0
        inferior = 0

        for yy in range(ya - 1, -1, -1):
            if mascara[yy, esquerda:direita].any():
                superior += 1
            elif superior:
                break

        for yy in range(yb, altura_g):
            if mascara[yy, esquerda:direita].any():
                inferior += 1
            elif inferior:
                break

        velas.append({
            "x": int(x1 + xa),
            "y": int(y1 + ya),
            "largura": int(w),
            "altura": int(h),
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
