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

    # Área aproximada do gráfico
    x1 = int(largura * 0.09)
    x2 = int(largura * 0.88)
    y1 = int(altura * 0.235)
    y2 = int(altura * 0.815)

    grafico = imagem[y1:y2, x1:x2]

    maior = grafico.max(axis=2).astype(int)
    menor = grafico.min(axis=2).astype(int)

    # Detecta pixels coloridos sem depender de uma cor fixa
    mascara = (maior - menor >= 45) & (maior >= 90)

    altura_g, largura_g = mascara.shape

    # Varredura vertical em pequenas tiras
    largura_tira = 3
    componentes = []

    for x in range(0, largura_g, largura_tira):
        tira = mascara[:, x:x + largura_tira]

        ativos = tira.sum(axis=1) >= 1

        inicio_y = None

        for y in range(altura_g):
            if ativos[y] and inicio_y is None:
                inicio_y = y

            fim_segmento = (
                inicio_y is not None
                and (not ativos[y] or y == altura_g - 1)
            )

            if fim_segmento:
                fim_y = y if not ativos[y] else y + 1

                if fim_y - inicio_y >= 5:
                    componentes.append({
                        "x1": x,
                        "x2": min(x + largura_tira, largura_g),
                        "y1": inicio_y,
                        "y2": fim_y
                    })

                inicio_y = None

    # Junta segmentos encontrados em tiras vizinhas
    grupos = []

    componentes.sort(key=lambda c: (c["x1"], c["y1"]))

    for item in componentes:
        melhor = None
        maior_sobreposicao = 0

        for grupo in grupos:
            if grupo["x2"] != item["x1"]:
                continue

            sobreposicao = min(grupo["y2"], item["y2"]) - max(
                grupo["y1"], item["y1"]
            )

            if sobreposicao >= -2 and sobreposicao > maior_sobreposicao:
                melhor = grupo
                maior_sobreposicao = sobreposicao

        if melhor is not None:
            melhor["x2"] = item["x2"]
            melhor["y1"] = min(melhor["y1"], item["y1"])
            melhor["y2"] = max(melhor["y2"], item["y2"])
        else:
            grupos.append(item.copy())

    velas = []

    for grupo in grupos:
        gx1, gx2 = grupo["x1"], grupo["x2"]
        gy1, gy2 = grupo["y1"], grupo["y2"]

        largura_corpo = gx2 - gx1

        if largura_corpo < 8 or largura_corpo > 100:
            continue

        # Procura as linhas que formam o corpo mais largo
        parte = mascara[:, gx1:gx2]
        contagem = parte.sum(axis=1)

        limite = max(3, int(largura_corpo * 0.30))
        linhas_corpo = contagem >= limite

        segmentos_corpo = []
        inicio_corpo = None

        for y in range(gy1, gy2):
            if linhas_corpo[y] and inicio_corpo is None:
                inicio_corpo = y

            if inicio_corpo is not None and (
                not linhas_corpo[y] or y == gy2 - 1
            ):
                fim_corpo = y if not linhas_corpo[y] else y + 1

                if fim_corpo - inicio_corpo >= 6:
                    segmentos_corpo.append(
                        (inicio_corpo, fim_corpo)
                    )

                inicio_corpo = None

        if not segmentos_corpo:
            continue

        topo, base = max(
            segmentos_corpo,
            key=lambda s: s[1] - s[0]
        )

        # Cor predominante do corpo
        recorte = grafico[topo:base, gx1:gx2]
        mascara_corpo = mascara[topo:base, gx1:gx2]
        pixels = recorte[mascara_corpo]

        if len(pixels) == 0:
            continue

        cor_media = np.median(pixels, axis=0)
        cor_hex, direcao = classificar_cor(cor_media)

        velas.append({
            "x": int(x1 + gx1),
            "y": int(y1 + topo),
            "largura": int(largura_corpo),
            "altura": int(base - topo),
            "cor": cor_hex,
            "direcao": direcao,
            "pavio_superior": int(topo - gy1),
            "pavio_inferior": int(gy2 - base)
        })

    velas.sort(key=lambda vela: vela["x"])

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
