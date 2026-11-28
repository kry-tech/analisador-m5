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

    # Região aproximada do gráfico, ignorando a interface
    x1 = int(largura * 0.09)
    x2 = int(largura * 0.88)
    y1 = int(altura * 0.235)
    y2 = int(altura * 0.815)

    grafico = imagem[y1:y2, x1:x2]

    # Procura pixels coloridos, sem exigir uma cor específica
    maior = grafico.max(axis=2).astype(int)
    menor = grafico.min(axis=2).astype(int)

    mascara = (maior - menor >= 55) & (maior >= 90)

    # Agrupa colunas coloridas próximas
    quantidade_colunas = mascara.sum(axis=0)
    colunas_ativas = quantidade_colunas >= 2

    grupos = []
    inicio = None

    for x, ativo in enumerate(colunas_ativas):
        if ativo and inicio is None:
            inicio = x
        elif not ativo and inicio is not None:
            grupos.append((inicio, x))
            inicio = None

    if inicio is not None:
        grupos.append((inicio, len(colunas_ativas)))

    velas = []

    for inicio_x, fim_x in grupos:
        largura_corpo = fim_x - inicio_x

        if largura_corpo < 4 or largura_corpo > 50:
            continue

        parte = mascara[:, inicio_x:fim_x]
        contagem_linhas = parte.sum(axis=1)

        limite = max(3, int(largura_corpo * 0.45))
        linhas_ativas = contagem_linhas >= limite

        segmentos = []
        inicio_y = None

        for y, ativo in enumerate(linhas_ativas):
            if ativo and inicio_y is None:
                inicio_y = y
            elif not ativo and inicio_y is not None:
                segmentos.append((inicio_y, y))
                inicio_y = None

        if inicio_y is not None:
            segmentos.append((inicio_y, len(linhas_ativas)))

        candidatos = []

        for topo, base in segmentos:
            altura_corpo = base - topo

            if altura_corpo < 3:
                continue

            preenchimento = (
                contagem_linhas[topo:base].mean() / largura_corpo
            )

            if preenchimento < 0.45:
                continue

            candidatos.append(
                (preenchimento * largura_corpo * altura_corpo, topo, base)
            )

        if not candidatos:
            continue

        # Seleciona a região mais parecida com um corpo de vela
        _, topo, base = max(candidatos)

        recorte_cor = grafico[
            topo:base,
            inicio_x:fim_x
        ]

        recorte_mascara = parte[topo:base]

        pixels = recorte_cor[recorte_mascara]

        if len(pixels) == 0:
            continue

        cor_media = np.median(pixels, axis=0)
        cor_hex, direcao = classificar_cor(cor_media)

        velas.append({
            "x": int(x1 + inicio_x),
            "y": int(y1 + topo),
            "largura": int(largura_corpo),
            "altura": int(base - topo),
            "cor": cor_hex,
            "direcao": direcao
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
