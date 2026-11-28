from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import io

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analisar", methods=["POST"])
def analisar():

    arquivo = request.files.get("imagem")

    if not arquivo:
        return jsonify({"erro": "Envie uma imagem."}), 400

    try:
        imagem = Image.open(io.BytesIO(arquivo.read())).convert("RGB")
        imagem_array = np.array(imagem)

        altura, largura = imagem_array.shape[:2]

        if largura < 300 or altura < 200:
            return jsonify({
                "erro": "Imagem com resolução insuficiente."
            }), 400

        return jsonify({
            "status": "IMAGEM_RECEBIDA",
            "timeframe": "M5",
            "resolucao": {
                "largura": largura,
                "altura": altura
            },
            "analise": {
                "rsi": None,
                "bollinger": None,
                "tendencia": None,
                "momentum": None,
                "acao": "INDETERMINADA"
            },
            "mensagem": "Imagem recebida. Reconhecimento de candles ainda será implementado."
        })

    except Exception:
        return jsonify({"erro": "Não foi possível processar a imagem."}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
