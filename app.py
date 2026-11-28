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
    # Maior sequência vertical contínua por coluna: a grade e textos
    # finos não unem mais candles vizinhos.
    ativo = mascara > 0
    corrida = np.zeros(largura_g, dtype=np.int32)
    projecao = np.zeros(largura_g, dtype=np.int32)
    for linha in ativo:
        corrida = np.where(linha, corrida + 1, 0)
        projecao = np.maximum(projecao, corrida)
    colunas_ativas = projecao >= 30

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


# --- DEPURACAO VISUAL (rotas auxiliares) ---
PAGINA_DEPURAR = """<!doctype html>
<html lang="pt-br"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Depurar</title></head>
<body style="background:#111;color:#eee;font-family:sans-serif;padding:12px">
<input type="file" id="f" accept="image/png,image/jpeg">
<button onclick="enviar()">DEPURAR</button>
<p id="s">Escolha uma imagem.</p>
<img id="r" style="max-width:100%">
<script>
async function enviar() {
  const a = document.getElementById("f").files[0];
  const s = document.getElementById("s");
  if (!a) { s.textContent = "Escolha uma imagem."; return; }
  const d = new FormData();
  d.append("imagem", a);
  s.textContent = "Processando...";
  const resp = await fetch("/api/depurar", {method: "POST", body: d});
  if (!resp.ok) { s.textContent = "Erro: " + await resp.text(); return; }
  document.getElementById("r").src = URL.createObjectURL(await resp.blob());
  s.textContent = "Velas detectadas: " + resp.headers.get("X-Total-Velas");
}
</script></body></html>"""


@app.route("/depurar")
def pagina_depurar():
    return PAGINA_DEPURAR


@app.route("/api/depurar", methods=["POST"])
def depurar():
    from flask import send_file

    arquivo = request.files.get("imagem")

    if not arquivo:
        return jsonify({"erro": "Envie uma imagem."}), 400

    try:
        imagem = Image.open(io.BytesIO(arquivo.read())).convert("RGB")
        arr = np.array(imagem)
        velas = detectar_velas(arr)

        saida = arr.copy()
        h, w = saida.shape[:2]

        # Região do gráfico usada hoje (percentuais fixos), em azul.
        cv2.rectangle(
            saida,
            (int(w * 0.09), int(h * 0.29)),
            (int(w * 0.88), int(h * 0.815)),
            (0, 120, 255), 2
        )

        cores = {
            "ALTA": (0, 255, 0),
            "BAIXA": (255, 0, 0),
            "NAO_DEFINIDA": (255, 255, 0)
        }

        for v in velas:
            cor = cores.get(v["direcao"], (255, 255, 0))
            x, y = v["x"], v["y"]
            lw, lh = v["largura"], v["altura"]
            cx = x + lw // 2

            cv2.rectangle(saida, (x, y), (x + lw, y + lh), cor, 2)
            cv2.line(saida, (cx, y - v["pavio_superior"]), (cx, y), (255, 255, 255), 2)
            cv2.line(saida, (cx, y + lh), (cx, y + lh + v["pavio_inferior"]), (255, 0, 255), 2)

        buf = io.BytesIO()
        Image.fromarray(saida).save(buf, format="PNG")
        buf.seek(0)

        resposta = send_file(buf, mimetype="image/png")
        resposta.headers["X-Total-Velas"] = str(len(velas))
        return resposta

    except Exception as erro:
        return jsonify({
            "erro": "Não foi possível depurar a imagem.",
            "detalhe": str(erro)
        }), 400



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
