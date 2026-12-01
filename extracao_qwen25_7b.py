"""Extrai dados de máquinas pesadas com Qwen 2.5 7B e avalia contra o gabarito.

O arquivo ``PopulacaoMP - Extracao.tsv`` contém somente as descrições. O arquivo
``PopulacaoMP - ExtracaoCorrigida.tsv`` é usado exclusivamente como regra ouro e
como origem dos critérios armazenados nas células K12:K20.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests
import urllib3
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
ENTRADA_PADRAO = BASE_DIR / "PopulacaoMP - Extracao.tsv"
GABARITO_PADRAO = BASE_DIR / "PopulacaoMP - ExtracaoCorrigida.tsv"
SAIDA_PADRAO = BASE_DIR / "results_llm"

CATEGORIAS = [
    "Retroescavadeira",
    "Trator Agricola",
    "Escavadeira",
    "Pa Carregadeira",
    "Rolo Compactador",
    "Motoniveladoras e Patrols",
    "Trator de Esteira",
    "-",
]

DEFINICOES_CATEGORIAS = {
    "Retroescavadeira": "Pá carregadeira frontal e braço escavador traseiro.",
    "Trator Agricola": "Trator destinado principalmente a atividades agrícolas.",
    "Escavadeira": "Máquina de escavação com lança, braço e caçamba.",
    "Pa Carregadeira": "Máquina com pá ou caçamba frontal para movimentar materiais.",
    "Rolo Compactador": "Máquina de compactação de solo, asfalto ou materiais.",
    "Motoniveladoras e Patrols": "Máquina de nivelamento e conformação de terrenos ou vias.",
    "Trator de Esteira": "Trator cujo sistema de locomoção utiliza esteiras.",
    "-": "Não é máquina pesada das categorias anteriores, é peça/acessório/serviço ou é insuficiente.",
}

CAMPOS_EXTRAIDOS = [
    "Categoria",
    "Marca",
    "Modelo",
    "Ano",
    "Estado de uso",
    "Chassi",
    "Motor",
    "Numero_serie",
    "Dados_inferidos",
]

# Ordem da máscara registrada em Dados_inferidos no gabarito.
CAMPOS_INFERIVEIS = [
    "Marca",
    "Modelo",
    "Ano",
    "Estado de uso",
    "Chassi",
    "Motor",
    "Numero_serie",
]

CHAVES_JSON = {
    "Categoria": "categoria",
    "Marca": "marca",
    "Modelo": "modelo",
    "Ano": "ano",
    "Estado de uso": "estado_de_uso",
    "Chassi": "chassi",
    "Motor": "motor",
    "Numero_serie": "numero_serie",
}

SCHEMA_RESPOSTA = {
    "type": "object",
    "properties": {
        "categoria": {"type": "string", "enum": CATEGORIAS},
        "marca": {"type": "string"},
        "modelo": {"type": "string"},
        "ano": {"type": "string"},
        "estado_de_uso": {"type": "string", "enum": ["", "Novo", "Usado"]},
        "chassi": {"type": "string"},
        "motor": {"type": "string"},
        "numero_serie": {"type": "string"},
        "campos_inferidos": {
            "type": "array",
            "items": {"type": "string", "enum": CAMPOS_INFERIVEIS},
            "uniqueItems": True,
        },
    },
    "required": [
        "categoria",
        "marca",
        "modelo",
        "ano",
        "estado_de_uso",
        "chassi",
        "motor",
        "numero_serie",
        "campos_inferidos",
    ],
    "additionalProperties": False,
}


def ler_tsv(caminho: Path) -> pd.DataFrame:
    return pd.read_csv(
        caminho,
        sep="\t",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )


def carregar_criterios(gabarito: pd.DataFrame) -> list[str]:
    """Lê K12:K20 (linhas Excel, incluindo o cabeçalho na contagem)."""
    if "Classe" not in gabarito.columns or len(gabarito) < 19:
        raise ValueError("não foi possível ler as células K12:K20 do gabarito")
    criterios = [valor.strip() for valor in gabarito.iloc[10:19]["Classe"] if valor.strip()]
    if len(criterios) != 9:
        raise ValueError(
            f"esperados 9 textos em K12:K20, mas foram encontrados {len(criterios)}"
        )
    return criterios


def carregar_dados(
    entrada_path: Path,
    gabarito_path: Path,
    amostra: int | None,
    fracao: float | None,
    semente: int,
) -> tuple[pd.DataFrame, list[str], int]:
    entrada = ler_tsv(entrada_path)
    gabarito = ler_tsv(gabarito_path)

    if entrada.columns.tolist() != ["descricao_produto"]:
        raise ValueError(
            "a entrada deve possuir somente a coluna descricao_produto; "
            f"colunas encontradas: {entrada.columns.tolist()}"
        )
    faltantes = [
        coluna
        for coluna in ["descricao_produto", *CAMPOS_EXTRAIDOS]
        if coluna not in gabarito.columns
    ]
    if faltantes:
        raise ValueError(f"colunas ausentes no gabarito: {faltantes}")
    if len(entrada) != len(gabarito):
        raise ValueError(
            f"entrada e gabarito têm tamanhos diferentes: {len(entrada)} e {len(gabarito)}"
        )

    descricoes_entrada = entrada["descricao_produto"].str.strip()
    descricoes_gabarito = gabarito["descricao_produto"].str.strip()
    divergentes = descricoes_entrada.ne(descricoes_gabarito)
    if divergentes.any():
        primeiros = divergentes[divergentes].index[:5].tolist()
        raise ValueError(
            "as descrições da entrada e do gabarito não estão alinhadas; "
            f"primeiros índices divergentes: {primeiros}"
        )

    categorias_desconhecidas = sorted(set(gabarito["Categoria"]) - set(CATEGORIAS))
    if categorias_desconhecidas:
        raise ValueError(f"categorias desconhecidas no gabarito: {categorias_desconhecidas}")

    dados = gabarito[["descricao_produto", *CAMPOS_EXTRAIDOS]].copy()
    dados.insert(0, "indice_original", dados.index)
    if amostra is None and (fracao is None or not 0 < fracao <= 1):
        raise ValueError("--fracao deve ser maior que zero e menor ou igual a 1")
    quantidade = (
        amostra if amostra is not None else round(len(dados) * float(fracao))
    )
    if quantidade < len(CATEGORIAS):
        opcao = "--amostra" if amostra is not None else "--fracao"
        raise ValueError(
            f"{opcao} deve selecionar ao menos {len(CATEGORIAS)} registros"
        )
    if quantidade < len(dados):
        _, dados = train_test_split(
            dados,
            test_size=quantidade,
            random_state=semente,
            stratify=dados["Categoria"],
        )
    return dados.reset_index(drop=True), carregar_criterios(gabarito), len(gabarito)


def montar_prompt(descricao: str, criterios: list[str]) -> str:
    categorias = "\n".join(
        f"- {nome}: {DEFINICOES_CATEGORIAS[nome]}" for nome in CATEGORIAS
    )
    criterios_texto = "\n".join(criterios)
    campos_inferiveis = ", ".join(CAMPOS_INFERIVEIS)
    return f"""Extraia dados da descrição de um produto de nota fiscal.

CATEGORIAS POSSÍVEIS:
{categorias}

CRITÉRIOS DO GABARITO (células K12:K20):
{criterios_texto}

INSTRUÇÕES DE PREENCHIMENTO:
1. Retorne um objeto JSON obedecendo exatamente ao schema solicitado.
2. Use string vazia quando um campo não estiver presente e não puder ser inferido.
3. Marca deve usar o nome comercial em letras maiúsculas quando identificável.
4. Ano deve conter quatro dígitos. Estado de uso deve ser "Novo", "Usado" ou vazio.
5. Chassi, motor e número de série devem preservar letras e números, sem rótulos.
6. Em campos_inferidos, liste apenas campos não explícitos na descrição e obtidos
   por inferência. Um campo cujo valor aparece literalmente na descrição NÃO é
   inferido. Valores apenas normalizados (maiúsculas, pontuação ou grafia) também
   NÃO são inferências.
7. Os únicos nomes permitidos em campos_inferidos são: {campos_inferiveis}.
8. Não use o gabarito nem invente valores; considere somente a descrição e os critérios.

EXEMPLOS PARA campos_inferidos:
- "RETROESCAVADEIRA NOVA MARCA JCB MODELO 3CX ANO 2024": marca, modelo, ano e
  estado aparecem no texto; portanto campos_inferidos deve ser [].
- "TRATOR MODELO TT4.75": se a marca NEW HOLLAND for obtida pelo conhecimento do
  modelo, campos_inferidos deve ser ["Marca"].
- Se o ano e o número de série forem decodificados do chassi sem aparecerem
  separadamente no texto, inclua ["Ano", "Numero_serie"].

DESCRIÇÃO:
{descricao}
"""


def mascara_inferidos(campos: list[str]) -> str:
    bits = "".join("1" if campo in campos else "0" for campo in CAMPOS_INFERIVEIS)
    return bits.lstrip("0") or "0"


def analisar_resposta(texto: str) -> dict[str, Any]:
    resposta = texto.strip()
    resposta = re.sub(r"^```(?:json)?\s*|\s*```$", "", resposta, flags=re.IGNORECASE)
    objeto = json.loads(resposta)
    if not isinstance(objeto, dict):
        raise ValueError("a resposta JSON não é um objeto")
    if set(objeto) != set(SCHEMA_RESPOSTA["required"]):
        raise ValueError(f"chaves JSON inesperadas: {sorted(objeto)}")
    if objeto["categoria"] not in CATEGORIAS:
        raise ValueError(f"categoria inválida: {objeto['categoria']!r}")
    if objeto["estado_de_uso"] not in {"", "Novo", "Usado"}:
        raise ValueError(f"estado de uso inválido: {objeto['estado_de_uso']!r}")
    for chave in [
        "categoria",
        "marca",
        "modelo",
        "ano",
        "estado_de_uso",
        "chassi",
        "motor",
        "numero_serie",
    ]:
        if not isinstance(objeto[chave], str):
            raise ValueError(f"{chave} não é uma string")
        objeto[chave] = objeto[chave].strip()
    inferidos = objeto["campos_inferidos"]
    if not isinstance(inferidos, list) or any(
        not isinstance(campo, str) or campo not in CAMPOS_INFERIVEIS
        for campo in inferidos
    ):
        raise ValueError("campos_inferidos inválido")
    if len(inferidos) != len(set(inferidos)):
        raise ValueError("campos_inferidos possui valores repetidos")
    inferidos_sem_valor = [
        campo for campo in inferidos if not objeto[CHAVES_JSON[campo]]
    ]
    if inferidos_sem_valor:
        raise ValueError(
            f"campos marcados como inferidos, mas sem valor: {inferidos_sem_valor}"
        )
    objeto["campos_inferidos"] = [
        campo for campo in CAMPOS_INFERIVEIS if campo in inferidos
    ]
    return objeto


def extrair(
    descricao: str,
    criterios: list[str],
    modelo: str,
    host: str,
    verificar_ssl: bool,
    timeout: float,
    tentativas: int,
) -> dict[str, Any]:
    inicio = time.perf_counter()
    ultimo_erro = None
    resposta_bruta = None
    houve_resposta = False
    tokens_entrada = tokens_saida = 0

    for tentativa in range(1, tentativas + 1):
        try:
            requisicao = requests.post(
                f"{host.rstrip('/')}/api/chat",
                json={
                    "model": modelo,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Você extrai dados estruturados de notas fiscais. "
                                "Responda somente com JSON válido."
                            ),
                        },
                        {
                            "role": "user",
                            "content": montar_prompt(descricao, criterios),
                        },
                    ],
                    "format": SCHEMA_RESPOSTA,
                    "stream": False,
                    "options": {"temperature": 0, "seed": 42},
                },
                timeout=timeout,
                verify=verificar_ssl,
            )
            requisicao.raise_for_status()
            dados = requisicao.json()
            houve_resposta = True
            resposta_bruta = str(dados["message"]["content"])
            tokens_entrada += int(dados.get("prompt_eval_count", 0) or 0)
            tokens_saida += int(dados.get("eval_count", 0) or 0)
            extraidos = analisar_resposta(resposta_bruta)
            return {
                "extraidos": extraidos,
                "resposta_bruta": resposta_bruta,
                "status": "ok",
                "erro": None,
                "tentativas": tentativa,
                "tempo_segundos": time.perf_counter() - inicio,
                "tokens_entrada": tokens_entrada,
                "tokens_saida": tokens_saida,
                "tokens_total": tokens_entrada + tokens_saida,
            }
        except (requests.RequestException, ValueError, KeyError, TypeError, json.JSONDecodeError) as erro:
            ultimo_erro = f"{type(erro).__name__}: {erro}"
            if tentativa < tentativas:
                time.sleep(min(2 ** (tentativa - 1), 5))

    return {
        "extraidos": None,
        "resposta_bruta": resposta_bruta,
        "status": "resposta_invalida" if houve_resposta else "erro_requisicao",
        "erro": ultimo_erro,
        "tentativas": tentativas,
        "tempo_segundos": time.perf_counter() - inicio,
        "tokens_entrada": tokens_entrada,
        "tokens_saida": tokens_saida,
        "tokens_total": tokens_entrada + tokens_saida,
    }


def normalizar_comparacao(valor: Any) -> str:
    texto = unicodedata.normalize("NFKC", str(valor or ""))
    return " ".join(texto.strip().casefold().split())


def host_local(host: str) -> bool:
    hostname = (urlparse(host).hostname or "").lower()
    return hostname in {"localhost", "127.0.0.1", "::1"}


def proximo_prefixo(pasta: Path, modelo: str) -> tuple[int, str]:
    id_modelo = re.sub(r"[^a-zA-Z0-9_-]+", "_", modelo).strip("_")
    padrao = re.compile(
        rf"ExtracaoAvaliacao(\d+)-{re.escape(id_modelo)}_metricas\.json$"
    )
    numeros = [
        int(resultado.group(1))
        for arquivo in pasta.glob(f"ExtracaoAvaliacao*-{id_modelo}_metricas.json")
        if (resultado := padrao.fullmatch(arquivo.name))
    ]
    numero = max(numeros, default=0) + 1
    return numero, f"ExtracaoAvaliacao{numero}-{id_modelo}"


def montar_linha_resultado(
    item: int, linha: pd.Series, resposta: dict[str, Any]
) -> dict[str, Any]:
    extraidos = resposta.pop("extraidos")
    resultado: dict[str, Any] = {
        "item": item,
        "indice_original": int(linha["indice_original"]),
        "descricao_produto": linha["descricao_produto"],
        **resposta,
    }
    for campo in CAMPOS_EXTRAIDOS:
        resultado[f"real_{campo}"] = linha[campo]
        if campo == "Dados_inferidos":
            previsto = mascara_inferidos(extraidos["campos_inferidos"]) if extraidos else ""
        else:
            previsto = extraidos[CHAVES_JSON[campo]] if extraidos else ""
        resultado[f"previsto_{campo}"] = previsto
        resultado[f"correto_{campo}"] = previsto == linha[campo]
        resultado[f"correto_normalizado_{campo}"] = (
            normalizar_comparacao(previsto) == normalizar_comparacao(linha[campo])
        )
    resultado["campos_inferidos_previstos"] = (
        "|".join(extraidos["campos_inferidos"]) if extraidos else ""
    )
    resultado["linha_totalmente_correta"] = all(
        resultado[f"correto_{campo}"] for campo in CAMPOS_EXTRAIDOS
    )
    return resultado


def salvar_resultados(resultados: list[dict[str, Any]], caminho: Path) -> None:
    pd.DataFrame(resultados).to_csv(caminho, index=False, encoding="utf-8-sig")


def divisao_segura(numerador: int, denominador: int) -> float:
    return numerador / denominador if denominador else 0.0


def media_harmonica(precisao: float, recall: float) -> float:
    return (
        2 * precisao * recall / (precisao + recall)
        if precisao + recall
        else 0.0
    )


def calcular_metricas(
    resultados: pd.DataFrame,
    criterios: list[str],
    args: argparse.Namespace,
    entrada: Path,
    gabarito: Path,
    numero: int,
    inicio: datetime,
    duracao: float,
    arquivos: list[Path],
) -> dict[str, Any]:
    metricas_campos: dict[str, Any] = {}
    for campo in CAMPOS_EXTRAIDOS:
        real = resultados[f"real_{campo}"].fillna("").astype(str)
        previsto = resultados[f"previsto_{campo}"].fillna("").astype(str)
        real_preenchido = real.ne("")
        previsto_preenchido = previsto.ne("")
        valor_correto = real.eq(previsto)

        vp_presenca = int((real_preenchido & previsto_preenchido).sum())
        fp_presenca = int((~real_preenchido & previsto_preenchido).sum())
        fn_presenca = int((real_preenchido & ~previsto_preenchido).sum())
        precisao_presenca = divisao_segura(
            vp_presenca, vp_presenca + fp_presenca
        )
        recall_presenca = divisao_segura(vp_presenca, vp_presenca + fn_presenca)

        vp_exato = int((real_preenchido & valor_correto).sum())
        fp_exato = int((previsto_preenchido & ~valor_correto).sum())
        fn_exato = int((real_preenchido & ~valor_correto).sum())
        precisao_valor_exato = divisao_segura(vp_exato, vp_exato + fp_exato)
        recall_valor_exato = divisao_segura(vp_exato, vp_exato + fn_exato)
        f1_valor_exato = media_harmonica(
            precisao_valor_exato, recall_valor_exato
        )
        metricas_campos[campo] = {
            "acuracia_exata": float(resultados[f"correto_{campo}"].mean()),
            "acuracia_normalizada": float(
                resultados[f"correto_normalizado_{campo}"].mean()
            ),
            "acertos_exatos": int(resultados[f"correto_{campo}"].sum()),
            "referencias_preenchidas": int(real_preenchido.sum()),
            "previsoes_preenchidas": int(previsto_preenchido.sum()),
            "precisao_presenca": precisao_presenca,
            "recall_presenca": recall_presenca,
            "f1_presenca": media_harmonica(precisao_presenca, recall_presenca),
            "precisao_valor_exato": precisao_valor_exato,
            "recall_valor_exato": recall_valor_exato,
            "f1_valor_exato": f1_valor_exato,
        }

    real_categoria = resultados["real_Categoria"]
    prevista_categoria = resultados["previsto_Categoria"].replace("", "__ERRO__")
    labels = CATEGORIAS + (["__ERRO__"] if prevista_categoria.eq("__ERRO__").any() else [])
    validas = resultados["status"].eq("ok")
    return {
        "data_hora_inicio": inicio.astimezone().isoformat(timespec="seconds"),
        "data_hora_fim": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duracao_execucao_segundos": round(duracao, 3),
        "numero_execucao": numero,
        "modelo": args.modelo,
        "ollama_host": args.host,
        "arquivo_entrada": str(entrada),
        "arquivo_gabarito": str(gabarito),
        "fracao_solicitada": args.fracao,
        "amostra_solicitada": args.amostra,
        "semente_amostragem": args.semente,
        "celulas_criterios": "K12:K20",
        "criterios_utilizados": criterios,
        "registros_avaliados": int(len(resultados)),
        "respostas_validas": int(validas.sum()),
        "respostas_invalidas": int(resultados["status"].eq("resposta_invalida").sum()),
        "erros_requisicao": int(resultados["status"].eq("erro_requisicao").sum()),
        "linhas_totalmente_corretas": int(resultados["linha_totalmente_correta"].sum()),
        "acuracia_linha_completa": float(resultados["linha_totalmente_correta"].mean()),
        "metricas_por_campo": metricas_campos,
        "f1_categoria_micro": float(
            f1_score(real_categoria, prevista_categoria, average="micro", zero_division=0)
        ),
        "f1_categoria_macro": float(
            f1_score(real_categoria, prevista_categoria, average="macro", zero_division=0)
        ),
        "f1_categoria_ponderado": float(
            f1_score(real_categoria, prevista_categoria, average="weighted", zero_division=0)
        ),
        "relatorio_categoria": classification_report(
            real_categoria,
            prevista_categoria,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "tempo_total_requisicoes_segundos": float(resultados["tempo_segundos"].sum()),
        "tempo_medio_por_item_segundos": float(resultados["tempo_segundos"].mean()),
        "tokens_entrada": int(resultados["tokens_entrada"].sum()),
        "tokens_saida": int(resultados["tokens_saida"].sum()),
        "tokens_total": int(resultados["tokens_total"].sum()),
        "arquivos_gerados": [str(arquivo) for arquivo in arquivos],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extração com Qwen 2.5 7B e avaliação contra TSV corrigido"
    )
    parser.add_argument("--entrada", type=Path, default=ENTRADA_PADRAO)
    parser.add_argument("--gabarito", type=Path, default=GABARITO_PADRAO)
    parser.add_argument("--modelo", default="qwen2.5:7b")
    parser.add_argument("--host", default="https://ollama.ceos.ufsc.br")
    parser.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    selecao = parser.add_mutually_exclusive_group()
    selecao.add_argument(
        "--fracao",
        type=float,
        help="Fração estratificada dos dados; o padrão é 0.8 (80%%)",
    )
    selecao.add_argument(
        "--amostra",
        type=int,
        help="Quantidade fixa de registros em uma amostra estratificada",
    )
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--tentativas", type=int, default=3)
    parser.add_argument("--salvar-a-cada", type=int, default=10)
    parser.add_argument("--verificar-ssl", action="store_true")
    parser.add_argument(
        "--permitir-envio-remoto",
        action="store_true",
        help="Confirma o envio das descrições, que podem conter identificadores, ao host remoto",
    )
    args = parser.parse_args()
    if args.fracao is None and args.amostra is None:
        args.fracao = 0.8

    if args.timeout <= 0 or args.tentativas <= 0 or args.salvar_a_cada <= 0:
        parser.error("timeout, tentativas e salvar-a-cada devem ser maiores que zero")
    if not host_local(args.host) and not args.permitir_envio_remoto:
        parser.error(
            "o TSV contém chassi, motor e números de série; revise o destino e "
            "use --permitir-envio-remoto para confirmar a transmissão"
        )
    if not args.verificar_ssl:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    entrada = args.entrada.expanduser().resolve()
    gabarito = args.gabarito.expanduser().resolve()
    for nome, caminho in [("entrada", entrada), ("gabarito", gabarito)]:
        if not caminho.is_file():
            parser.error(f"arquivo de {nome} não encontrado: {caminho}")
    try:
        dados, criterios, total_base = carregar_dados(
            entrada, gabarito, args.amostra, args.fracao, args.semente
        )
    except ValueError as erro:
        parser.error(str(erro))

    args.saida.mkdir(parents=True, exist_ok=True)
    numero, prefixo = proximo_prefixo(args.saida, args.modelo)
    arquivo_resultados = args.saida / f"{prefixo}_resultados.csv"
    arquivo_matriz = args.saida / f"{prefixo}_matriz_categoria.csv"
    arquivo_metricas = args.saida / f"{prefixo}_metricas.json"

    print(
        f"Modelo: {args.modelo} | Registros selecionados: {len(dados)} "
        f"({len(dados) / total_base:.2%} da base)"
    )
    print(f"Entrada: {entrada}\nGabarito: {gabarito}")
    print("Critérios incorporados ao prompt:")
    for criterio in criterios:
        print(f"  {criterio}")

    inicio_data = datetime.now().astimezone()
    inicio = time.perf_counter()
    resultados: list[dict[str, Any]] = []
    for item, linha in tqdm(
        dados.iterrows(), total=len(dados), desc=f"Extraindo com {args.modelo}"
    ):
        resposta = extrair(
            linha["descricao_produto"],
            criterios,
            args.modelo,
            args.host,
            args.verificar_ssl,
            args.timeout,
            args.tentativas,
        )
        resultados.append(montar_linha_resultado(item, linha, resposta))
        if len(resultados) % args.salvar_a_cada == 0:
            salvar_resultados(resultados, arquivo_resultados)

    salvar_resultados(resultados, arquivo_resultados)
    df_resultados = pd.DataFrame(resultados)
    categoria_prevista = df_resultados["previsto_Categoria"].replace("", "__ERRO__")
    labels = CATEGORIAS + (["__ERRO__"] if categoria_prevista.eq("__ERRO__").any() else [])
    matriz = confusion_matrix(
        df_resultados["real_Categoria"], categoria_prevista, labels=labels
    )
    pd.DataFrame(matriz, index=labels, columns=labels).rename_axis(
        "categoria_real", axis="index"
    ).rename_axis("categoria_prevista", axis="columns").to_csv(
        arquivo_matriz, encoding="utf-8-sig"
    )

    arquivos = [arquivo_resultados, arquivo_matriz, arquivo_metricas]
    metricas = calcular_metricas(
        df_resultados,
        criterios,
        args,
        entrada,
        gabarito,
        numero,
        inicio_data,
        time.perf_counter() - inicio,
        arquivos,
    )
    arquivo_metricas.write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== RESULTADO ===")
    print(
        f"Respostas válidas: {metricas['respostas_validas']}/{len(df_resultados)} | "
        f"Linhas integralmente corretas: {metricas['linhas_totalmente_corretas']}"
    )
    for campo, valores in metricas["metricas_por_campo"].items():
        print(
            f"{campo}: acurácia exata={valores['acuracia_exata']:.4f} | "
            f"F1 valor exato={valores['f1_valor_exato']:.4f}"
        )
    print(
        f"Categoria: F1 macro={metricas['f1_categoria_macro']:.4f} | "
        f"F1 ponderado={metricas['f1_categoria_ponderado']:.4f}"
    )
    print(f"Arquivos salvos em: {args.saida.resolve()}")


if __name__ == "__main__":
    main()
