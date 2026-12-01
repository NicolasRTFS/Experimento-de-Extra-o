# Extração e avaliação com Qwen 2.5 7B

O programa `extracao_qwen25_7b.py` envia descrições de produtos ao Qwen 2.5 7B,
extrai campos estruturados e compara as respostas com uma regra ouro.

## Arquivos utilizados

Os caminhos padrão são relativos à pasta `llm/`:

| Arquivo | Uso |
|---|---|
| `PopulacaoMP - Extracao.tsv` | Entrada com apenas a coluna `descricao_produto`. |
| `PopulacaoMP - ExtracaoCorrigida.tsv` | Regra ouro com as respostas esperadas. |
| `extracao_qwen25_7b.py` | Programa de extração e avaliação. |
| `results_llm/` | Pasta criada ou reutilizada para armazenar os resultados. |

Os dois TSVs devem possuir as mesmas descrições, na mesma ordem. Antes de
consultar a LLM, o programa verifica o número de linhas e o alinhamento das
descrições.

O arquivo corrigido é usado localmente para:

- selecionar uma amostra estratificada pela categoria;
- ler os critérios presentes nas células `K12:K20`;
- comparar os valores previstos com os valores reais;
- calcular as métricas.

Os valores esperados da regra ouro não são enviados à LLM. Em cada consulta são
enviados somente uma descrição, as definições das categorias, as instruções de
extração e os critérios de `K12:K20`.

## Servidor e modelo

Por padrão, cada consulta é enviada para:

```text
POST https://ollama.ceos.ufsc.br/api/chat
Modelo: qwen2.5:7b
```

O programa solicita uma resposta JSON estruturada e usa `temperature=0` e
`seed=42` nas opções do modelo.

As descrições podem conter chassi, motor e número de série. Por isso, o envio a
um servidor não local exige a opção `--permitir-envio-remoto`.

## Campos extraídos

O JSON retornado pelo modelo contém:

- categoria;
- marca;
- modelo;
- ano;
- estado de uso;
- chassi;
- motor;
- número de série;
- campos obtidos por inferência.

O programa converte a lista de campos inferidos para `Dados_inferidos`, usando a
seguinte ordem:

```text
Marca, Modelo, Ano, Estado de uso, Chassi, Motor, Numero_serie
```

Cada posição recebe `1` quando o campo foi inferido e `0` caso contrário. Os
zeros à esquerda são removidos para reproduzir a representação da regra ouro.

## Seleção dos dados

Por padrão, é selecionada uma amostra estratificada de **80% da base**. Para os
1.472 registros atuais, isso corresponde a 1.178 descrições. A proporção das
oito categorias é preservada aproximadamente.

A seleção é reproduzível: a semente padrão é `42` e o índice original de cada
descrição é registrado no resultado.

`--fracao` e `--amostra` são opções mutuamente exclusivas:

- `--fracao 0.5` seleciona 50% da base;
- `--amostra 80` seleciona exatamente 80 registros;
- `--fracao 1` seleciona toda a base.

## Como executar

Abra o terminal na raiz do projeto:

```bash
cd /home/100000001222400/Documents/Extracao-teste
```

### Execução padrão — 80% da base

```bash
llm/.venv/bin/python llm/extracao_qwen25_7b.py \
  --permitir-envio-remoto
```

### Teste menor — 80 registros

```bash
llm/.venv/bin/python llm/extracao_qwen25_7b.py \
  --amostra 80 \
  --permitir-envio-remoto
```

### Toda a base

```bash
llm/.venv/bin/python llm/extracao_qwen25_7b.py \
  --fracao 1 \
  --permitir-envio-remoto
```

### Servidor Ollama local

```bash
llm/.venv/bin/python llm/extracao_qwen25_7b.py \
  --host http://localhost:11434
```

Um host local não exige `--permitir-envio-remoto`.

## Parâmetros disponíveis

| Parâmetro | Padrão | Finalidade |
|---|---:|---|
| `--entrada` | `llm/PopulacaoMP - Extracao.tsv` | TSV contendo as descrições. |
| `--gabarito` | `llm/PopulacaoMP - ExtracaoCorrigida.tsv` | TSV usado como regra ouro. |
| `--modelo` | `qwen2.5:7b` | Modelo disponível no Ollama. |
| `--host` | `https://ollama.ceos.ufsc.br` | Servidor Ollama. |
| `--saida` | `llm/results_llm` | Pasta dos arquivos gerados. |
| `--fracao` | `0.8` | Fração estratificada selecionada. |
| `--amostra` | — | Quantidade fixa em uma amostra estratificada. |
| `--semente` | `42` | Semente usada na seleção dos registros. |
| `--timeout` | `180` | Limite, em segundos, para cada requisição. |
| `--tentativas` | `3` | Máximo de tentativas por descrição. |
| `--salvar-a-cada` | `10` | Frequência do salvamento parcial. |
| `--verificar-ssl` | desativado | Ativa a validação do certificado TLS. |
| `--permitir-envio-remoto` | desativado | Confirma o envio das descrições a um host remoto. |

Para consultar a ajuda gerada pelo próprio programa:

```bash
llm/.venv/bin/python llm/extracao_qwen25_7b.py --help
```

## Arquivos gerados

Cada execução recebe um número sequencial para o modelo. Os arquivos são
gravados em `llm/results_llm/`:

```text
ExtracaoAvaliacaoN-qwen2_5_7b_resultados.csv
ExtracaoAvaliacaoN-qwen2_5_7b_matriz_categoria.csv
ExtracaoAvaliacaoN-qwen2_5_7b_metricas.json
```

### CSV de resultados

O arquivo `*_resultados.csv` contém uma linha por descrição, incluindo:

- `item` e `indice_original`;
- `descricao_produto`;
- `status`, `erro`, `resposta_bruta` e `tentativas`;
- valores `real_*` e `previsto_*` para cada campo;
- indicadores `correto_*` e `correto_normalizado_*`;
- `linha_totalmente_correta`;
- `tempo_segundos`;
- `tokens_entrada`, `tokens_saida` e `tokens_total`.

`tempo_segundos` representa o tempo total gasto com aquela descrição, incluindo
eventuais novas tentativas. As contagens de tokens são as informadas pelo
servidor Ollama e também acumulam as tentativas realizadas.

O CSV parcial é atualizado a cada dez descrições por padrão. Uma execução
interrompida preserva o que já foi gravado, mas o programa ainda não retoma
automaticamente do último item; uma nova execução recebe outro número.

### JSON de métricas

O arquivo `*_metricas.json` registra:

- servidor, modelo, arquivos de entrada e período da execução;
- quantidade de respostas válidas, inválidas e erros de requisição;
- acurácia exata e normalizada por campo;
- precisão, recall e F1 de presença por campo;
- precisão, recall e F1 de valor exato por campo;
- F1 micro, macro e ponderado da categoria;
- relatório completo por categoria;
- quantidade de linhas integralmente corretas;
- tempo total e médio das consultas;
- tokens de entrada, saída e total da execução.

O **F1 de presença** verifica se o campo deveria ou não estar preenchido. O
**F1 de valor exato** exige que o conteúdo previsto seja idêntico ao gabarito.
Para a categoria, o F1 macro dá o mesmo peso às oito classes, enquanto o F1
ponderado considera a quantidade de exemplos de cada classe.

### Matriz de categorias

O arquivo `*_matriz_categoria.csv` cruza a categoria real com a prevista. Uma
resposta inválida ou falha de requisição aparece como `__ERRO__`, não como a
categoria legítima `-`.

## Status das respostas

Cada consulta recebe um dos seguintes status:

- `ok`: resposta JSON válida e compatível com o formato esperado;
- `resposta_invalida`: o servidor respondeu, mas o JSON ou algum campo não passou pela validação;
- `erro_requisicao`: não foi possível obter uma resposta válida do servidor.

Respostas inválidas e erros são incluídos nas métricas gerais como previsões
ausentes. Consulte sempre as contagens de status ao interpretar acurácia e F1.

