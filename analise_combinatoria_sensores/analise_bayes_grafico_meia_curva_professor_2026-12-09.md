# Probabilidade de acerto do Extra Trees no corte de 70%

**Análise para discussão — 09/12/2026.** Modelo Extra Trees com sensores MQ e ambiente; 55.946 leituras de dez vasos, avaliadas por leave-one-vessel-out (LOSO). Classe 0: grupo inoculado; classe 1: controle.

## Pergunta e cálculo

O objetivo é verificar se o escore atribuído à **classe escolhida** representa a frequência de acertos, sobretudo perto do corte de 70%. Definimos `S = max[P(classe 0), P(classe 1)]` e `A = previsão correta`. Para uma faixa de escores `B`, o teorema de Bayes dá:

`P(A | S em B) = N_acertos × P(S em B | A) / [N_acertos × P(S em B | A) + N_erros × P(S em B | erro)]`.

Nesta base, `N_acertos = 53.938` e `N_erros = 2.008`. Para um corte `S >= t`, `B` é a região acima do corte. Para verificar se uma probabilidade informada perto de 70% está calibrada, `B` deve ser uma **faixa estreita em torno de 70%**, não todas as leituras acima do corte.

Este procedimento é **Bayes aplicado à calibração do escore do Extra Trees**. Não é o classificador Naive Bayes, que seria um novo modelo dos sinais dos sensores.

## Comparação verificável na mesma base

A planilha `tabelinha_gauss.xlsx` recebida contém o ajuste de **gaussianas inteiras** aos acertos e erros. A meia gaussiana abaixo foi ajustada separadamente às **mesmas 55.946 previsões** nos arquivos do projeto. Ambas foram ponderadas pelos 53.938 acertos e 2.008 erros antes de aplicar Bayes.

| Região avaliada | Leituras | Escore médio informado | Acerto por Bayes + gaussiana inteira | Acerto por Bayes + meia gaussiana do projeto | Acerto observado |
|---|---:|---:|---:|---:|---:|
| `70% <= S < 72%` | 1.650 | 71,03% | 97,67% | 97,11% | **94,00%** (1.551/1.650) |
| `70% <= S < 80%` | 7.354 | 74,35% | 99,29% | 98,81% | **98,30%** (7.229/7.354) |
| `S >= 70%` | 45.715 | 89,50% | 99,79% | 99,72% | **99,73%** (45.590/45.715) |
| `S >= 75%` | 40.973 | 91,44% | 99,96% | 99,90% | **99,995%** (40.971/40.973) |

**Leitura dos resultados:** o escore médio de 71,03% na primeira faixa é bem inferior aos 94,00% de acerto observados. Portanto, nesta amostra, o número emitido pelo Extra Trees **não está calibrado como probabilidade de acerto** nessa faixa. As curvas gaussianas aproximam o acerto na região ampla `S >= 70%`, mas ambas superestimam o acerto na faixa estreita `70% <= S < 72%`.

O corte de 70% aceitou 45.715 leituras (81,71% do total) e nelas houve 125 erros (0,273%). Assim, **70% é o corte de aceitação**, enquanto 99,73% é a frequência de acerto observada entre as decisões aceitas. São grandezas diferentes.

**Justificativa do corte:** 70% pode ser apresentado como uma escolha **exploratória e conservadora**: nessa base, manteve 81,71% das leituras e reduziu a taxa de erro entre as aceitas para 0,273%. Ele não foi demonstrado como limiar único ou ótimo. Por exemplo, o corte de 65% aceitou 90,03% das leituras, com 0,977% de erro entre as aceitas; a preferência por 70% depende de quanto vale reduzir erros frente ao aumento de leituras indeterminadas. O cruzamento das curvas e as linhas de cobertura de 90% e 95% não fornecem essa preferência. Para uma afirmação operacional, é necessário explicitar uma meta de erro ou os custos dos erros e das indeterminações e testar o corte definido em vasos novos.

## Figura de meias curvas enviada pelo professor

A **imagem** tem parâmetros diferentes do ajuste de meia gaussiana do projeto. Os valores impressos nas linhas de 90% e 95% permitem uma reconstrução **aproximada** das curvas da figura: pico de acertos em `S=1,00`, altura `4.959`, escala `0,15035`; pico de erros em `S=0,52`, altura `278`, escala `0,10652`. Aplicando Bayes às áreas das curvas em suas **escalas originais de contagem**, obtemos:

| Região | Acerto estimado pelas meias curvas **da imagem** |
|---|---:|
| `70% <= S < 72%` | 93,15% |
| `70% <= S < 80%` | 97,67% |
| `S >= 70%` | 99,62% |

Esses números **não são exatos**: a reconstrução usa rótulos arredondados da imagem. A planilha recebida traz gaussianas inteiras e não contém as fórmulas ou parâmetros das meias curvas da imagem. Antes de usar a proximidade com as frequências observadas como validação daquela figura, é necessário confirmar que ela foi feita com **essas mesmas previsões e as mesmas contagens**. As linhas de 90% e 95% da imagem delimitam área de cada curva; não indicam probabilidade de acerto.

## Probabilidade de uma classe específica

As curvas de acertos e erros estimam `P(classe escolhida correta | S)`, independentemente de qual classe foi escolhida. Para verificar `P(classe 1 | sensores)` diretamente, os resultados precisam ser separados pela probabilidade emitida para a classe 1. Entre 4.386 leituras com `0,70 <= P(classe 1) < 0,80`, a média informada foi **74,68%**, enquanto a classe 1 ocorreu em **97,95%** delas. Isso também indica falta de calibração nessa faixa.

## Limite da inferência

As curvas e as frequências observadas usam as mesmas previsões LOSO. As 55.946 leituras são correlacionadas dentro de somente dez vasos. A comparação é **descritiva** e não comprova calibração em vasos novos. Para um teste independente, o ajuste da curva e a definição do corte precisam ocorrer nos vasos de treino, com avaliação em vasos não usados nessas etapas.

## Arquivos consultados

- `C:/Users/matheus/Downloads/tabelinha_gauss.xlsx` — gaussianas inteiras e contagens dos dados.
- `analise_combinatoria_sensores/loso_55946_ponderado_solo_binario/predicoes_mq_ambiente_et.csv` — probabilidades e classes verdadeiras por leitura.
- `analise_combinatoria_sensores/loso_55946_ponderado_solo_binario/analise_limiares_probabilidade/meias_gaussianas/resumo_meias_gaussianas_todos_modelos.csv` — ajuste de meia gaussiana do projeto, distinto da imagem.
