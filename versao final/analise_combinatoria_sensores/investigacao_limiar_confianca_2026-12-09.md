# Investigação do limiar de confiança das classificações

**Base analisada:** planilha `C:/Users/matheus/Downloads/tabelinha_gauss.xlsx` e as 55.946 previsões individuais LOSO por vaso de `loso_55946_ponderado_solo_binario/predicoes_mq_ambiente_et.csv`. Modelo principal: Extra Trees com sensores MQ e variáveis ambientais. Há dez vasos e 31 coletas; classe 0 = inoculado, classe 1 = controle.

## Regra e resultado principal

Para cada leitura, a confiança é `S = max[P(classe 0), P(classe 1)]`. A regra aceita a classificação quando `S >= t` e a marca como **indeterminada** quando `S < t`. A acurácia entre as aceitas é `acertos aceitos / (acertos aceitos + erros aceitos)`. A cobertura é `leituras aceitas / 55.946`.

| Limiar | Aceitas | Indeterminadas | Acurácia entre aceitas | Erros ainda aceitos | Erros rejeitados | Acertos rejeitados |
|---:|---:|---:|---:|---:|---:|---:|
| 50% | 55.946 | 0 | 96,411% | 2.008 | 0 | 0 |
| 65% | 50.369 | 5.577 | 99,023% | 492 | 1.516 | 4.061 |
| 69% | 46.240 | 9.706 | 99,609% | 181 | 1.827 | 7.879 |
| **70%** | **45.715** | **10.231** | **99,727%** | **125** | **1.883** | **8.348** |
| 72% | 44.065 | 11.881 | 99,941% | 26 | 1.982 | 9.899 |
| 75% | 40.973 | 14.973 | 99,995% | 2 | 2.006 | 12.967 |
| 80% | 38.361 | 17.585 | 100,000% | 0 | 2.008 | 15.577 |

No corte de **70%**, a cobertura é **81,71%** e a taxa de erro entre as leituras aceitas é **0,273%**. A regra rejeita **93,77% dos erros originais**, mas também **15,48% dos acertos originais**. Entre as 10.231 leituras rejeitadas, **1.883 (18,40%)** teriam sido classificadas incorretamente e **8.348 (81,60%)** corretamente. Portanto, indeterminação significa que o modelo se absteve de decidir, e não que aquela leitura era de fato um erro.

O efeito incremental também importa: aumentar o corte de **65% para 70%** rejeita mais **4.654** leituras, das quais **367 erros e 4.287 acertos**. Aumentar de **70% para 72%** rejeita mais **1.650**, das quais **99 erros e 1.551 acertos**. Aumentar de **70% para 75%** rejeita mais **4.742**, das quais **123 erros e 4.619 acertos**.

## Qual limiar os dados sugerem?

O cruzamento das gaussianas com pesos iguais em **69,7%**, exibido na planilha, descreve densidades condicionais de acertos e erros sem considerar que há **53.938 acertos e 2.008 erros**. Ao incluir essa incidência, o cruzamento da aproximação fica em **55,6%**. Nenhum desses cruzamentos estabelece sozinho um custo aceitável para erros e indeterminações. A comparação operacional deve usar a curva empírica de cobertura e erro, não a interseção visual das gaussianas.

Se o critério exploratório fosse **erro observado de até 1% entre as aceitas**, o menor limiar testado em passos de um ponto percentual seria **65%**, com **90,03%** de cobertura. Para **até 0,5%**, seria **69%**, com **82,65%** de cobertura. O corte de **70%** entrega erro ainda menor (**0,273%**) com cobertura **81,71%**, mas não decorre de uma meta previamente especificada. O ponto de **72%** reduz o erro observado a **0,059%**, com cobertura **78,76%**. Portanto, 70% é um candidato defensável para discussão, desde que a preferência por menos erros em troca de indeterminações seja explicitada.

No limiar de 70%, permanecem **90 erros** em leituras de vasos inoculados classificadas como controle e **35 erros** no sentido inverso. Os 125 erros aceitos concentram-se em **dois vasos**: 90 em `classe_0_vaso_6` e 35 em `classe_1_vaso_5`. A cobertura por vaso varia de **67,10% a 100%**. Assim, a acurácia agregada por leitura não representa uniformemente todos os vasos.

O efeito do corte depende do classificador. Em 70%, o Extra Trees com **somente MQ** alcança **98,146%** de acurácia entre as aceitas com **75,96%** de cobertura; com **MQ + ambiente**, alcança **99,727%** e **81,71%**, respectivamente. No mesmo cenário MQ + ambiente, a TCN mantém **89,779%** de acurácia com **98,86%** de cobertura e o KNN mantém **93,246%** com **99,49%**. Portanto, o valor 70% não deve ser transferido automaticamente entre modelos.

## Interpretação metodológica

O resultado sustenta uma **classificação com opção de abstenção**: o nariz eletrônico emite o rótulo somente quando o escore supera o limiar e informa “indeterminado” nas demais leituras. Isso reduz erros entre as decisões emitidas nesta base, ao custo de deixar parte das leituras sem classificação. O escore ainda **não está calibrado como probabilidade de acerto**: por exemplo, na faixa `70% <= S < 72%`, o escore médio é aproximadamente **71,03%**, enquanto o acerto observado é **94,00%** (1.551/1.650). Logo, “70% de confiança” é o valor de saída do modelo, não uma garantia de 70% de acerto individual.

Esta é uma análise **exploratória**: as mesmas previsões LOSO foram usadas para examinar os cortes e estimar seus resultados. As 55.946 leituras são correlacionadas dentro de somente dez vasos. Para afirmar desempenho de uma regra operacional, é necessário definir antes uma meta de erro ou os custos dos dois tipos de erro e da indeterminação; depois, calibrar o escore e escolher o limiar exclusivamente nos vasos de treino de cada rodada externa, avaliando o vaso externo sem reajustar a regra, ou testar em vasos novos. Os resultados próximos de 100% em cortes altos não demonstram ausência de erro futuro.

**Fontes de reprodução:** `loso_55946_ponderado_solo_binario/analise_limiares_probabilidade/curva_limiares_todos_modelos.csv` contém todas as contagens por corte; `rejeicao_limiar_070/et_mq_ambiente_por_vaso.csv` contém a cobertura e os erros por vaso; `analise_limiares_probabilidade/bootstrap_por_vaso_et_mq_ambiente.csv` apresenta variação descritiva por reamostragem de vasos.
