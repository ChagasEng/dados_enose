# Cortes de 50% a 80% — Extra Trees com MQ + ambiente

**Fonte:** 55.946 previsões individuais de validação LOSO por vaso (10 vasos, 31 coletas). O modelo acertou 53.938 e errou 2.008 sem rejeição. Classes: 0 = inoculado; 1 = controle.

Para cada leitura, `S = max[P(0), P(1)]`. A classificação é aceita quando `S >= limiar`; caso contrário, fica indeterminada. O percentual da tabela é erro entre as leituras **aceitas**, não o percentual de erros rejeitados.

| Corte | Aceitas | Cobertura | Erros aceitos | Erro entre aceitas | Erros rejeitados | Acertos rejeitados |
|---:|---:|---:|---:|---:|---:|---:|
| 50% | 55.946 | 100,00% | 2.008 | 3,589% | 0 | 0 |
| 51% | 55.575 | 99,34% | 1.822 | 3,278% | 186 | 185 |
| 52% | 55.191 | 98,65% | 1.589 | 2,879% | 419 | 336 |
| 53% | 54.904 | 98,14% | 1.412 | 2,572% | 596 | 446 |
| 54% | 54.616 | 97,62% | 1.317 | 2,411% | 691 | 639 |
| 55% | 54.215 | 96,91% | 1.221 | 2,252% | 787 | 944 |
| 56% | 53.817 | 96,19% | 1.085 | 2,016% | 923 | 1.206 |
| 57% | 53.506 | 95,64% | 961 | 1,796% | 1.047 | 1.393 |
| 58% | 53.025 | 94,78% | 884 | 1,667% | 1.124 | 1.797 |
| 59% | 52.411 | 93,68% | 784 | 1,496% | 1.224 | 2.311 |
| 60% | 51.970 | 92,89% | 751 | 1,445% | 1.257 | 2.719 |
| 61% | 51.584 | 92,20% | 712 | 1,380% | 1.296 | 3.066 |
| 62% | 51.263 | 91,63% | 672 | 1,311% | 1.336 | 3.347 |
| 63% | 50.985 | 91,13% | 624 | 1,224% | 1.384 | 3.577 |
| 64% | 50.680 | 90,59% | 563 | 1,111% | 1.445 | 3.821 |
| 65% | 50.369 | 90,03% | 492 | 0,977% | 1.516 | 4.061 |
| 66% | 49.761 | 88,94% | 396 | 0,796% | 1.612 | 4.573 |
| 67% | 48.171 | 86,10% | 316 | 0,656% | 1.692 | 6.083 |
| 68% | 46.838 | 83,72% | 235 | 0,502% | 1.773 | 7.335 |
| 69% | 46.240 | 82,65% | 181 | 0,391% | 1.827 | 7.879 |
| 70% | 45.715 | 81,71% | 125 | 0,273% | 1.883 | 8.348 |
| 71% | 44.925 | 80,30% | 72 | 0,160% | 1.936 | 9.085 |
| 72% | 44.065 | 78,76% | 26 | 0,059% | 1.982 | 9.899 |
| 73% | 43.325 | 77,44% | 10 | 0,023% | 1.998 | 10.623 |
| 74% | 42.206 | 75,44% | 3 | 0,007% | 2.005 | 11.735 |
| 75% | 40.973 | 73,24% | 2 | 0,005% | 2.006 | 12.967 |
| 76% | 40.134 | 71,74% | 1 | 0,002% | 2.007 | 13.805 |
| 77% | 39.715 | 70,99% | 0 | 0,000% | 2.008 | 14.223 |
| 78% | 39.363 | 70,36% | 0 | 0,000% | 2.008 | 14.575 |
| 79% | 38.916 | 69,56% | 0 | 0,000% | 2.008 | 15.022 |
| 80% | 38.361 | 68,57% | 0 | 0,000% | 2.008 | 15.577 |

![Efeito do limiar de 50% a 80%](grafico_limiares_50_80.png)

## Critério para escolher o corte

Se a regra for **maximizar a cobertura sujeito a um teto de erro observado entre as aceitas**, o menor corte da grade de 1 ponto percentual que atinge até 1% é **65%**: erro 0,977%, cobertura 90,03%. Para o teto de 0,5%, o corte é **69%**: erro 0,391%, cobertura 82,65%. Em 68%, o erro é 0,5017%, portanto supera 0,5% por pequena margem; arredondá-lo a duas casas esconde esse fato.

A escolha do teto de 1% ou 0,5% é uma **exigência operacional** a definir antes de usar o sistema. Os dados medem as consequências de cada escolha, mas não fixam sozinhos qual erro é aceitável.

## Proposta de 68% como compromisso exploratório

| Meta aproximada de erro | Corte em passos de 1 pp | Erro observado | Cobertura | Erros ainda aceitos | Acertos rejeitados |
|---:|---:|---:|---:|---:|---:|
| 1% | 65% | 0,977% | 90,03% | 492 | 4.061 |
| 0,5% | 68% | 0,5017% | 83,72% | 235 | 7.335 |
| 0,25% | 71% | 0,160% | 80,30% | 72 | 9.085 |

Adotar **68%** expressa uma meta **aproximada** de 0,5% de erro observado, mantendo 83,72% das leituras classificadas. Em relação ao corte de 65%, elimina 257 erros adicionais, com 3.274 acertos adicionais rejeitados e perda de 6,31 pontos percentuais de cobertura. Em relação a 71%, preserva 1.750 acertos e 3,42 pontos percentuais de cobertura, mas aceita 163 erros adicionais. Esses números expõem o preço de escolher 1%, 0,5% ou 0,25%; não demonstram que o valor intermediário seja universalmente ótimo.

A média aritmética entre 0,25% e 1% é 0,625%; 0,5% é a média geométrica. Ser intermediário, por si, não justifica a meta. A justificativa precisa vir de uma exigência anterior à análise: risco máximo tolerado, capacidade de repetir leituras indeterminadas ou custo relativo de erro e abstenção. Se a exigência for **no máximo 0,5%** nesta amostra, 68,0% não cumpre; **68,1%** cumpre, com erro 0,4832% e cobertura 83,60%. O corte de 68,1% também foi identificado nestas mesmas previsões, de modo que essa precisão não substitui validação em vasos novos.

## Troca entre erros e acertos rejeitados

- De **65% para 68%**: rejeitam-se mais **257 erros** e **3.274 acertos** (12,7 acertos por erro adicional removido).
- De **68% para 69%**: rejeitam-se mais **54 erros** e **544 acertos** (10,1 acertos por erro adicional removido).
- De **69% para 70%**: rejeitam-se mais **56 erros** e **469 acertos** (8,4 acertos por erro adicional removido).
- De **70% para 72%**: rejeitam-se mais **99 erros** e **1.551 acertos** (15,7 acertos por erro adicional removido).

Os cortes acima formam uma troca: elevar o limiar reduz os erros aceitos e a cobertura ao mesmo tempo. Se a tarefa específica fosse **identificar erros do classificador com peso igual para a taxa de erros capturados e a taxa de acertos preservados**, o índice `J = erros_rejeitados/2.008 - acertos_rejeitados/53.938` atingiria seu máximo nesta grade em **72%** (`J = 0,804`). Isso é outro objetivo, com pesos próprios; não define o melhor corte para a aplicação.

**70%** mantém erro observado de 0,273% com cobertura de 81,71%. Em relação a 69%, elimina 56 erros adicionais e deixa 469 acertos adicionais indeterminados. Logo, não há fundamento empírico para chamar 70% de ótimo sem explicitar o valor dessa troca. O corte de 65% é justificável se 1% for o teto; 69% se o teto for 0,5%. O corte de 68% fica próximo da segunda meta, mas não a satisfaz exatamente.

## Limite da inferência

Os cortes foram comparados nas mesmas previsões LOSO usadas para selecioná-los. As leituras de um vaso são correlacionadas; portanto, 55.946 leituras não equivalem a 55.946 unidades independentes. Uma reamostragem descritiva de 20.000 conjuntos de dez vasos (com reposição) deu intervalo percentil de 2,5% a 97,5% para o erro de **0 a 2,319%** no corte 65% e de **0 a 0,956%** no corte 69%. Esses intervalos descrevem a instabilidade entre os dez vasos observados; não são validação externa nem intervalos de garantia para vasos futuros. Estes são resultados descritivos, sem garantia da mesma taxa de erro em vasos novos. O escore do Extra Trees não está calibrado como probabilidade individual de acerto. Para afirmar um corte operacional, a meta deve ser pré-especificada e o corte escolhido somente com vasos de treino em validação aninhada, seguido de avaliação em vasos externos ou novos.

**Reprodução:** `gerar_analise_limiares_50_80.py` lê `predicoes_mq_ambiente_et.csv` e verifica cada contagem contra `curva_limiares_todos_modelos.csv`. A tabela completa também está em CSV e XLSX nesta pasta; o gráfico está em PNG e PDF. A reamostragem descritiva por vaso está em CSV.
