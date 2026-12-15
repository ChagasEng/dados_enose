# Classificação com abstenção no corte de 68%

Esta análise aplica um limiar retrospectivo às previsões LOSO já salvas do
Extra Trees ponderado, com cinco sensores MQ, condição binária do solo,
temperatura e pressão. A base contém 55.946 leituras de 31 coletas e dez
vasos. Classe 0: grupo inoculado; classe 1: grupo controle. O modelo não
foi treinado de novo para este corte.

## Quatro destinos das leituras

| Destino | Leituras | Interpretação |
|---|---:|---|
| Acerto aceito | 46.603 | Classe emitida corretamente |
| Erro aceito | 235 | Classe emitida incorretamente |
| Acerto abstido | 7.335 | Rótulo correto original perdido pela abstenção |
| Erro abstido | 1.773 | Erro original que deixou de ser emitido |

As duas primeiras linhas somam 46.838 decisões (83,72% de cobertura). As
duas últimas somam 9.108 leituras indeterminadas. O erro entre as decisões
emitidas foi 235/46.838 = 0,5017%. Assim, o corte de 68% aproxima a meta
de 0,5%, mas fica ligeiramente acima dela. O corte de 68,1% apresentou
0,4832% de erro entre decisões emitidas e 83,60% de cobertura, na mesma
base. Este ajuste de décimo de ponto também é retrospectivo.

## Matriz de três saídas

| Grupo experimental | Inoculado | Controle | Indeterminado |
|---|---:|---:|---:|
| Inoculado | 21.253 | 178 | 4.911 |
| Controle | 57 | 25.350 | 4.197 |

Os 235 erros aceitos estão em três vasos: 177 no inoculado 6, um no
inoculado 8 e 57 no controle 5. O arquivo `resultados_por_vaso.csv`
detalha os quatro destinos em cada vaso. `decisoes_por_leitura.csv` contém
a classificação e o destino de cada uma das 55.946 leituras.
`resumo_12_modelos.csv` mostra a aplicação descritiva do mesmo corte aos
outros modelos e ao cenário somente MQ; esse limiar foi escolhido para o
Extra Trees com MQ e ambiente e não serve automaticamente para os demais.

## Seções e figuras para o artigo

| Parte | Título sugerido | Figura |
|---|---|---|
| Materiais e métodos | Regra de decisão com abstenção | `regra_decisao_068.pdf`: regiões de decisão no escore da classe controle |
| Resultados | Classificação seletiva com limiar de 68% | `matriz_tres_saidas.pdf`: grupo experimental por decisão emitida |
| Discussão | Compromisso entre erro e abstenção | `destino_leituras_por_limiar.pdf`: quatro destinos nos cortes de 65%, 68%, 69% e 71% |
| Discussão | Erros residuais e limites da interpretação | `erros_indeterminadas_por_vaso.pdf`: erros aceitos e abstenções em cada vaso |

Os textos estão em `../metodologia_ponderacao.tex`,
`../resultados_ponderados.tex` e `../discussao_limiar_068.tex`. As quatro
figuras também estão em PNG para slides.

## Limites

O escore não foi calibrado como probabilidade individual de acerto. O
limiar foi escolhido nas mesmas previsões usadas para avaliá-lo. Leituras
do mesmo vaso são correlacionadas; dez vasos, e não 55.946 leituras,
determinam a independência biológica. ``Indeterminado'' é uma abstenção
do classificador, não uma terceira classe biológica.
