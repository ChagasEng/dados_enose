# Probabilidades e abstenção no manuscrito de 52.486 leituras

A fonte é `../predicoes_mq_ambiente_et.csv`, da execução LOSO com cinco
sensores MQ, condição **binária** do solo, temperatura e pressão. Ela
reproduz os 50.539 acertos sem abstenção já descritos no manuscrito
anexado. O arquivo de 52.486 leituras com índice de solo contínuo é
outra execução e não foi usado aqui.

No corte de 68%, as 52.486 leituras se distribuem em 42.761 acertos
aceitos, 218 erros aceitos, 7.778 acertos abstidos e 1.729 erros
abstidos. A cobertura é 81,89% e o erro entre decisões emitidas é
0,5072%. O corte de 68,1%, examinado na mesma base, reduz esse erro
para 0,4783%, com cobertura de 81,66%.

Para o artigo, inserir `paragrafo_metodos_para_artigo.tex` ao final da
subseção de métricas, `secao_resultados_para_artigo.tex` depois do
desempenho LOSO por leitura, e `paragrafo_discussao_para_artigo.tex`
na Discussão. A subseção de Resultados já referencia a figura PDF de
erro e cobertura. A matriz de três saídas em PNG ou PDF pode substituir
a tabela correspondente se houver limite de espaço.

`limiares_50_80.csv` contém as contagens para os cortes de 50% a 80% e
68,1%; `matriz_tres_saidas_068.csv` e `resultados_por_vaso_068.csv`
detalham o corte de 68%; `decisoes_por_leitura_068.csv` mantém cada
previsão e seu destino. Para reproduzir, executar
`gerar_resultados_probabilidades_52486.py` a partir da raiz do projeto.

O escore do Extra Trees não foi calibrado como probabilidade individual
de acerto. O corte foi escolhido nas mesmas previsões usadas para
relatar seu desempenho; esta é uma análise descritiva e exploratória.
