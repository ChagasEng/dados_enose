# Validação LOSO com ponderação de classes

## Uso no artigo

Use tabela_55946.tex para incluir a seleção interna ou tabela_55946_seis_modelos.tex para manter apenas as doze linhas de resultados originais. As duas versões usam o mesmo rótulo tab:loso_modelos. Escolha uma delas. A tabela correspondente de 63.492 leituras usa tab:loso_completa. Os pacotes LaTeX são float, array, tabularx e booktabs. O texto de métodos está em metodos.tex.

## Interpretação

- mq usa MQ-2, MQ-3, MQ-8, MQ-135 e MQ-138. mq_solo_tp acrescenta Condicao_solo_binaria (1 para índice até 0,4 e 0 acima de 0,4), Temp_C e Pres_kPa.
- et, rf, tcn, mlp e knn identificam os cinco classificadores. ensemble é a média simples das cinco probabilidades de controle. nested representa a seleção entre os seis candidatos dentro de cada cenário. Cada modelo fixo é avaliado por LOSO externo. Só a linha de seleção incorpora a escolha aninhada.
- As métricas são calculadas sobre as previsões externas reunidas por leitura. A classe 0 identifica inoculados e a classe 1 identifica controles. A unidade biológica é o vaso. Há dez vasos ao todo. Não há um conjunto independente de novos vasos.
- O treinamento mantém os exemplos de cada base, com pesos inversamente proporcionais à frequência das classes no treino. A TCN usa a frequência nas janelas. A MLP preserva a parada antecipada do projeto, com uma divisão aleatória de 15% das leituras do próprio treino. Essa divisão não é uma validação independente por vaso. Os vasos de validação interna e de teste externo ficam fora dela.
- As cinco coletas foram excluídas previamente. Quatro tiveram como motivo registrado, pelo menos em parte, erros no LOSO anterior. Em consequência, os resultados filtrados devem ser apresentados como exploratórios.

## Dados e conferência

- metricas.csv contém os resultados e as matrizes de confusão. Em n01 a classe verdadeira é 0 e a prevista é 1. Em teste, todos representa a base indicada na coluna base. comuns e excluidas separam as predições externas da base completa entre as leituras mantidas e as retiradas.
- impacto.csv contém as diferenças em pontos percentuais entre a base filtrada e a completa. A soma de mudanca_teste_pp e mudanca_treino_pp resulta em delta_pp. A primeira parcela troca o conjunto avaliado mantendo as predições. A segunda troca o treino e, se aplicável, a seleção interna, mantendo as leituras avaliadas.
- selecao.csv registra os escores internos e a decisão por vaso externo. pesos.csv registra as contagens e os pesos nos 10 ajustes externos e nos 45 pares por base. Os pesos são iguais nos dois cenários para o mesmo conjunto de treino.
- por_vaso.csv apresenta os acertos por vaso. predicoes_*.csv contém a posição original na base de 63.492 leituras, iniciando em zero, e as probabilidades da classe 1. A coluna fold vai de 1 a 10. Os nomes de arquivos intermediários usam índices de 0 a 9.
- Para o LOSO interno, reter A para teste e B para validação usa os mesmos oito vasos de ajuste que reter B para teste e A para validação. O modelo é ajustado uma vez por par. Ao selecionar o classificador para A, apenas os resultados de B entram no escore desse par e vice-versa. As janelas da TCN são formadas por coleta.

## Reprodução no projeto

Execute os scripts abaixo em analise_combinatoria_sensores com o Python da .venv. Eles utilizam os dados e módulos originais do projeto. O primeiro reaproveita os arquivos da pasta partes. Ao modificar as dependências de modelos, use uma pasta de saída nova.

1. nested_mq_solo_tp.py
2. controle_solo_tp_et.py
3. relatorio_mq_solo_tp.py
4. conferir_mq_solo_tp.py
5. pdf_mq_solo_tp.py

Versões usadas no ajuste e no relatório incluem scikit-learn 1.9.1, torch 2.14.1, numpy 2.5.3, pandas 3.0.6, matplotlib 3.11.2 e openpyxl 3.1.5.


## Comparação com a avaliação anterior

O cenário mq reutiliza as predições de nested_mq_tp_ponderado/partes após conferir as assinaturas. O cenário mq_solo_tp usa a subpasta partes desta análise. O script de relatório requer o arquivo metricas.csv do estudo anterior em nested_mq_tp_ponderado. O arquivo efeito_solo.csv compara o cenário de oito entradas com o de sete entradas. Os deltas correspondem à diferença em pontos percentuais após incluir o solo. A linha nested inclui a nova escolha de classificador em cada rodada.

O controle ambiental (solo_tp) avalia somente o Extra Trees com as três variáveis ambientais em cada base. Ele não participa do ensemble nem da seleção. A análise é preditiva e não comprova compensação das respostas dos MQ.
