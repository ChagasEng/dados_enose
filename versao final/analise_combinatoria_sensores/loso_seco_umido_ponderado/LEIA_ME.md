# Análise por condição de solo

O PDF resume os resultados. A planilha inclui os pesos e as predições agregadas por vaso. Para o artigo, use metodos.tex, resultados.tex e tabela_seco.tex e tabela_umido.tex. As versões alternativas com sufixo seis_modelos omitem a linha de seleção interna.

Em cada condição, mq representa cinco sensores e mq_temp inclui também a temperatura. Os números 33775 e 22171 identificam respectivamente o seco e o úmido. Os arquivos predicoes contêm probabilidades de controle (classe 1). A classe 0 é o grupo inoculado. A coluna p1_nested refere-se à seleção entre os seis candidatos por LOSO interno. A coluna origem indica a posição da leitura no arquivo original, começando em zero.

Em sensibilidade_et, completa inclui as 36 coletas, por_leitura usa o corte histórico individual nas 31 coletas e filtrada usa a mediana por coleta nas mesmas 31 com temperatura isolada. Os pesos são calculados no treino em todas as análises. A planilha mostra os pesos por leitura e por janela. Um par de vasos retidos representa dois usos do mesmo ajuste em oito vasos, alternando qual é o teste externo e qual é a validação interna. Os escores de seleção usam apenas os vasos internos.

Para reproduzir no projeto, execute com o Python da .venv em analise_combinatoria_sensores, na ordem abaixo. São necessários os módulos e dados originais do projeto.
1. loso_seco_umido.py
2. sensibilidade_seco_umido.py
3. relatorio_seco_umido.py
4. pdf_seco_umido.py
5. conferir_seco_umido.py
