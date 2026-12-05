<!-- Gerado por simulacoes/gerar_tabelas.py a partir dos JSON listados no Apêndice C. Não editar à mão. -->

# Tabelas das simulações citadas no pré-registro

Cada valor deste arquivo é lido de um JSON versionado neste repositório (resultados publicados no commit `ad973ae`). Os dados são sintéticos: os valores vêm de geradores escolhidos para o estudo e não estimam o desempenho em fala apráxica real. Nos cenários da seção 1 o gerador credita 1/12 à transcrição vazia; a análise registrada credita zero.

O anexo `Simulation_Tables.pdf` do pré-registro tem as seções 1 e 2 deste arquivo, com as mesmas taxas e intervalos. Na seção 2 o anexo traz o ganho verdadeiro em proporção e este arquivo, em pontos percentuais. A procedência, o resumo e os apêndices estão só neste arquivo.

- Regenerar este arquivo: `python simulacoes/gerar_tabelas.py --idioma pt`
- Conferir que este arquivo corresponde aos JSON: `python simulacoes/gerar_tabelas.py --idioma pt --verificar`
- Refazer uma simulação: ver o Apêndice B

## Proveniência

| Tabelas | Semente raiz | Programa | Função do programa de análise testada | Réplicas por célula | Células | Arquivos de resultado | Tempo registrado |
|---|---|---|---|---|---|---|---|
| 1.1 - 1.9 | 20261004 | `simulacoes/h1/a_nivel.py` | `analise_do_estudo.ganho_frases_fixas` | 20.000 | 189 | 9 | 0,7 h |
| 2.1, 2.2 | 20261005 | `simulacoes/entre_pessoas/h1b_igualado_dois_metodos.py` | `analise_do_estudo.teste_da_h1b_dois_metodos` | 10.000 (N = 3, 5, 8); 5.000 (N = 12) | 24 | 24 | 2,3 h |
| 2.3 | 20261005 | `simulacoes/entre_pessoas/t_comum_igualado.py` | `analise_do_estudo.ganho_frases_fixas` | 10.000 (N = 3, 5, 8); 5.000 (N = 12) | 24 | 24 | 3,0 h |

Ambiente registrado nos arquivos de resultado: Python 3.13.16, numpy 2.5.3, scipy 1.18.1.

Programa de análise testado: `analise/analise_do_estudo.py` do commit de referência `ad973ae`, SHA-256 `06dff422ce043397fe239258249abb8e7d9b335f4c3afe26d0bf81d17870d1c1` (registrado nos 57 arquivos de resultado). Os quatro arquivos de resultado da bateria do procedimento de Holm sobre a 1a e a 1b (`simulacoes/holm_1a_1b/resultados/`, fora destas tabelas) e os cinco arquivos com o nível de 2% (`nivel_2pct/`) foram gravados pelo programa de análise desta versão (`docs/reproduce.md`).

## Unidades e convenções

- As taxas são porcentagens de estudos simulados, com duas casas decimais.
- Entre colchetes, o intervalo de Wilson de 95% da taxa (z = 1,96), que mede o erro de Monte Carlo da simulação, não a incerteza do estudo.
- Os ganhos estão em pontos percentuais de identificação correta.
- N é o número de participantes elegíveis em cada estudo simulado; n é o número de réplicas (estudos simulados) por célula.
- Todos os testes são unilaterais. O nível registrado é 4%; a coluna de 5% serve de comparação.

## Resumo. Poder ao nível de 4%, como aparece no campo "Justificativa do tamanho da amostra"

Cada célula mostra o valor das tabelas completas abaixo e, entre parênteses, o valor arredondado que aparece no campo. Linhas 1 e 2: Tabela 1.1 (cenário S1). Linhas 3 e 4: Tabela 2.2 (mundos `entre_media` e `pior_caso`, coluna "os dois métodos").

| Teste e cenário | N = 3 | N = 5 | N = 8 | N = 12 |
|---|---:|---:|---:|---:|
| Hipótese 1a, ganho verdadeiro de 10 pontos, cenário S1 | 15,96 (16) | 29,03 (29) | 47,08 (47) | 65,69 (66) |
| Hipótese 1a, ganho verdadeiro de 15 pontos, cenário S1 | 26,25 (26) | 52,38 (52) | 78,03 (78) | 92,96 (93) |
| Hipótese 1b sozinha, mundo `entre_media` (ganho verdadeiro de 12 a 14 pontos) | 10,35 (10) | 43,06 (43) | 76,18 (76) | 92,40 (92) |
| Hipótese 1b sozinha, mundo `pior_caso` (ganho verdadeiro de 21 a 23 pontos) | 7,65 (8) | 26,97 (27) | 57,70 (58) | 88,36 (88) |

## 1. Primeira comparação (Personalizado contra Genérico, hipótese 1a): taxa de rejeição por cenário, N, ganho verdadeiro e nível nominal

Porcentagem de estudos simulados em que o teste t unilateral do programa de análise indica ganho. Ganho verdadeiro 0 dá a taxa de falso positivo; ganhos verdadeiros de 10 e 15 pontos dão o poder. Semente raiz 20261004; 20.000 réplicas por célula em todos os cenários.

### Tabela 1.1. Cenário S1: simétrico

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 4,50 [4,22; 4,79] | 3,52 [3,28; 3,79] |
| 3 | 10 | 19,73 [19,18; 20,29] | 15,96 [15,45; 16,47] |
| 3 | 15 | 31,83 [31,19; 32,48] | 26,25 [25,64; 26,86] |
| 4 | 0 | 4,84 [4,55; 5,15] | 3,85 [3,60; 4,13] |
| 4 | 10 | 27,62 [27,01; 28,25] | 22,91 [22,33; 23,49] |
| 4 | 15 | 46,28 [45,59; 46,98] | 40,08 [39,40; 40,76] |
| 5 | 0 | 4,72 [4,43; 5,02] | 3,69 [3,44; 3,96] |
| 5 | 10 | 33,87 [33,21; 34,52] | 29,03 [28,41; 29,66] |
| 5 | 15 | 58,70 [58,01; 59,38] | 52,38 [51,68; 53,07] |
| 6 | 0 | 5,11 [4,81; 5,42] | 4,04 [3,78; 4,32] |
| 6 | 10 | 41,40 [40,72; 42,09] | 36,10 [35,44; 36,77] |
| 6 | 15 | 68,68 [68,03; 69,32] | 63,34 [62,67; 64,01] |
| 8 | 0 | 4,86 [4,57; 5,16] | 3,89 [3,63; 4,16] |
| 8 | 10 | 52,30 [51,61; 52,99] | 47,08 [46,38; 47,77] |
| 8 | 15 | 82,17 [81,64; 82,70] | 78,03 [77,46; 78,60] |
| 10 | 0 | 5,00 [4,71; 5,32] | 4,00 [3,74; 4,28] |
| 10 | 10 | 63,12 [62,45; 63,79] | 58,35 [57,67; 59,03] |
| 10 | 15 | 89,80 [89,37; 90,21] | 87,02 [86,55; 87,48] |
| 12 | 0 | 4,92 [4,63; 5,23] | 3,92 [3,66; 4,20] |
| 12 | 10 | 70,19 [69,56; 70,82] | 65,69 [65,03; 66,34] |
| 12 | 15 | 94,48 [94,16; 94,79] | 92,96 [92,60; 93,31] |

### Tabela 1.2. Cenário S2: cauda à esquerda, em 20% dos participantes o Personalizado falha

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 6,08 [5,76; 6,42] | 4,88 [4,59; 5,19] |
| 3 | 10 | 19,48 [18,93; 20,03] | 16,12 [15,62; 16,64] |
| 3 | 15 | 27,56 [26,95; 28,18] | 23,23 [22,64; 23,82] |
| 4 | 0 | 6,34 [6,01; 6,69] | 5,17 [4,87; 5,49] |
| 4 | 10 | 24,50 [23,91; 25,11] | 21,01 [20,45; 21,58] |
| 4 | 15 | 36,57 [35,91; 37,24] | 32,37 [31,72; 33,02] |
| 5 | 0 | 6,29 [5,96; 6,63] | 5,11 [4,81; 5,42] |
| 5 | 10 | 27,93 [27,31; 28,56] | 24,29 [23,70; 24,88] |
| 5 | 15 | 42,47 [41,79; 43,16] | 38,02 [37,35; 38,70] |
| 6 | 0 | 6,04 [5,72; 6,38] | 5,02 [4,73; 5,33] |
| 6 | 10 | 31,79 [31,14; 32,43] | 27,99 [27,38; 28,62] |
| 6 | 15 | 49,71 [49,02; 50,41] | 45,09 [44,40; 45,78] |
| 8 | 0 | 5,97 [5,65; 6,31] | 4,96 [4,67; 5,27] |
| 8 | 10 | 38,80 [38,13; 39,48] | 34,68 [34,02; 35,34] |
| 8 | 15 | 61,13 [60,45; 61,80] | 56,41 [55,72; 57,09] |
| 10 | 0 | 5,80 [5,49; 6,14] | 4,84 [4,56; 5,15] |
| 10 | 10 | 44,82 [44,13; 45,51] | 40,37 [39,69; 41,05] |
| 10 | 15 | 70,28 [69,64; 70,91] | 66,03 [65,38; 66,69] |
| 12 | 0 | 5,90 [5,58; 6,23] | 4,80 [4,51; 5,11] |
| 12 | 10 | 51,94 [51,25; 52,63] | 47,61 [46,92; 48,30] |
| 12 | 15 | 77,87 [77,29; 78,44] | 74,19 [73,58; 74,80] |

### Tabela 1.3. Cenário S3: cauda à esquerda rara e forte (10%)

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 6,17 [5,84; 6,51] | 4,99 [4,70; 5,30] |
| 3 | 10 | 21,29 [20,72; 21,86] | 17,75 [17,22; 18,28] |
| 3 | 15 | 32,71 [32,07; 33,37] | 27,60 [26,98; 28,22] |
| 4 | 0 | 6,58 [6,24; 6,93] | 5,33 [5,03; 5,66] |
| 4 | 10 | 28,36 [27,73; 28,98] | 24,25 [23,67; 24,85] |
| 4 | 15 | 41,89 [41,21; 42,58] | 37,22 [36,55; 37,89] |
| 5 | 0 | 6,46 [6,13; 6,81] | 5,24 [4,94; 5,56] |
| 5 | 10 | 33,17 [32,53; 33,83] | 29,00 [28,38; 29,64] |
| 5 | 15 | 49,41 [48,72; 50,10] | 45,04 [44,35; 45,73] |
| 6 | 0 | 6,97 [6,62; 7,33] | 5,73 [5,42; 6,07] |
| 6 | 10 | 37,03 [36,36; 37,70] | 33,04 [32,39; 33,70] |
| 6 | 15 | 52,79 [52,10; 53,48] | 48,74 [48,05; 49,44] |
| 8 | 0 | 6,64 [6,30; 6,99] | 5,39 [5,09; 5,72] |
| 8 | 10 | 43,70 [43,01; 44,38] | 39,62 [38,94; 40,29] |
| 8 | 15 | 62,00 [61,33; 62,68] | 58,07 [57,39; 58,76] |
| 10 | 0 | 6,71 [6,37; 7,07] | 5,49 [5,18; 5,81] |
| 10 | 10 | 49,04 [48,34; 49,73] | 45,13 [44,44; 45,82] |
| 10 | 15 | 70,71 [70,08; 71,34] | 67,29 [66,64; 67,94] |
| 12 | 0 | 6,88 [6,53; 7,23] | 5,49 [5,18; 5,81] |
| 12 | 10 | 53,80 [53,10; 54,49] | 49,90 [49,21; 50,59] |
| 12 | 15 | 76,13 [75,54; 76,72] | 72,73 [72,11; 73,35] |

### Tabela 1.4. Cenário S4: cauda à direita, em 20% dos participantes o Genérico colapsa

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 4,10 [3,83; 4,38] | 3,21 [2,98; 3,47] |
| 3 | 10 | 14,24 [13,76; 14,73] | 11,43 [10,99; 11,87] |
| 3 | 15 | 23,88 [23,29; 24,47] | 19,56 [19,02; 20,12] |
| 4 | 0 | 3,92 [3,66; 4,20] | 3,14 [2,90; 3,39] |
| 4 | 10 | 20,37 [19,82; 20,93] | 16,53 [16,02; 17,05] |
| 4 | 15 | 35,33 [34,67; 36,00] | 29,65 [29,02; 30,29] |
| 5 | 0 | 3,89 [3,63; 4,16] | 2,94 [2,71; 3,18] |
| 5 | 10 | 25,75 [25,14; 26,36] | 21,50 [20,93; 22,07] |
| 5 | 15 | 45,74 [45,05; 46,43] | 39,58 [38,90; 40,26] |
| 6 | 0 | 3,86 [3,60; 4,14] | 2,96 [2,73; 3,20] |
| 6 | 10 | 31,45 [30,81; 32,09] | 26,61 [26,01; 27,23] |
| 6 | 15 | 54,42 [53,73; 55,11] | 48,36 [47,67; 49,05] |
| 8 | 0 | 4,23 [3,96; 4,52] | 3,31 [3,07; 3,57] |
| 8 | 10 | 41,32 [40,64; 42,00] | 35,98 [35,32; 36,65] |
| 8 | 15 | 70,23 [69,59; 70,85] | 65,16 [64,49; 65,81] |
| 10 | 0 | 4,28 [4,00; 4,56] | 3,42 [3,18; 3,68] |
| 10 | 10 | 50,44 [49,75; 51,14] | 45,03 [44,35; 45,73] |
| 10 | 15 | 80,92 [80,36; 81,45] | 76,81 [76,21; 77,38] |
| 12 | 0 | 4,26 [3,99; 4,55] | 3,37 [3,13; 3,63] |
| 12 | 10 | 58,46 [57,78; 59,14] | 53,55 [52,86; 54,25] |
| 12 | 15 | 88,03 [87,58; 88,48] | 85,08 [84,58; 85,57] |

### Tabela 1.5. Cenário S5: agrupado em trios, lido para a população de serviços

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 9,19 [8,79; 9,59] | 7,54 [7,18; 7,91] |
| 3 | 10 | 24,87 [24,28; 25,47] | 21,00 [20,44; 21,57] |
| 3 | 15 | 34,44 [33,78; 35,10] | 29,43 [28,81; 30,07] |
| 4 | 0 | 7,95 [7,58; 8,33] | 6,35 [6,03; 6,70] |
| 4 | 10 | 28,51 [27,88; 29,13] | 24,69 [24,09; 25,29] |
| 4 | 15 | 42,52 [41,83; 43,20] | 37,19 [36,52; 37,86] |
| 5 | 0 | 8,45 [8,07; 8,84] | 7,00 [6,65; 7,36] |
| 5 | 10 | 33,87 [33,22; 34,53] | 29,84 [29,20; 30,47] |
| 5 | 15 | 51,17 [50,48; 51,86] | 46,48 [45,79; 47,17] |
| 6 | 0 | 9,59 [9,18; 10,00] | 8,21 [7,83; 8,59] |
| 6 | 10 | 39,03 [38,36; 39,71] | 35,16 [34,51; 35,83] |
| 6 | 15 | 58,11 [57,42; 58,79] | 53,85 [53,16; 54,55] |
| 8 | 0 | 8,91 [8,52; 9,31] | 7,40 [7,05; 7,77] |
| 8 | 10 | 45,52 [44,83; 46,21] | 41,37 [40,68; 42,05] |
| 8 | 15 | 67,92 [67,27; 68,56] | 63,88 [63,21; 64,54] |
| 10 | 0 | 9,69 [9,29; 10,11] | 8,04 [7,68; 8,43] |
| 10 | 10 | 51,91 [51,21; 52,60] | 47,84 [47,14; 48,53] |
| 10 | 15 | 76,02 [75,42; 76,61] | 72,89 [72,27; 73,50] |
| 12 | 0 | 9,59 [9,19; 10,01] | 8,21 [7,83; 8,59] |
| 12 | 10 | 57,34 [56,66; 58,03] | 53,73 [53,03; 54,42] |
| 12 | 15 | 81,99 [81,45; 82,52] | 79,03 [78,47; 79,59] |

### Tabela 1.6. Cenário S6: agrupado, metade num só serviço, lido para a população de serviços

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 5,83 [5,51; 6,16] | 4,55 [4,27; 4,85] |
| 3 | 10 | 19,02 [18,48; 19,57] | 15,60 [15,11; 16,11] |
| 3 | 15 | 28,73 [28,11; 29,37] | 23,91 [23,32; 24,51] |
| 4 | 0 | 5,49 [5,18; 5,81] | 4,42 [4,15; 4,72] |
| 4 | 10 | 23,88 [23,29; 24,47] | 19,96 [19,41; 20,51] |
| 4 | 15 | 38,77 [38,10; 39,45] | 33,32 [32,67; 33,98] |
| 5 | 0 | 7,38 [7,03; 7,76] | 6,12 [5,79; 6,46] |
| 5 | 10 | 31,91 [31,27; 32,56] | 27,93 [27,31; 28,55] |
| 5 | 15 | 50,02 [49,33; 50,71] | 45,20 [44,51; 45,89] |
| 6 | 0 | 6,99 [6,64; 7,35] | 5,71 [5,40; 6,04] |
| 6 | 10 | 36,24 [35,58; 36,91] | 31,87 [31,23; 32,52] |
| 6 | 15 | 57,25 [56,56; 57,93] | 52,53 [51,84; 53,23] |
| 8 | 0 | 8,11 [7,73; 8,49] | 6,74 [6,40; 7,10] |
| 8 | 10 | 44,95 [44,26; 45,64] | 40,79 [40,11; 41,47] |
| 8 | 15 | 68,83 [68,18; 69,47] | 64,83 [64,17; 65,49] |
| 10 | 0 | 9,19 [8,80; 9,60] | 7,71 [7,35; 8,09] |
| 10 | 10 | 52,15 [51,46; 52,84] | 48,48 [47,79; 49,18] |
| 10 | 15 | 76,12 [75,52; 76,71] | 72,97 [72,35; 73,58] |
| 12 | 0 | 10,42 [10,00; 10,85] | 8,80 [8,42; 9,21] |
| 12 | 10 | 57,67 [56,99; 58,36] | 54,18 [53,49; 54,87] |
| 12 | 15 | 81,25 [80,70; 81,78] | 78,67 [78,10; 79,24] |

### Tabela 1.7. Cenário S7: agrupado em trios, lido só para os serviços da amostra

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 5,05 [4,76; 5,36] | 3,98 [3,71; 4,25] |
| 3 | 10 | 21,19 [20,62; 21,76] | 17,29 [16,77; 17,82] |
| 3 | 15 | 32,51 [31,86; 33,16] | 27,33 [26,72; 27,95] |
| 4 | 0 | 4,12 [3,85; 4,40] | 3,21 [2,97; 3,46] |
| 4 | 10 | 23,62 [23,04; 24,21] | 19,60 [19,06; 20,16] |
| 4 | 15 | 41,35 [40,67; 42,04] | 35,21 [34,55; 35,87] |
| 5 | 0 | 3,77 [3,52; 4,05] | 2,92 [2,70; 3,16] |
| 5 | 10 | 29,43 [28,80; 30,07] | 24,70 [24,11; 25,31] |
| 5 | 15 | 51,99 [51,30; 52,68] | 45,66 [44,98; 46,36] |
| 6 | 0 | 3,77 [3,51; 4,04] | 2,88 [2,65; 3,12] |
| 6 | 10 | 35,42 [34,76; 36,09] | 30,52 [29,89; 31,16] |
| 6 | 15 | 61,66 [60,98; 62,33] | 55,66 [54,98; 56,35] |
| 8 | 0 | 3,19 [2,96; 3,45] | 2,46 [2,25; 2,68] |
| 8 | 10 | 44,30 [43,61; 44,98] | 38,76 [38,08; 39,43] |
| 8 | 15 | 74,91 [74,31; 75,51] | 69,89 [69,26; 70,53] |
| 10 | 0 | 3,27 [3,03; 3,53] | 2,52 [2,31; 2,75] |
| 10 | 10 | 53,24 [52,55; 53,94] | 47,63 [46,94; 48,33] |
| 10 | 15 | 84,65 [84,14; 85,14] | 80,78 [80,23; 81,32] |
| 12 | 0 | 2,99 [2,76; 3,23] | 2,25 [2,05; 2,46] |
| 12 | 10 | 61,57 [60,89; 62,24] | 56,17 [55,49; 56,86] |
| 12 | 15 | 90,35 [89,93; 90,75] | 87,76 [87,29; 88,20] |

### Tabela 1.8. Cenário S8: pior caso, S2 com trios, lido para a população de serviços

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 8,87 [8,48; 9,27] | 7,32 [6,97; 7,69] |
| 3 | 10 | 20,81 [20,25; 21,38] | 17,71 [17,18; 18,24] |
| 3 | 15 | 29,02 [28,39; 29,65] | 25,20 [24,60; 25,80] |
| 4 | 0 | 7,84 [7,48; 8,22] | 6,55 [6,22; 6,90] |
| 4 | 10 | 23,66 [23,08; 24,26] | 20,29 [19,74; 20,85] |
| 4 | 15 | 33,93 [33,28; 34,59] | 29,79 [29,17; 30,43] |
| 5 | 0 | 8,04 [7,67; 8,42] | 6,69 [6,36; 7,05] |
| 5 | 10 | 27,04 [26,43; 27,66] | 23,58 [23,00; 24,17] |
| 5 | 15 | 40,44 [39,76; 41,12] | 35,83 [35,16; 36,49] |
| 6 | 0 | 8,48 [8,10; 8,87] | 7,17 [6,83; 7,54] |
| 6 | 10 | 30,58 [29,94; 31,22] | 26,98 [26,37; 27,60] |
| 6 | 15 | 46,77 [46,08; 47,46] | 42,45 [41,76; 43,13] |
| 8 | 0 | 8,06 [7,70; 8,45] | 6,87 [6,53; 7,23] |
| 8 | 10 | 36,36 [35,70; 37,03] | 32,70 [32,05; 33,35] |
| 8 | 15 | 55,92 [55,23; 56,61] | 51,67 [50,97; 52,36] |
| 10 | 0 | 8,13 [7,76; 8,52] | 6,96 [6,61; 7,32] |
| 10 | 10 | 40,90 [40,22; 41,58] | 36,83 [36,16; 37,50] |
| 10 | 15 | 64,78 [64,11; 65,43] | 60,53 [59,85; 61,21] |
| 12 | 0 | 8,58 [8,20; 8,98] | 7,29 [6,94; 7,66] |
| 12 | 10 | 46,39 [45,70; 47,09] | 42,38 [41,70; 43,07] |
| 12 | 15 | 70,65 [70,01; 71,28] | 66,72 [66,06; 67,37] |

### Tabela 1.9. Cenário S9: estresse, cauda exponencial à esquerda

| N | Ganho verdadeiro (pontos) | Nível 5%, % [Wilson 95%] | Nível 4%, % [Wilson 95%] |
|---:|---:|---:|---:|
| 3 | 0 | 6,94 [6,60; 7,31] | 5,75 [5,44; 6,08] |
| 3 | 10 | 31,39 [30,75; 32,04] | 26,66 [26,05; 27,28] |
| 3 | 15 | 47,48 [46,79; 48,18] | 41,61 [40,93; 42,29] |
| 4 | 0 | 6,94 [6,60; 7,31] | 5,79 [5,47; 6,12] |
| 4 | 10 | 42,05 [41,37; 42,74] | 37,34 [36,67; 38,01] |
| 4 | 15 | 61,41 [60,73; 62,08] | 56,31 [55,62; 56,99] |
| 5 | 0 | 7,20 [6,85; 7,56] | 5,91 [5,59; 6,24] |
| 5 | 10 | 49,36 [48,67; 50,06] | 44,91 [44,22; 45,60] |
| 5 | 15 | 71,03 [70,39; 71,65] | 66,82 [66,16; 67,47] |
| 6 | 0 | 7,02 [6,67; 7,38] | 5,75 [5,44; 6,08] |
| 6 | 10 | 55,60 [54,91; 56,29] | 51,20 [50,51; 51,90] |
| 6 | 15 | 77,98 [77,40; 78,55] | 74,41 [73,80; 75,01] |
| 8 | 0 | 6,88 [6,54; 7,24] | 5,69 [5,38; 6,02] |
| 8 | 10 | 65,83 [65,17; 66,48] | 61,90 [61,22; 62,57] |
| 8 | 15 | 87,78 [87,32; 88,23] | 85,00 [84,50; 85,49] |
| 10 | 0 | 6,73 [6,40; 7,09] | 5,58 [5,27; 5,90] |
| 10 | 10 | 74,16 [73,54; 74,76] | 70,57 [69,93; 71,20] |
| 10 | 15 | 93,19 [92,83; 93,53] | 91,65 [91,26; 92,03] |
| 12 | 0 | 6,71 [6,38; 7,07] | 5,67 [5,35; 5,99] |
| 12 | 10 | 80,51 [79,96; 81,05] | 77,39 [76,81; 77,96] |
| 12 | 15 | 96,51 [96,25; 96,76] | 95,47 [95,17; 95,75] |

## 2. Comparação com o Entre-pessoas igualado (hipótese 1b, testada sozinha)

Semente raiz 20261005, K = 20 sorteios do Entre-pessoas igualado, vetores gaussianos de dezesseis dimensões e classificador de um vizinho mais próximo. Porcentagem de estudos em que o teste indica ganho maior que zero. "Os dois métodos" é a regra registrada dos dois métodos; as duas colunas seguintes aplicam cada método sozinho. O ganho verdadeiro de cada mundo é o ganho médio sobre o Entre-pessoas igualado num piloto de 2.000 estudos. Não coberto: fala apráxica real, seleção de configuração, regressão logística, empate 1/k, frases faltando, serviço comum e o Genérico.

Mundos (parâmetros do gerador em `simulacoes/entre_pessoas/gerador.py`, `MUNDOS`):

- `nulo_exato`: sem efeito por construção
- `nulo_heterogeneo`: segundo mundo nulo, não descrito nos campos
- `entre_baixa`: pouca variação entre falantes
- `entre_media`: variação média entre falantes
- `entre_alta`: variação grande entre falantes
- `pior_caso`: mais variação de voz, aparelho e sessão

### Tabela 2.1. Taxa de falso positivo (ganho verdadeiro subtraído)

Subtrair de cada mundo o seu ganho verdadeiro produz um nulo com a mesma dependência entre os ganhos; a taxa é o tamanho do teste sob esse nulo.

| Mundo | N | n | Ganho verdadeiro (pontos) | Os dois métodos (regra), 4% | Só Nadeau e Bengio, 4% | Só jackknife, 4% | Os dois métodos, 5% | Sem veredito, estudos (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nulo_exato` | 3 | 10.000 | -0,3 | 0,24 [0,16; 0,36] | 1,54 [1,32; 1,80] | 1,72 [1,48; 1,99] | 0,36 [0,26; 0,50] | 24 (0,24) |
| `nulo_exato` | 5 | 10.000 | -0,3 | 0,51 [0,39; 0,67] | 0,88 [0,71; 1,08] | 2,76 [2,46; 3,10] | 0,70 [0,55; 0,88] | 0 (0,00) |
| `nulo_exato` | 8 | 10.000 | -0,4 | 0,61 [0,48; 0,78] | 0,85 [0,69; 1,05] | 2,56 [2,27; 2,89] | 0,90 [0,73; 1,10] | 0 (0,00) |
| `nulo_exato` | 12 | 5.000 | -0,4 | 0,42 [0,27; 0,64] | 0,48 [0,32; 0,71] | 1,62 [1,31; 2,01] | 0,62 [0,44; 0,88] | 0 (0,00) |
| `nulo_heterogeneo` | 3 | 10.000 | -3,0 | 0,41 [0,30; 0,56] | 1,13 [0,94; 1,36] | 2,55 [2,26; 2,88] | 0,56 [0,43; 0,73] | 40 (0,40) |
| `nulo_heterogeneo` | 5 | 10.000 | -5,4 | 1,08 [0,90; 1,30] | 1,16 [0,97; 1,39] | 5,91 [5,46; 6,39] | 1,31 [1,11; 1,55] | 0 (0,00) |
| `nulo_heterogeneo` | 8 | 10.000 | -6,0 | 0,64 [0,50; 0,82] | 0,68 [0,54; 0,86] | 4,62 [4,23; 5,05] | 0,86 [0,70; 1,06] | 0 (0,00) |
| `nulo_heterogeneo` | 12 | 5.000 | -6,3 | 0,32 [0,20; 0,52] | 0,32 [0,20; 0,52] | 3,80 [3,30; 4,37] | 0,44 [0,29; 0,67] | 0 (0,00) |
| `entre_baixa` | 3 | 10.000 | +5,9 | 0,14 [0,08; 0,23] | 0,86 [0,70; 1,06] | 2,13 [1,86; 2,43] | 0,20 [0,13; 0,31] | 19 (0,19) |
| `entre_baixa` | 5 | 10.000 | +4,8 | 0,34 [0,24; 0,47] | 0,71 [0,56; 0,89] | 2,95 [2,64; 3,30] | 0,52 [0,40; 0,68] | 0 (0,00) |
| `entre_baixa` | 8 | 10.000 | +4,4 | 0,38 [0,28; 0,52] | 0,54 [0,41; 0,70] | 3,10 [2,78; 3,46] | 0,52 [0,40; 0,68] | 0 (0,00) |
| `entre_baixa` | 12 | 5.000 | +4,2 | 0,64 [0,45; 0,90] | 0,74 [0,54; 1,02] | 2,76 [2,34; 3,25] | 0,76 [0,55; 1,04] | 0 (0,00) |
| `entre_media` | 3 | 10.000 | +14,1 | 0,40 [0,29; 0,54] | 2,40 [2,12; 2,72] | 1,95 [1,70; 2,24] | 0,59 [0,46; 0,76] | 13 (0,13) |
| `entre_media` | 5 | 10.000 | +12,6 | 0,78 [0,63; 0,97] | 2,56 [2,27; 2,89] | 2,12 [1,86; 2,42] | 1,26 [1,06; 1,50] | 0 (0,00) |
| `entre_media` | 8 | 10.000 | +11,8 | 1,18 [0,99; 1,41] | 2,68 [2,38; 3,02] | 2,39 [2,11; 2,71] | 1,78 [1,54; 2,06] | 0 (0,00) |
| `entre_media` | 12 | 5.000 | +11,6 | 1,22 [0,95; 1,56] | 2,30 [1,92; 2,75] | 1,96 [1,61; 2,38] | 1,70 [1,38; 2,10] | 0 (0,00) |
| `entre_alta` | 3 | 10.000 | +43,9 | 1,92 [1,67; 2,21] | 6,84 [6,36; 7,35] | 3,91 [3,55; 4,31] | 2,74 [2,44; 3,08] | 6 (0,06) |
| `entre_alta` | 5 | 10.000 | +41,7 | 2,70 [2,40; 3,04] | 6,51 [6,04; 7,01] | 3,50 [3,16; 3,88] | 3,43 [3,09; 3,80] | 0 (0,00) |
| `entre_alta` | 8 | 10.000 | +40,8 | 2,86 [2,55; 3,21] | 6,10 [5,65; 6,59] | 3,37 [3,03; 3,74] | 3,76 [3,40; 4,15] | 0 (0,00) |
| `entre_alta` | 12 | 5.000 | +40,2 | 2,70 [2,29; 3,19] | 5,68 [5,07; 6,36] | 3,08 [2,64; 3,60] | 3,36 [2,90; 3,90] | 0 (0,00) |
| `pior_caso` | 3 | 10.000 | +23,1 | 0,64 [0,50; 0,82] | 2,71 [2,41; 3,05] | 1,78 [1,54; 2,06] | 0,98 [0,80; 1,19] | 3 (0,03) |
| `pior_caso` | 5 | 10.000 | +21,4 | 0,68 [0,54; 0,86] | 1,51 [1,29; 1,77] | 1,31 [1,11; 1,55] | 1,01 [0,83; 1,23] | 0 (0,00) |
| `pior_caso` | 8 | 10.000 | +20,7 | 0,70 [0,55; 0,88] | 1,15 [0,96; 1,38] | 1,50 [1,28; 1,76] | 1,01 [0,83; 1,23] | 0 (0,00) |
| `pior_caso` | 12 | 5.000 | +20,7 | 0,66 [0,47; 0,93] | 0,80 [0,59; 1,09] | 1,48 [1,18; 1,85] | 0,96 [0,72; 1,27] | 0 (0,00) |

### Tabela 2.2. Poder (ganho verdadeiro do mundo)

Em `nulo_exato` e `nulo_heterogeneo` não há ganho a detectar, e a taxa é a de rejeição sem o deslocamento.

| Mundo | N | n | Ganho verdadeiro (pontos) | Os dois métodos (regra), 4% | Só Nadeau e Bengio, 4% | Só jackknife, 4% | Os dois métodos, 5% | Sem veredito, estudos (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nulo_exato` | 3 | 10.000 | -0,3 | 0,20 [0,13; 0,31] | 1,29 [1,09; 1,53] | 1,36 [1,15; 1,61] | 0,28 [0,19; 0,40] | 24 (0,24) |
| `nulo_exato` | 5 | 10.000 | -0,3 | 0,34 [0,24; 0,47] | 0,65 [0,51; 0,83] | 2,15 [1,88; 2,45] | 0,53 [0,41; 0,69] | 0 (0,00) |
| `nulo_exato` | 8 | 10.000 | -0,4 | 0,41 [0,30; 0,56] | 0,56 [0,43; 0,73] | 1,60 [1,37; 1,87] | 0,53 [0,41; 0,69] | 0 (0,00) |
| `nulo_exato` | 12 | 5.000 | -0,4 | 0,16 [0,08; 0,32] | 0,26 [0,15; 0,44] | 0,80 [0,59; 1,09] | 0,28 [0,17; 0,47] | 0 (0,00) |
| `nulo_heterogeneo` | 3 | 10.000 | -3,0 | 0,01 [0,00; 0,06] | 0,13 [0,08; 0,22] | 0,35 [0,25; 0,49] | 0,01 [0,00; 0,06] | 40 (0,40) |
| `nulo_heterogeneo` | 5 | 10.000 | -5,4 | 0,00 [0,00; 0,04] | 0,01 [0,00; 0,06] | 0,02 [0,01; 0,07] | 0,00 [0,00; 0,04] | 0 (0,00) |
| `nulo_heterogeneo` | 8 | 10.000 | -6,0 | 0,00 [0,00; 0,04] | 0,00 [0,00; 0,04] | 0,00 [0,00; 0,04] | 0,00 [0,00; 0,04] | 0 (0,00) |
| `nulo_heterogeneo` | 12 | 5.000 | -6,3 | 0,00 [0,00; 0,08] | 0,00 [0,00; 0,08] | 0,00 [0,00; 0,08] | 0,00 [0,00; 0,08] | 0 (0,00) |
| `entre_baixa` | 3 | 10.000 | +5,9 | 1,53 [1,31; 1,79] | 5,35 [4,93; 5,81] | 12,65 [12,01; 13,32] | 2,33 [2,05; 2,64] | 19 (0,19) |
| `entre_baixa` | 5 | 10.000 | +4,8 | 5,79 [5,35; 6,26] | 7,68 [7,17; 8,22] | 25,82 [24,97; 26,69] | 7,82 [7,31; 8,36] | 0 (0,00) |
| `entre_baixa` | 8 | 10.000 | +4,4 | 10,64 [10,05; 11,26] | 11,39 [10,78; 12,03] | 36,97 [36,03; 37,92] | 13,31 [12,66; 13,99] | 0 (0,00) |
| `entre_baixa` | 12 | 5.000 | +4,2 | 16,24 [15,24; 17,29] | 16,58 [15,57; 17,64] | 47,96 [46,58; 49,35] | 20,10 [19,01; 21,23] | 0 (0,00) |
| `entre_media` | 3 | 10.000 | +14,1 | 10,35 [9,77; 10,96] | 27,89 [27,02; 28,78] | 26,79 [25,93; 27,67] | 14,59 [13,91; 15,30] | 13 (0,13) |
| `entre_media` | 5 | 10.000 | +12,6 | 43,06 [42,09; 44,03] | 53,59 [52,61; 54,57] | 62,81 [61,86; 63,75] | 50,24 [49,26; 51,22] | 0 (0,00) |
| `entre_media` | 8 | 10.000 | +11,8 | 76,18 [75,34; 77,00] | 78,73 [77,92; 79,52] | 88,39 [87,75; 89,00] | 80,98 [80,20; 81,74] | 0 (0,00) |
| `entre_media` | 12 | 5.000 | +11,6 | 92,40 [91,63; 93,10] | 92,68 [91,92; 93,37] | 97,72 [97,27; 98,10] | 94,48 [93,81; 95,08] | 0 (0,00) |
| `entre_alta` | 3 | 10.000 | +43,9 | 59,68 [58,72; 60,64] | 79,18 [78,37; 79,96] | 68,18 [67,26; 69,09] | 68,95 [68,04; 69,85] | 6 (0,06) |
| `entre_alta` | 5 | 10.000 | +41,7 | 97,86 [97,56; 98,13] | 98,64 [98,39; 98,85] | 99,03 [98,82; 99,20] | 98,84 [98,61; 99,03] | 0 (0,00) |
| `entre_alta` | 8 | 10.000 | +40,8 | 100,00 [99,96; 100,00] | 100,00 [99,96; 100,00] | 100,00 [99,96; 100,00] | 100,00 [99,96; 100,00] | 0 (0,00) |
| `entre_alta` | 12 | 5.000 | +40,2 | 100,00 [99,92; 100,00] | 100,00 [99,92; 100,00] | 100,00 [99,92; 100,00] | 100,00 [99,92; 100,00] | 0 (0,00) |
| `pior_caso` | 3 | 10.000 | +23,1 | 7,65 [7,15; 8,19] | 16,24 [15,53; 16,98] | 24,78 [23,94; 25,64] | 10,56 [9,97; 11,18] | 3 (0,03) |
| `pior_caso` | 5 | 10.000 | +21,4 | 26,97 [26,11; 27,85] | 29,76 [28,87; 30,66] | 56,82 [55,85; 57,79] | 32,79 [31,88; 33,72] | 0 (0,00) |
| `pior_caso` | 8 | 10.000 | +20,7 | 57,70 [56,73; 58,67] | 57,85 [56,88; 58,81] | 89,98 [89,38; 90,55] | 65,53 [64,59; 66,46] | 0 (0,00) |
| `pior_caso` | 12 | 5.000 | +20,7 | 88,36 [87,44; 89,22] | 88,36 [87,44; 89,22] | 99,22 [98,94; 99,43] | 92,02 [91,24; 92,74] | 0 (0,00) |

"Sem veredito": estudos em que o programa não devolveu resultado (erro padrão igual a zero). Contam como não rejeição.

### Tabela 2.3. Teste t comum, sem correção da dependência, nos nulos da Tabela 2.1

Mesmos estudos simulados da Tabela 2.1 (mesmas sementes, piloto e sorteios). Teste t de uma amostra, unilateral, do programa de análise (`analise_do_estudo.ganho_frases_fixas`), que trata os ganhos dos participantes como independentes.

| Mundo | N | n | Nível 4%, % [Wilson 95%] | Nível 5%, % [Wilson 95%] |
|---|---:|---:|---:|---:|
| `nulo_exato` | 3 | 10.000 | 3,71 [3,36; 4,10] | 4,53 [4,14; 4,96] |
| `nulo_exato` | 5 | 10.000 | 3,31 [2,98; 3,68] | 4,44 [4,05; 4,86] |
| `nulo_exato` | 8 | 10.000 | 3,37 [3,03; 3,74] | 4,30 [3,92; 4,72] |
| `nulo_exato` | 12 | 5.000 | 3,24 [2,78; 3,77] | 4,24 [3,72; 4,83] |
| `nulo_heterogeneo` | 3 | 10.000 | 2,18 [1,91; 2,49] | 2,61 [2,32; 2,94] |
| `nulo_heterogeneo` | 5 | 10.000 | 2,90 [2,59; 3,25] | 3,39 [3,05; 3,76] |
| `nulo_heterogeneo` | 8 | 10.000 | 1,91 [1,66; 2,20] | 2,35 [2,07; 2,67] |
| `nulo_heterogeneo` | 12 | 5.000 | 1,80 [1,47; 2,21] | 2,28 [1,90; 2,73] |
| `entre_baixa` | 3 | 10.000 | 2,21 [1,94; 2,52] | 2,87 [2,56; 3,22] |
| `entre_baixa` | 5 | 10.000 | 2,75 [2,45; 3,09] | 3,55 [3,20; 3,93] |
| `entre_baixa` | 8 | 10.000 | 2,73 [2,43; 3,07] | 3,42 [3,08; 3,79] |
| `entre_baixa` | 12 | 5.000 | 2,70 [2,29; 3,19] | 3,54 [3,06; 4,09] |
| `entre_media` | 3 | 10.000 | 5,02 [4,61; 5,47] | 6,33 [5,87; 6,82] |
| `entre_media` | 5 | 10.000 | 6,39 [5,93; 6,89] | 7,69 [7,18; 8,23] |
| `entre_media` | 8 | 10.000 | 7,62 [7,12; 8,16] | 9,11 [8,56; 9,69] |
| `entre_media` | 12 | 5.000 | 7,14 [6,46; 7,89] | 8,42 [7,68; 9,22] |
| `entre_alta` | 3 | 10.000 | 13,32 [12,67; 14,00] | 15,37 [14,68; 16,09] |
| `entre_alta` | 5 | 10.000 | 12,72 [12,08; 13,39] | 14,15 [13,48; 14,85] |
| `entre_alta` | 8 | 10.000 | 13,25 [12,60; 13,93] | 14,59 [13,91; 15,30] |
| `entre_alta` | 12 | 5.000 | 12,76 [11,86; 13,71] | 14,52 [13,57; 15,52] |
| `pior_caso` | 3 | 10.000 | 5,13 [4,71; 5,58] | 6,01 [5,56; 6,49] |
| `pior_caso` | 5 | 10.000 | 4,14 [3,77; 4,55] | 5,08 [4,67; 5,53] |
| `pior_caso` | 8 | 10.000 | 4,25 [3,87; 4,66] | 5,17 [4,75; 5,62] |
| `pior_caso` | 12 | 5.000 | 3,40 [2,93; 3,94] | 4,38 [3,85; 4,98] |

## Apêndice A. Outras simulações deste repositório

Os números delas não estão neste arquivo. O Protocolo detalhado, seção 8, diz onde cada semente é citada; as tabelas estão no `resultados/tabelas.md` de cada pasta.

| Semente raiz | Programa | Réplicas por célula | Arquivos de resultado |
|---|---|---|---|
| 20261004 | `simulacoes/h1/a_h1.py` | 5.000 | `simulacoes/h1/resultados/alternativas_S*.json` (5) |
| 20261008 | `simulacoes/h1/frases_como_amostra.py` | 4.000 | `simulacoes/h1/resultados/frases_como_amostra.json` (1) |
| 20261009 | `simulacoes/h1/frases_faltantes.py` | 2.000 | `simulacoes/h1/resultados/frases_faltantes.json` (1) |
| 20261006 | `simulacoes/sequencia/sequencia_completa.py` | 10.000 | `simulacoes/sequencia/resultados/a[0-9]*.json` (4) |
| 202611161 | `simulacoes/h1/misturas_media_nula.py` | 20.000 | `simulacoes/h1/resultados/misturas_media_nula.json` (1) |
| 202611162 | `simulacoes/h1/frases_seis_ou_mais.py` | 4.000 | `simulacoes/h1/resultados/frases_seis_ou_mais.json` (1) |
| 20261116 | `simulacoes/entre_pessoas_sorteio/sorteio_doadores.py` | 150 | `simulacoes/entre_pessoas_sorteio/sorteio_doadores.json` (1) |

## Apêndice B. Como refazer as simulações

Rodar a partir da pasta de cada programa, com o ambiente de `simulacoes/requirements.txt`. Os argumentos abaixo são os registrados nos arquivos de resultado. Os comandos gravam em `/tmp`, e os arquivos publicados em `resultados/` ficam como referência; compare cada arquivo novo com o publicado de mesmo nome com `python ../conferir_simulacao.py <novo> <publicado>`. O tempo registrado dos 57 arquivos soma 6,0 horas na máquina que os produziu.

```
cd simulacoes/h1
python a_nivel.py S1 20000 /tmp/nivel_S1.json
python a_nivel.py S2 20000 /tmp/nivel_S2.json
python a_nivel.py S3 20000 /tmp/nivel_S3.json
python a_nivel.py S4 20000 /tmp/nivel_S4.json
python a_nivel.py S5 20000 /tmp/nivel_S5.json
python a_nivel.py S6 20000 /tmp/nivel_S6.json
python a_nivel.py S7 20000 /tmp/nivel_S7.json
python a_nivel.py S8 20000 /tmp/nivel_S8.json
python a_nivel.py S9 20000 /tmp/nivel_S9.json

cd ../entre_pessoas
mkdir -p /tmp/t_comum
python h1b_igualado_dois_metodos.py nulo_exato 3 10000 /tmp/nulo_exato_N3.json 2000
python h1b_igualado_dois_metodos.py nulo_exato 5 10000 /tmp/nulo_exato_N5.json 2000
python h1b_igualado_dois_metodos.py nulo_exato 8 10000 /tmp/nulo_exato_N8.json 2000
python h1b_igualado_dois_metodos.py nulo_exato 12 5000 /tmp/nulo_exato_N12.json 2000
python h1b_igualado_dois_metodos.py nulo_heterogeneo 3 10000 /tmp/nulo_heterogeneo_N3.json 2000
python h1b_igualado_dois_metodos.py nulo_heterogeneo 5 10000 /tmp/nulo_heterogeneo_N5.json 2000
python h1b_igualado_dois_metodos.py nulo_heterogeneo 8 10000 /tmp/nulo_heterogeneo_N8.json 2000
python h1b_igualado_dois_metodos.py nulo_heterogeneo 12 5000 /tmp/nulo_heterogeneo_N12.json 2000
python h1b_igualado_dois_metodos.py entre_baixa 3 10000 /tmp/entre_baixa_N3.json 2000
python h1b_igualado_dois_metodos.py entre_baixa 5 10000 /tmp/entre_baixa_N5.json 2000
python h1b_igualado_dois_metodos.py entre_baixa 8 10000 /tmp/entre_baixa_N8.json 2000
python h1b_igualado_dois_metodos.py entre_baixa 12 5000 /tmp/entre_baixa_N12.json 2000
python h1b_igualado_dois_metodos.py entre_media 3 10000 /tmp/entre_media_N3.json 2000
python h1b_igualado_dois_metodos.py entre_media 5 10000 /tmp/entre_media_N5.json 2000
python h1b_igualado_dois_metodos.py entre_media 8 10000 /tmp/entre_media_N8.json 2000
python h1b_igualado_dois_metodos.py entre_media 12 5000 /tmp/entre_media_N12.json 2000
python h1b_igualado_dois_metodos.py entre_alta 3 10000 /tmp/entre_alta_N3.json 2000
python h1b_igualado_dois_metodos.py entre_alta 5 10000 /tmp/entre_alta_N5.json 2000
python h1b_igualado_dois_metodos.py entre_alta 8 10000 /tmp/entre_alta_N8.json 2000
python h1b_igualado_dois_metodos.py entre_alta 12 5000 /tmp/entre_alta_N12.json 2000
python h1b_igualado_dois_metodos.py pior_caso 3 10000 /tmp/pior_caso_N3.json 2000
python h1b_igualado_dois_metodos.py pior_caso 5 10000 /tmp/pior_caso_N5.json 2000
python h1b_igualado_dois_metodos.py pior_caso 8 10000 /tmp/pior_caso_N8.json 2000
python h1b_igualado_dois_metodos.py pior_caso 12 5000 /tmp/pior_caso_N12.json 2000
python t_comum_igualado.py nulo_exato 3 10000 /tmp/t_comum/nulo_exato_N3.json 2000
python t_comum_igualado.py nulo_exato 5 10000 /tmp/t_comum/nulo_exato_N5.json 2000
python t_comum_igualado.py nulo_exato 8 10000 /tmp/t_comum/nulo_exato_N8.json 2000
python t_comum_igualado.py nulo_exato 12 5000 /tmp/t_comum/nulo_exato_N12.json 2000
python t_comum_igualado.py nulo_heterogeneo 3 10000 /tmp/t_comum/nulo_heterogeneo_N3.json 2000
python t_comum_igualado.py nulo_heterogeneo 5 10000 /tmp/t_comum/nulo_heterogeneo_N5.json 2000
python t_comum_igualado.py nulo_heterogeneo 8 10000 /tmp/t_comum/nulo_heterogeneo_N8.json 2000
python t_comum_igualado.py nulo_heterogeneo 12 5000 /tmp/t_comum/nulo_heterogeneo_N12.json 2000
python t_comum_igualado.py entre_baixa 3 10000 /tmp/t_comum/entre_baixa_N3.json 2000
python t_comum_igualado.py entre_baixa 5 10000 /tmp/t_comum/entre_baixa_N5.json 2000
python t_comum_igualado.py entre_baixa 8 10000 /tmp/t_comum/entre_baixa_N8.json 2000
python t_comum_igualado.py entre_baixa 12 5000 /tmp/t_comum/entre_baixa_N12.json 2000
python t_comum_igualado.py entre_media 3 10000 /tmp/t_comum/entre_media_N3.json 2000
python t_comum_igualado.py entre_media 5 10000 /tmp/t_comum/entre_media_N5.json 2000
python t_comum_igualado.py entre_media 8 10000 /tmp/t_comum/entre_media_N8.json 2000
python t_comum_igualado.py entre_media 12 5000 /tmp/t_comum/entre_media_N12.json 2000
python t_comum_igualado.py entre_alta 3 10000 /tmp/t_comum/entre_alta_N3.json 2000
python t_comum_igualado.py entre_alta 5 10000 /tmp/t_comum/entre_alta_N5.json 2000
python t_comum_igualado.py entre_alta 8 10000 /tmp/t_comum/entre_alta_N8.json 2000
python t_comum_igualado.py entre_alta 12 5000 /tmp/t_comum/entre_alta_N12.json 2000
python t_comum_igualado.py pior_caso 3 10000 /tmp/t_comum/pior_caso_N3.json 2000
python t_comum_igualado.py pior_caso 5 10000 /tmp/t_comum/pior_caso_N5.json 2000
python t_comum_igualado.py pior_caso 8 10000 /tmp/t_comum/pior_caso_N8.json 2000
python t_comum_igualado.py pior_caso 12 5000 /tmp/t_comum/pior_caso_N12.json 2000
```

## Apêndice C. Arquivos de entrada

SHA-256 de cada arquivo lido para montar este documento.

| Arquivo | SHA-256 |
|---|---|
| `simulacoes/h1/resultados/nivel_S1.json` | `3271044961dacb1debd1886f6bc3aae7b164d757a4271d25a1bbcdd9f208b0d5` |
| `simulacoes/h1/resultados/nivel_S2.json` | `6c98be5ed8a0ec1f05726cedc0d234da79f7f865bf70a5b23f8a7ffb826bb64d` |
| `simulacoes/h1/resultados/nivel_S3.json` | `602b04a5e8bf52d60ec213c1b871e317d57679c14ce16ec4ef796a9dc09031f6` |
| `simulacoes/h1/resultados/nivel_S4.json` | `33047d311067163757f6c496ab52552f14622c1362360fb9bbc3d230e5546b01` |
| `simulacoes/h1/resultados/nivel_S5.json` | `dabbcd1092881532201a65339bb407b76f37a5c0256c93b3465d1b5db0ece082` |
| `simulacoes/h1/resultados/nivel_S6.json` | `6dc6236e3f3810f7deea23f0121ba89b43950cf7ff80a70ab0763686e2eb1da6` |
| `simulacoes/h1/resultados/nivel_S7.json` | `bda2d9413126a2bc3ceaaacded747deb02e1d5f23e23f906123485c9a56eb0a8` |
| `simulacoes/h1/resultados/nivel_S8.json` | `85bc92e9fe38da3094b61c6df10a5927b1ca9bfc059d5493ab01e4f672240dff` |
| `simulacoes/h1/resultados/nivel_S9.json` | `fb8614202bf80f1b40c8daedffc95a2b0e6f4169444f0c9f58e06b3ff6635e37` |
| `simulacoes/entre_pessoas/resultados/entre_alta_N12.json` | `431ee3753831b272ecb0e600df807448bd84e4af96bac20c78158ebff2e34c99` |
| `simulacoes/entre_pessoas/resultados/entre_alta_N3.json` | `d13943c9094df99cd0290d08881cfef20638e5690caaa8f6a08c3451bffbdd5f` |
| `simulacoes/entre_pessoas/resultados/entre_alta_N5.json` | `89cf00acf51dc99ea0e47f007cbf1398314066123d6736760b46dd1691002905` |
| `simulacoes/entre_pessoas/resultados/entre_alta_N8.json` | `0e0e066b8b6aa6254833e51eac2ad202f46894b5184ed25114e9ff12959b5be3` |
| `simulacoes/entre_pessoas/resultados/entre_baixa_N12.json` | `f294df0acb3032c4e96b657c5526dc1cbad0e953cf58924a9328bdf1f2aeabf8` |
| `simulacoes/entre_pessoas/resultados/entre_baixa_N3.json` | `ea39e7ff4d272a208d7b2d2f01a9324faf0f23d0c6e90568bb13a780c04a0377` |
| `simulacoes/entre_pessoas/resultados/entre_baixa_N5.json` | `bf724dd4200500a9149174efa2d214ac54973de03be4e8fb876f421db5ac6c6e` |
| `simulacoes/entre_pessoas/resultados/entre_baixa_N8.json` | `e4e50cb8503fad2b9777f7ba803587ad6dbe198a8128cc0a07ece0b194463670` |
| `simulacoes/entre_pessoas/resultados/entre_media_N12.json` | `ad4ed24092f9230fa3bca2b364a0803d31a231292908d9cadea9214f7a2e00b4` |
| `simulacoes/entre_pessoas/resultados/entre_media_N3.json` | `3a7088393d46fcabd385f17e3d51ada6b6975cd439b49d96b781a8a3c7adf4ca` |
| `simulacoes/entre_pessoas/resultados/entre_media_N5.json` | `0aa7d50aca75de279914dc1efaf256ee467acd57cc86e993e12b498ce108f995` |
| `simulacoes/entre_pessoas/resultados/entre_media_N8.json` | `bab39a46724a9ecebd6f12c4815211dcd8e41c2e9b4edd1cc74f318afe484eb4` |
| `simulacoes/entre_pessoas/resultados/nulo_exato_N12.json` | `4da5451a8c6c737eeab05032568f67197776e575a969d3090ac5a030d40b537d` |
| `simulacoes/entre_pessoas/resultados/nulo_exato_N3.json` | `eccfec293e8db96d6126744fecb6bc82fd1913bdc610d82db43fac117a6dff47` |
| `simulacoes/entre_pessoas/resultados/nulo_exato_N5.json` | `f19b224c6af63e367585335383108d7ae5473c174b9aaf5fd658b80206245c11` |
| `simulacoes/entre_pessoas/resultados/nulo_exato_N8.json` | `9fd2303371f6d409ea42638c6eb1ec6ffb4e982dcad2c00aedcf4e2edc22bbea` |
| `simulacoes/entre_pessoas/resultados/nulo_heterogeneo_N12.json` | `3a9cf999c7c7d9b9450a18c5649f8b799229d5be8f143f3cbe75562fc9d76b46` |
| `simulacoes/entre_pessoas/resultados/nulo_heterogeneo_N3.json` | `254c110e18b5a7637b7832c7338901b632fe7c78d5bb958fa757f5778d0588ef` |
| `simulacoes/entre_pessoas/resultados/nulo_heterogeneo_N5.json` | `5624bdb914d00faaa9e35db55dd1062cd398453b19fa790768214ac5330a6d1c` |
| `simulacoes/entre_pessoas/resultados/nulo_heterogeneo_N8.json` | `3687d0b580543b7c62afe9b28a49ed476143012400a933ede395f0db89cf6f86` |
| `simulacoes/entre_pessoas/resultados/pior_caso_N12.json` | `949d3f9756bd1396d068847414e3c43c961c29f1e39e1436f83e6dd690c0e900` |
| `simulacoes/entre_pessoas/resultados/pior_caso_N3.json` | `c648776d755e51be46cc4729b7dfba08595f1d12ba2b46c6a508eecad4337dbe` |
| `simulacoes/entre_pessoas/resultados/pior_caso_N5.json` | `4a360977d286006f57ce32992a355c53691be536b40d9f3cebb33c5b7a34da61` |
| `simulacoes/entre_pessoas/resultados/pior_caso_N8.json` | `a027989ad57eb2b71574e9a2182645662c07c355cb57bf8d51f7007a71e98c19` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_alta_N12.json` | `6d11e620599bf06c208386b457e925a901b7faf887e40630e4bf22ce641ba07c` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_alta_N3.json` | `a440feea91050b931fae3ba31914225a679d7f451fd64b18972e5ae6bf40c696` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_alta_N5.json` | `383caf1482b80627aa2e4140c5051f99bcc487dba83fffd08d40c413b636eebe` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_alta_N8.json` | `704559b6e263b5540909d83b7f6fdd03000eedf2a0a2617d993ac8597836f87b` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_baixa_N12.json` | `4ac8d6ef0f6e43384422fd7c92bf386f3ba511cf1b46041b1f5e86744327dd93` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_baixa_N3.json` | `9e8dc5af11e6c5af8eebfe1bec34263ecb0ee5125f4d9d7c9b2c3fa04ced2950` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_baixa_N5.json` | `94b922204cb757d6bce66291e857ba927325ceff1c6f0ed5078d7f592302fbd5` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_baixa_N8.json` | `adca08fee1a30c44bc1580b64428665479506ee4f7a0c93583735e6cf09c6b25` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_media_N12.json` | `c511bee651718b7e97ae339321d9ebb54ad9468d9fe61881d3377bd3bebe817c` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_media_N3.json` | `1a79cbf0ffac721b1e7044ad8d0a7696385886c4ab38bd65d54aa420df783b4e` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_media_N5.json` | `55dd7c2182e0882b231b28886d836bc63e1ddd276a0562a132a5e87ac8363feb` |
| `simulacoes/entre_pessoas/resultados/t_comum/entre_media_N8.json` | `482492b7a8048f957779c8ed418b9fa7f4de67ae8f764a838bc3b1c3ef091e56` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_exato_N12.json` | `2104bec1970a0f9b7af5d539a537c5a35b141e28ece73aa78db2d98c84d55c11` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_exato_N3.json` | `34db92d66df96b787ce4df880204c41fbcec0496a9f02614600e193d8c23dcdd` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_exato_N5.json` | `cf2d9b6867fc17535c1904edd6bf76e5eb59905402c8387c8a6810780f20b0d9` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_exato_N8.json` | `98fc21ccc4ea36e8201c0830e94d1b1fc5ef60ea29d0d0228ced22e16fb03326` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_heterogeneo_N12.json` | `16acecb194b0aef8dff5b54345a7e0d47fc766f1278f06e19129b8871386b1b2` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_heterogeneo_N3.json` | `a4f0aae482084ce265cdbcd68e73af28ea27ae3814d6a21f5f9b611b60544b13` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_heterogeneo_N5.json` | `60a8a185ca6045b862a190acb527e27782330033a3307f7335c5640683b527d2` |
| `simulacoes/entre_pessoas/resultados/t_comum/nulo_heterogeneo_N8.json` | `ffe2f15971121a56aced1efa0c989dd4df5c39284813731fafeb30b8c3d5b99e` |
| `simulacoes/entre_pessoas/resultados/t_comum/pior_caso_N12.json` | `601f223805a008eb0eb53864d536b04eaa8502d325bb58bf5aa03a99d2f6f9d4` |
| `simulacoes/entre_pessoas/resultados/t_comum/pior_caso_N3.json` | `d374f912bc7a392828c3b7f69af2b8105082129ac86a0f965bc6df5d698270a8` |
| `simulacoes/entre_pessoas/resultados/t_comum/pior_caso_N5.json` | `9bf0aa8b1444cbaccc8c11f923c32f4073aebc58dba1bb5da333f72333cbfdfc` |
| `simulacoes/entre_pessoas/resultados/t_comum/pior_caso_N8.json` | `49b78ba4402530f04d2fe07c0018e1bf698d728caeeb14bbd97740470e89da2a` |
