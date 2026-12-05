"""Chaves congeladas da análise, constantes da hipótese 1 e conferências contra o
config.yaml.
"""
import hashlib
import json
import os
import sys


PASTA_DA_ANALISE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAIZ = os.path.dirname(PASTA_DA_ANALISE)


N_FRASES = 12

ACASO = 1.0 / N_FRASES

SEMENTE = 20260921

# Nível do intervalo individual de cada participante (campo 18): 95%.
NIVEL_DO_IC = 0.95

# Cada chave nomeia uma regra registrada ou um valor que a análise usa. A cópia congelada é
# `analise/chaves.json`; o hash dela vai para o resultado.
CHAVES = {
    # Frase avaliável (campo 20): pelo menos três gravações de teste válidas.
    "n_min_por_frase": 3,
    # Elegibilidade (campo 20): pelo menos quatro frases avaliáveis.
    "min_frases_no_grupo": 4,
    # A configuração do Personalizado é escolhida por participante, entre as quatro da lista, na
    # ordem que desempata (campo 15). Quem executa é `src/selecao.py`.
    "selecao": "por_participante",
    "grade_de_configuracoes": "12:knn_k1,12:regressao_logistica,18:knn_k1,18:regressao_logistica",
    "replicas_permutacao": 0,
    # Reamostragem em dois estágios do intervalo individual (Protocolo, seções 3 e 7): 600
    # réplicas, semente 20260925 combinada com o código do participante.
    "replicas_bootstrap_duplo": 600,
    "semente_bootstrap_duplo": 20260925,
    # Hipótese 2: 20.000 permutações de Freedman e Lane (campo 18).
    "replicas_permutacao_h2": 20000,
    # Intervalo individual (campo 18): Wald com graus de liberdade de Welch-Satterthwaite. A
    # reamostragem em dois estágios é sensibilidade descritiva (Protocolo, seção 7).
    "metodo_do_intervalo": "wald_gl_efetivos",
    "metodo_do_intervalo_sensibilidade": "bootstrap_duplo",
    # Oito das doze frases têm bloco de consistência (campo 07); 0 desliga a conferência.
    "frases_de_consistencia": 8,
    # Hipótese 2 (campos 18, 19 e 20): acerto da célula como proporção.
    "metodo_da_h2": "freedman_lane_proporcao",
    "h2_minimo_de_frases_com_indice": 4,
    # As três sensibilidades da hipótese 2 (campo 20), cada uma num arquivo `pessoa,frase,valor`
    # no diretório de dados; arquivo ausente deixa a sensibilidade "não executada". A sessão do
    # bloco é a covariável de célula (campo 18; Protocolo, seção 7).
    "sensibilidade_h2_sessao_do_bloco": "h2_sessao_do_bloco_por_celula.csv",
    # Só blocos completos (campos 17 e 20): repetições válidas do bloco de cada célula.
    "h2_repeticoes_do_bloco": "h2_repeticoes_do_bloco_por_celula.csv",
    # Critério do marco de voz para o começo da fala (campos 17 e 20): o índice de cada célula
    # recalculado com ele, no mesmo formato.
    "h2_indice_marco_de_voz": "h2_indice_marco_de_voz_por_celula.csv",
    # Hipótese 1c (campos 03, 15 e 20): escolha forçada entre as doze frases. As três versões da
    # nota decidem juntas: o valor p da 1c é o maior dos três valores p unilaterais.
    "h1c_versoes_da_nota": "soma,media_por_token,calibrada_silencio",
    "h1c_regra": "maior_dos_tres_p_unilaterais_decide_a_1c",
    "h1c_referencia_de_silencio": "silencio_digital_30s_uma_vez_por_sequencia",
    # A análise confere `condicoes.whisper_forcado.ligado` do config.yaml contra esta chave.
    "h1c_escolha_forcada_ligada": True,
    # Duas grafias por frase; a frase recebe a maior nota entre as duas. O SHA-256 é o das 24
    # sequências no texto de `src.escolha_forcada.texto_das_sequencias`.
    "h1c_grafias": "como_escrita,maiuscula_e_ponto",
    "h1c_agregacao_das_grafias": "maior_nota_por_rotulo_e_gravacao",
    "h1c_sha256_das_sequencias":
        "93a05e4d52a6b1230e8c5d34d344f774a4df9f741b714e23fae7b1184d6a6bbf",
    # As 24 listas de tokens e o SHA-256 delas (Protocolo, seção 6) são medidos com o
    # tokenizador do executor da escolha forçada antes do congelamento; o valor fica só no
    # arquivo congelado (`CHAVES_SO_NO_ARQUIVO`).
    # Hipótese 1 (campos 03 e 20): Holm a 4% unilateral sobre a 1a e a 1b; a 1c a 4%, só com as
    # duas sustentadas; menos de três elegíveis, sem veredito. As constantes `ALFA_DA_H1` e
    # `N_MINIMO_DA_H1` executam os valores, e a análise recusa rodar se discordarem das chaves.
    "h1_alfa_unilateral": 0.04,
    "h1_n_minimo_para_veredito": 3,
    "h1_multiplicidade": "holm_4pct_sobre_1a_e_1b_depois_1c_a_4pct_so_com_as_duas_sustentadas",
    "h1_intervalos_relatados": "92_nas_partes_com_veredito_95_nas_partes_sem_veredito",
    "h1_rotulo_de_n_pequeno": "preliminar_nesta_amostra_de_3_a_7_sem_rotulo_com_8_ou_mais",
    "h1_testes_de_apoio": "permutacao_de_sinais_ao_lado_sem_decidir",
    # Hipótese 1b (campos 15, 18 e 22): Personalizado contra o Entre-pessoas igualado, em vinte
    # sorteios com a semente do estudo; teste com o maior de dois erros-padrão.
    "h1b_comparador": "entre_pessoas_igualado",
    "h1b_igualado_contagem": "por_frase_e_sessao_igual_ao_personalizado",
    "h1b_igualado_sorteios": 20,
    "h1b_igualado_semente": 20260921,
    "h1b_regra": "nadeau_bengio_e_jackknife_por_participante",
    "h1b_fator_nadeau_bengio": "1/N+1/(N-1)",
    "h1b_valor_p": "maior_entre_nadeau_bengio_e_jackknife",
    "h1b_igualado_faltante": "reduz_os_dois_ate_zero_sem_reposicao_pareado_por_sorteio",
    "h1b_igualado_minimo_por_celula": "nenhum_os_dois_lados_ate_zero",
    "h1b_igualado_configuracao": "saida_de_um_doador_por_vez_na_quantidade_igualada_com_o_sorteio_registrado",
    "h1b_ordem": "sempre_calculada_veredito_pelo_holm_qualquer_que_seja_a_1a",
    "h1b_sorteios_relatados": "cada_sorteio_e_a_media",
    "h1b_igualado_sorteio": "mesmos_doadores_por_sessao_permutacao_por_sorteio_e_sessao",
    # Verificação da regra dos dois métodos (campo 18; Protocolo, seção 8): os parâmetros são os
    # de `scripts/verificar_regra_dois_metodos.py`. O resultado dela fica só no arquivo
    # congelado (`CHAVES_SO_NO_ARQUIVO`).
    "verificacao_dois_metodos_semente": 20261120,
    "verificacao_dois_metodos_replicas": 2000,
    "verificacao_dois_metodos_piloto": 2000,
    "verificacao_dois_metodos_criterio": "taxa_observada_a_4pct_acima_de_5pct_em_alguma_celula_nula",
    "verificacao_dois_metodos_camadas": "iguais_os_mesmos_vetores_nas_camadas_12_e_18",
    "verificacao_dois_metodos_sementes": "SeedSequence_semente_celula_0_no_piloto_e_1_nas_replicas",
    # Entre-pessoas completo (campo 23, item 8): exploratório, sem valor p e sem veredito.
    "entre_pessoas_completo_papel": "exploratorio_sem_valor_p_e_sem_veredito",
    # Empate na maior nota (campo 20): com k frases empatadas, a gravação vale 1/k se a correta
    # está entre elas e zero se não está.
    "empate": "credito_fracionario_1_sobre_k",
    # Frase avaliável e elegibilidade (campo 20).
    "frase_avaliavel": "tres_gravacoes_de_teste_validas_sem_exigencia_de_treino",
    "elegibilidade_h1": "treino_feito_teste_nas_sessoes_5_e_6_generico_e_4_frases",
    # Campo 23: dezenove itens, nenhum com valor p. As sensibilidades da hipótese 1 são os itens
    # 2 a 7, numa tabela por parte, na ordem registrada.
    "campo_23": "dezenove_itens_sem_valor_p",
    "sensibilidades_da_h1": "itens_2_a_7_frase_ausente_pelo_menor_ganho_marcadas_num_so_filtro",
    "sensibilidade_configuracao_padrao": "primeira_da_lista_para_todos_sem_decidir",
    # Campo 23, item 14: só o número de participantes por sistema do aparelho, local das sessões
    # e categoria do serviço, sem média, sem valor por participante, sem estratos e sem teste.
    # Todos entram nas hipóteses 1 e 2, qualquer que seja o aparelho.
    "servico_plataforma_e_local": "agregado_por_categoria_sem_valor_por_participante",
    # O alvo de cada gravação é a frase pedida; o estudo não confere se o adolescente produziu
    # outra das doze (campo 16).
    "desvio_de_producao": "nao_conferido_o_alvo_e_sempre_a_frase_pedida",
    # Ordem das frases e divisão do bloco de consistência (campo 08; Protocolo, seção 3).
    # Executadas por `src/agenda.py`.
    "ordem_das_frases": "random_Random_texto_shuffle_rotulos_alfabeticos_repeticoes_juntas",
    "ordem_das_frases_semente": "{semente_do_sorteio}|{pessoa}|sessao{N}",
    "consistencia_divisao_entre_sessoes":
        "escolha_clinica_ou_shuffle_{semente_do_sorteio}|{pessoa}_metades_na_ordem_das_sessoes",
    "ordem_retomada": "mesma_ordem_primeira_pendente_contada_por_sessao_e_frase_no_banco",
    # Sorteios de 20% da segunda escuta e da marcação manual (campo 08; Protocolo, seção 3).
    # Executados por `src/conferencia_humana.py`.
    "conferencia_20_sementes": "afi-2026|escuta20|{codigo};afi-2026|onset20|{codigo}",
    "conferencia_20_derivacao": "sha256_utf8_8_primeiros_bytes_big_endian_random_Random_sample",
    "conferencia_20_amostra": "por_participante_ordem_lexicografica_sem_reposicao_teto_20pct_min_1",
    # Sem duas gravações válidas de cada frase em cada sessão de treino, o Personalizado usa a
    # primeira configuração da lista (campo 15). Executada por `src/selecao.py`.
    "selecao_sem_cobertura":
        "primeira_da_lista_com_motivo_se_alguma_frase_tiver_menos_de_2_validas_numa_sessao_de_treino",
    # Classe 2 (campo 21; Protocolo, seção 1). Executada por `src/conferencia_humana.py`.
    "escuta_classe_2":
        "ficha_de_3_itens_e_marca_incerta_segunda_escuta_dos_20pct_e_das_incertas",
    # Classe 1 (campo 21), os mesmos valores do config.yaml. A gravação com mais de 10 s de
    # som fica na análise (classe 3) e é contada.
    "classe_1_saturacao_fracao_maxima": 0.001,
    "classe_1_fala_cortada_folga_minima_inicio_s": 0.1,
    "classe_1_fala_cortada_folga_minima_fim_s": 0.1,
    "classe_3_duracao_contada_acima_de_s": 10,
    # Revisões e SHA-256 dos pesos (Protocolo, seção 6); a carga recusa pesos diferentes
    # (`src/identidade_dos_pesos.py`).
    "pesos_xlsr53_revisao": "c3f9d884181a224a6ac87bf8885c84d1cff3384f",
    "pesos_xlsr53_sha256_dos_tensores": "9f7863587e4a2a77e40d66745e41f6820bbad95320466b0e07fdb07095901dff",
    "pesos_whisper_revisao": "08e178d48790749d25932bbc082711ddcfdfbc4f",
    "pesos_whisper_sha256_dos_arquivos": "b4ffdc08b46c4f51f369a7b3af94d7408b0ae898451f6c5e7a5798143ef7171c",
    "pesos_vad_sha256_dos_tensores": "6d939b3e09ac660b64b825ba75d2271e52c48df240ddc454d6bb25c7111ac50a",
    "large_v3_revisao": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "large_v3_sha256_dos_arquivos": "c513112f5ddf9bebb186bd2b093d7af452126692003cbeeb4bf92c0e0f8324bf",
    # Genérico e escolha forçada (campo 15; Protocolo, seção 6).
    "generico_tipo_de_computo": "float32",
    "regra_do_detector_de_voz": "fixo_sem_detector_na_principal_e_no_large_v3_com_detector_na_sensibilidade",
    "escolha_forcada_executor": "openai_whisper_pytorch_float32_cpu_checkpoint_medium",
    "escolha_forcada_janela": "pad_30s_mais_longa_so_os_primeiros_30s_contadas",
}

# Chaves de regra com uma só implementação: a análise recusa rodar com outro valor.
REGRAS_COM_UMA_IMPLEMENTACAO = {k: CHAVES[k] for k in (
    "h1c_grafias", "h1c_agregacao_das_grafias", "h1_testes_de_apoio", "campo_23",
    "sensibilidades_da_h1", "servico_plataforma_e_local", "desvio_de_producao",
    "ordem_das_frases", "ordem_das_frases_semente", "consistencia_divisao_entre_sessoes",
    "ordem_retomada", "conferencia_20_sementes", "conferencia_20_derivacao",
    "conferencia_20_amostra", "h1_multiplicidade", "h1b_valor_p", "h1_rotulo_de_n_pequeno",
    "selecao_sem_cobertura", "sensibilidade_configuracao_padrao", "escuta_classe_2",
    "frase_avaliavel", "elegibilidade_h1", "empate", "metodo_do_intervalo",
    "metodo_do_intervalo_sensibilidade", "h1b_comparador", "h1b_regra",
    "h1b_fator_nadeau_bengio", "h1b_ordem", "h1b_igualado_faltante",
    "h1b_igualado_configuracao", "h1b_igualado_contagem", "h1b_igualado_sorteio",
    "entre_pessoas_completo_papel", "h1c_regra", "h1c_versoes_da_nota",
    "regra_do_detector_de_voz", "generico_tipo_de_computo", "escolha_forcada_executor",
    "escolha_forcada_janela")}

# Chaves cujo valor é medido antes do congelamento. Enquanto a marca estiver no valor, o
# programa que o usa recusa rodar.
MARCA_A_PREENCHER = "A PREENCHER"

CHAVES_COM_VALOR_A_PREENCHER = (
    "classe_1_saturacao_fracao_maxima", "classe_1_fala_cortada_folga_minima_inicio_s",
    "classe_1_fala_cortada_folga_minima_fim_s", "classe_3_duracao_contada_acima_de_s",
    "pesos_xlsr53_revisao", "pesos_xlsr53_sha256_dos_tensores", "pesos_whisper_revisao",
    "pesos_whisper_sha256_dos_arquivos", "pesos_vad_sha256_dos_tensores")


def marcas_a_preencher(chaves):
    """As chaves de valor ainda marcadas como a preencher, na ordem declarada."""
    return [k for k in CHAVES_COM_VALOR_A_PREENCHER
            if isinstance(chaves.get(k), str) and MARCA_A_PREENCHER in chaves[k]]


def conferir_regras_com_uma_implementacao(chaves):
    """Recusa rodar se uma chave de regra pede valor que o programa não implementa."""
    diferentes = sorted(k for k, v in REGRAS_COM_UMA_IMPLEMENTACAO.items()
                        if chaves.get(k) != v)
    if diferentes:
        raise ValueError(
            "chave(s) {} com valor que o programa não implementa ({}); a única "
            "implementação é {}".format(
                ", ".join(diferentes),
                "; ".join("{}={!r}".format(k, chaves.get(k)) for k in diferentes),
                "; ".join("{}={!r}".format(k, REGRAS_COM_UMA_IMPLEMENTACAO[k])
                          for k in diferentes)))

METODOS_DA_H2 = ("freedman_lane_proporcao",)

# Com menos de oito participantes, a hipótese 2 sai sem valor p (campo 20).
MINIMO_DE_PARTICIPANTES = 8

ARQUIVO_DAS_CHAVES = os.path.join(PASTA_DA_ANALISE, "chaves.json")

# Chaves cujo valor só existe em `analise/chaves.json`, não no programa: as que se preenchem no
# congelamento. O resultado da verificação da regra dos dois métodos ("pendente", "aprovada" ou
# "reprovada: <motivo>"; pendente ou reprovada, a 1b não recebe veredito;
# `h1.estado_da_verificacao_dos_dois_metodos` confere o valor) e o SHA-256 das listas de tokens
# da escolha forçada. A verificação carrega este arquivo; com os valores fora dele, preenchê-los
# não muda a identidade dela (Protocolo, seção 8). Os valores entram nas chaves da execução por
# `pendencias.chaves_do_programa`; nenhum valor de `CHAVES` fica a preencher.
CHAVES_SO_NO_ARQUIVO = ("h1b_verificacao_dos_dois_metodos", "h1c_sha256_das_listas_de_tokens")

MODOS = ("pre_registrado", "em_verificacao", "exploratorio")


def chaves_congeladas(caminho=ARQUIVO_DAS_CHAVES):
    """(chaves do arquivo, sha256 do arquivo). Recusa se o arquivo discorda de `CHAVES`."""
    with open(caminho, "rb") as f:
        bruto = f.read()
    congeladas = json.loads(bruto.decode("utf-8"))
    faltam = sorted((set(CHAVES) | set(CHAVES_SO_NO_ARQUIVO)) - set(congeladas))
    sobram = sorted(set(congeladas) - set(CHAVES) - set(CHAVES_SO_NO_ARQUIVO))
    diferentes = sorted(k for k in set(CHAVES) & set(congeladas)
                        if congeladas[k] != CHAVES[k]
                        or type(congeladas[k]) is not type(CHAVES[k]))
    if faltam or sobram or diferentes:
        raise ValueError(
            "o arquivo de chaves congeladas ({}) discorda de CHAVES no programa: "
            "faltam {}, sobram {}, valores diferentes em {}.".format(
                caminho, faltam, sobram, diferentes))
    invalidas = valores_so_no_arquivo_invalidos(congeladas)
    if invalidas:
        raise ValueError("o arquivo de chaves congeladas ({}) tem valor fora do formato em "
                         "{}".format(caminho, invalidas))
    return congeladas, hashlib.sha256(bruto).hexdigest()


def valores_so_no_arquivo_invalidos(chaves):
    """As chaves de `CHAVES_SO_NO_ARQUIVO` com valor fora do formato: o resultado da verificação
    é "pendente", "aprovada" ou "reprovada: <motivo>"; o SHA-256 das listas de tokens é a marca
    a preencher ou 64 dígitos hexadecimais."""
    invalidas = []
    verificacao = chaves.get("h1b_verificacao_dos_dois_metodos")
    if not (isinstance(verificacao, str) and (
            verificacao in ("pendente", "aprovada")
            or (verificacao.startswith("reprovada:") and verificacao[10:].strip()))):
        invalidas.append("h1b_verificacao_dos_dois_metodos")
    tokens = chaves.get("h1c_sha256_das_listas_de_tokens")
    if not (isinstance(tokens, str) and (
            tokens == MARCA_A_PREENCHER or (len(tokens) == 64 and all(
                c in "0123456789abcdef" for c in tokens)))):
        invalidas.append("h1c_sha256_das_listas_de_tokens")
    return invalidas

# Coluna `causa` do acertos.csv: por que a gravação teve o acerto que teve.
CAUSAS = {
    "acertou": "o sistema respondeu a frase pedida",
    "predicao_errada": "o sistema respondeu outra das doze frases",
    "empate_no_topo": "k frases empataram na maior nota; vale 1/k se a pedida está entre elas",
    "sem_saida": "o reconhecedor não devolveu nada, ou devolveu fora das doze",
    "falha_tecnica": "falha do programa que persistiu depois de uma nova tentativa",
    "gravacao_ausente": "não há gravação válida",
}

# Causa que não é tentativa de reconhecimento: a gravação foi excluída (classes 1 e 2 do
# campo 21) e sai das três condições.
CAUSAS_QUE_NAO_SAO_GRAVACAO = ("gravacao_ausente",)

# O Genérico não devolveu frase: transcrição vazia ou falha do programa.
CAUSAS_SEM_RESPOSTA_DO_GENERICO = ("sem_saida", "falha_tecnica")

# CSV sem a coluna `causa`: o motivo de cada erro fica desconhecido (None).
CAUSA_AUSENTE = None

# Separador das frases empatadas na coluna `predito` (o mesmo de `src/exportar_acertos.py`).
SEPARADOR_DO_EMPATE = "|"

ROTULOS_DO_MODO = {
    "pre_registrada": "análise pré-registrada",
    "incompleta": ("análise no modo pré-registrado com peças pendentes do congelamento "
                   "(não é a análise do estudo)"),
    "em_verificacao": "análise em verificação",
    "exploratoria": "análise exploratória",
}


def rotulo_do_modo(chaves_fora_do_arquivo, modo="pre_registrado", pendencias=()):
    """O nome que a execução leva no JSON e na tela.

    "análise pré-registrada" só no modo pré-registrado, com as chaves do arquivo congelado e sem
    peça pendente do congelamento (`pendencias.pendencias_do_congelamento`).
    """
    if chaves_fora_do_arquivo or modo == "exploratorio":
        return ROTULOS_DO_MODO["exploratoria"]
    if modo == "em_verificacao":
        return ROTULOS_DO_MODO["em_verificacao"]
    if pendencias:
        return ROTULOS_DO_MODO["incompleta"]
    return ROTULOS_DO_MODO["pre_registrada"]


def caminho_do_config():
    return os.path.join(RAIZ, "config.yaml")

N_MINIMO_DA_H1 = 3

ALFA_DA_H1 = 0.04

ALFA_DA_H1B = ALFA_DA_H1


def conferir_constantes_da_h1(chaves):
    """Recusa a análise se as chaves da H1 discordam das constantes que a executam."""
    if float(chaves["h1_alfa_unilateral"]) != ALFA_DA_H1:
        raise ValueError("h1_alfa_unilateral = {} e ALFA_DA_H1 = {}: o nível da H1 é "
                         "constante; a chave só viaja com o hash".format(
                             chaves["h1_alfa_unilateral"], ALFA_DA_H1))
    if int(chaves["h1_n_minimo_para_veredito"]) != N_MINIMO_DA_H1:
        raise ValueError("h1_n_minimo_para_veredito = {} e N_MINIMO_DA_H1 = {}".format(
            chaves["h1_n_minimo_para_veredito"], N_MINIMO_DA_H1))
    if int(chaves["h1b_igualado_semente"]) != SEMENTE:
        raise ValueError("h1b_igualado_semente = {} e a semente do estudo é {}".format(
            chaves["h1b_igualado_semente"], SEMENTE))


def conferir_lista_de_configuracoes_no_config(config, modo):
    """A lista de configurações da seleção é a registrada (campo 15): `condicoes.grade_fixa.usar`
    ausente ou "pontos". O programa de seleção aceita uma segunda lista, "pontos_em_verificacao",
    para engenharia; no modo pré-registrado ela é recusada (ValueError). Devolve a lista lida, ou
    None sem config."""
    if config is None:
        return None
    lista = ((((config.get("condicoes") or {}).get("grade_fixa")) or {}).get("usar", "pontos"))
    if modo == "pre_registrado" and lista != "pontos":
        raise ValueError(
            "condicoes.grade_fixa.usar = {!r} no config.yaml; no modo pré-registrado a seleção "
            "usa só a lista registrada, \"pontos\" (campo 15)".format(lista))
    return lista


def conferir_escolha_forcada_no_config(chaves, config, modo):
    """Confere `condicoes.whisper_forcado.ligado` do config contra a chave congelada.

    Nos modos pré-registrado e em verificação, a discordância interrompe a análise; no
    exploratório, sai só o aviso. Sem config (`None`: script fora do repositório), o bloco diz
    que não foi conferido. Devolve o bloco para a procedência.
    """
    if config is None:
        return {"config": None, "chave_congelada": bool(chaves["h1c_escolha_forcada_ligada"]),
                "concordam": None,
                "motivo": "config.yaml ausente ao lado do script: não conferido"}
    ligado = bool((((config or {}).get("condicoes") or {}).get("whisper_forcado") or {})
                  .get("ligado", False))
    esperado = bool(chaves["h1c_escolha_forcada_ligada"])
    bloco = {"config": ligado, "chave_congelada": esperado, "concordam": ligado == esperado}
    if ligado != esperado and modo in ("pre_registrado", "em_verificacao"):
        raise ValueError(
            "condicoes.whisper_forcado.ligado = {} no config.yaml, mas a chave congelada "
            "h1c_escolha_forcada_ligada = {}: a 1c não rodaria como "
            "registrado".format(ligado, esperado))
    return bloco


def conferir_grafias_no_config(chaves, config, modo):
    """Confere as grafias e as 24 sequências literais da escolha forcada.

    Recalcula, com `src.escolha_forcada.sha256_das_sequencias`, o sha256 das sequências que o
    config faria o Whisper pontuar (`frases_alvo` x `condicoes.whisper_forcado.grafias`) e
    compara com as chaves `h1c_grafias` e `h1c_sha256_das_sequencias`. Nos modos pré-registrado
    e em verificação, a discordância interrompe a análise; no exploratório, sai só o aviso. Sem
    config (`None`), o bloco diz que não foi conferido.
    """
    esperadas = [g for g in str(chaves["h1c_grafias"]).split(",") if g]
    bloco = {"grafias_congeladas": esperadas,
             "agregacao": chaves["h1c_agregacao_das_grafias"],
             "sha256_congelado": chaves["h1c_sha256_das_sequencias"]}
    if config is None:
        return dict(bloco, concordam=None,
                    motivo="config.yaml ausente ao lado do script: não conferido")
    if RAIZ not in sys.path:
        sys.path.insert(0, RAIZ)
    from src.escolha_forcada import sha256_das_sequencias
    opcoes = ((config.get("condicoes") or {}).get("whisper_forcado") or {})
    grafias = list(opcoes.get("grafias") or [])
    try:
        sha, n = sha256_das_sequencias(config.get("frases_alvo") or {}, grafias)
    except ValueError as erro:
        sha, n = None, 0
        bloco["erro"] = str(erro)
    concordam = grafias == esperadas and sha == bloco["sha256_congelado"]
    bloco.update(grafias_no_config=grafias, sha256_do_config=sha, n_sequencias=n,
                 concordam=concordam)
    if not concordam and modo in ("pre_registrado", "em_verificacao"):
        raise ValueError(
            "as sequências literais da escolha forçada no config.yaml (grafias {}, "
            "sha256 {}) não são as congeladas (grafias {}, sha256 {}): a 1c "
            "não pontuaria os textos registrados".format(
                grafias, sha, esperadas, bloco["sha256_congelado"]))
    return bloco

ALFA_DA_H1A = ALFA_DA_H1

TOLERANCIA_DEGENERADO = 1e-9
