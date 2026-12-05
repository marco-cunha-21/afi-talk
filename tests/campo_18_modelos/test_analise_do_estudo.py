"""Testes da analise pre-registrada e do gerador sintetico.

O que eles protegem: a análise tem de ser a mesma antes e depois de ver os
dados, e as regras escritas antes têm de valer quando o dado as contraria.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def _carregar(nome):
    spec = importlib.util.spec_from_file_location(
        nome, RAIZ / ("analise" if nome == "analise_do_estudo" else "scripts") / (nome + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def ger():
    return _carregar("gerar_dados_sinteticos")


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


def _dados(ger, cenario="homogeneo", semente=1):
    linhas, _consistencia, verdade = ger.gerar(cenario, semente)
    # a lista de colunas vem do gerador, não de uma cópia aqui: `zip` trunca sem
    # reclamar, e uma cópia desatualizada derrubaria `gravacao` e `causa` em
    # silêncio, fazendo os testes exercitarem o caminho degradado.
    return ger.como_dicionarios(linhas), verdade


# O IC por participante

def test_o_ic_por_participante_contem_a_diferenca_observada(ger, an):
    """O intervalo de escore de cada participante contém a diferença observada.

    `_ic_newcombe` devolve (diferença, inferior, superior); ler os dois primeiros como
    limites daria um intervalo que começa na diferença.
    """
    dados, _v = _dados(ger)
    primario, _s, _m = an.elegiveis(dados, an.CHAVES)
    pp = an.por_participante(dados, primario, an.CHAVES)

    for pessoa, r in pp.items():
        for chave in ("personalizado_x_generico", "personalizado_x_entre_pessoas"):
            bloco = r[chave]
            lo, hi = bloco["ic_por_metodo"]["escore_somado"]
            assert lo is not None and hi is not None, (pessoa, chave)
            assert lo < hi, "o intervalo está invertido em {} {}".format(pessoa, chave)
            assert lo <= bloco["dif"] <= hi, (
                "o IC de {} em {} não contém a própria diferença: "
                "dif={:.4f} IC=[{:.4f}, {:.4f}]".format(
                    pessoa, chave, bloco["dif"], lo, hi))


# As regras escritas antes

def test_frase_com_poucas_gravacoes_sai_das_tres_condicoes(ger, an):
    """Descontar só onde faltou compararia conjuntos diferentes."""
    dados, _v = _dados(ger)
    # tira gravações de uma frase só do personalizado
    reduzido = [d for d in dados
                if not (d["frase"] == "f00" and d["condicao"] == "personalizado"
                        and d["sessao"] == 5)]
    avaliaveis = an.frases_avaliaveis(reduzido, dict(an.CHAVES, n_min_por_frase=5))
    # ainda tem 3 da sessão 6, abaixo do mínimo de 5 -> sai
    assert "f00" not in avaliaveis["P001"], (
        "a frase com poucas gravações válidas tinha de sair")

    pp = an.por_participante(reduzido, ["P001"], an.CHAVES)
    n_pares = pp["P001"]["personalizado_x_generico"]["n"]
    assert n_pares == pp["P001"]["personalizado_x_entre_pessoas"]["n"], (
        "os dois contrastes têm de usar o mesmo conjunto de frases")


def test_participante_de_uma_sessao_de_teste_vai_para_a_sensibilidade(ger, an):
    """Com o piso de 3 gravações por frase, a regra da sessão única passa a valer.

    Com 3 repetições por sessão, quem tem uma sessão de teste só chega a 3
    gravações por frase, que é o piso: as frases continuam avaliáveis, e a
    regra da sessão única (pré-registro, campo 21) o manda para a análise de
    sensibilidade, com esse motivo. Com o piso 5 ele saía antes, por falta de
    frases, e a regra da sessão única não rodava.
    """
    dados, _v = _dados(ger, "uma_sessao_so")
    assert an.CHAVES["n_min_por_frase"] == 3
    primario, sens, motivos = an.elegiveis(dados, an.CHAVES)

    assert "P001" not in primario, "o participante de uma sessão de teste entrou na hipótese 1"
    assert sens == ["P001"]
    assert "sem gravação de teste válida" in motivos["P001"] and "[6]" in motivos["P001"]
    # com o piso 5 o comportamento antigo volta: sai por frases, sem sensibilidade
    primario5, sens5, motivos5 = an.elegiveis(dados, dict(an.CHAVES, n_min_por_frase=5))
    assert "P001" not in primario5 and sens5 == [] and "frase" in motivos5["P001"]


def test_quatro_frases_fora_ficam_no_primario_com_8_frases(ger, an):
    """Quatro frases fora: o participante fica no primário com as 8 que sobraram.

    Com 12 frases, o mínimo de 9 e a regra de descartar frases não conviveriam
    (12 - 4 = 8) se o mínimo fosse aplicado depois do descarte; a regra vigente
    mantém o participante com as frases que sobraram.
    """
    dados, _v = _dados(ger, "frases_fora_4")
    primario, _sens, motivos = an.elegiveis(dados, an.CHAVES)
    assert primario, "pela regra vigente ninguém sai por ter perdido frases"
    assert not motivos, motivos
    pp = an.por_participante(dados, primario, an.CHAVES)
    assert {pp[p]["n_frases"] for p in primario} == {8}


# Permutação de sinais

def test_a_permutacao_e_exata_com_n_pequeno_e_tem_p_minimo(an):
    """Com n = 10 o p mínimo é 1/1024.

    É um teto da permutação exata, não um defeito: quem lê o resultado precisa
    saber que 0,00098 é o chão, não uma medida de força.
    """
    r = an.permutacao_de_sinais([0.2] * 10)
    assert r["exato"] is True
    assert r["p"] == pytest.approx(1 / 1024)
    assert r["p_minimo"] == pytest.approx(1 / 1024)


def test_permutacao_sem_observacoes_nao_inventa_p(an):
    """Saída indefinida tem de ser indefinida, não zero."""
    r = an.permutacao_de_sinais([])
    assert r["p"] is None and "erro" in r


# Procedência

def test_a_saida_carrega_o_hash_do_script(ger, an, tmp_path):
    """Se a análise mudar depois do pré-registro, o hash denuncia.

    Sem ele, "a análise foi pré-registrada" é uma afirmação sem como conferir.
    """
    import subprocess

    dados_dir = tmp_path / "d"
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(dados_dir), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    saida = tmp_path / "r.json"
    subprocess.run([sys.executable, str(RAIZ / "analise" / "analise_do_estudo.py"),
                    str(dados_dir), str(saida), "--modo", "em_verificacao"],
                   check=True, capture_output=True)
    r = json.loads(saida.read_text(encoding="utf-8"))
    proc = r["procedencia"]
    assert len(proc["programa"]["sha256_do_conjunto"]) == 64
    assert proc["programa"] == an.hashes_do_programa()
    assert proc["semente"] == an.SEMENTE
    for campo in ("python", "numpy", "scipy"):
        assert proc[campo], "a versão de {} tem de ser gravada".format(campo)


def test_o_acaso_e_um_doze_avos(an):
    """8,3% é o piso de acaso que todo número do estudo enfrenta."""
    assert an.ACASO == pytest.approx(1 / 12)


# Pareamento das gravações entre condições e STI por frase
#
# Cada um destes testes falha numa implementação com o defeito correspondente.

def _discordantes(bloco):
    """[só o primeiro acertou, só o segundo acertou] da tabela 2x2 dos pares."""
    tabela = bloco["escore_somado_detalhe"]["tabela_2x2"]
    return [tabela["so_o_primeiro_acertou"], tabela["so_o_segundo_acertou"]]


def _linhas_pareadas(remover=None):
    """12 frases x 2 sessões x 3 repetições; as 3 condições acertam as mesmas gravações.

    A diferença verdadeira entre quaisquer duas condições é 0.
    `remover` tira uma gravação, como a ponte do WhisperX faria ao falhar.
    """
    out = []
    for f in range(12):
        for s in (5, 6):
            for r in range(3):
                for c in ("personalizado", "generico", "entre_pessoas"):
                    if remover and (c, f, s, r) == remover:
                        continue
                    out.append({"pessoa": "P001", "frase": "f{:02d}".format(f),
                                "sessao": s, "condicao": c,
                                "acerto": 1 if r == 0 else 0, "sti": 10.0})
    return out


def test_uma_gravacao_a_menos_nao_desliza_o_pareamento(an):
    """Uma gravação a menos não desliza o pareamento.

    Chave por índice global fabricaria 24 discordantes e diferença +0,500.
    O teste não exige que a análise continue; exige que ela não invente.
    Recusar com erro nomeado é resposta certa; parear com a vizinha não é.
    """
    ls = _linhas_pareadas(remover=("generico", 0, 5, 0))
    r = an.por_participante(ls, an.frases_avaliaveis(ls, an.CHAVES), an.CHAVES)
    b = r["P001"]["personalizado_x_generico"]
    if "erro" in b:
        assert "gravacao" in b["erro"], (
            "recusou, mas a mensagem não diz que falta identificador de "
            "gravacao: {!r}".format(b["erro"]))
        assert "f00" in b["erro"], "a mensagem não nomeia a frase afetada"
    else:
        assert _discordantes(b) == [0, 0], (
            "as três condições acertam as mesmas gravações, mas saíram {} "
            "discordantes, o pareamento deslizou".format(_discordantes(b)))
        assert b["dif"] == pytest.approx(0.0), (
            "diferença verdadeira é 0 e saiu {:+.3f}".format(b["dif"]))

    # E o caso completo tem de continuar dando 72 pares e diferença zero,
    # senão o teste passaria com uma implementação que recusa tudo.
    completo = _linhas_pareadas()
    rc = an.por_participante(completo, an.frases_avaliaveis(completo, an.CHAVES),
                             an.CHAVES)["P001"]["personalizado_x_generico"]
    assert rc["n"] == 72 and rc["dif"] == pytest.approx(0.0)
    assert _discordantes(rc) == [0, 0]


def test_o_indice_do_par_e_dentro_do_grupo_frase_sessao(an):
    """O caso que separa índice dentro do grupo de índice global.

    As contagens por (frase, sessão) são iguais entre as condições, então a
    trava de contagem não dispara, e só o índice decide. A única diferença é a
    ordem em que as condições aparecem no CSV: uma lista a frase longa
    primeiro, a outra a curta. Com índice global, gravações da frase longa
    seriam pareadas com as da curta.
    """
    def bloco(cond, frase, n_reps, acerto):
        return [{"pessoa": "P001", "frase": frase, "sessao": 5,
                 "condicao": cond, "acerto": acerto, "sti": 10.0}
                for _ in range(n_reps)]

    # fLONGA: 6 gravações, todas certas nas duas condições.
    # fCURTA: 6 gravações, todas erradas nas duas condições.
    # Pareado certo -> 0 discordantes. Pareado cruzado -> 6 e 6.
    linhas = (bloco("personalizado", "fLONGA", 6, 1)
              + bloco("personalizado", "fCURTA", 6, 0)
              + bloco("generico", "fCURTA", 6, 0)        # ordem invertida
              + bloco("generico", "fLONGA", 6, 1)
              + bloco("entre_pessoas", "fLONGA", 6, 1)
              + bloco("entre_pessoas", "fCURTA", 6, 0))
    r = an.por_participante(linhas, an.frases_avaliaveis(linhas, an.CHAVES),
                            an.CHAVES)["P001"]["personalizado_x_generico"]
    assert "erro" not in r, (
        "as contagens por (frase, sessão) são iguais; não havia por que "
        "recusar: {!r}".format(r.get("erro")))
    assert _discordantes(r) == [0, 0], (
        "as condições acertam as mesmas gravações, mas saíram {} discordantes: o índice "
        "do par é global, não dentro do grupo".format(_discordantes(r)))
    assert r["dif"] == pytest.approx(0.0)


def test_o_sti_da_pessoa_e_a_mediana_das_frases_e_nao_das_linhas(an):
    """O STI da pessoa é a mediana das frases, não das linhas.

    Pesar por linha pode inverter o sinal da H2 quando as frases têm N
    diferente. O fixture é construído para que as duas contas deem ordens
    opostas; do contrário o teste passaria com as duas implementações.

    Pessoa i: frase A com 6 gravações de STI `a_i` crescente, frase B com 1
    gravação de STI `b_i` decrescente e bem maior.
      · mediana por linha  = a_i          (6 de 7 valores são a_i) -> cresce
      · mediana por frase  = (a_i+b_i)/2                           -> decresce
    """
    import numpy as _np
    from scipy import stats as _st
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    b = [100.0, 80.0, 60.0, 40.0, 20.0, 0.0]
    uar = [1.0 - 0.1 * i for i in range(6)]
    linhas, por_part = [], {}
    for i in range(6):
        pessoa = "P{:03d}".format(i + 1)
        for _ in range(6):
            linhas.append({"pessoa": pessoa, "frase": "fA", "sessao": 5,
                           "condicao": "personalizado", "acerto": 1, "sti": a[i]})
        linhas.append({"pessoa": pessoa, "frase": "fB", "sessao": 5,
                       "condicao": "personalizado", "acerto": 1, "sti": b[i]})
        por_part[pessoa] = {"uar": {"personalizado": uar[i], "generico": 0.5},
                            "ganho_contra_o_generico": uar[i] - 0.5,
                            "personalizado_x_generico": {"dif": 0.1}}

    por_frase = [float(_np.median([a[i], b[i]])) for i in range(6)]
    por_linha = [float(_np.median([a[i]] * 6 + [b[i]])) for i in range(6)]
    rho_frase = float(_st.spearmanr(por_frase, uar).statistic)
    rho_linha = float(_st.spearmanr(por_linha, uar).statistic)
    assert rho_frase * rho_linha < 0, (
        "o fixture não opoe as duas contas: {:.2f} e {:.2f}".format(
            rho_frase, rho_linha))

    r = an.h2(linhas, por_part, dict(an.CHAVES))["entre_participantes"]
    assert r["rho"] == pytest.approx(rho_frase, abs=1e-9), (
        "rho saiu {:+.4f}; por frase seria {:+.4f} e por linha {:+.4f}: o índice "
        "está sendo pesado pelo número de gravações da frase".format(
            r["rho"], rho_frase, rho_linha))


# IC de Moses com o quantil exato de Mann-Whitney
#
# Um corte calculado como fração do total, `max(int(n1 * n2 * 0.05), 0)`, não é
# o valor crítico de coisa nenhuma. Contra um Hodges-Lehmann verdadeiro = 0, a
# cobertura desse corte seria 89,7% com n=3 por grupo (anticonservador,
# no tamanho previsto), 98,6% com n=5 e 100,0% com n=8.

# A coluna `gravacao`: pareamento por identidade do áudio

def _linhas_com_gravacao(remover=None):
    """As mesmas linhas do fixture anterior, agora com identificador de áudio.

    A gravação é a mesma nas três condições (as três ouvem o mesmo áudio),
    então o identificador é de (pessoa, sessão, frase, repetição), não da
    condição.
    """
    out = []
    for f in range(12):
        for s in (5, 6):
            for r in range(3):
                g = "P001_s{}_f{:02d}_{}".format(s, f, r)
                for c in ("personalizado", "generico", "entre_pessoas"):
                    if remover and (c, f, s, r) == remover:
                        continue
                    out.append({"pessoa": "P001", "frase": "f{:02d}".format(f),
                                "sessao": s, "condicao": c, "gravacao": g,
                                "acerto": 1 if r == 0 else 0, "sti": 10.0})
    return out


def test_com_a_coluna_gravacao_a_falta_de_uma_nao_desliza_nem_recusa(an):
    """Com a coluna, a análise segue, perdendo só o par que faltou.

    Sem a coluna, o script tem de recusar: não há como saber qual gravação
    faltou. Com ela, o par não se forma e o `n` cai de 72 para 71, declarado.
    A diferença continua sendo a verdadeira, que é zero.
    """
    ls = _linhas_com_gravacao(remover=("generico", 0, 5, 0))
    r = an.por_participante(ls, an.frases_avaliaveis(ls, an.CHAVES),
                            an.CHAVES)["P001"]["personalizado_x_generico"]
    assert "erro" not in r, (
        "com identificador de gravação não há por que recusar: {!r}".format(
            r.get("erro")))
    assert _discordantes(r) == [0, 0], (
        "as condições acertam as mesmas gravações; saíram {} discordantes, "
        "o par voltou a ser por posição".format(_discordantes(r)))
    assert r["gravacoes_sem_par"] == 1
    assert r["dif"] == pytest.approx(0.0)
    assert r["n"] == 71, (
        "sobrou {} pares; era para cair de 72 para 71, perdendo só o que "
        "faltou".format(r["n"]))


def test_o_par_e_por_identidade_e_nao_por_ordem_do_arquivo(an):
    """O caso que separa identidade de posição, com contagens iguais.

    As três condições têm o mesmo número de linhas, mas o genérico vem em
    ordem invertida dentro de cada grupo. Com par por posição, gravações
    diferentes se casam; com par por identidade, nada muda.
    """
    ls = _linhas_com_gravacao()
    embaralhadas = [l for l in ls if l["condicao"] != "generico"]
    gen = [l for l in ls if l["condicao"] == "generico"]
    embaralhadas += list(reversed(gen))
    r = an.por_participante(embaralhadas,
                            an.frases_avaliaveis(embaralhadas, an.CHAVES),
                            an.CHAVES)["P001"]["personalizado_x_generico"]
    assert "erro" not in r
    assert r["n"] == 72 and _discordantes(r) == [0, 0], (
        "a ordem do arquivo mudou o resultado: n={} discordantes={}, o par "
        "está sendo feito por ordem, não por identidade".format(
            r["n"], _discordantes(r)))


def test_csv_antigo_sem_a_coluna_continua_protegido_pela_trava(an):
    """O recuo não pode virar buraco: sem a coluna, a recusa continua valendo."""
    ls = _linhas_pareadas(remover=("generico", 0, 5, 0))   # sem `gravacao`
    r = an.por_participante(ls, an.frases_avaliaveis(ls, an.CHAVES),
                            an.CHAVES)["P001"]["personalizado_x_generico"]
    assert "erro" in r and "gravacao" in r["erro"], (
        "CSV sem identificador e com contagens diferentes tinha de recusar "
        "nomeando o que falta; veio {!r}".format(r)[:200])


def test_csv_com_a_coluna_gravacao_so_em_parte_das_linhas_e_recusado(an):
    """Com a coluna `gravacao` só em parte das linhas, o contraste é recusado: parear umas
    linhas pela gravação e outras pela posição misturaria dois esquemas no participante.
    """
    ls = _linhas_com_gravacao()
    # tira o identificador de metade das linhas do genérico
    for i, l in enumerate(ls):
        if l["condicao"] == "generico" and i % 2 == 0:
            l.pop("gravacao")
    r = an.por_participante(ls, an.frases_avaliaveis(ls, an.CHAVES),
                            an.CHAVES)["P001"]["personalizado_x_generico"]
    # Sem a recusa, o par por posição dá o número certo neste conjunto por acaso; por isso
    # o teste exige a recusa, com o motivo.
    assert "erro" in r, {k: v for k, v in r.items() if k in ("n", "dif")}
    assert "coluna `gravacao`" in r["erro"] and "108 de 144" in r["erro"], r["erro"]
    assert "P001" in r["erro"], "a mensagem não nomeia o participante"


# O p do Spearman por permutação
#
# O `p` do scipy vem de aproximação para amostra grande. Com 6 a 12
# participantes ela não vale, e com empates no preditor as tabelas clássicas
# também não valem.


# A separação entre o índice e o acerto
#
# A hipótese 2 correlaciona o índice de variabilidade com o acerto. O índice sai das
# sessões de consistência (3 e 4) e o acerto, das de teste (5 e 6) (campo 07). O
# programa confere isso na leitura do `acertos.csv`.

def _csv_com_sessoes(tmp_path, sessoes):
    """Um acertos.csv mínimo, com as sessões pedidas."""
    linhas = ["pessoa,grupo,sessao,frase,condicao,acerto,predito,sti"]
    for s in sessoes:
        for cond in ("personalizado", "generico", "entre_pessoas"):
            linhas.append(
                "P001,afi,{},f01,{},1,f01,12.5".format(s, cond))
    (tmp_path / "acertos.csv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return tmp_path


def test_acerto_so_das_sessoes_de_teste_e_aceito(an, tmp_path):
    """O arquivo só com as sessões 5 e 6 é lido."""
    d = _csv_com_sessoes(tmp_path, [5, 6])
    linhas = an.ler(str(d))
    assert {l["sessao"] for l in linhas} == {5, 6}


@pytest.mark.parametrize("sessao_intrusa", [1, 2, 3, 4])
def test_sessao_que_nao_e_de_teste_derruba_a_analise(an, tmp_path, sessao_intrusa):
    """Treino ou consistência no acertos.csv tem de parar a análise."""
    d = _csv_com_sessoes(tmp_path, [5, 6, sessao_intrusa])
    with pytest.raises(SystemExit) as erro:
        an.ler(str(d))
    assert "não são de teste" in str(erro.value)


def test_a_mensagem_diz_o_motivo_da_recusa(an, tmp_path):
    d = _csv_com_sessoes(tmp_path, [3, 5, 6])
    with pytest.raises(SystemExit) as erro:
        an.ler(str(d))
    mensagem = str(erro.value)
    assert "circularidade" in mensagem and "campo 07" in mensagem


def test_as_sessoes_declaradas_sao_disjuntas(an):
    """Pina o protocolo: consistência e teste não podem se tocar."""
    assert not (set(an.SESSOES_DE_CONSISTENCIA) & set(an.SESSOES_DE_TESTE))
    assert an.SESSOES_DE_CONSISTENCIA == (3, 4)
    assert an.SESSOES_DE_TESTE == (5, 6)


