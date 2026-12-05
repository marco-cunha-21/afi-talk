"""Testes da medida de inconsistência (inconsistencia/): STI acústico.

Sinais sintéticos com envoltória controlada: uma portadora rápida modulada
por um contorno lento conhecido, o "desenho da frase" que o STI compara.
Assim cada propriedade do índice (volume fora, ritmo fora, forma dentro) é
verificável com resposta conhecida.
"""
import copy
import subprocess
import warnings
import sys

import numpy as np
import pytest

from inconsistencia import (
    calcular_sti,
    extrair_envoltoria,
    normalizar_amplitude,
    normalizar_tempo,
    stis_por_frase,
)
from src.config import RAIZ_PROJETO, carregar_config

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

TAXA = 16000


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def fala_sintetica(freq_da_envoltoria, duracao_s=1.0, amplitude=0.5, fase=0.0):
    """'Fala' de brinquedo: portadora de 220 Hz com envoltória senoidal lenta
    e conhecida, o contorno que o STI deve enxergar."""
    t = np.linspace(0.0, duracao_s, int(TAXA * duracao_s), endpoint=False)
    envoltoria = 0.55 + 0.45 * np.sin(2.0 * np.pi * freq_da_envoltoria * t + fase)
    portadora = np.sin(2.0 * np.pi * 220.0 * t)
    return (amplitude * envoltoria * portadora).astype(np.float64)


def esticar(sinal, fator):
    """Reamostra o sinal para outra duração (mesmo desenho, outro ritmo)."""
    n_novo = int(round(len(sinal) * fator))
    tempo_original = np.linspace(0.0, 1.0, len(sinal))
    tempo_novo = np.linspace(0.0, 1.0, n_novo)
    return np.interp(tempo_novo, tempo_original, sinal)


def deslocar(sinal, fracao):
    """Desloca o conteúdo do sinal por uma fração do comprimento (bordas
    mantidas por extrapolação do np.interp): muda onde as coisas caem no
    tempo normalizado, sem mudar o desenho; é o desalinhamento que a
    subamostragem sentiria."""
    n = len(sinal)
    origem = np.arange(n)
    return np.interp(origem - fracao * n, origem, sinal)


# ----------------------------------------------------------------------------
# Os testes obrigatórios do protocolo
# ----------------------------------------------------------------------------
def test_repeticoes_identicas_dao_sti_zero(config):
    """(1) A mesma gravação N vezes = consistência perfeita → STI ≈ 0."""
    repeticao = fala_sintetica(3.0)
    sti = calcular_sti([repeticao] * 4, config)
    assert abs(sti) < 1e-9, "repetições idênticas têm desvio zero entre si"


def test_repeticoes_diferentes_dao_sti_maior(config):
    """(2) Envoltórias bem diferentes → STI claramente maior que parecidas."""
    parecidas = [fala_sintetica(3.0), fala_sintetica(3.05), fala_sintetica(2.95)]
    diferentes = [fala_sintetica(2.0), fala_sintetica(5.0), fala_sintetica(9.0)]

    sti_parecidas = calcular_sti(parecidas, config)
    sti_diferentes = calcular_sti(diferentes, config)
    assert sti_diferentes > 3.0 * sti_parecidas, (
        "desenhos de frase diferentes têm que produzir STI muito maior "
        "(parecidas={:.3f}, diferentes={:.3f})".format(sti_parecidas, sti_diferentes)
    )


def test_sti_e_invariante_a_volume(config):
    """(3) O z-score tira o volume da conta: escalar as gravações não muda o STI."""
    base = [fala_sintetica(3.0), fala_sintetica(4.0), fala_sintetica(5.0)]
    com_volumes = [base[0] * 3.0, base[1] * 0.2, base[2] * 1.7]

    sti_base = calcular_sti(base, config)
    sti_volumes = calcular_sti(com_volumes, config)
    assert abs(sti_base - sti_volumes) < 1e-6, (
        "falar mais alto ou mais baixo não é inconsistência"
    )


def test_sti_e_robusto_a_duracao(config):
    """A reamostragem tira a duração total: a mesma forma dita mais rápido ou mais devagar
    dá índice pequeno ao lado do de formas diferentes (medido aqui: cerca de 5%)."""
    base = fala_sintetica(3.0)
    repeticoes = [base, esticar(base, 1.3), esticar(base, 0.7)]

    sti_esticadas = calcular_sti(repeticoes, config)
    sti_diferentes = calcular_sti(
        [fala_sintetica(2.0), fala_sintetica(5.0), fala_sintetica(9.0)], config
    )
    assert sti_esticadas < 0.10 * sti_diferentes, (
        "mudar só a duração não pode registrar inconsistência relevante "
        "(esticadas={:.4f}, diferentes={:.3f})".format(sti_esticadas, sti_diferentes)
    )


def test_isolamento_nada_de_torch_transformers_sklearn():
    """(5a) Isolamento em tempo de execução: importar `inconsistencia` num
    processo limpo não pode puxar torch/transformers/sklearn; a
    anti-circularidade da medida de inconsistência é constitutiva."""
    codigo = (
        "import sys; import inconsistencia; "
        "proibidos = [m for m in ('torch', 'transformers', 'sklearn') "
        "if m in sys.modules]; "
        "assert not proibidos, 'proibidos importados: ' + repr(proibidos); "
        "print('isolado')"
    )
    processo = subprocess.run(
        [sys.executable, "-c", codigo],
        cwd=RAIZ_PROJETO, capture_output=True, text=True, timeout=120,
    )
    assert processo.returncode == 0, processo.stderr
    assert "isolado" in processo.stdout


def test_isolamento_estatico_dos_imports():
    """(5b) Isolamento estático: nenhum arquivo do subpacote menciona um
    import proibido, nem dentro de funções."""
    pasta = RAIZ_PROJETO / "inconsistencia"
    for arquivo in sorted(pasta.glob("*.py")):
        fonte = arquivo.read_text(encoding="utf-8")
        for proibido in ("import torch", "import transformers", "import sklearn",
                         "from torch", "from transformers", "from sklearn"):
            assert proibido not in fonte, (
                "{} contém '{}', a medida de inconsistência não pode tocar o mundo do "
                "classificador".format(arquivo.name, proibido)
            )


def test_audio_silencioso_nao_quebra_e_avisa(config):
    """(6) Caso degenerado: envoltória constante (std==0) vira zeros com
    aviso; comportamento definido, não divisão por zero."""
    silencio = np.zeros(TAXA, dtype=np.float64)
    with pytest.warns(UserWarning, match="silencioso"):
        sti = calcular_sti([silencio, silencio.copy()], config)
    assert sti == 0.0, "duas envoltórias de zeros não divergem entre si"

    # misto: uma fala real + um silêncio; não quebra e o STI é positivo
    with pytest.warns(UserWarning, match="silencioso"):
        sti_misto = calcular_sti([fala_sintetica(3.0), np.zeros(TAXA)], config)
    assert sti_misto > 0.0


def test_envoltoria_de_variacao_real_pequena_nao_e_zerada(config):
    """(6c) A guarda não pode engolir modulação fraca porém legítima.

    O contrapeso do teste acima: uma guarda que zera demais é tão ruim quanto
    uma que não pega nada, porque apagaria a variação que o STI existe para
    medir. A modulação de 0,1% deste sinal sintético (um tom de 220 Hz) fica ordens
    de grandeza acima da tolerância de envoltória constante.
    """
    t_ = np.arange(TAXA, dtype=np.float64) / TAXA
    fraca = (1.0 + 0.001 * np.sin(2 * np.pi * 4 * t_)) * np.sin(2 * np.pi * 220 * t_)
    envoltoria = extrair_envoltoria(fraca, TAXA, config["inconsistencia"]["suavizacao"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # qualquer aviso aqui é falso positivo
        normalizada = normalizar_amplitude(envoltoria)
    assert not np.all(normalizada == 0.0), (
        "Modulação de 0,1% é variação real e tem de sobreviver ao z-score."
    )


# ----------------------------------------------------------------------------
# O algoritmo, etapa a etapa
# ----------------------------------------------------------------------------
def test_reducao_final_igual_a_reimplementacao_independente(config):
    """Fixa os passos 4 a 6 (matriz, ddof do config, agregação por bloco, soma)
    contra uma reimplementação independente no próprio teste.

    O `ddof` é lido do config, não fixado aqui: um teste que duplica o parâmetro
    em vez de o ler estaria fixando a própria cópia.
    """
    sinais = [fala_sintetica(2.0), fala_sintetica(5.0)]
    sti = calcular_sti(sinais, config)

    opcoes = config["inconsistencia"]
    envoltorias = [
        normalizar_tempo(
            normalizar_amplitude(extrair_envoltoria(s, TAXA, opcoes["suavizacao"])),
            opcoes["pontos_no_tempo"],
        )
        for s in sinais
    ]
    matriz = np.vstack(envoltorias)
    desvio_ponto_a_ponto = matriz.std(axis=0, ddof=opcoes["ddof"])
    blocos = np.array_split(desvio_ponto_a_ponto, opcoes["pontos_do_desvio"])
    esperado = sum(float(bloco.mean()) for bloco in blocos)
    assert abs(sti - esperado) < 1e-12


def test_agregacao_por_bloco_difere_da_subamostragem():
    """Prova determinística de que a agregação por bloco muda o algoritmo: num
    perfil de desvio que é 0 nos instantes de 2% e 1 no resto, a
    subamostragem (ponto exato) lê zero e a média por bloco lê quase tudo, a
    estrutura fina que a subamostragem descartaria."""
    pontos, n_blocos = 1000, 50
    instantes = np.linspace(0, pontos - 1, n_blocos).round().astype(int)
    desvio = np.ones(pontos)
    desvio[instantes] = 0.0  # some onde a subamostragem olharia

    por_bloco = sum(float(b.mean()) for b in np.array_split(desvio, n_blocos))
    subamostrado = float(desvio[instantes].sum())
    assert subamostrado == 0.0, "a subamostragem cairia toda nos zeros plantados"
    assert por_bloco > 0.9 * n_blocos, (
        "a média por bloco enxerga o conteúdo do bloco (~{:.0f}/{}), não o "
        "ponto central".format(por_bloco, n_blocos)
    )


def test_ddof_configuravel_e_explicito(config):
    """ddof=1 (amostral) é o padrão; mudar o ddof muda o STI de forma previsível
    (com N=2, amostral = populacional × √2).

    O ddof não torna comparáveis STIs com número de repetições diferente: o STI
    depende de N, e o motor recusa agregar frases com N diferentes
    (inconsistencia/agregar.py).

    Nem o 0 nem o 1 vêm da literatura. Smith et al. (1995) é o STI cinemático;
    a adaptação acústica sobre a envoltória é de Benham et al. (2023), seguindo
    Howell et al. (2009). Nenhum dos três especifica o estimador. O valor é
    escolha de implementação justificada.
    """
    sinais = [fala_sintetica(2.0), fala_sintetica(5.0)]
    sti_amostral = calcular_sti(sinais, config)
    assert config["inconsistencia"]["ddof"] == 1, "o padrão do config é o amostral"

    config_populacional = copy.deepcopy(config)
    config_populacional["inconsistencia"]["ddof"] = 0
    sti_populacional = calcular_sti(sinais, config_populacional)
    assert abs(sti_amostral - sti_populacional * np.sqrt(2.0)) < 1e-9

    config_invalido = copy.deepcopy(config)
    config_invalido["inconsistencia"]["ddof"] = 2
    with pytest.raises(ValueError, match="ddof"):
        calcular_sti(sinais, config_invalido)


def test_sti_estavel_sob_pequeno_desalinhamento_temporal(config):
    """Deslocar todas as repetições em menos que a largura de um intervalo de 2% muda
    pouco o índice (medido aqui: cerca de 2,6%; o teste aceita até 5%)."""
    base = [fala_sintetica(2.0), fala_sintetica(3.5), fala_sintetica(5.0)]
    deslocadas = [deslocar(s, 0.007) for s in base]  # 0,7% < 2% do bloco

    sti_base = calcular_sti(base, config)
    sti_deslocado = calcular_sti(deslocadas, config)
    assert abs(sti_deslocado - sti_base) < 0.05 * sti_base, (
        "STI de bloco mudou demais sob desalinhamento sub-bloco "
        "(base={:.4f}, deslocado={:.4f})".format(sti_base, sti_deslocado)
    )


def test_blocos_nao_divisiveis_repartem_a_sobra_sem_quebrar(config):
    """pontos_no_tempo não divisível por pontos_do_desvio: blocos o mais
    uniformes possível (array_split reparte a sobra 1 a 1), partição exata,
    STI finito; comportamento definido, não quebra sem aviso."""
    config["inconsistencia"]["pontos_no_tempo"] = 103
    config["inconsistencia"]["pontos_do_desvio"] = 7  # 103/7 não é inteiro
    sinais = [fala_sintetica(2.0), fala_sintetica(5.0), fala_sintetica(8.0)]

    sti = calcular_sti(sinais, config)
    assert np.isfinite(sti) and sti > 0.0

    tamanhos = [len(b) for b in np.array_split(np.arange(103), 7)]
    assert sorted(tamanhos) == [14, 14, 15, 15, 15, 15, 15], "sobra repartida 1 a 1"
    assert sum(tamanhos) == 103, "partição exata: nenhum ponto some ou repete"

    # Confere também o valor, não só a partição: um código que troca blocos
    # contíguos por fatias com passo `d[i::n]` passaria só com a partição.
    #
    # Ele é equivalente no config canônico: com 1000/50 (divisão exata) todos os
    # blocos têm 20 pontos, então Σ médias = (1/20)·Σ pontos nas duas partições,
    # o mesmo número por identidade aritmética. A diferença só aparece quando os
    # blocos têm tamanhos diferentes, que é este caso (103/7 → 14 e 15).
    opcoes = config["inconsistencia"]
    envoltorias = [
        normalizar_tempo(
            normalizar_amplitude(extrair_envoltoria(s, TAXA, opcoes["suavizacao"])),
            opcoes["pontos_no_tempo"],
        )
        for s in sinais
    ]
    desvio = np.vstack(envoltorias).std(axis=0, ddof=opcoes["ddof"])
    por_bloco = sum(float(b.mean()) for b in np.array_split(desvio, 7))
    por_passo = sum(float(desvio[i::7].mean()) for i in range(7))
    assert abs(sti - por_bloco) < 1e-12, "o motor usa blocos contíguos"
    assert abs(por_bloco - por_passo) > 1e-9, (
        "com blocos de tamanhos diferentes, contíguo e por-passo têm de divergir "
        ", se coincidirem, este teste deixou de distinguir as duas coisas"
    )


def test_zscore_centra_a_envoltoria_invariante_a_deslocamento(config):
    """A centragem do z-score (env - média) precisa ser fixada: o código trocado
    (e-mean)/std → e/std sobrevive às propriedades de escala e muda o STI.
    Aqui se fixa o valor de normalizar_amplitude: somar uma constante à
    envoltória não pode mudar o resultado (invariância a deslocamento aditivo/DC
    é o que a subtração da média garante). O código que remove a
    centragem quebra este teste."""
    rng = np.random.default_rng(42)
    envoltoria = np.abs(rng.normal(1.0, 0.4, size=500)) + 0.2

    referencia = normalizar_amplitude(envoltoria)
    for deslocamento in (5.0, -3.0, 100.0):
        deslocada = normalizar_amplitude(envoltoria + deslocamento)
        assert np.allclose(referencia, deslocada, atol=1e-12), (
            "z-score tem que ser invariante a deslocamento aditivo "
            "(DC={})".format(deslocamento)
        )
    # e o resultado é de fato centrado (média ~0) e escalado (desvio ~1)
    assert abs(referencia.mean()) < 1e-12 and abs(referencia.std() - 1.0) < 1e-12


def test_sinal_curto_para_a_ordem_do_filtro_e_erro_ptbr(config):
    """A guarda fixa (size<8) não cobre ordens altas: o sosfiltfilt exige
    > padlen, que cresce com a ordem. Sinais na faixa entre a guarda fixa e o
    padlen têm que falhar em PT-BR, não com o erro cru do scipy em inglês."""
    opcoes = copy.deepcopy(config["inconsistencia"]["suavizacao"])

    # ordem 2 → padlen 9: um sinal de 9 amostras passa a guarda fixa e cairia
    # cru no scipy; aqui é erro PT-BR nomeando o que fazer
    opcoes["ordem_do_filtro"] = 2
    with pytest.raises(ValueError, match="Sinal curto demais.*ordem 2.*mais de 9"):
        extrair_envoltoria(np.ones(9), TAXA, opcoes)

    # ordem 6 → padlen 21: sinal de 20 amostras (bem acima do 8 fixo)
    opcoes["ordem_do_filtro"] = 6
    with pytest.raises(ValueError, match="Sinal curto demais.*ordem 6.*mais de 21"):
        extrair_envoltoria(np.ones(20), TAXA, opcoes)

    # o mesmo sinal de 20 amostras roda normalmente na ordem 2 (padlen 9)
    opcoes["ordem_do_filtro"] = 2
    assert extrair_envoltoria(np.ones(20) + np.linspace(0, 0.1, 20), TAXA, opcoes).shape == (20,)


def test_ndarray_com_nan_e_erro_ptbr_nao_scipy_cru(config):
    """A porta ndarray precisa da mesma proteção da porta de arquivo (que barra
    NaN/Inf em PT-BR no pré-processamento): NaN/Inf numa repetição é erro PT-BR,
    não o erro cru do CubicSpline em inglês."""
    boa = fala_sintetica(3.0)
    for ruim in (fala_sintetica(3.0).copy(), fala_sintetica(3.0).copy()):
        ruim[1000] = np.nan
        with pytest.raises(ValueError, match="valores inválidos.*NaN/infinito"):
            calcular_sti([boa, ruim], config)
    com_inf = fala_sintetica(3.0).copy()
    com_inf[500] = np.inf
    with pytest.raises(ValueError, match="valores inválidos"):
        calcular_sti([boa, com_inf], config)


def test_configs_invalidos_falham_orientando(config):
    sinais = [fala_sintetica(2.0), fala_sintetica(3.0)]

    errado = copy.deepcopy(config)
    errado["inconsistencia"]["suavizacao"]["metodo"] = "wavelet"
    with pytest.raises(ValueError, match="wavelet"):
        calcular_sti(sinais, errado)

    errado = copy.deepcopy(config)
    errado["inconsistencia"]["suavizacao"]["frequencia_de_corte_hz"] = 9000
    with pytest.raises(ValueError, match="frequencia_de_corte_hz"):
        calcular_sti(sinais, errado)

    errado = copy.deepcopy(config)
    errado["inconsistencia"]["pontos_do_desvio"] = 1
    with pytest.raises(ValueError, match="pontos_do_desvio"):
        calcular_sti(sinais, errado)

    with pytest.raises(ValueError, match="2\\+ gravações"):
        calcular_sti([fala_sintetica(2.0)], config)


def test_normalizacao_temporal_mapeia_o_eixo_original(config):
    """A reamostragem cobre o intervalo [0, 1] inteiro, do primeiro ao último
    ponto, para qualquer comprimento original."""
    curta = np.linspace(0.0, 1.0, 7)  # rampa com 7 amostras
    longa = np.linspace(0.0, 1.0, 5000)
    for envoltoria in (curta, longa):
        reamostrada = normalizar_tempo(envoltoria, 1000)
        assert reamostrada.shape == (1000,)
        assert abs(reamostrada[0] - envoltoria[0]) < 1e-9
        assert abs(reamostrada[-1] - envoltoria[-1]) < 1e-9

    with pytest.raises(ValueError, match="spline"):
        normalizar_tempo(np.zeros(3), 1000)


def test_frase_com_uma_gravacao_e_erro_nomeando_a_frase(config):
    gravacoes = {
        "vamos_conversar": [fala_sintetica(2.0), fala_sintetica(3.0)],
        "estou_com_dor": [fala_sintetica(4.0)],
    }
    with pytest.raises(ValueError, match="'estou_com_dor'"):
        stis_por_frase(gravacoes, config)


# ---------------------------------------------------------------------------
# Teste de sanidade publicado: Smith et al. (1995)
#
# É a única âncora numérica externa que o projeto tem para a própria medida.
# O resto da validação do STI é interno: compara direção entre grupos dentro do
# estudo, ou configurações do projeto entre si. Um número publicado que dá para
# reproduzir é âncora de outra natureza, e pega regressão em qualquer passo da
# cadeia: envoltória, z-score, spline, desvio, soma.
#
# O que Smith fez: aplicou o STI a um "gerador de padrão perfeito", senoides de
# amplitudes e durações variadas, que depois do z-score e da normalização
# temporal deveriam ficar idênticas. Obteve 0,71, "próximo de zero, como
# esperado".
#
# Por que o valor aqui é bem menor que o de Smith, e isso não é defeito:
#      Smith normaliza o tempo por ressíntese FFT com dez harmônicos, que distorce
#      uma senoide de forma dependente da duração. Aqui se usa spline cúbico, quase
#      exato neste caso. O 0,71 dele é o piso do interpolador dele, não uma
#      propriedade do índice. Valores de STI desta cadeia não estão na mesma
#      escala que os publicados.
#
# O limiar: a comparação é no desvio médio por intervalo (STI/50), porque o STI é
# a soma de 50 desvios em unidades de z-score.
#      Smith:  0,71 / 50 = 0,0142 z por intervalo
#      corte:  0,02 z por intervalo  (STI ≤ 1,0)
# O corte é a mesma ordem de grandeza de Smith, não o valor dele: o teste afirma
#   "um padrão perfeito produz STI próximo de zero, no sentido em que a fonte usa a
#   palavra", que é a propriedade publicada. Fixá-lo no valor que esta cadeia produz
#   ancoraria a suíte no resultado do próprio projeto, que é o oposto de uma âncora
#   externa.
STI_DO_PADRAO_PERFEITO_EM_SMITH_1995 = 0.71
CORTE_DE_REPRODUCAO_POR_INTERVALO = 0.02


def _registros_de_padrao_perfeito(n=15, semente=42):
    """Senoides de amplitudes e durações variadas: o gerador de Smith."""
    sorteio = np.random.default_rng(semente)
    registros = []
    for _ in range(n):
        amplitude = float(sorteio.uniform(0.3, 3.0))
        duracao = int(sorteio.integers(600, 1800))
        tempo = np.linspace(0.0, 1.0, duracao, endpoint=False)
        registros.append(amplitude * np.sin(2 * np.pi * tempo))
    return registros


def test_padrao_perfeito_reproduz_a_sanidade_de_smith(config):
    """Um padrão sem variação produz STI ≈ 0, no sentido em que Smith usa a palavra."""
    opcoes = config["inconsistencia"]
    pontos, intervalos = opcoes["pontos_no_tempo"], opcoes["pontos_do_desvio"]
    matriz = np.vstack(
        [
            normalizar_tempo(normalizar_amplitude(registro), pontos)
            for registro in _registros_de_padrao_perfeito()
        ]
    )
    desvio = matriz.std(axis=0, ddof=int(opcoes["ddof"]))
    sti = float(
        np.array([bloco.mean() for bloco in np.array_split(desvio, intervalos)]).sum()
    )
    por_intervalo = sti / intervalos

    assert por_intervalo <= CORTE_DE_REPRODUCAO_POR_INTERVALO, (
        "O padrão perfeito produziu STI={:.4f} ({:.5f} z por intervalo), acima do corte "
        "de {} z. Smith et al. (1995) obtiveram {} ({:.5f} z por intervalo) e chamaram "
        "isso de 'próximo de zero'.\n\nAlgum passo da cadeia passou a inventar variação "
        "onde não há: envoltória, z-score, normalização temporal, desvio ou soma. Este "
        "teste não diz QUAL, diz que a cadeia deixou de reproduzir a única referência "
        "numérica externa que a medida tem.".format(
            sti, por_intervalo, CORTE_DE_REPRODUCAO_POR_INTERVALO,
            STI_DO_PADRAO_PERFEITO_EM_SMITH_1995,
            STI_DO_PADRAO_PERFEITO_EM_SMITH_1995 / intervalos,
        )
    )


def test_o_config_agrega_o_sti_pela_mediana():
    """A agregação do config é a mediana das 8 frases.

    Média e mediana divergem quando uma frase é muito inconsistente,
    o caso clínico que importa.
    """
    from pathlib import Path

    import yaml

    raiz = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((raiz / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["inconsistencia"]["agregacao"] == "mediana", (
        "a agregação decidida é mediana; o config diz {!r}".format(
            cfg["inconsistencia"]["agregacao"]))

    texto = (raiz / "config.yaml").read_text(encoding="utf-8")
    assert "decisão pendente (fonoaudióloga)" not in texto, (
        "o config.yaml marca a agregação como decisão pendente, mas ela está "
        "definida como mediana; o comentário contradiz a chave")


def test_so_o_metodo_registrado_e_aceito(config):
    """Campo 17: a envoltória é a retificação de meia onda com o passa-baixa Butterworth."""
    opcoes = copy.deepcopy(config["inconsistencia"]["suavizacao"])
    assert opcoes == {"metodo": "meia_onda", "frequencia_de_corte_hz": 15, "ordem_do_filtro": 4}
    for outro in ("hilbert_butterworth", "rms"):
        opcoes["metodo"] = outro
        with pytest.raises(ValueError, match="meia_onda"):
            extrair_envoltoria(fala_sintetica(3.0), TAXA, opcoes)


def test_a_envoltoria_e_a_meia_onda_filtrada(config):
    from scipy.signal import butter, sosfiltfilt

    sinal = fala_sintetica(3.0)
    opcoes = config["inconsistencia"]["suavizacao"]
    sos = butter(4, 15.0, btype="low", fs=TAXA, output="sos")
    esperado = sosfiltfilt(sos, np.where(sinal > 0, sinal, 0.0))
    np.testing.assert_allclose(extrair_envoltoria(sinal, TAXA, opcoes), esperado, atol=1e-12)


def test_o_indice_do_participante_e_a_mediana_das_frases_com_indice():
    """Campo 17: a mediana, e não a média, dos índices das frases com bloco válido; o número
    de linhas de cada frase no arquivo não pesa."""
    from apoio_do_programa import carregar

    an = carregar("analise_do_estudo")
    linhas = ([{"pessoa": "P1", "frase": "a", "sti": 1.0}] * 5
              + [{"pessoa": "P1", "frase": "b", "sti": 2.0},
                 {"pessoa": "P1", "frase": "c", "sti": 30.0},
                 {"pessoa": "P1", "frase": "d", "sti": None},
                 {"pessoa": "P2", "frase": "a", "sti": 4.0},
                 {"pessoa": "P2", "frase": "b", "sti": 10.0},
                 {"pessoa": "P3", "frase": "a", "sti": None}])
    assert an.indice_por_participante(linhas) == {"P1": 2.0, "P2": 7.0}
