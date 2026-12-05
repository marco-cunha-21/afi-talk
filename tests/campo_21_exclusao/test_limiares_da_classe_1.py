"""Campo 21: os dois limiares da classe 1 medidos no áudio, com os valores do config.yaml.

Saturação: mais de 0,1 % das amostras no valor absoluto máximo do formato de 16 bits. Fala
cortada: menos de 0,1 s de silêncio entre a borda do arquivo e o começo ou o fim da fala.
Sinais sintéticos (um tom entre dois trechos de silêncio).
"""
import numpy as np
import pytest

from src import preprocess
from src.config import carregar_config

TAXA = 16000


@pytest.fixture(scope="module")
def config():
    config = carregar_config()
    assert config["audio"]["criterios_da_classe_1"]["saturacao"] == 0.001
    assert config["audio"]["criterios_da_classe_1"]["fala_cortada"] == {
        "inicio_s": 0.1, "fim_s": 0.1}
    return config


def _tom(silencio_antes_s, silencio_depois_s, duracao_s=1.0, amplitude=0.5):
    t = np.arange(int(duracao_s * TAXA)) / TAXA
    tom = amplitude * np.sin(2 * np.pi * 220 * t)
    return np.concatenate([np.zeros(int(silencio_antes_s * TAXA)), tom,
                           np.zeros(int(silencio_depois_s * TAXA))]).astype(np.float32)


def _tipo_da_reprovacao(sinal, config):
    try:
        preprocess.aplicar_criterios_da_classe_1(sinal, TAXA, config)
    except preprocess.AudioInvalido as erro:
        return erro.tipo
    return None


def test_fala_com_silencio_nas_duas_bordas_passa(config):
    assert _tipo_da_reprovacao(_tom(0.3, 0.3), config) is None


def test_fala_encostada_so_no_fim_do_arquivo_e_fala_cortada(config):
    sinal = _tom(0.3, 0.0)
    medidas = preprocess.medir_criterios_da_classe_1(sinal, TAXA, config)
    assert medidas["folga_inicio_s"] >= 0.1 and medidas["folga_fim_s"] < 0.1
    assert _tipo_da_reprovacao(sinal, config) == "fala cortada"


def test_fala_encostada_so_no_comeco_do_arquivo_e_fala_cortada(config):
    sinal = _tom(0.0, 0.3)
    medidas = preprocess.medir_criterios_da_classe_1(sinal, TAXA, config)
    assert medidas["folga_inicio_s"] < 0.1 and medidas["folga_fim_s"] >= 0.1
    assert _tipo_da_reprovacao(sinal, config) == "fala cortada"


@pytest.mark.parametrize("inicio,fim,reprova", [
    (0.10, 0.10, False), (0.09, 0.10, True), (0.10, 0.09, True), (0.50, 0.00, True)])
def test_a_folga_minima_vale_para_cada_borda(inicio, fim, reprova):
    valores = {"saturacao": 0.001, "fala_cortada": {"inicio_s": 0.1, "fim_s": 0.1},
               "classe_3_duracao_contada_acima_de_s": 10.0}
    medidas = {"fracao_no_teto": 0.0, "folga_inicio_s": inicio, "folga_fim_s": fim}
    criterios = [c for c, _texto in preprocess.reprovacoes_da_classe_1(medidas, valores)]
    assert criterios == (["fala_cortada"] if reprova else [])


def _com_amostras_no_teto(fracao):
    sinal = _tom(0.3, 0.3)
    n = int(round(fracao * sinal.size))
    meio = np.linspace(int(0.5 * TAXA), int(1.1 * TAXA), n).astype(int)
    sinal[meio] = 1.0
    return sinal, n / sinal.size


def test_meio_por_cento_das_amostras_no_teto_e_saturacao(config):
    sinal, fracao = _com_amostras_no_teto(0.005)
    assert fracao == pytest.approx(0.005, abs=1e-4)
    medidas = preprocess.medir_criterios_da_classe_1(sinal, TAXA, config)
    assert medidas["fracao_no_teto"] == pytest.approx(fracao)
    assert _tipo_da_reprovacao(sinal, config) == "saturada"


def test_menos_de_um_decimo_por_cento_no_teto_nao_e_saturacao(config):
    sinal, fracao = _com_amostras_no_teto(0.0005)
    assert 0 < fracao < 0.001
    assert _tipo_da_reprovacao(sinal, config) is None


@pytest.mark.parametrize("fracao,reprova", [(0.0010, False), (0.0011, True), (0.0050, True)])
def test_o_limiar_da_saturacao_e_um_decimo_por_cento(fracao, reprova):
    valores = {"saturacao": 0.001, "fala_cortada": None, "classe_3_duracao_contada_acima_de_s": None}
    medidas = {"fracao_no_teto": fracao, "folga_inicio_s": 1.0, "folga_fim_s": 1.0}
    criterios = [c for c, _texto in preprocess.reprovacoes_da_classe_1(medidas, valores)]
    assert criterios == (["saturacao"] if reprova else [])


def test_mais_de_dez_segundos_de_som_nao_exclui_e_fica_marcado(config):
    # Campo 21, classe 3: a gravação fica na análise e é contada.
    # silêncio em mais de 10 % dos quadros, para o piso de ruído sair do silêncio
    sinal = _tom(1.5, 1.5, duracao_s=10.5)
    medidas = preprocess.aplicar_criterios_da_classe_1(sinal, TAXA, config)
    assert medidas["duracao_apos_corte_s"] > 10
    assert medidas["duracao_acima_do_limite"] is True
    assert preprocess.aplicar_criterios_da_classe_1(
        _tom(0.3, 0.3), TAXA, config)["duracao_acima_do_limite"] is False


def test_saturacao_so_no_teto_positivo_do_int16_conta(config, tmp_path):
    """Campo 21: o teto do formato de 16 bits vale nos dois sinais; lido de um WAV, o positivo
    é 32767/32768. Com 0,5 % das amostras em +32767 e nenhuma em -32768, a gravação é
    saturada."""
    import soundfile as sf
    sinal = _tom(0.3, 0.3)
    n = sinal.size
    picos = np.linspace(int(0.3 * TAXA) + 100, n - int(0.3 * TAXA) - 100,
                        int(0.005 * n)).astype(int)
    inteiro = np.round(sinal * 32767).astype(np.int16)
    inteiro[picos] = 32767
    caminho = tmp_path / "positivo.wav"
    sf.write(caminho, inteiro, TAXA, subtype="PCM_16")
    with pytest.raises(preprocess.AudioInvalido) as erro:
        preprocess.preprocessar_arquivo(caminho, config, classe_1=True)
    assert erro.value.tipo == "saturada"


@pytest.mark.parametrize("amostras,reprova", [(4000, False), (3999, True)])
def test_o_minimo_de_som_e_um_quarto_de_segundo_inclusive(config, amostras, reprova):
    """Campo 21: menos de 0,25 s de som depois do corte é classe 1; exatamente 0,25 s (4.000
    amostras a 16 kHz) fica."""
    assert config["audio"]["duracao_minima_s"] == 0.25
    assert config["audio"]["taxa_amostragem"] == TAXA
    tom = (0.5 * np.sin(2 * np.pi * 220 * np.arange(amostras) / TAXA)).astype(np.float32)
    assert len(preprocess.cortar_silencio(
        tom, config["audio"]["cortar_silencio"]["top_db"])) == amostras
    try:
        preprocess.preprocessar_sinal(tom, TAXA, config)
        tipo = None
    except preprocess.AudioInvalido as erro:
        tipo = erro.tipo
    assert tipo == ("curta demais" if reprova else None)


def _int16_com_picos(valor, quantos, n=1000):
    sinal = np.zeros(n, dtype=np.int16)
    sinal[100:900] = (3000 * np.sin(np.arange(800) / 5)).astype(np.int16)
    sinal[np.linspace(200, 800, quantos).astype(int)] = valor
    return sinal


@pytest.mark.parametrize("valor,quantos,reprova", [
    (32767, 2, True), (-32768, 2, True), (-32767, 2, True), (32766, 2, False),
    (-32766, 2, False), (32767, 1, False)])
def test_o_teto_da_saturacao_e_o_valor_maximo_do_int16(config, valor, quantos, reprova):
    """Campo 21: "the maximum absolute value of the 16-bit format". Em 1.000 amostras, duas no
    teto (|valor| de 32767 ou mais, nos dois sinais) passam de 0,1 % e reprovam; as mesmas duas
    uma unidade abaixo do teto não contam; uma só no teto é exatamente 0,1 % e não reprova."""
    medidas = preprocess.medir_criterios_da_classe_1(_int16_com_picos(valor, quantos), TAXA,
                                                      config)
    esperado = quantos / 1000 if abs(int(valor)) >= 32767 else 0.0
    assert medidas["fracao_no_teto"] == pytest.approx(esperado)
    valores = {"saturacao": 0.001, "fala_cortada": None,
               "classe_3_duracao_contada_acima_de_s": None}
    criterios = [c for c, _t in preprocess.reprovacoes_da_classe_1(
        dict(medidas, folga_inicio_s=1.0, folga_fim_s=1.0), valores)]
    assert criterios == (["saturacao"] if reprova else [])


@pytest.mark.parametrize("duracao, acima", [(9.99, False), (10.0, False), (10.01, True)])
def test_classe_3_so_com_mais_de_10_s(duracao, acima):
    """Campo 21: "more than 10 s of sound"; 10 s exatos não contam."""
    from src import preprocess as P
    r = P.duracao_acima_do_limite({"duracao_apos_corte_s": duracao},
                                  {P.DURACAO_DA_CLASSE_3: 10.0})
    assert r[P.SINAL_DE_DURACAO] is acima
