"""Nome da pasta da avaliação oficial quando o carimbo de tempo já foi usado.

`gravar_avaliacao_oficial` dá à pasta de resultados e ao arquivo protegido das transcrições
o mesmo nome, com o carimbo do segundo. Se o nome já existe, entra um sufixo numérico; a
pasta que já existia não é tocada. Banco sintético.
"""
import threading
from pathlib import Path

from src import avaliacao_estudo as A
from src import io_store

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import config  # noqa: F401
from tests.apoio_do_lote import _lote


def test_pasta_de_resultados_existente_ganha_sufixo(monkeypatch, config):  # noqa: F811
    from datetime import datetime, timezone

    fixo = datetime(2026, 9, 28, 4, 0, 0, tzinfo=timezone.utc)

    class _Relogio(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixo

    monkeypatch.setattr(A, "datetime", _Relogio)
    nome = fixo.strftime("%Y-%m-%d_%H-%M-%S_UTC") + "_avaliacao_oficial"
    antiga = Path(config["caminhos"]["resultados"]) / nome
    antiga.mkdir(parents=True)
    (antiga / "da_execucao_anterior.txt").write_text("x", encoding="utf-8")
    saida = {}
    fio = threading.Thread(
        target=lambda: saida.update(r=A.gravar_avaliacao_oficial(config, _lote())),
        daemon=True)
    fio.start()
    fio.join(timeout=60)
    assert not fio.is_alive()
    assert saida["r"]["resultados"].name == nome + "_1"
    assert (antiga / "da_execucao_anterior.txt").read_text(encoding="utf-8") == "x"


def test_tres_auditorias_do_mesmo_segundo_nao_penduram(monkeypatch, config):  # noqa: F811
    from datetime import datetime, timezone

    fixo = datetime(2026, 9, 28, 3, 30, 0, tzinfo=timezone.utc)

    class _Relogio(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixo

    monkeypatch.setattr(A, "datetime", _Relogio)
    nome = fixo.strftime("%Y-%m-%d_%H-%M-%S_UTC") + "_avaliacao_oficial"
    protegida = io_store.pasta_store(config) / "transcricoes"
    protegida.mkdir(parents=True, exist_ok=True)
    for n in (nome, nome + "_1", nome + "_2"):
        (protegida / (n + ".json")).write_text("{}", encoding="utf-8")
    saida = {}
    fio = threading.Thread(
        target=lambda: saida.update(r=A.gravar_avaliacao_oficial(config, _lote())),
        daemon=True)
    fio.start()
    fio.join(timeout=60)
    assert not fio.is_alive(), "gravar_avaliacao_oficial pendurou na 3ª colisão"
    assert saida["r"]["resultados"].name == nome + "_3"


def test_quatro_auditorias_do_mesmo_segundo_nao_penduram(monkeypatch, config):  # noqa: F811
    from datetime import datetime, timezone

    fixo = datetime(2026, 9, 28, 3, 30, 0, tzinfo=timezone.utc)

    class _Relogio(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixo

    monkeypatch.setattr(A, "datetime", _Relogio)
    nome = fixo.strftime("%Y-%m-%d_%H-%M-%S_UTC") + "_avaliacao_oficial"
    protegida = io_store.pasta_store(config) / "transcricoes"
    protegida.mkdir(parents=True, exist_ok=True)
    for n in (nome, nome + "_1", nome + "_2", nome + "_3"):
        (protegida / (n + ".json")).write_text("{}", encoding="utf-8")
    saida = {}
    fio = threading.Thread(
        target=lambda: saida.update(r=A.gravar_avaliacao_oficial(config, _lote())),
        daemon=True)
    fio.start()
    fio.join(timeout=60)
    assert not fio.is_alive(), "gravar_avaliacao_oficial pendurou na 4ª colisão"
    assert saida["r"]["resultados"].name == nome + "_4"
