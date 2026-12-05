"""`scripts/treinar_participantes.py` treina cada participante com a população da seleção do
campo 15: a lista dada e os doadores do grupo com AFI no banco.

Antes a população era só a lista. O registro (campos 15 e 18) põe entre os doadores todo
participante com AFI com treino válido, inclusive quem parou antes do teste; a população vem
de `io_store.populacao_da_varredura`, e o lote confere a mesma regra."""
from apoio_do_programa import carregar


def test_cada_participante_e_treinado_com_a_lista_e_os_doadores(monkeypatch, capsys):
    script = carregar("treinar_participantes")
    chamadas = []
    monkeypatch.setattr(script, "carregar_config", lambda caminho: {"config": caminho})
    monkeypatch.setattr(script, "populacao_da_varredura",
                        lambda config, lista: sorted(set(lista) | {"P003"}))
    monkeypatch.setattr(script, "treinar_para_pessoa",
                        lambda config, pessoa, participantes=None: chamadas.append(
                            (config, pessoa, list(participantes))))
    assert script.main(["P001", "P002", "--config", "outro.yaml"]) == 0
    populacao = ["P001", "P002", "P003"]
    assert chamadas == [({"config": "outro.yaml"}, "P001", populacao),
                        ({"config": "outro.yaml"}, "P002", populacao)]
    assert "classificador gravado para P002" in capsys.readouterr().out
