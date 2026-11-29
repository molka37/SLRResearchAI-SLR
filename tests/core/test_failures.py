from slrresearch.core.failures import FailureLog, error_text


def test_disjoncteur_s_ouvre_apres_echecs_consecutifs_et_se_referme_sur_succes():
    log = FailureLog(max_consecutive=3)
    log.record("evidence", RuntimeError("429"))
    log.record("evidence", RuntimeError("429"))
    assert not log.tripped
    log.success()  # un succès remet le compteur à zéro
    for _ in range(3):
        entry = log.record("evidence", RuntimeError("429"), rq_id="RQ1")
    assert log.tripped and entry["breaker_opened"] and entry["rq_id"] == "RQ1"
    assert len(log.entries) == 5


def test_echec_avec_repli_local_n_ouvre_pas_le_disjoncteur():
    log = FailureLog(max_consecutive=1)
    log.record("facets", ValueError("x"), counts=False)
    assert not log.tripped and log.entries[0]["error_type"] == "ValueError"


def test_suivi_en_echec_ne_casse_pas_l_enregistrement():
    def broken(entry):
        raise RuntimeError("interface")

    log = FailureLog(on_failure=broken)
    log.record("judge", TimeoutError())
    assert log.entries[0]["error"] == "TimeoutError"


def test_message_d_erreur_tronque_et_sur_une_ligne():
    assert error_text(RuntimeError("a\n  b" + "c" * 500), limit=10) == "RuntimeError: a bccccccc"
