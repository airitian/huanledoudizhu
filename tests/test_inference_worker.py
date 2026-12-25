import threading

import pytest

from scripts.run_offline_eval import make_random_state
from strategy.router import StrategyRouter


class Engine:
    name = "douzero"
    device_str = "cpu"

    def __init__(self):
        self.calls = []
        self.release = threading.Event()

    def is_ready(self, role):
        return True

    def act(self, info, moves):
        self.calls.append(threading.current_thread())
        if len(self.calls) == 1:
            self.release.wait(5)
            return moves[0], 1
        return moves[-1], 2

    def rank_actions(self, info, moves):
        return [self.act(info, moves)]


def test_slow_cpu_inference_does_not_block_or_reuse_stale_result():
    engine = Engine()
    router = StrategyRouter({"timing": {"engine_timeout_s": .05}}, engine)
    st = make_random_state(1000)
    try:
        decision = router.decide_play(st)
        assert decision.source == "rule_fallback"
        assert "权重未就绪" not in decision.note
        first = router._engine_pending
        assert not first.done()
        assert router.decide_play(st).source == "rule_fallback"
        assert router._engine_pending is first
    finally:
        engine.release.set()
    first.result(timeout=2)
    router.engine_timeout_s = 2
    assert router._call_engine_with_timeout(st, [[3], [4]], rank=True) == [([4], 2)]
    assert len(engine.calls) == 2 and engine.calls[0] is engine.calls[1]


def test_worker_recovers_from_engine_failure():
    engine = Engine()
    def broken(info, moves):
        raise RuntimeError("engine failed")

    engine.act = broken
    router = StrategyRouter({"timing": {"engine_timeout_s": 2}}, engine)
    st = make_random_state(1001)
    assert router.decide_play(st).source == "rule_fallback"
    del engine.act
    engine.release.set()
    assert router.decide_play(st).source == "douzero"


def test_shared_history_scores_match_original_batch():
    torch = pytest.importorskip("torch")
    from game.card_rules import CardRules
    from strategy.douzero_models import encode_douzero_obs
    from utils.config_loader import load_config

    engine = StrategyRouter(load_config("config").strategy).engine
    roles = set()
    for seed in [1000, 1001, 1002]:
        st = make_random_state(seed)
        if not engine.is_ready(st.my_role):
            pytest.skip("local checkpoints unavailable")
        if engine.model_archs[st.my_role] != "lstm":
            pytest.skip("LSTM checkpoints required")
        roles.add(st.my_role)
        info = st.to_douzero_infoset()
        info["card_play_action_seq"] = [[3], [4], [], [17], [30], [], []]
        moves = CardRules.generate_legal_moves(st.my_hand_env, [])
        model = engine.models[st.my_role]
        with torch.no_grad():
            def scores(shared):
                z, x = encode_douzero_obs(info, moves, shared_history=shared)
                assert len(z) == (1 if shared else len(moves))
                return model(torch.from_numpy(z).to(engine.device_str),
                             torch.from_numpy(x).to(engine.device_str), return_value=True)["values"]
            full, compact = scores(False), scores(True)
            torch.testing.assert_close(full, compact, rtol=1e-5, atol=1e-6)
            assert full.argmax() == compact.argmax()
    assert len(roles) == 3


def test_close_stops_worker_and_allows_restart():
    engine = Engine()
    engine.release.set()
    router = StrategyRouter({"timing": {"engine_timeout_s": 2}}, engine)
    st = make_random_state(1002)
    assert router.decide_play(st).source == "douzero"
    first_thread = router._engine_thread
    assert first_thread is not None and first_thread.is_alive()
    router.close()
    router.close()  # idempotent
    assert not first_thread.is_alive()
    assert router._engine_jobs is None and router._engine_thread is None
    assert router.decide_play(st).source == "douzero"
    assert router._engine_thread is not first_thread
    router.close()
