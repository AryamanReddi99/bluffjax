"""Kuhn and Leduc exploitability (bluffjax/utils/game_utils/{kuhn,leduc}_exploitability.py)
against OpenSpiel's (kuhn_poker, leduc_poker; player 0 acts first), for
uniform play and random policies mapped infoset by infoset."""

import numpy as np
import pytest

pyspiel = pytest.importorskip("pyspiel")

from open_spiel.python import policy as os_policy  # noqa: E402
from open_spiel.python.algorithms import exploitability as os_expl  # noqa: E402

from bluffjax.utils.game_utils import kuhn_exploitability as kuhn  # noqa: E402
from bluffjax.utils.game_utils import leduc_exploitability as leduc  # noqa: E402


def random_rows(legal_mask, seed, alpha):
    """Dirichlet(alpha) rows over each row's legal actions; seed None is
    uniform."""
    legal_mask = np.asarray(legal_mask, bool)
    if seed is None:
        x = legal_mask.astype(np.float64)
    else:
        x = np.random.default_rng(seed).gamma(alpha, size=legal_mask.shape) * legal_mask
        x[legal_mask & (x == 0)] = 1e-300
    return x / x.sum(-1, keepdims=True)


POLICIES = [(None, None), (0, 1.0), (1, 0.3), (2, 0.1)]


@pytest.mark.parametrize("seed,alpha", POLICIES)
def test_kuhn_matches_openspiel(seed, alpha):
    table = random_rows(np.ones((len(kuhn.INFOSETS), 2)), seed, alpha)
    game = pyspiel.load_game("kuhn_poker")
    tab = os_policy.TabularPolicy(game)
    assert sorted(tab.state_lookup) == sorted(kuhn.INFOSETS)  # same infoset keys
    for key, row in zip(kuhn.INFOSETS, table):
        tab.policy_for_key(key)[:] = row
    ours = kuhn.exploitability_from_policy_array(table)
    assert ours == pytest.approx(os_expl.exploitability(game, tab), abs=1e-12)
    if seed is None:
        assert ours == pytest.approx(0.4583333333333333, abs=1e-12)


@pytest.mark.parametrize("seed,alpha", POLICIES)
def test_leduc_matches_openspiel(seed, alpha):
    legal = np.zeros((len(leduc._INFOSET_LIST), 3), bool)
    for i, (_, actions) in enumerate(leduc._INFOSET_LIST):
        legal[i, list(actions)] = True
    table = random_rows(legal, seed, alpha)

    game = pyspiel.load_game("leduc_poker")
    tab = os_policy.TabularPolicy(game)
    row_of = {key[:5]: i for i, (key, _) in enumerate(leduc._INFOSET_LIST)}
    filled = set()

    def walk(state, cards, board, seq1, seq2):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for a, _ in state.chance_outcomes():
                if len(cards) < 2:
                    walk(state.child(a), cards + (a,), board, seq1, seq2)
                else:
                    walk(state.child(a), cards, a, seq1, seq2)
            return
        p = state.current_player()
        i = row_of[(p, cards[p], board, seq1, seq2)]
        assert np.array_equal(np.nonzero(legal[i])[0], state.legal_actions())
        tab.policy_for_key(state.information_state_string(p))[:] = table[i]
        filled.add(state.information_state_string(p))
        for a in state.legal_actions():
            if board < 0:
                walk(state.child(a), cards, board, seq1 + (a,), seq2)
            else:
                walk(state.child(a), cards, board, seq1, seq2 + (a,))

    walk(game.new_initial_state(), (), -1, (), ())
    assert len(filled) == len(tab.state_lookup) == len(leduc._INFOSET_LIST)
    ours = leduc.exploitability_from_policy_array(table, leduc._KEY_TO_IDX)
    assert ours == pytest.approx(os_expl.exploitability(game, tab), abs=1e-10)
