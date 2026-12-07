"""mllf.pretrain.trainer: the prepared-data cache shared by pretraining runs."""
import pytest


torch = pytest.importorskip('torch')

from mllf.pretrain import trainer  # noqa: E402  (after the torch skip)
from mllf.pretrain.config import PretrainOptions  # noqa: E402
from mllf.pretrain.features import RunInputs  # noqa: E402


CONFIG = {'reward': {'w_P': 0.5}, 'unimol': {'env_input': 'phase'}}


@pytest.fixture
def stub_preparation(monkeypatch):
    """The preparation steps replaced by stand-ins that count their calls."""
    calls = []

    def select(runs, opts, reward_config):
        calls.append('select')
        return runs[:2]
    monkeypatch.setattr(trainer, 'select_runs', select)
    monkeypatch.setattr(trainer, 'build_run_inputs', lambda runs, unimol, out: RunInputs(
        graph_cache=[None] * len(runs), n_ok=len(runs), nsubs_by_system={}, consensus={}))
    monkeypatch.setattr(trainer, 'build_pairwise_weights', lambda runs, nsubs, hyg: {0: 1.0})
    monkeypatch.setattr(trainer, 'build_pair_advantages', lambda runs, cache, rc: {0: 0.5})
    monkeypatch.setattr(trainer, 'assign_run_rewards', lambda runs, rc: len(runs))
    return calls


def test_prepare_only_writes_the_cache_and_a_second_run_loads_it(tmp_path, stub_preparation):
    cache = tmp_path / 'data.pt'
    runs = [{'id': k} for k in range(3)]
    opts = PretrainOptions(data_cache=cache, prepare_only=True, max_runs_per_combo=15)
    trainer.pretrain_with_runs(runs, tmp_path / 'prep', CONFIG, opts)
    assert cache.exists() and stub_preparation == ['select']
    data = trainer.load_data_cache(cache, CONFIG, PretrainOptions(
        data_cache=cache, max_runs_per_combo=15, learning_rate=3e-4, awr_temperature=1.0))
    assert [r['id'] for r in data['runs']] == [0, 1]
    assert data['inputs'].n_ok == 2 and data['advantages'] == {0: 0.5}
    assert stub_preparation == ['select']          # loading prepares nothing


def test_a_cache_prepared_with_other_selection_settings_is_refused(tmp_path, stub_preparation):
    cache = tmp_path / 'data.pt'
    trainer.pretrain_with_runs([{'id': 0}], tmp_path / 'prep', CONFIG, PretrainOptions(
        data_cache=cache, prepare_only=True, max_runs_per_combo=15))
    with pytest.raises(ValueError, match='max_runs_per_combo'):
        trainer.load_data_cache(cache, CONFIG, PretrainOptions(max_runs_per_combo=10))
    with pytest.raises(ValueError, match='reward'):
        trainer.load_data_cache(cache, {**CONFIG, 'reward': {'w_P': 1.0}},
                                PretrainOptions(max_runs_per_combo=15))
    assert trainer.load_data_cache(None, CONFIG, PretrainOptions()) is None
