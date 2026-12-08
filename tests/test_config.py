import pytest

from shm.config import CONFIGS_DIR, Config, read_changes


def test_change():
    config = Config().change(["d_model=256", "lr=1e-4", "dropout=0", "to_c=false", "tokenizer=MMM",
                              'tokenizer_settings={"base_tokenizer": "REMI"}', "time_signatures=[[4, 4], [3, 4]]"])
    assert config == Config(d_model=256, lr=1e-4, dropout=0.0, to_c=False, tokenizer="MMM",
                            tokenizer_settings={"base_tokenizer": "REMI"}, time_signatures=((4, 4), (3, 4)))
    assert config.change([]) == config


@pytest.mark.parametrize("change", [
    "d_modl=256", "d_model", "d_model=big", "d_model=2.5", "to_c=maybe", "time_signatures=4/4", "time_signatures=4",
    "time_signatures=[4, 4]", "tokenizer_settings=5", "slots_per_beat=7", "min_bars=17", "n_heads=3", "epochs=0"])
def test_mistakes_are_errors(change):
    with pytest.raises(ValueError):
        Config().change([change])


def test_save_load(tmp_path):
    config = Config(max_bars=8, time_signatures=((4, 4), (3, 4)), tokenizer_settings={"a": 1})
    config.save(tmp_path / "config.json")
    assert Config.load(tmp_path / "config.json") == config


def test_show_marks_what_is_not_default():
    marked = [line.split()[0] for line in Config(d_model=256, to_c=False).show().split("\n") if "default" in line]
    assert marked == ["to_c", "d_model"]


@pytest.mark.parametrize("path", sorted(CONFIGS_DIR.glob("*.toml")), ids=lambda path: path.stem)
def test_config_files_work(path):
    assert Config().change(read_changes(path)) != Config()


def test_read_changes(tmp_path):
    path = tmp_path / "x.toml"
    path.write_text('lr = 1e-4\nto_c = false\ntokenizer = "MMM"\ntokenizer_settings = {base_tokenizer = "REMI"}\n'
                    'time_signatures = [[4, 4], [3, 4]]  # comment\n')
    assert Config().change(read_changes(path)) == Config(
        lr=1e-4, to_c=False, tokenizer="MMM", tokenizer_settings={"base_tokenizer": "REMI"},
        time_signatures=((4, 4), (3, 4)))
