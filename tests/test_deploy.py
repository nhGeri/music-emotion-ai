import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("deploy_space", Path(__file__).parents[1] / "scripts" / "deploy_space.py")
deploy_space = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(deploy_space)


def test_space_url_follows_hf_naming():
    assert deploy_space.space_url("Kovacs/music-emotion-ai") == "https://kovacs-music-emotion-ai.hf.space"
    assert deploy_space.space_url("a.b/my_app") == "https://a-b-my-app.hf.space"
