from pathlib import Path

from alc.paths import DEFAULT_PATHS_FILE, REPO_ROOT, load_paths


def _write(tmp_path, text):
    f = tmp_path / "p.yaml"
    f.write_text(text)
    return f


def test_default_file_loads():
    p = load_paths(DEFAULT_PATHS_FILE, env={})
    assert p.base_models["ouro"].name == "Ouro-1.4B"
    assert p.base_models["qwen"].name == "Qwen3-1.7B-Base"
    assert p.device == "cuda:0"
    assert p.outputs == REPO_ROOT / "outputs"


def test_env_overrides_and_rebase(tmp_path):
    f = _write(tmp_path, "model_root: /a/models\nbase_models: {ouro: /a/models/base/O, qwen: /elsewhere/Q}\n"
                         "adapters: /a/models/adapters\noutputs: outputs\ndevice: cuda:0\n")
    p = load_paths(f, env={"ALC_MODEL_ROOT": str(tmp_path / "m"), "ALC_DEVICE": "cuda:1",
                           "ALC_OUTPUTS": str(tmp_path / "out")})
    assert p.model_root == tmp_path / "m"
    assert p.base_models["ouro"] == tmp_path / "m" / "base" / "O"   # re-rooted
    assert p.base_models["qwen"] == Path("/elsewhere/Q")            # outside root: untouched
    assert p.adapters == tmp_path / "m" / "adapters"
    assert p.device == "cuda:1" and p.outputs == tmp_path / "out"


def test_relative_paths_and_revisions(tmp_path):
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "REVISIONS.txt").write_text("ByteDance/Ouro-1.4B abc123\nQwen/Qwen3-1.7B-Base def456\n")
    f = _write(tmp_path, f"model_root: {tmp_path}\nbase_models: {{ouro: base/O}}\nadapters: adapters\n")
    p = load_paths(f, env={"ALC_QWEN_PATH": "/q"})
    assert p.base_models["ouro"] == tmp_path / "base" / "O"
    assert p.base_models["qwen"] == Path("/q")
    assert p.adapters == tmp_path / "adapters"
    assert p.base_revision("ouro") == "abc123" and p.base_revision("qwen") == "def456"


def test_example_3090_file_parses():
    p = load_paths(REPO_ROOT / "configs/common/paths_3090.example.yaml", env={})
    assert p.base_models["ouro"] == p.model_root / "base" / "Ouro-1.4B"
