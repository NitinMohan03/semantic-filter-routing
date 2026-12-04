from semroute.env import load_dotenv


def test_load_dotenv_sets_missing_only(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text('# comment\nA_KEY=abc\nexport B_KEY="q v"\nEMPTY=\nC_KEY=new\nnot a line\n')
    monkeypatch.delenv("A_KEY", raising=False)
    monkeypatch.delenv("B_KEY", raising=False)
    monkeypatch.delenv("EMPTY", raising=False)
    monkeypatch.setenv("C_KEY", "existing")
    loaded = load_dotenv(p)
    import os

    assert sorted(loaded) == ["A_KEY", "B_KEY"]
    assert os.environ["A_KEY"] == "abc" and os.environ["B_KEY"] == "q v"
    assert os.environ["C_KEY"] == "existing"   # environment wins
    assert "EMPTY" not in os.environ


def test_missing_file_is_noop(tmp_path):
    assert load_dotenv(tmp_path / "nope.env") == []
