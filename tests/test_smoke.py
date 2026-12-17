from rolefit_ai import __version__
from rolefit_ai.cli import main
from rolefit_ai.config import Settings


def test_default_settings_respect_extraction_temperature_bounds() -> None:
    settings = Settings(_env_file=None)
    assert __version__ == "0.1.0"
    assert 0.0 <= settings.llm_extraction_temperature <= 0.2
    assert settings.llm_base_url.endswith("/v1")


def test_cli_config_command(capsys) -> None:
    assert main(["config"]) == 0
    assert "extraction=" in capsys.readouterr().out
