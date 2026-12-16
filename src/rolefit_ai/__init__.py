"""RoleFit AI — адаптація CV під вакансію з контролем фактів і ручним підтвердженням змін."""

from rolefit_ai.config import get_settings

__version__ = "0.1.0"


def main() -> None:
    s = get_settings()
    print(
        f"RoleFit AI v{__version__} | endpoint={s.llm_base_url} | "
        f"extraction={s.llm_extraction_model} (temp={s.llm_extraction_temperature}) | "
        f"rewrite={s.llm_rewrite_model} (temp={s.llm_rewrite_temperature})"
    )
