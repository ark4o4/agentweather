"""python -m agents.check_llm  -> make one real LLM call and say exactly what happened."""
import tempfile

from dotenv import load_dotenv

from agents.config import load_agent_config
from agents.llm import LLMClient
from agents.state_store import StateStore
from features.config import ROOT


def main() -> None:
    load_dotenv(ROOT / ".env")
    cfg = load_agent_config()
    llm = LLMClient(StateStore(tempfile.mkdtemp()), "check", cfg.llm_models, max_retries=0, timeout=cfg.llm_timeout_s)
    print("models to try, in order:", cfg.llm_models)
    r = llm.generate("check", "ping", "You are a helpful assistant.",
                     "Write one friendly sentence of at least ten words about sunny weather in Miami.",
                     fallback=lambda: "(template fallback used)")
    print(f"\nstatus : {r.status}\nused LLM: {r.used_llm}\nmodel  : {r.model}\nlatency: {r.latency_ms} ms\n"
          f"error  : {r.error}\ntext   : {r.text}")
    if not r.used_llm:
        print("\nThe pipeline still works (templates are used), but fix the error above to get LLM wording.")


if __name__ == "__main__":
    main()
