"""Controlled LIVE smoke test of the OpenAI provider. Sends real, billed API requests — only with ``--confirm``.

Exactly three requests, on one sample (fabricnet_0055.jpg):
  1. fabric identification from the image   (Responses API, structured output -> FabricIdentification)
  2. AI fabric report                       (Responses API, structured output -> FabricReport)
  3. one chatbot follow-up question          (Responses API, text)
then a PDF built from the real outputs. Prints request ids, token usage, HTTP attempts (retries), an estimated cost,
checks that the composition/GSM outputs are unchanged, and flags numbers or defect claims that the models did not
produce. The API key is never printed.

    venv\\Scripts\\python.exe scripts\\live_smoke_openai.py            # dry run: shows the plan, sends nothing
    venv\\Scripts\\python.exe scripts\\live_smoke_openai.py --confirm  # sends the 3 requests

Configuration: BWORTH_LLM_PROVIDER must resolve to "openai" (environment or .streamlit/secrets.toml); the key is
OPENAI_API_KEY from .streamlit/secrets.toml or the environment; the model is BWORTH_LLM_MODEL or the default.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# USD per 1M tokens (input, cached input, output), standard tier, prompts under 272K tokens — from
# https://developers.openai.com/api/docs/pricing as read on 2026-12-17. Unknown models get no estimate.
PRICES = {
    "gpt-6.3-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
}
SAMPLE = ROOT / "GSM_Fabric" / "Dataset" / "images" / "fabricnet_0055.jpg"
QUESTION = "What does the estimated GSM indicate for this fabric, and is it suitable for T-shirts?"


def load_secrets() -> dict:
    f = ROOT / ".streamlit" / "secrets.toml"
    return tomllib.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def number_claims(text: str, allowed_pct: set[float], allowed_gsm: set[float]) -> list[str]:
    """Every percentage / g/m² figure in ``text`` that does not match a model output or a supplied reference value."""
    flags = []
    for m in re.finditer(r"(\d{1,3}(?:\.\d+)?)\s?%", text):
        v = float(m.group(1))
        if not any(abs(v - a) <= 0.51 for a in allowed_pct):
            flags.append(f"percentage {m.group(0)!r}: …{text[max(0, m.start() - 60):m.end() + 30]}…")
    for m in re.finditer(r"(\d{2,4}(?:\.\d+)?)\s?(?:g/m²|g/m2|gsm|GSM|g per m)", text):
        v = float(m.group(1))
        if not any(abs(v - a) <= 1.0 for a in allowed_gsm):
            flags.append(f"GSM figure {m.group(0)!r}: …{text[max(0, m.start() - 60):m.end() + 30]}…")
    return flags


def defect_claims(text: str) -> list[str]:
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        s = sent.lower()
        if re.search(r"defect (model|detection|detector)", s) and not re.search(
                r"unavailable|not (yet )?(available|integrated|run)|no defect[- ]detection|none", s):
            out.append(sent.strip())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="actually send the 3 billed API requests")
    ap.add_argument("--pdf", default=str(ROOT / "output" / "live_smoke_openai_report.pdf"))
    args = ap.parse_args()

    from backend.llm.config import LLMConfig

    secrets = load_secrets()
    cfg = LLMConfig.from_env(secrets)
    if cfg.provider != "openai":
        print(f"BWORTH_LLM_PROVIDER resolves to {cfg.provider!r}, not 'openai'. Set it in .streamlit/secrets.toml or "
              "the environment. Nothing was sent (no fallback to another provider).")
        return 2
    import os
    key = secrets.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    key_source = ("secrets.toml" if secrets.get("OPENAI_API_KEY") else "environment") if key else None
    price = PRICES.get(cfg.model)
    print(f"provider=openai model={cfg.model} effort={cfg.effort} chat_effort={cfg.chat_effort} "
          f"timeout={cfg.timeout_s:.0f}s max_retries={cfg.max_retries} key={'found in ' + key_source if key else 'MISSING'}")
    print(f"pricing used for the estimate: {price or 'unknown model - no estimate'} (USD per 1M: input, cached, output)")
    print(f"sample: {SAMPLE.relative_to(ROOT)}  exists={SAMPLE.is_file()}")
    if not key:
        print("No OPENAI_API_KEY found. Nothing was sent.")
        return 2
    if not args.confirm:
        print("\nDry run: would send 3 requests (identification, report, 1 chat question). Re-run with --confirm.")
        return 0

    import httpx2
    import openai

    from backend.llm.context import FabricRecord, build_model_results
    from backend.llm.fabric_analyzer import identify_fabric
    from backend.llm.fabric_chat import ask
    from backend.llm.images import prepare_image
    from backend.llm.knowledge_base import GSM_REFERENCE
    from backend.llm.openai_provider import OpenAIProvider
    from backend.llm.pdf_report import build_pdf
    from backend.llm.report_generator import generate_report
    from backend.llm.schemas import FabricIdentification, FabricReport
    from configs.config import display_label
    from inference.analysis import analyze_fabric
    from inference.composition.predict import CompositionPredictor
    from inference.gsm.predict import GSMPredictor
    from PIL import Image

    # ---- local ML analysis (unchanged pipelines)
    comp_pred, gsm_pred = CompositionPredictor(device="cpu"), GSMPredictor(device="cpu")
    analysis = analyze_fabric(SAMPLE, comp_pred, gsm_pred)
    direct_comp, direct_gsm = comp_pred.predict(SAMPLE), gsm_pred.predict(SAMPLE)
    mr = build_model_results(analysis, {"model": "13-class baseline", "output_type": "cotton-percentage category",
                                        "notes": ["The score is an uncalibrated top-class probability."]}, display_label)
    snapshot = json.dumps(mr, sort_keys=True)
    part = prepare_image(analysis.image, cfg)
    sent = Image.open(io.BytesIO(part.data))
    print(f"\nimage: original {analysis.image.size} -> sent {sent.size} {part.media_type}, {len(part.data):,} bytes, "
          f"EXIF tags in sent copy: {len(sent.getexif())}")
    print("ML outputs:", json.dumps({"composition": mr["composition"].get("predicted"),
                                     "score": mr["composition"].get("top_class_probability_uncalibrated"),
                                     "gsm": mr["gsm"].get("estimated_gsm_g_per_m2")}, ensure_ascii=False))
    record = FabricRecord("Fabric 1 (live smoke test)", "sample", part, mr)

    # ---- client with attempt counting (no content or headers logged)
    attempts = {"n": 0}
    http = httpx2.Client(event_hooks={"request": [lambda req: attempts.__setitem__("n", attempts["n"] + 1)]})
    sdk = openai.OpenAI(api_key=key, timeout=cfg.timeout_s, max_retries=cfg.max_retries, http_client=http)
    provider = OpenAIProvider(cfg, client=sdk)
    usage: list[dict] = []
    for name in ("parse", "create"):
        real = getattr(sdk.responses, name)

        def wrapped(*a, _real=real, _name=name, **kw):
            before, t0 = attempts["n"], time.time()
            r = _real(*a, **kw)
            u = r.usage
            usage.append({"call": f"responses.{_name}", "request_id": getattr(r, "_request_id", None),
                          "model": r.model, "status": r.status, "seconds": round(time.time() - t0, 1),
                          "http_attempts": attempts["n"] - before,
                          "input": u.input_tokens, "cached": u.input_tokens_details.cached_tokens,
                          "output": u.output_tokens, "reasoning": u.output_tokens_details.reasoning_tokens})
            return r
        setattr(sdk.responses, name, wrapped)

    results, history = {}, []
    steps = [("identification", lambda: identify_fabric(provider, record.image)),
             ("report", lambda: generate_report(provider, record)),
             ("chat", lambda: ask(provider, record, history, QUESTION))]
    for step, fn in steps:
        if step != "identification" and record.identification is None:
            print(f"\n=== {step.upper()}: SKIPPED (identification failed)")
            continue
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001
            print(f"\n=== {step.upper()}: FAILED {type(exc).__name__}: {exc}")
            cause = exc.__cause__
            if cause is not None:
                print(f"    cause: {type(cause).__name__} status={getattr(cause, 'status_code', None)} "
                      f"request_id={getattr(cause, 'request_id', None)} code={getattr(cause, 'code', None)}")
            continue
        results[step] = out
        if step == "identification":
            record.identification = FabricIdentification.model_validate(out.model_dump())   # schema re-check
        elif step == "report":
            record.report = FabricReport.model_validate(out.model_dump())
        print(f"\n=== {step.upper()}: OK")
        print(out.model_dump_json(indent=2) if hasattr(out, "model_dump_json") else out)

    # ---- checks
    print("\n=== CHECKS")
    print("schema validation: identification", "pass" if "identification" in results else "n/a",
          "| report", "pass" if "report" in results else "n/a")
    print("ML outputs unchanged after LLM steps:", json.dumps(record.model_results, sort_keys=True) == snapshot)
    print("pipeline == direct predictions:", analysis.composition.probabilities == direct_comp.probabilities,
          analysis.gsm.gsm == direct_gsm.gsm)
    if record.identification is not None:
        print("GSM plausibility:", record.plausibility().message)
    if "chat" in results:
        print("chat history roles:", [m["role"] for m in history])
    allowed_pct = {round(v * 100, 1) for v in mr["composition"].get("probabilities", {}).values()}
    allowed_pct |= {float(x) for lbl in mr["composition"].get("probabilities", {}) for x in re.findall(r"\d+", lbl)}
    allowed_pct |= {float(x) for lbl in mr["composition"].get("probabilities", {})
                    for x in re.findall(r"\d+", display_label(lbl))}
    gsm_val = mr["gsm"].get("estimated_gsm_g_per_m2")
    allowed_gsm = ({float(gsm_val)} if gsm_val is not None else set()) | {
        float(x) for ref in GSM_REFERENCE for x in re.findall(r"\d+", str(ref))}
    llm_text = " ".join(json.dumps(results[k].model_dump(), ensure_ascii=False)
                        for k in ("identification", "report") if k in results) + " " + str(results.get("chat", ""))
    flags = number_claims(llm_text, allowed_pct, allowed_gsm)
    print("numeric claims not traceable to model outputs or reference ranges:", flags or "none")
    print("defect-model assertions:", defect_claims(llm_text) or "none")
    if record.identification is not None:
        print("visual defects reported by the vision LLM (observations, not a defect model):",
              record.visible_defects() or "none")

    # ---- PDF
    try:
        pdf = build_pdf(record)
        Path(args.pdf).parent.mkdir(parents=True, exist_ok=True)
        Path(args.pdf).write_bytes(pdf)
        print(f"\nPDF: OK, {len(pdf):,} bytes -> {args.pdf}")
    except Exception as exc:  # noqa: BLE001
        print(f"\nPDF: FAILED {type(exc).__name__}: {exc}")

    # ---- usage and cost
    total = 0.0
    for u in usage:
        print("usage:", json.dumps(u))
        if price:
            p_in, p_cached, p_out = price
            total += ((u["input"] - u["cached"]) * p_in + u["cached"] * p_cached + u["output"] * p_out) / 1e6
    print(f"API responses: {len(usage)} | HTTP attempts incl. retries: {attempts['n']}")
    print(f"estimated cost: ${total:.4f} (list prices above; output includes reasoning tokens)" if price
          else "estimated cost: unknown model price")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
