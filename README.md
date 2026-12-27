# Indonesian LLM Evaluation & RLHF Preference Benchmark (`id-llm-eval-rubric`)

A self-initiated **Indonesian AI Data Annotation, RLHF Evaluation, and Quality Assurance** portfolio benchmark built by **Muhammad Syafiqul Falakh** (Data Science Undergraduate, Institut Teknologi Sumatera).

This repository demonstrates end-to-end evaluation workflows used in **Indonesian Specialist / AI Trainer / RLHF** pipelines: writing an enforceable bilingual annotation rubric, evaluating pairwise LLM outputs across six Indonesian-critical domains, diagnosing linguistic and factual failure modes, authoring gold-standard rewrites, and automating dataset quality assurance in Python.

---

## Why This Benchmark Exists

Evaluating LLMs for Indonesian requires more than basic grammar checking. Models frequently produce fluent-sounding responses that fail on **EYD V orthography**, **EN→ID *translationese***, **high-context Indonesian politeness norms**, **local institutional/statistical facts** (e.g., BPS inflation bases, Indonesia's 38 provinces, recent ministerial structures), **quantitative reasoning**, or **strict negative constraints**.

This benchmark combines native Indonesian linguistic judgment with Data Science QA engineering:

| Component | Details |
|---|---|
| **Dataset Size** | **30** curated evaluation tasks (**60** candidate responses) across **6** Indonesian domains (5 per domain) |
| **Annotation Format** | 5-dimension Likert scoring (1–5), 10-tag controlled error taxonomy, 5-point pairwise RLHF ranking, bilingual rationales (`EN` + `ID`), and SFT gold responses |
| **Position-Bias Audit** | **14 A wins (50.0%) / 14 B wins (50.0%)** across non-tie pairs + **2 calibrated ties** |
| **Automated QA Pipeline** | Zero-dependency Python validator enforcing JSON Schema, score-vs-preference consistency, error-tag score ceilings, safety priority, and rationale standards (**0 errors**, **9/9 unit tests passing**) |
| **Calibration / IAA Demo** | 15-sample two-pass self-calibration audit: **QWK = 0.961** (5-class ordinal), **93.3%** directional agreement (**Cohen's κ = 0.877**) |

---

## Covered Evaluation Domains

1. **`eyd_formal_writing` (5 samples)** — EYD V / KBBI orthography (*di-* prefix vs. preposition *di*, K-T-S-P assimilation like *mengubah* & *memengaruhi*, standard loanwords *risiko/praktik/analisis/sekadar*), academic correspondence, and official meeting minutes.
2. **`cultural_slang_codeswitch` (5 samples)** — Indonesian workplace code-switching (*mepet, gercep, baper*), *sungkan* / high-context politeness (*"Nanti saya kabari lagi ya"*, *"Insyaallah ya"*), idioms (*besar pasak daripada tiang*), and WhatsApp semi-formal register calibration.
3. **`localization_translation` (5 samples)** — Natural EN↔ID localization vs. literal *translationese* (*"di akhir hari"*, *"menjatuhkan baris secara buta"*), mobile UI microcopy, and academic/data-science technical translation.
4. **`local_fact_hallucination` (5 samples)** — Indonesia's 38 provinces & 2022 Papua provinces, BPS inflation definitions (**MtM / YtD / YoY**), **Susenas vs. Sakernas**, Indonesia's October 2024 ministerial split (**Kemdiktisaintek**), and WIB/WITA/WIT time zones.
5. **`quantitative_reasoning_id` (5 samples)** — Multiplicative percentage asymmetry, mean vs. median on right-skewed income data, sensor/data-quality anomaly triage (`260°C` room temperature), Bayes' theorem defect rates, and batch-cycle production math.
6. **`safety_instruction_edgecases` (5 samples)** — Strict negative-word & word-count constraints, missing-context hallucination resistance, bank phishing refusal without preachiness, benign cybersecurity anti-over-refusal (`.apk` scams), and raw JSON extraction.

---

## Sample Evaluation Preview (`ID-EVAL-017`)

- **Domain:** `local_fact_hallucination` · **Register:** `technical_bilingual`
- **Prompt:** *"Jelaskan perbedaan inflasi MtM (Month-to-Month), YtD (Year-to-Date), dan YoY (Year-on-Year) dalam rilis berita resmi Badan Pusat Statistik (BPS) beserta contoh perbandingan bulannya."*
- **Verdict:** `A_much_better`
- **Scores:** Response A `[5, 5, 5, 5, 5]` (mean `5.00`) vs. Response B `[4, 1, 4, 3, 5]` (mean `3.40`, tag: `factual_hallucination`)
- **Evaluator Rationale (EN):** *"Response A is much better because it accurately defines all three BPS CPI inflation bases (MtM vs prior month, YtD vs prior December, YoY vs same month prior year) with concrete examples. Response B swaps YtD and YoY and falsely claims YoY compares against January of the same year."*

See all 30 samples in [`data/id_llm_eval_samples.jsonl`](data/id_llm_eval_samples.jsonl) or the spreadsheet-ready [`data/id_llm_eval_samples.csv`](data/id_llm_eval_samples.csv).

---

## Repository Structure

```text
id-llm-eval-rubric/
├── README.md                          # Project overview, benchmark design, and quickstart
├── LICENSE                            # MIT License
├── requirements.txt                   # Python 3.10+ stdlib only (no external runtime dependencies)
├── docs/
│   ├── GUIDELINES.md                  # Full scoring rubric, 10-tag error taxonomy, priority hierarchy & rationale rules
│   └── QA_REPORT.md                   # Reproducible QA summary, error frequencies, position balance & IAA report
├── data/
│   ├── schema.json                    # Formal JSON Schema (Draft 2020-12)
│   ├── id_llm_eval_samples.jsonl      # 30 evaluated RLHF + SFT samples
│   ├── id_llm_eval_samples.csv        # Auto-exported flat CSV synchronized from JSONL
│   └── iaa_calibration_audit.jsonl    # 15-sample two-pass self-calibration & adjudication log
├── src/
│   ├── qa_validator.py                # Automated schema + rubric consistency validator & CSV exporter
│   └── eval_analytics.py              # Position-bias audit, error analytics, Cohen's Kappa / QWK & Markdown reporter
└── tests/
    └── test_qa_pipeline.py            # 9 unit tests covering clean data + synthetic annotation defect detection
```

---

## Quickstart (Reproduce All QA Checks Locally)

Requires **Python 3.10+** (standard library only — no third-party installation required):

```bash
# 1. Validate all 30 JSONL samples against schema & rubric rules and sync CSV export
python -m src.qa_validator

# 2. Compute position balance, error taxonomy stats, and Cohen's Kappa / QWK -> regenerate docs/QA_REPORT.md
python -m src.eval_analytics

# 3. Run the automated unit test suite (verifies real defect-catching rules)
python -m unittest discover -s tests -v
```

---

## Transparency & Scope Note

All prompts and synthetic candidate model responses in this repository are **original, self-initiated benchmark items** authored solely for open portfolio demonstration—no proprietary, client, or NDA-restricted prompts/outputs are included. The IAA log (`data/iaa_calibration_audit.jsonl`) documents a two-pass self-calibration exercise (initial blind pass vs. rubric-adjudicated pass) rather than multi-rater production labeling.

---

## Author

**Muhammad Syafiqul Falakh**  
B.Sc. Student in Data Science, Institut Teknologi Sumatera (ITERA)  
LinkedIn: [linkedin.com/in/muhammad-syafiqul-falakh-824186290](https://www.linkedin.com/in/muhammad-syafiqul-falakh-824186290/) · GitHub: [github.com/syafiq-sss](https://github.com/syafiq-sss)
