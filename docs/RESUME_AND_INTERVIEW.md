# Resume bullets, interview pitch, and viva Q&A

All figures below come from the real UNSW-NB15 run in [RESULTS.md](RESULTS.md). Synthetic smoke-test numbers are excluded.

## Resume bullets

- Built **ShadowTrace**, an agentic security investigation system combining an OSINT tool loop with a hybrid intrusion-detection model; exposed through a Streamlit dashboard and CLI with SQLite case memory.
- Implemented a ReAct-style planner with a deterministic offline policy and pluggable OpenAI/Gemini/Ollama adapters; final threat scores are computed only from tool observations to prevent LLM hallucination.
- Integrated no-key OSINT tools (DNS, RDAP, crt.sh certificate transparency, HTTP headers) plus key-gated Shodan, Censys, and HIBP lookups, with private-target blocking by default.
- Trained a hybrid **XGBoost + PyTorch LSTM** detector on 175,341 UNSW-NB15 flows, with class-weighted losses and weighted, two-stage, and stacked fusion strategies.
- Selected stacked fusion on validation macro-F1 (0.5060) and reported held-out test results: **0.7755 accuracy / 0.5057 macro-F1**, versus XGBoost alone at 0.5031 and LSTM alone at 0.4150 macro-F1.
- Built evaluation tooling for per-class precision, recall, F1, false-positive rate, confusion matrices, and branch comparison, with a guard that blocks synthetic metrics from being reported.
- Documented dataset limitations explicitly: missing source IP, ports, TTL, and flag-count features; two zero-support classes; and a stratified-row split forced by the dataset release.

## 60-second interview pitch

"ShadowTrace is an agentic security investigation tool I built end to end. A master agent plans a tool loop — DNS, RDAP, certificate transparency, HTTP headers, and optional Shodan/Censys/HIBP — and then can call an IDS on traffic involving the same target. The IDS is a hybrid of XGBoost over per-flow statistics and a PyTorch LSTM over sequences of flows, combined by weighted averaging, a two-stage rule, or logistic stacked fusion.

I trained it on a 175,341-flow UNSW-NB15 release. I chose the fusion method on validation macro-F1, then evaluated once on the test set: stacked fusion reached 77.55% accuracy and 0.5057 macro-F1, compared with 0.5031 for XGBoost alone and 0.4150 for the LSTM. The honest caveat is that this dataset release lacks source IPs, ports, TTLs and flag counts, and two classes have no samples, so macro-F1 is limited and rare-attack precision is weak.

The key design choice is grounding: the LLM only picks tools, while the final report and risk score are computed deterministically from tool outputs, so it cannot invent evidence."

## Project report section

**Architecture.** The master agent runs a ReAct-style loop over a tool registry. The default planner is deterministic and offline; OpenAI, Gemini, and Ollama adapters are interchangeable behind one interface. Every tool returns a structured observation with a summary, data, and evidence strings. The final report is built from those observations only.

**Detection pipeline.** Native UNSW-NB15 and CICIDS2017 columns are mapped to a shared 20-feature canonical schema. Preprocessing handles imputation, 1st/99th-percentile clipping, and standard scaling. Imbalance is addressed with inverse-frequency sample weights in both branches rather than SMOTE. The XGBoost branch classifies individual flows; the LSTM consumes left-padded sequences of consecutive flows from a source host. Fusion options are weighted averaging, two-stage fallback, and logistic stacking fitted on validation-time probabilities.

**Evaluation.** A stratified-row split was used because this UNSW-NB15 release has no source IP (normally a group-aware split by host is used to reduce leakage). Metrics include accuracy, macro/weighted F1, per-class precision, recall, F1, false-positive rate, and confusion matrices. Fusion was selected using validation macro-F1 before test evaluation. The selected stacked model scored 0.7755 accuracy and 0.5057 macro-F1 on the test set; XGBoost alone scored 0.5031 and LSTM alone 0.4150 macro-F1.

**Cross-linking.** OSINT findings and the IDS verdict feed one risk assessment. The IDS result contributes only when the model was trained on real data; synthetic smoke-test verdicts are flagged as non-reportable.

## Viva Q&A

**Q1. Why combine XGBoost and LSTM?**
XGBoost is strong on tabular per-flow features for known attacks; the LSTM can capture ordering and slower patterns across consecutive flows. On this dataset the tabular branch dominated, but the framework supports both and evaluates them separately.

**Q2. How are the two branches fused?**
Three ways: weighted average, two-stage (use XGBoost unless confidence is below a threshold, then use the LSTM), and stacking with a logistic meta-classifier trained on validation probabilities. Stacking was selected because it had the best validation macro-F1.

**Q3. Did you select the fusion on the test set?**
No. I compared validation macro-F1 first: stack 0.5060, weighted 0.4965, two-stage 0.4675. The test set was used only after selection.

**Q4. Why is accuracy 77.5% but macro-F1 only 0.51?**
The dataset is imbalanced and two of eight canonical classes have zero support. Rare classes such as MALWARE have low precision and recall, which drags down the unweighted macro average.

**Q5. How did you handle class imbalance?**
Inverse-frequency sample weights in XGBoost and a weighted cross-entropy loss in the LSTM. I avoided SMOTE to keep the implementation dependency-light and the evaluation simple.

**Q6. Why not group traffic by source IP?**
I normally do — the pipeline has a group-aware split. This particular UNSW-NB15 release omits source IPs, so it fell back to a stratified row split. That limitation is recorded in the results file.

**Q7. How do you prevent LLM hallucination?**
The LLM only chooses the next tool. Risk factors, verdicts, evidence, and caveats are computed from tool observations by deterministic code. If a tool fails, the report records the failure rather than inventing data.

**Q8. Which OSINT tools are used?**
DNS records, RDAP registration data, crt.sh certificate transparency, and HTTP header inspection run without keys. Shodan, Censys, and HIBP are wired but only run when credentials are configured. Private and reserved targets are refused by default.

**Q9. Can it process live traffic?**
The CLI and dashboard handle CSV flows and PCAP files in batch. PCAP features are approximate and may not match benchmark features, so those verdicts are flagged as indicative.

**Q10. What are the legal and ethical limits?**
Tool use is passive and logged; key-based tools require the user's own credentials; private-target lookups are disabled by default. Users remain responsible for terms-of-service and jurisdiction rules.

**Q11. Why is there a synthetic dataset at all?**
Only as a smoke test to verify training, fusion, and inference without downloading gigabytes. A `reportable` guard prevents those numbers from being presented as results.

**Q12. What would you improve next?**
Train on the full 45-column UNSW-NB15 release and CICIDS2017, restore host-level splitting, improve rare-class features and calibration, and add agent-level metrics for tool selection, completion rate, and latency.
