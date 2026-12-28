# NLC TURBINE AI
### Synthetic Turbine Predictive Maintenance & Intelligent Fault Detection

**Repository:** https://github.com/Skannan03/NLC-Turbine-AI  
**Project Link** https://nlc-turbine-ai.streamlit.app/ 

**Technology:** Python, Streamlit, TensorFlow/Keras, Scikit-learn, Pandas, Plotly  
**Project type:** Independent industrial AI prototype for internship demonstration

> **Important:** All turbine readings, fault scenarios, thresholds and inspection suggestions are simulated. This is not actual NLC plant data, an endorsed NLC product, a validated digital twin, or a turbine safety/protection system. Do not connect it to operational equipment or use it to authorize maintenance.

## 1. Overview
NLC TURBINE AI demonstrates how historical sensor measurements can support early identification of potentially abnormal steam-turbine behavior. A synthetic dataset generator creates seven sensor channels and labelled fault events. An LSTM forecasts next-minute bearing temperature and vibration, an Isolation Forest flags unusual multivariate conditions, and a rule-based alert engine provides interpretable explanations and inspection suggestions. A Streamlit interface brings these components together for an interactive demonstration.

## 2. Features
- **Overview:** equipment status, selected timestamp, KPI cards and temperature trends.
- **Sensor Monitoring:** interactive trends for seven channels.
- **AI Predictions:** actual-versus-predicted bearing temperature and vibration from saved evaluation outputs.
- **Fault Analysis:** simulated fault labels and generated alert history.
- **Model Performance:** per-scenario forecasting and anomaly detection metrics, including a persistence baseline.
- **Maintenance:** inspection suggestions and local JSON inspection notes.
- **Live Simulator:** Start, Pause, Reset, scenario injection and model inference on replayed synthetic sensor readings.

## 3. Sensor Channels
| Sensor | Unit | Purpose |
|---|---|---|
| Bearing temperature | °C | Bearing thermal behavior |
| Vibration | mm/s | Mechanical abnormality indicator |
| Shaft speed | RPM | Rotational speed |
| Steam pressure | bar | Steam-side operating condition |
| Oil temperature | °C | Lubrication thermal condition |
| Oil pressure | bar | Lubrication supply condition |
| Turbine load | MW | Operating load context |

## 4. Synthetic Dataset
The initial generator created **50,000 timestamped records** with **44,983 normal** and **5,017 fault-labelled** records. Fault types include bearing overheating, excessive vibration, lubrication issues, pressure instability and sensor spikes. Phase 3.1 introduced three additional independently seeded synthetic evaluation runs, each with 12,000 records and randomized fault windows. The evaluation runs are independent random draws, but use related synthetic assumptions and do not demonstrate real-world generalization.

## 5. System Architecture
```text
Synthetic generator -> raw CSV -> chronological preprocessing
                                   |-> train/validation/test CSV + sequences
                                   |-> training-fitted scaler
                                   |-> LSTM model (forecast temperature + vibration)
                                   |-> Isolation Forest (multivariate anomaly)
                                   v
Streamlit dashboard <- alert engine <- thresholds + forecast residuals + anomaly flag
       |-> interactive replay simulator
       |-> local JSON maintenance records
       |-> evaluation reports and Plotly charts
```
The LSTM uses the **previous 60 readings** to predict the next reading. The current reading is excluded from its forecasting input. The Isolation Forest evaluates the current multivariate sensor vector. Engineering thresholds are illustrative placeholders, not NLC specifications.

## 6. Project Layout
The unified project should contain these core paths (additional scripts/notebooks may be present):
```text
nlc-turbine-ai/
├── app.py
├── requirements.txt
├── README.md
├── dashboard/
│   ├── live_simulator.py
│   ├── maintenance.py
│   └── model_performance.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
├── data_generator/
├── ml_models/
├── models/
│   ├── lstm_model.keras
│   └── isolation_forest.joblib
├── utils/
│   ├── alert_engine.py
│   └── storage.py
├── reports/
├── notebooks/
├── tests/
└── .streamlit/config.toml
```

## 7. Local Installation (Windows)
Use a compatible Python environment. **Python 3.11** is recommended for the documented TensorFlow 2.15–2.18 range. From the project root:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open the localhost URL shown in the terminal. Stop Streamlit using **Ctrl+C**. Do not commit `.venv`, credentials or local inspection notes.

### Required runtime artifacts
For live ML inference, the following must exist and be compatible with the installed libraries:
- `models/lstm_model.keras`
- `models/isolation_forest.joblib`
- `data/processed/sensor_scaler.joblib`
- `data/processed/test_clean.csv`
- `utils/alert_engine.py`

For model performance charts, include `reports/independent_evaluation.json`; for saved forecast plots, include `reports/test_predictions.csv`. If these are absent, run the relevant evaluation scripts. Only deserialize model files from trusted sources.

## 8. Model Training and Evaluation
The development workflow uses chronological 70%/15%/15% train/validation/test partitions, training-only scaling, and 60-step input windows. The initial fixed-window fault distribution left only three fault rows in the original test partition, so anomaly metrics from that split were not representative. Three new synthetic evaluation scenarios were generated with different seeds and randomized fault windows, without retraining the models on them.

### Independent synthetic evaluation
| Scenario | F1 | Precision | Recall | Bearing LSTM MAE | Bearing persistence MAE | Vibration LSTM MAE | Vibration persistence MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | 0.7263 | 0.8662 | 0.6253 | 0.6645 °C | 0.8971 °C | 0.0931 mm/s | 0.1206 mm/s |
| 202 | 0.7140 | 0.8711 | 0.6049 | 0.6729 °C | 0.9043 °C | 0.0946 mm/s | 0.1227 mm/s |
| 303 | 0.6947 | 0.8682 | 0.5790 | 0.6607 °C | 0.8981 °C | 0.0933 mm/s | 0.1217 mm/s |

Across these runs, mean F1 is approximately **0.712**, precision **0.8685**, and recall **0.6031** (unweighted scenario averages). The LSTM beats the one-step persistence baseline on MAE in each scenario, but Isolation Forest still misses many simulated fault records. These metrics are not operational safety evidence.

## 9. Alert Logic
The Phase 4 engine combines: (1) illustrative sensor thresholds, (2) absolute LSTM forecast residuals, (3) Isolation Forest anomaly flags and (4) missing/invalid reading checks. Threshold breaches can produce **Warning** or **Critical**; ML-only signals produce **Warning**. Each alert includes reasons and inspection suggestions. Recommendations are decision-support text, not confirmed diagnoses.

## 10. Live Simulator Walkthrough
1. Launch the app and select **Simulator**.
2. Click **Start** to advance through synthetic readings; use **Pause** and **Reset** as needed.
3. Inject **Bearing overheating**, **Excessive vibration**, **Lubrication issue**, **Pressure instability** or **Combined fault**.
4. Observe bearing/vibration forecasts, Isolation Forest status, severity and suggested inspections.
5. Open **Maintenance** to record a local inspection note.

The live replay applies fault changes to the current simulated reading. The LSTM forecast uses the preceding 60 historical readings; the fault-injected current reading is then compared with that forecast. This is a useful fault-injection demonstration, not a physically calibrated dynamic turbine model.

## 11. Testing
```powershell
python -m pytest -v --html=reports/phase7_test_results.html --self-contained-html
```
The developer reported **19 tests passed** after correcting test paths. Coverage includes threshold behavior, missing values, chronological splits, model loading/output shapes and six simulation scenarios. These tests verify software functionality, not real equipment reliability.

## 12. Deployment
The app was configured for GitHub and Streamlit Community Cloud. Select a Python version compatible with your TensorFlow release (the previous Python 3.14 deployment failed because TensorFlow <2.19 lacked matching wheels). Set the entry point to `app.py`, install dependencies from `requirements.txt`, and verify model artifacts are available. Do not expose secrets or real plant data. Local JSON maintenance writes may not persist across cloud restarts and are not suitable for concurrent multi-user operation.

## 13. Known Limitations
- All sensor relationships and fault effects are synthetic and simplified.
- Alert thresholds are not calibrated to an actual turbine or validated against standards.
- Fault detection recall on synthetic scenarios is around 60%; missed events remain possible.
- The live simulator is replay-based, not a physics-based digital twin.
- Local JSON maintenance records are single-user and not durable cloud storage.
- No PLC, SCADA, historian, telemetry gateway or plant control connection exists.

## 14. Future Work
- Validate with authorized, governed plant telemetry and equipment experts.
- Compare LSTM with naive, linear, tree-based and sequence-model baselines.
- Evaluate fault-event detection delay, false alarms per operating hour and drift.
- Add uncertainty bounds, sensor-quality gates and asset-specific calibrated thresholds.
- Add authenticated persistent storage and role-based review before production use.

## 15. Demonstration & Attribution
**Suggested 5-minute demo:** Overview (30 sec), sensor trends (45 sec), forecast/baseline comparison (60 sec), live fault injection and alerts (90 sec), maintenance note (45 sec), limitations (30 sec).  
**Project owner:** S. Senthamarai Kannan.  
**Repository:** https://github.com/Skannan03/NLC-Turbine-AI

**Visuals:** Charts are rendered from synthetic data using Plotly; no third-party images are required for this README.
