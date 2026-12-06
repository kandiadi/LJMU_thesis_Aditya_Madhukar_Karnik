==============================================================================
 THESIS CODE SUBMISSION - README
 Forecasting the INR/USD Exchange Rate with Deep Learning Models
 (GRU, LSTM, Temporal Attention, Temporal Fusion Transformer) and
 Evaluating Explainable AI (XAI) Methods
 Author : Aditya Madhukar Karnik  (LJMU MS ML and AI)
==============================================================================

1. CONTENTS OF THE SUBMISSION
------------------------------------------------------------------------------
Expected folder layout (the notebooks use relative paths, keep it as is):

  <submission root>/
  |-- FinalSubmission/                      <- the notebooks (this folder)
  |     |-- readme.txt                      (this file)
  |     |-- inr_usd_gru_forecasting.ipynb
  |     |-- inr_usd_lstm_forecasting.ipynb
  |     |-- inr_usd_gru_baseline_xai.ipynb
  |     |-- inr_usd_gru_attention_xai.ipynb
  |     |-- inr_usd_lstm_attention_xai.ipynb
  |     `-- inr_usd_tft_forecasting_xai.ipynb
  |-- dataset/
  |     |-- inr_usd_daily_lean_1990_2026Jun_daily parameters.csv
  |     `-- dataset_metadata.txt            (definition of every column)
  `-- results/                              (created/filled by the notebooks)

The notebooks read the data from  ../dataset/  and write outputs to
../results/  (relative to the FinalSubmission folder). The results/ folder
is created automatically if it does not exist.

Dataset: daily INR/USD exchange rate with macro-financial drivers,
1990-01-01 to 2026-06-30, 13,330 rows x 50 columns. See
dataset/dataset_metadata.txt for the definition of each column.
Note: the file has a row for every calendar day. Weekend values are not
real market quotes; they are interpolated values with random variation
added (details in dataset_metadata.txt).

Forecast target in all notebooks: inr_per_usd. The models are trained on
the next-day return (stationary) and the forecast is converted back to a
next-day INR/USD rate.

Common set-up in all notebooks:
  - Chronological split: 70% train / 15% validation / 15% test (no shuffling)
  - Scalers fitted on the training rows only (no look-ahead leakage)
  - Random seed 42 (final models of the XAI notebooks: seeds 42, 7, 2024)
  - Feature selection by a composite score (Pearson, Spearman, mutual
    information, Random Forest and permutation importance)


2. DESCRIPTION OF THE NOTEBOOKS
------------------------------------------------------------------------------
(1) inr_usd_gru_forecasting.ipynb          Framework: TensorFlow / Keras
    EDA, stationarity tests (ADF/KPSS), feature engineering and selection,
    random-search hyperparameter tuning (lookback, GRU units, dropout,
    dense units, learning rate, batch size), final two-layer GRU with a
    temporal attention layer, evaluation (RMSE, MAE, MAPE, directional
    accuracy vs naive baseline), attention weights, and post-hoc
    explanations with SHAP, LIME and ALE.

(2) inr_usd_lstm_forecasting.ipynb         Framework: TensorFlow / Keras
    Same pipeline as (1) with an LSTM + temporal attention model:
    EDA, feature selection, hyperparameter tuning, final model, attention
    weight inspection, evaluation, and SHAP (KernelExplainer), LIME and ALE.

(3) inr_usd_gru_baseline_xai.ipynb         Framework: TensorFlow / Keras
    "Model 1" of the GRU comparison: plain two-layer GRU (no attention).
    EDA, feature selection, and a joint hyperparameter search (20
    configurations) that trains both the GRU and the GRU + attention model
    at every trial and picks one configuration for both. The winning
    configuration is saved to results/gru_baseline_hparams.json for
    notebook (4). Final training with 3 seeds, forecast evaluation, XAI with
    Integrated Gradients, GradientSHAP, Temporal Occlusion, LIME and
    KernelSHAP, and evaluation of the explanations (sensitivity,
    faithfulness - AOPC MoRF/LeRF -, complexity) with a reliability ranking.
    Writes: results/gru_baseline_hparams.json,
            results/gru_baseline_performance.csv,
            results/gru_baseline_primary_predictions.csv,
            results/gru_baseline_primary_model.keras,
            results/gru_baseline_xai_metrics.csv,
            results/gru_baseline_xai_ranking.csv

(4) inr_usd_gru_attention_xai.ipynb        Framework: TensorFlow / Keras
    "Model 2": the same GRU with a temporal attention layer, trained with
    the same hyperparameters and features as Model 1, so the attention
    layer is the only difference (controlled ablation). Multi-seed
    training, forecast evaluation incl. a Diebold-Mariano test against the
    baseline, the same five XAI methods plus the built-in attention
    weights, the same explanation metrics, and Section 11 comparing GRU
    baseline vs GRU + attention (forecasts and explanations).
    Needs:  the output files of notebook (3) - RUN (3) FIRST.
    Writes: results/gru_attention_performance.csv,
            results/gru_attention_primary_predictions.csv,
            results/gru_attention_primary_model.keras,
            results/gru_attention_xai_metrics.csv,
            results/gru_attention_xai_ranking.csv

(5) inr_usd_lstm_attention_xai.ipynb       Framework: PyTorch + Captum
    Model A = plain LSTM, Model B = LSTM + temporal attention, with a joint
    hyperparameter search (20 configurations) and 3 seeds. Forecast
    evaluation, XAI with Integrated Gradients, GradientSHAP, Temporal
    Occlusion, LIME, KernelSHAP and attention weights, a case study of one
    forecast explained by every method, and the evaluation of the
    explanations (sensitivity, faithfulness, complexity) with a reliability
    ranking of the XAI methods.
    Writes: results/case_study_lstm.csv

(6) inr_usd_tft_forecasting_xai.ipynb      Framework: PyTorch Lightning +
                                            pytorch-forecasting + Captum
    Temporal Fusion Transformer: 60-day encoder, 7-day forecast horizon,
    quantile (probabilistic) forecasts. Evaluation per horizon, pinball
    loss / CRPS, calibration, statistical tests and residual diagnostics,
    TFT built-in interpretability (variable selection + attention), the same
    XAI methods and explanation metrics as notebook (5), comparison with the
    LSTM and GRU results, and a 7-day forecast beyond the end of the data.
    Writes: results/case_study_tft.csv, results/tft_xai_metrics.csv,
            results/tft_xai_metrics_segments.csv
    Reads (optional, used only for comparison tables if present):
            results/case_study_lstm.csv, results/gru_baseline_xai_metrics.csv,
            results/gru_attention_xai_metrics.csv


3. SOFTWARE REQUIREMENTS
------------------------------------------------------------------------------
Python 3.12 or 3.13 (the notebooks were last run with Python 3.13),
Jupyter Notebook / JupyterLab or VS Code.

Common packages:
  numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, statsmodels

Notebooks (1) to (4):
  tensorflow (2.x, includes Keras)
  Notebooks (1) and (2) also need: shap, lime, PyALE

Notebooks (5) and (6):
  torch, captum

Notebook (6) in addition:
  lightning, pytorch-forecasting

Install everything with:
  pip install numpy pandas matplotlib seaborn scipy scikit-learn statsmodels
  pip install tensorflow shap lime PyALE
  pip install torch captum lightning pytorch-forecasting

Hardware: a normal CPU is enough. A GPU is used automatically by
TensorFlow / Lightning if available. Notebook (5) is forced to CPU so the
runs are reproducible bit-for-bit.


4. HOW TO RUN
------------------------------------------------------------------------------
1. Keep the folder layout from Section 1 (dataset/ next to FinalSubmission/).
2. Install the packages from Section 3.
3. Open a notebook from the FinalSubmission folder (so the working
   directory is FinalSubmission) and run all cells from top to bottom
   ("Run All" / "Restart & Run All").

Run order:
   (1) inr_usd_gru_forecasting.ipynb        independent
   (2) inr_usd_lstm_forecasting.ipynb       independent
   (3) inr_usd_gru_baseline_xai.ipynb       must run BEFORE (4)
   (4) inr_usd_gru_attention_xai.ipynb      needs the outputs of (3)
   (5) inr_usd_lstm_attention_xai.ipynb     independent
   (6) inr_usd_tft_forecasting_xai.ipynb    run last, so it can pick up the
                                            LSTM and GRU results

Notebook (4) stops with a FileNotFoundError if
results/gru_baseline_hparams.json (written by notebook (3)) is missing.

Quick test run: notebooks (5) and (6) support a fast smoke-test mode with
fewer trials, epochs, seeds and explained windows. Set the environment
variable before starting Jupyter:
   Windows (PowerShell) :  $env:XAI_FAST_RUN = "1"
   Linux / macOS        :  export XAI_FAST_RUN=1
Results in this mode are only for checking that the code runs; the thesis
results come from the full run (variable not set).

Run time: notebooks (3) to (6) take much longer than (1) and (2), because
of the hyperparameter search, multi-seed training and the XAI evaluation.


5. OUTPUT FILES (results/ folder)
------------------------------------------------------------------------------
  gru_baseline_hparams.json              tuned hyperparameters and selected
                                         features (shared by notebooks 3, 4)
  gru_baseline_performance.csv           forecast metrics, GRU baseline
  gru_baseline_primary_predictions.csv   test-set predictions (seed 42)
  gru_baseline_primary_model.keras       trained GRU baseline model
  gru_baseline_xai_metrics.csv           XAI evaluation metrics per method
  gru_baseline_xai_ranking.csv           reliability ranking of XAI methods
  gru_attention_*                        same five files for GRU + attention
  case_study_lstm.csv                    one-forecast case study, LSTM models
  case_study_tft.csv                     one-forecast case study, TFT
  tft_xai_metrics.csv                    XAI evaluation metrics, TFT
  tft_xai_metrics_segments.csv           XAI metrics, segment-level protocol

Notebook (6) also writes Lightning training logs and checkpoints to a
local log folder, FinalSubmission/tft_logs/.


6. REPRODUCIBILITY NOTES
------------------------------------------------------------------------------
- Seeds are fixed in every notebook. Small differences can still appear on
  GPU or with other library versions (TensorFlow and cuDNN kernels are not
  fully deterministic).
- All splits are chronological; the test set is the most recent 15% of the
  data, so no future information is used in training.
- All figures and tables in the thesis come from the saved outputs of these
  notebooks; the notebooks are submitted with their outputs.

7. ACKNOWLEDGEMENT
------------------------------------------------------------------------------
I would like to thank my thesis supervisor Dr. Jyoti Dabass for guiding me 
for this project. Also I am thankful to LJMU, LJMU faculties and Upgrad for
this opportunity.
