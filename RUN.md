# Raspberry Pi soil moisture forecast

This folder adds the Windows modelling stage to ProjectSem3_2025. Keep the original hardware script, Git history and Agile workbook. The digital probe verifies threshold switching only. Its binary readings are never treated as continuous training measurements.

## Reproduce on Windows

Open the project root in PyCharm. Use a Python 3.11 or 3.12 virtual environment. In CMD from that root run:

    py -3.11 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe main.py
    .venv\Scripts\python.exe verify.py

If PyCharm already has a suitable active environment, use python in place of the full executable path and skip creation. No CUDA or PyTorch is required. The LSTM uses NumPy and backpropagation through time. Running main.py regenerates the synthetic files and figures. Keep real observations separate. Tested with NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8 and scikit-learn 1.8.0.

## Method

1. Generate 672 samples with seed 42 over 14 simulated days without watering. The dates are illustrative. A daily sine wave plus Gaussian noise models temperature. The soil index declines faster in warmer conditions and includes measurement noise.
2. Check half-hour spacing, finite values and bounds. Use a trailing three-reading mean with shorter windows at the start. Scale filtered temperature with training extrema and clip to [0,1]. Divide the filtered 0–100 soil index by 100. Fixed bounds avoid losing variability as the test period dries below the training minimum.
3. Split 470/101/101 rows chronologically. Each forecast uses 48 past points and targets the next 24 raw simulated observations. Each target sequence lies entirely inside one split. Rolling forecasts may use earlier observed history. There are 399/78/78 training, validation and test windows.
4. Both models see temperature and relative moisture. Center the moisture history on its last filtered reading, divide by 200 and add 0.5. Predict changes from that reading and add it back for scoring. Linear regression flattens the window. The LSTM uses 16 cells and 24 outputs, Adam, a learning rate of 0.009 and 55 epochs. Select the checkpoint with lowest validation MSE. Persistence repeats the last filtered value.
5. results/metrics.csv reports all 1,872 overlapping origin/horizon pairs and the 78 final 12-hour predictions separately. The former are not independent observations. The plot shows the first test origin only. MAE and RMSE use index points. R2 is dimensionless. See results/statistics.csv for raw statistics. The simple simulated drying pattern favours linear forecasts. Field performance needs independent measurements.

## Stage commits after checking outputs

Run in CMD. If the repository has no local proxy setting, replace git push with git -c http.proxy=http://127.0.0.1:7897 push while the local proxy is active.

    git add src/generate_data.py data/simulated_data.csv
    git commit -m "Generate reproducible half-hourly simulated readings"
    git push

    git add requirements.txt src/preprocessing.py src/analysis.py data/processed_data.csv results/statistics.csv figures/01_trends.png figures/02_denoising.png figures/03_normalization.png
    git commit -m "Filter and normalize observations and plot simulated trends"
    git push

    git add src/linear_regression.py src/lstm_model.py src/evaluation.py main.py verify.py RUN.md results/metrics.csv results/predictions.csv results/loss.csv figures/04_training.png figures/05_forecast.png figures/06_errors.png
    git commit -m "Evaluate regression and LSTM against persistence on held-out data"
    git push
    git log --oneline

Keep the virtual environment, IDE configuration and generated binary checkpoint local.
