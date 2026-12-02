# TimeBelief

This is the implementation of TimeBelief for long-term time series forecasting.

## Getting Started

### Supervised Learning

1. Install requirements with Python 3.10–3.12. For GPU training, first install the CUDA build for your system. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Download data. Create a `./dataset` folder and put the ETT, Electricity, Traffic, and Weather CSVs in it. [Autoformer datasets](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy)

   Put `solar_AL.txt.gz` in the same folder and convert it to CSV. [Solar dataset](https://github.com/laiguokun/multivariate-time-series-data/tree/master/solar-energy)

   ```bash
   python -c 'import pandas as pd; pd.read_csv("dataset/solar_AL.txt.gz", header=None).to_csv("dataset/solar_AL_numeric.csv", index=False)'
   ```

3. Training. All scripts are in `./scripts/TimeBelief`. Each script runs horizons 96, 192, 336, and 720 with a 96-step look-back and seed `2026`. For multivariate forecasting on Weather, run the following command.

   ```bash
   bash scripts/TimeBelief/weather.sh
   ```

   Results are saved to `results/<run>/metrics.json`. You can set `DATA_ROOT` and `HORIZONS` to change the dataset directory and forecast horizons. Use `--use_gpu false` to run on CPU.

### FLOPs

Estimate FLOPs for one FP32 forecast window with all input variables, counting two operations per multiply–accumulate. Use the same model options as in training.

```bash
python -m utils.flops --enc_in 7 --pred_len 96 --use_gpu false
```
