# FRP-RC PINN Predictor

Deployable inference app for the trained physics-informed neural network used in the manuscript. It supports:

- single prediction for one FRP-RC beam
- batch prediction from CSV
- a Streamlit UI for demos
- a FastAPI service for API-based deployment

## Inputs

The model expects these columns and units:

- `b_mm`: beam width in mm
- `d_mm`: effective depth in mm
- `fc_MPa`: concrete compressive strength in MPa
- `Af_mm2`: FRP reinforcement area in mm^2
- `Ef_GPa`: FRP elastic modulus in GPa
- `ffu_MPa`: FRP tensile strength in MPa

## Outputs

The app returns:

- predicted flexural capacity in kN·m
- FR probability `p_fr`
- CC probability `p_cc`
- predicted dominant failure mode
- branch moments and physics-related internal quantities (means over the five networks)

## Local Setup

```bash
pip install -r requirements.txt
```

## Model

The app uses the five-member PINN ensemble reported in the manuscript. Each member was
fitted and fine-tuned on the 225 development specimens, with settings selected by five-fold
cross-validation, and the members differ only in their initialisation seed. The estimate is
the mean of the member moments, and the reported rupture probability is the mean of the
member probabilities. The sectional terms use the concrete stress–strain relation of
EN 1992-1-1:2023 (5.1.6(3), Formulae (5.6) to (5.10)), with the mean strength taken as the
cylinder strength of the beam. The checkpoints and matching feature scalers are bundled in
`artifacts/`. Capacity estimates are reported in kN·m.
The model covers simply supported FRP-reinforced concrete beams with flexural failure
by concrete crushing or FRP rupture.

## Run the Streamlit App

```bash
streamlit run streamlit_app.py
```

## Run the FastAPI Service

```bash
uvicorn app.app_fastapi:app --reload
```

Swagger docs will be available at:

```text
http://127.0.0.1:8000/docs
```

## Run Batch Prediction from CLI

```bash
python -m app.predict_cli --input sample_input.csv --output predictions.csv
```

## Notes

- The bundled checkpoints are `artifacts/pinn_seed_1.pth` to `artifacts/pinn_seed_5.pth`.
- The normalization statistics, checkpoint hashes and development input ranges are stored in `artifacts/model_metadata.json`.
- If you later want a cleaner public-facing UI, keep FastAPI as the backend and put Streamlit or a custom frontend on top of it.
