# lead_assign

Suggests which salesperson should take a lead. Separate from `lead_mlops`, which scores how likely a lead is to be won.

Method: [González-Flores & Sosa-Gómez (2026)](https://doi.org/10.3390/math14244661). Win probability from lead features, salesperson and salesperson × industry, then an assignment with a cap on leads per person.

DVC runs the pipeline, MLflow tracks runs and keeps the model registry, FastAPI serves the production version.

## Train (about 10 seconds)

```
pip install -r requirements.txt
dvc repro
```

The new version goes live (`production` alias) only if industry fit predicts better than a plain ranking, and it is not worse than the live version on the same data. Settings are in `params.yaml`. The training CSVs are the ones tracked in `lead_mlops`, which must sit next to this folder.

See runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Serve

```
uvicorn serve:app --app-dir src --host 127.0.0.1 --port 8300
```

Endpoints: `GET /health` (live version), `POST /match`, `POST /train` and `GET /train` (retrain, status).

## Odoo addon

`odoo_addons/lead_assign` adds "Suggest Salesperson" and "Assign Suggested" to leads (form, and Actions menu of the list), plus the CRM → AI Lead Assignment menu (unassigned leads, retrain, status). The API URL can be changed with the system parameter `lead_assign.api_url`.

## Notes

- `metrics.json` compares with random assignment and with one global ranking. The wins are simulated: the size of the gain comes from `gen_odoo_leads.py --specialize` (0 = no gain), not from real salespeople.
- Test: `python src/test_matching.py`
