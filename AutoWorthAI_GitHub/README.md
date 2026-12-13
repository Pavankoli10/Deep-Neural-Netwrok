# AutoWorth AI

Estimate historical UK advertised vehicle prices in GBP using vehicle details and a photo. The app includes three trained models, preprocessing files and vehicle options. The SHAP and Grad-CAM images are saved examples.

## Deploy

Extract the ZIP and upload its contents to the root of a GitHub repository. Preserve the assets and .streamlit folders. In Streamlit Community Cloud select that repository, choose AutoWorth_dashboard.py and Python 3.11, then deploy.

## Run locally with Python 3.11

```sh
python -m pip install -r requirements.txt
python -m streamlit run AutoWorth_dashboard.py
```
