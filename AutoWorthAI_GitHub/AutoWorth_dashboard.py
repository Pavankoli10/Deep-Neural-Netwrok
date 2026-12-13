"""AutoWorth AI | Valuation Studio -- Streamlit interface for auto(4).ipynb.
Run from a directory containing the saved Keras models, preprocessing files and
vehicle_options.csv. No training occurs in the application.
"""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from html import escape
from datetime import datetime, timezone
import calendar
import json

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="AutoWorth | Valuation Studio", page_icon="\U0001f698", layout="wide")
ROOT = Path(__file__).resolve().parent
# Allow an extracted dashboard subfolder inside the existing project.
DATA = ROOT if (ROOT / 'preprocessor.pkl').exists() else ROOT.parent if (ROOT.parent / 'preprocessor.pkl').exists() else ROOT
CAT = ['Maker', 'Genmodel', 'Color', 'Bodytype', 'Engin_size', 'Gearbox', 'Fuel_type']
NUM = ['Adv_year', 'Adv_month', 'Reg_year', 'Runned_Miles', 'Seat_num', 'Door_num']
FEATURES = CAT + NUM
MODEL_FILES = ['tuned_dnn.keras', 'tuned_cnn.keras', 'hybrid_model.keras',
               'preprocessor.pkl', 'price_scaler.pkl', 'vehicle_options.csv']

# Real historical test-set snapshot from auto(4).ipynb, not live confidence scores.
BENCHMARK = pd.DataFrame([
    ['DNN', 0.9635, 1542.3768, 2454.9617],
    ['CNN', 0.3831, 5687.2837, 10090.4315],
    ['Hybrid', 0.9648, 1477.2528, 2409.1635],
], columns=['Model', 'R2', 'MAE (GBP)', 'RMSE (GBP)'])

CSS = """
<style>
:root { --ink:#edf3fc; --muted:#92a3ba; --line:#233247; --aqua:#63f4d5; --blue:#74a9ff; --bg:#0a111c; --panel:#111d2c; }
.stApp { background: radial-gradient(ellipse at 90% 0%,#142b37 0%,#0a111c 37%,#0a111c 100%); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(10,17,28,.88); }
[data-testid="stToolbar"] { right:1.5rem; }
[data-testid="stMainBlockContainer"], .block-container { max-width:1440px; padding-top:2.8rem; padding-bottom:2rem; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius:18px; }
[data-testid="stVerticalBlock"] [data-testid="stVerticalBlockBorderWrapper"] { background:transparent; }
.stApp h1,.stApp h2,.stApp h3,.stApp h4 { color:var(--ink); letter-spacing:-.025em; }
.stApp p,.stApp label { color:#c8d5e5; }
[data-testid="stCaptionContainer"] p { color:var(--muted); }
[data-testid="stWidgetLabel"] p { font-size:.78rem; font-weight:600; letter-spacing:.01em; color:#b4c4d7; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stNumberInputContainer"] { border-radius:10px!important; }
[data-testid="stFileUploaderDropzone"] { background:#0d1827; border:1px dashed #3e6474; border-radius:12px; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:1.7rem; border-bottom:1px solid #253448; }
[data-testid="stTabs"] button[role="tab"] { padding:0 0 .8rem; color:#9aabc1; font-weight:600; }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--aqua)!important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:var(--aqua); }
.stButton button[kind="primary"] { background:#63f4d5!important; border:0!important; color:#05261f!important; font-weight:800; border-radius:10px; min-height:3rem; box-shadow:0 7px 28px #63f4d51c; }
.stButton button[kind="primary"] p { color:#05261f!important; font-weight:800; }
.stButton button[kind="primary"]:hover { background:#a0ffe9!important; }
.stButton button:disabled { opacity:.42; }
[data-testid="stDownloadButton"] button { border:1px solid #355367; border-radius:9px; color:#dbe9f8; }
.aw-brand { display:flex; align-items:center; gap:11px; margin-bottom:15px; }
.aw-mark { display:grid; place-items:center; height:35px; width:39px; background:#63f4d5; color:#05261f; border-radius:9px; font-size:16px; font-weight:900; letter-spacing:-1px; transform:skew(-6deg); }
.aw-name { color:#edf3fc; font-weight:850; font-size:19px; letter-spacing:-.55px; }
.aw-name em { font-style:normal; color:#63f4d5; }
.aw-brand-note { margin-left:auto; color:#90a5bd; letter-spacing:.13em; font-size:10px; text-transform:uppercase; }
.aw-hero { position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between; gap:16px; min-height:198px; background:linear-gradient(120deg,#162a38 0%,#101e2f 55%,#101e2f 100%); border:1px solid #2b4857; padding:25px 30px; border-radius:20px; }
.aw-hero-copy { position:relative; z-index:1; max-width:670px; }
.aw-kicker { font-size:10px; letter-spacing:.20em; font-weight:750; text-transform:uppercase; color:#63f4d5; margin-bottom:12px; }
.aw-hero h1 { font-size:clamp(30px,4vw,47px)!important; line-height:1.05; color:#f0f6fc; margin:0 0 12px!important; font-weight:850; letter-spacing:-.055em; }
.aw-hero h1 span { color:#63f4d5; }
.aw-hero p { font-size:14px; color:#adbed0; line-height:1.55; margin:0!important; }
.aw-hero-art { flex:0 1 360px; min-width:140px; max-width:360px; align-self:stretch; display:flex; align-items:center; }
.aw-hero-art svg { width:100%; height:auto; }
.aw-strip { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin-top:12px; }
.aw-tile { min-width:0; border:1px solid #26394d; border-radius:13px; background:#101b2a; padding:14px 17px; }
.aw-tile-label { color:#92a3ba; text-transform:uppercase; font-size:10px; font-weight:700; letter-spacing:.10em; }
.aw-tile-value { color:#f1f6fc; font-size:clamp(20px,2.5vw,28px); line-height:1.25; margin:7px 0 3px; font-weight:800; font-variant-numeric:tabular-nums; letter-spacing:-.04em; }
.aw-tile-note { font-size:11px; color:#92a3ba; }
.aw-section { display:flex; align-items:center; gap:11px; padding:4px 0 10px; }
.aw-num { font-size:11px; font-weight:800; letter-spacing:.04em; color:#63f4d5; background:#15332f; border:1px solid #275349; border-radius:8px; padding:7px 9px; }
.aw-section h3 { font-size:18px!important; line-height:1.2; margin:0!important; }
.aw-section small { font-size:11px; color:#8ea3ba; display:block; margin-top:4px; }
.aw-label { color:#90a7be; font-size:10px; letter-spacing:.15em; font-weight:750; text-transform:uppercase; padding:6px 0 2px; }
.aw-empty { border:1px dashed #314a60; background:linear-gradient(130deg,#101e2d,#101824); border-radius:14px; min-height:180px; display:flex; align-items:center; justify-content:center; flex-direction:column; text-align:center; gap:8px; padding:20px; }
.aw-empty strong { color:#cbd9ea; font-size:15px; }
.aw-empty span { color:#8499b0; font-size:12px; max-width:280px; }
.aw-profile { margin:8px 0 14px; padding:13px 15px; border:1px solid #2b3b50; background:#111d2c; border-radius:12px; }
.aw-profile-top { color:#f1f6fc; font-size:17px; font-weight:750; }
.aw-profile-sub { color:#9bafc5; font-size:12px; margin-top:6px; line-height:1.6; }
.aw-pill { display:inline-block; color:#8debd9; border:1px solid #305348; border-radius:30px; padding:5px 9px; background:#12302b; font-size:10px; letter-spacing:.03em; }
.aw-result { position:relative; background:linear-gradient(130deg,#16382f,#122b2b 48%,#12212d); border:1px solid #326b59; border-radius:17px; padding:20px 22px; margin:7px 0 12px; }
.aw-result-title { color:#96cfc5; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.13em; }
.aw-price { font-size:clamp(32px,4vw,48px); font-weight:850; letter-spacing:-.055em; color:#75f3d5; font-variant-numeric:tabular-nums; line-height:1.15; margin:9px 0 8px; }
.aw-result-note { color:#aecdc8; font-size:12px; line-height:1.55; }
.aw-mini-grid { display:grid; grid-template-columns:1fr 1fr; gap:9px; margin:9px 0; }
.aw-mini { border:1px solid #2b3b50; background:#111d2c; border-radius:12px; padding:12px; min-width:0; }
.aw-mini span { color:#9db0c5; font-size:11px; display:block; }
.aw-mini strong { color:#f1f6fc; font-size:20px; font-weight:750; display:block; margin-top:4px; letter-spacing:-.04em; }
.aw-chart { border:1px solid #283a50; border-radius:13px; padding:15px; background:#101b29; margin:10px 0; }
.aw-chart-title { color:#eef4fd; font-weight:700; font-size:13px; margin-bottom:12px; }
.aw-chart-row { display:flex; align-items:center; gap:10px; margin:12px 0; }
.aw-chart-label { color:#b4c4d8; font-size:11px; width:54px; flex-shrink:0; }
.aw-track { flex:1; height:8px; background:#25354a; border-radius:6px; overflow:hidden; }
.aw-bar { height:100%; border-radius:6px; }
.aw-chart-value { color:#e8f0fa; font-size:11px; font-variant-numeric:tabular-nums; width:89px; text-align:right; flex-shrink:0; }
.aw-foot { color:#8499af; font-size:11px; line-height:1.6; margin-top:10px; }
.aw-flow { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:12px; }
.aw-flow-card { border:1px solid #2b435b; border-radius:13px; padding:16px; background:#122031; }
.aw-flow-card strong { color:#dce9f8; font-size:16px; }
.aw-flow-card p { color:#9fb0c7; font-size:12px; margin:8px 0 0; }
.aw-fusion { text-align:center; border:1px solid #326b59; border-radius:13px; padding:18px; background:#15302d; color:#a0f6e3; font-size:15px; font-weight:700; }
.aw-divider { border-top:1px solid #26384b; margin:14px 0; }
@media(max-width:720px){ .aw-hero{padding:20px;min-height:0} .aw-hero-art{display:none} .aw-brand-note{display:none} .aw-strip{gap:6px} .aw-tile{padding:10px 8px} .aw-tile-note{font-size:10px} .aw-tile-label{font-size:9px} .aw-chart-value{width:78px} }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


def money(value, signed=False):
    value = float(value)
    if signed:
        return ('+' if value >= 0 else '-') + f'\u00a3{abs(value):,.0f}'
    return ('-' if value < 0 else '') + f'\u00a3{abs(value):,.0f}'


def section(number, title, desc):
    st.markdown(f'<div class="aw-section"><div class="aw-num">{escape(number)}</div><div><h3>{escape(title)}</h3><small>{escape(desc)}</small></div></div>', unsafe_allow_html=True)


def tile(label, value, note):
    return f'<div class="aw-tile"><div class="aw-tile-label">{escape(label)}</div><div class="aw-tile-value">{escape(str(value))}</div><div class="aw-tile-note">{escape(note)}</div></div>'


def chart(title, values, formatter=money, maximum=None):
    colors = {'DNN':'#9c9cff','CNN':'#74a9ff','Hybrid':'#63f4d5'}
    denom = max([abs(float(v)) for v in values.values()] + [float(maximum or 0), 1e-9])
    rows = []
    for name, value in values.items():
        percent = max(0, min(100, abs(float(value))/denom*100))
        rows.append(f'<div class="aw-chart-row"><div class="aw-chart-label">{escape(name)}</div><div class="aw-track"><div class="aw-bar" style="width:{percent:.3f}%;background:{colors.get(name,"#74a9ff")}"></div></div><div class="aw-chart-value">{escape(formatter(value))}</div></div>')
    st.markdown('<div class="aw-chart"><div class="aw-chart-title">'+escape(title)+'</div>'+''.join(rows)+'</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_assets(directory, signature):
    directory = Path(directory)
    return (tf.keras.models.load_model(directory / 'tuned_dnn.keras', compile=False),
            tf.keras.models.load_model(directory / 'tuned_cnn.keras', compile=False),
            tf.keras.models.load_model(directory / 'hybrid_model.keras', compile=False),
            joblib.load(directory / 'preprocessor.pkl'),
            joblib.load(directory / 'price_scaler.pkl'))


@st.cache_data(show_spinner=False)
def load_options(path, signature):
    # Keep categorical feature types identical to training, including engine-size strings.
    data = pd.read_csv(path, dtype={c: str for c in CAT}, keep_default_na=False)
    missing = set(FEATURES) - set(data.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    data = data[FEATURES].copy()
    for c in CAT:
        data[c] = data[c].astype(str).str.strip().replace('', 'Unknown')
    for c in NUM:
        data[c] = pd.to_numeric(data[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
        if data[c].dropna().empty:
            raise ValueError(f'No usable numeric values in {c}')
    if data.empty:
        raise ValueError('vehicle_options.csv has no rows')
    return data


def predict_prices(raw, photo, dnn, cnn, hybrid, preprocessor, scaler):
    # No extra /255: the saved CNN contains its own normalization.
    frame = pd.DataFrame([raw], columns=FEATURES)
    for c in NUM:
        frame[c] = pd.to_numeric(frame[c], errors='raise')
    X = preprocessor.transform(frame).astype('float32')
    if hasattr(X, 'toarray'):
        X = X.toarray()
    I = np.asarray(photo.convert('RGB').resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)[None, ...]
    expected = int(dnn.input_shape[-1])
    if X.shape != (1, expected):
        raise ValueError(f'Preprocessor output {X.shape} does not match model input (1, {expected}).')
    predictions = {
        'DNN': dnn.predict(X, verbose=0),
        'CNN': cnn.predict(I, verbose=0),
        'Hybrid': hybrid.predict([X, I], verbose=0),
    }
    result = {name: float(scaler.inverse_transform(np.asarray(v).reshape(-1, 1))[0, 0]) for name, v in predictions.items()}
    if not all(np.isfinite(list(result.values()))):
        raise ValueError('The model returned non-finite predictions.')
    return result


# Hero is an inline vector, not an external stock image or network dependency.
st.markdown('''<div class="aw-brand"><div class="aw-mark">AW</div><div class="aw-name">AutoWorth <em>AI</em></div><div class="aw-brand-note">Applied deep learning / UK vehicle archive</div></div>
<div class="aw-hero"><div class="aw-hero-copy"><div class="aw-kicker">Multimodal valuation studio &nbsp; / &nbsp; 01</div><h1>Value beyond<br><span>the specification.</span></h1><p>Combine vehicle specifications with visual intelligence. Explore three neural network estimates and the additional adjustment learned by the multimodal model.</p></div>
<div class="aw-hero-art"><svg viewBox="0 0 360 185" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><defs><linearGradient id="body" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#63f4d5" stop-opacity=".18"/><stop offset="1" stop-color="#74a9ff" stop-opacity=".02"/></linearGradient></defs><g stroke="#31505d" stroke-width=".8" opacity=".55"><path d="M0 42H360M0 81H360M0 120H360M0 159H360M33 0V185M91 0V185M149 0V185M207 0V185M265 0V185M323 0V185"/></g><path d="M17 115L31 93 69 85 113 50Q126 42 145 42H207Q225 43 240 57L273 83 311 91Q332 95 338 115L342 135H317Q310 111 285 111T253 135H108Q101 111 77 111T45 135H17Z" fill="url(#body)" stroke="#63f4d5" stroke-width="1.8" stroke-linejoin="round"/><path d="M87 83L125 54H169L167 83ZM178 54H207Q220 55 235 70L249 83H176ZM115 89H249M19 109H50M302 103L330 110M133 98H148M218 98H233M176 88L175 130" fill="none" stroke="#78b6c7" stroke-width="1.2"/><g fill="#101e2f" stroke="#63f4d5" stroke-width="1.7"><circle cx="77" cy="135" r="22"/><circle cx="285" cy="135" r="22"/></g><g fill="none" stroke="#4c8193" stroke-width="1.2"><circle cx="77" cy="135" r="13"/><circle cx="285" cy="135" r="13"/><path d="M77 122V148M64 135H90M285 122V148M272 135H298M30 164H330"/></g><g fill="#63f4d5"><circle cx="113" cy="50" r="3"/><circle cx="273" cy="83" r="3"/><circle cx="175" cy="130" r="3"/></g><g font-size="9" font-family="sans-serif" fill="#79a5b8" letter-spacing="1"><text x="14" y="18">VISUAL FEATURE MAP</text><text x="346" y="178" text-anchor="end">CNN + DNN / FUSION</text></g></svg></div></div>''', unsafe_allow_html=True)
st.markdown('<div class="aw-strip">'+tile('Dataset', '4,991', 'Matched training, validation & test records')+tile('Hybrid test R2', '0.9648', 'Saved notebook benchmark')+tile('Hybrid test MAE', '\u00a31,477', 'Historical advertised-price error')+'</div>', unsafe_allow_html=True)
st.caption('Research prototype | Historical UK listing prices in GBP. Benchmark figures come from auto(4).ipynb, not a live prediction guarantee.')

studio, intelligence, explain, history = st.tabs(['Valuation studio', 'Model intelligence', 'Explainable AI', 'Session history'])

with studio:
    missing = [f for f in MODEL_FILES if not (DATA / f).is_file()]
    if missing:
        st.error('The studio is not connected to your saved project files yet.')
        st.write('Missing from: ' + str(DATA))
        st.code('\n'.join(missing), language='text')
        st.markdown('Place the missing files next to this dashboard (or in its parent project folder). Export vehicle options from the notebook if needed:')
        st.code("X_tabular.iloc[train_idx].to_csv('vehicle_options.csv', index=False)", language='python')
    else:
        try:
            signatures = tuple((f, (DATA / f).stat().st_mtime_ns, (DATA / f).stat().st_size) for f in MODEL_FILES)
            with st.spinner('Connecting the valuation engine...'):
                dnn, cnn, hybrid, preprocessor, price_scaler = load_assets(str(DATA), signatures)
                options = load_options(str(DATA / 'vehicle_options.csv'), signatures[-1])
        except Exception as exc:
            st.error('Unable to load the saved model or preprocessing files.')
            st.code(str(exc), language='text')
            options = None
        if options is not None:
            left, right = st.columns([1.13, 1], gap='large')
            with left:
                with st.container(border=True):
                    section('01', 'Vehicle configuration', 'Choose the specification of the vehicle you want to value.')
                    a, b = st.columns(2)
                    with a:
                        maker = st.selectbox('Manufacturer', sorted(options.Maker.unique()), key='aw_maker')
                    maker_rows = options[options.Maker == maker]
                    with b:
                        genmodel = st.selectbox('Model / generation', sorted(maker_rows.Genmodel.unique()), key='aw_model_'+maker)
                    rows = maker_rows[maker_rows.Genmodel == genmodel]
                    key = sha256(f'{maker}|{genmodel}'.encode()).hexdigest()[:12]

                    def category(label, col):
                        values = sorted(rows[col].unique().tolist())
                        mode = rows[col].mode().iloc[0]
                        return st.selectbox(label, values, index=values.index(mode), key=f'aw_{col}_{key}')

                    def median(col, fallback=None):
                        n = rows[col].median()
                        if pd.isna(n):
                            n = options[col].median()
                        if pd.isna(n) and fallback is not None:
                            return fallback
                        return int(round(n))

                    st.markdown('<div class="aw-label">Powertrain and design</div>', unsafe_allow_html=True)
                    a, b = st.columns(2)
                    with a:
                        fuel = category('Fuel type', 'Fuel_type')
                        engine = category('Engine size (dataset units)', 'Engin_size')
                        color = category('Colour', 'Color')
                    with b:
                        gearbox = category('Transmission', 'Gearbox')
                        bodytype = category('Body style', 'Bodytype')
                    st.markdown('<div class="aw-label">Listing history and mileage</div>', unsafe_allow_html=True)
                    a, b = st.columns(2)
                    min_adv, max_adv = int(options.Adv_year.min()), int(options.Adv_year.max())
                    with a:
                        adv_year = int(st.number_input('Listing year', min_value=min_adv, max_value=max_adv, value=min(max_adv,max(min_adv,median('Adv_year'))), step=1, key='aw_year_'+key))
                    with b:
                        month = int(st.selectbox('Listing month', list(range(1,13)), index=max(0,min(11,median('Adv_month')-1)), format_func=lambda m: calendar.month_name[m], key='aw_month_'+key))
                    min_reg = int(options.Reg_year.min())
                    max_reg = min(int(options.Reg_year.max()), adv_year)
                    # All training records have historically valid years; guard invalid custom CSVs.
                    if max_reg < min_reg:
                        st.error('No supported registration year for this listing year.')
                        st.stop()
                    with a:
                        reg_year = int(st.number_input('Registration year', min_value=min_reg, max_value=max_reg, value=min(max_reg,max(min_reg,median('Reg_year'))), step=1, key=f'aw_reg_{key}_{adv_year}'))
                    with b:
                        miles = int(st.number_input('Mileage (miles)', min_value=0, max_value=max(0,int(options.Runned_Miles.max())), value=max(0,min(int(options.Runned_Miles.max()),median('Runned_Miles'))), step=1000, key='aw_miles_'+key))
                    a, b = st.columns(2)
                    with a:
                        seats_options = sorted(options.Seat_num.dropna().astype(int).unique().tolist())
                        seats = int(st.selectbox('Seats', seats_options, index=seats_options.index(min(seats_options,key=lambda n:abs(n-median('Seat_num')))), key='aw_seats_'+key))
                    with b:
                        doors_options = sorted(options.Door_num.dropna().astype(int).unique().tolist())
                        doors = int(st.selectbox('Doors', doors_options, index=doors_options.index(min(doors_options,key=lambda n:abs(n-median('Door_num')))), key='aw_doors_'+key))
                    raw = {'Maker':maker, 'Genmodel':genmodel, 'Color':color, 'Bodytype':bodytype,
                           'Engin_size':engine, 'Gearbox':gearbox, 'Fuel_type':fuel, 'Adv_year':adv_year,
                           'Adv_month':month, 'Reg_year':reg_year, 'Runned_Miles':miles,
                           'Seat_num':seats, 'Door_num':doors}
                    st.markdown(f'<div class="aw-profile"><div class="aw-profile-top">{escape(maker)} {escape(genmodel)}</div><div class="aw-profile-sub">{escape(str(adv_year-reg_year))} years old at listing &nbsp; / &nbsp; {miles:,} miles &nbsp; / &nbsp; {escape(fuel)}<br>{len(rows):,} training records for this make/model in the options file.</div></div>', unsafe_allow_html=True)
                    combo = rows[(rows.Fuel_type == fuel)&(rows.Gearbox == gearbox)&(rows.Engin_size == engine)&(rows.Bodytype == bodytype)]
                    if combo.empty:
                        st.warning('This powertrain/body combination is not represented for this model in the training options. Treat any prediction cautiously.')
                    st.caption('Listing dates are intentionally historical. The dataset does not support a current-price appraisal.')

            with right:
                with st.container(border=True):
                    section('02', 'Visual inspection', 'Upload the same vehicle shown in the specifications.')
                    uploaded = st.file_uploader('Vehicle photograph', type=['jpg','jpeg','png','webp'], label_visibility='collapsed', key='aw_photo')
                    photo, photo_bytes = None, None
                    if uploaded is not None:
                        try:
                            photo_bytes = uploaded.getvalue()
                            with Image.open(BytesIO(photo_bytes)) as im:
                                if im.width * im.height > 40_000_000:
                                    raise ValueError('Use an image smaller than 40 megapixels.')
                                photo = im.convert('RGB')
                            preview = Image.new('RGB', (960, 480), (17, 29, 44))
                            fitted = ImageOps.contain(photo, (928, 448), method=Image.Resampling.LANCZOS)
                            preview.paste(fitted, ((960-fitted.width)//2, (480-fitted.height)//2))
                            st.image(preview, use_container_width=True)
                            st.caption(f'{photo.width} x {photo.height} px input | Resized to 96 x 96 for inference.')
                        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                            st.warning('Cannot use this photograph: '+str(exc))
                            photo = None
                    else:
                        st.markdown('<div class="aw-empty"><svg width="72" height="42" viewBox="0 0 72 42" fill="none" aria-hidden="true"><rect x="1" y="1" width="70" height="40" rx="7" stroke="#507688" stroke-dasharray="4 4"/><path d="M12 28l7-12 12-2 8-6h12l10 12 4 8H12z" stroke="#63f4d5" stroke-width="1.5"/><circle cx="24" cy="29" r="5" stroke="#63f4d5" stroke-width="1.5"/><circle cx="54" cy="29" r="5" stroke="#63f4d5" stroke-width="1.5"/></svg><strong>Awaiting vehicle image</strong><span>Use a clear exterior photo with a viewpoint similar to the training dataset.</span></div>', unsafe_allow_html=True)
                    run = st.button('Generate valuation', type='primary', use_container_width=True, disabled=photo is None)
                    fingerprint = sha256(json.dumps(raw,sort_keys=True).encode() + (photo_bytes or b'') + repr(signatures).encode()).hexdigest()
                    if run and photo is not None:
                        try:
                            with st.spinner('Combining specifications and visual features...'):
                                result = predict_prices(raw, photo, dnn, cnn, hybrid, preprocessor, price_scaler)
                            st.session_state['aw_result'] = {'fingerprint':fingerprint, 'raw':raw.copy(), 'values':result}
                            record = {**raw, 'DNN (GBP)':result['DNN'], 'CNN (GBP)':result['CNN'], 'Hybrid (GBP)':result['Hybrid'], 'Hybrid adjustment (GBP)':result['Hybrid']-result['DNN'], 'UTC time':datetime.now(timezone.utc).isoformat(timespec='seconds')}
                            records = st.session_state.setdefault('aw_history', [])
                            records.insert(0,record)
                            del records[100:]
                        except Exception as exc:
                            st.session_state.pop('aw_result', None)
                            st.error('Valuation failed. Confirm the models and preprocessor were saved from the same training run.')
                            st.code(str(exc), language='text')
                    result_state = st.session_state.get('aw_result')
                    if result_state and result_state['fingerprint'] == fingerprint and photo is not None:
                        values = result_state['values']
                        adjustment = values['Hybrid']-values['DNN']
                        st.markdown(f'<div class="aw-result"><div class="aw-result-title">Hybrid estimated listing price</div><div class="aw-price">{money(values["Hybrid"])}</div><div class="aw-result-note"><span class="aw-pill">{money(adjustment, signed=True)} vs DNN</span> &nbsp; Learned multimodal adjustment</div></div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="aw-mini-grid"><div class="aw-mini"><span>Specifications only / DNN</span><strong>{money(values["DNN"])}</strong></div><div class="aw-mini"><span>Photograph only / CNN</span><strong>{money(values["CNN"])}</strong></div></div>', unsafe_allow_html=True)
                        chart('Model price comparison (GBP)', values)
                        if min(values.values()) < 0:
                            st.warning('One or more models returned a negative price. The result is unreliable. Bar lengths show absolute magnitudes.')
                        st.caption('Hybrid minus DNN is a learned correction using both feature vectors, not a causal image-only or damage valuation.')
                        report = pd.DataFrame([{**raw, **{f'{n} estimate (GBP)':v for n,v in values.items()}, 'Hybrid adjustment (GBP)':adjustment}])
                        st.download_button('Download valuation report (CSV)', report.to_csv(index=False).encode('utf-8'), file_name='autoworth_valuation.csv', mime='text/csv', use_container_width=True)
                    elif result_state:
                        st.info('Inputs have changed. Generate a new valuation to refresh the results.')
                    else:
                        st.caption('Your model estimates and price adjustment will appear here after valuation.')

with intelligence:
    section('03','Model intelligence','Recorded experiment results and multimodal architecture.')
    c1,c2 = st.columns([1,1], gap='large')
    with c1:
        with st.container(border=True):
            st.subheader('Benchmark comparison')
            st.caption('Saved test results from auto(4).ipynb | 751 test examples')
            chart('R2 score / higher is better', dict(zip(BENCHMARK.Model,BENCHMARK.R2)), lambda x:f'{x:.4f}', maximum=1.0)
            chart('Mean absolute error / lower is better', dict(zip(BENCHMARK.Model,BENCHMARK['MAE (GBP)'])))
            st.dataframe(BENCHMARK.round({'R2':4,'MAE (GBP)':2,'RMSE (GBP)':2}), hide_index=True, use_container_width=True)
            gain = 100*(1542.3768-1477.2528)/1542.3768
            st.markdown('<div class="aw-strip" style="grid-template-columns:1fr 1fr">'+tile('MAE improvement',f'{gain:.2f}%','Hybrid vs tuned DNN')+tile('Average reduction',money(1542.3768-1477.2528),'Absolute error in GBP')+'</div>', unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            st.subheader('Residual feature fusion')
            st.markdown('''<div class="aw-flow"><div class="aw-flow-card"><div class="aw-kicker">01 / Structure</div><strong>DNN branch</strong><p>99 encoded features<br>Frozen learned representations<br>Original price estimate</p></div><div class="aw-flow-card"><div class="aw-kicker">02 / Visual</div><strong>MobileNetV2</strong><p>96 x 96 RGB image<br>Pretrained visual features<br>Frozen learned representations</p></div></div><div class="aw-fusion">Concatenate features &nbsp; / &nbsp; Learn residual correction<br><span style="font-size:12px;font-weight:500">Final price = DNN estimate + learned correction</span></div>''', unsafe_allow_html=True)
            st.markdown('<div class="aw-divider"></div>', unsafe_allow_html=True)
            st.subheader('Image permutation check')
            st.caption('Validation R2 from the final saved notebook')
            chart('Correct vs shuffled image pairs', {'Correct':0.9548735619,'Shuffled':0.9514045715}, lambda x:f'{x:.5f}', maximum=1.0)
            st.caption('Shuffling reduced validation R2 by approximately 0.00347. This supports an image contribution, but is not a statistical significance test.')
    st.info('All benchmark metrics are a fixed research snapshot. If you retrain or replace the models, update the benchmark values before presenting the dashboard.')
    st.caption('Dataset split: 3,491 train / 749 validation / 751 test. Identical specifications were used as a grouping proxy, not a verified vehicle identity.')

with explain:
    section('04','Explainable AI','See how the trained models use specifications and image regions.')
    def find_plot(name):
        for p in (ROOT/'assets'/name, ROOT/name, DATA/name):
            if p.is_file():
                return p
        return None
    a,b = st.columns(2,gap='large')
    with a:
        with st.container(border=True):
            st.subheader('SHAP / Tabular intelligence')
            st.caption('Mean absolute contribution for 20 explained DNN test examples, from auto(4).ipynb.')
            p = find_plot('shap_summary.png')
            if p:
                st.image(str(p), use_container_width=True)
            else:
                st.info('The SHAP plot is optional. Copy shap_summary.png into assets/.')
            st.caption('A larger SHAP magnitude indicates a stronger average contribution; one-hot encoded categories should be interpreted carefully.')
    with b:
        with st.container(border=True):
            st.subheader('Grad-CAM / Visual intelligence')
            st.caption('A held-out vehicle example, explaining positive local influence on the hybrid price correction.')
            p = find_plot('gradcam_example.png')
            if p:
                st.image(str(p), use_container_width=True)
            else:
                st.info('The Grad-CAM plot is optional. Copy gradcam_example.png into assets/.')
            st.caption('The heatmap is not an accident detector, condition score or proof of damage. Image features are spatially coarse at this resolution.')
    st.info('These are actual saved notebook research plots, when bundled, rather than live explanations of the uploaded vehicle.')

with history:
    section('05','Valuation history','Review or export estimates from this browser session.')
    records = st.session_state.get('aw_history', [])
    if records:
        ledger = pd.DataFrame(records)
        display_cols = ['Maker','Genmodel','Reg_year','Runned_Miles','DNN (GBP)','CNN (GBP)','Hybrid (GBP)','Hybrid adjustment (GBP)','UTC time']
        st.dataframe(ledger[display_cols].round(2), hide_index=True, use_container_width=True)
        a,b = st.columns(2)
        with a:
            st.download_button('Export all session valuations', ledger.to_csv(index=False).encode('utf-8'), 'autoworth_session.csv','text/csv',use_container_width=True)
        with b:
            if st.button('Clear session history', use_container_width=True):
                st.session_state['aw_history'] = []
                st.rerun()
    else:
        st.markdown('<div class="aw-empty"><strong>No valuations yet</strong><span>Generate an estimate in the Valuation studio to begin building your session history.</span></div>',unsafe_allow_html=True)
    st.caption('History is session-only. Photographs are not included in exports.')

st.markdown('<div class="aw-divider"></div><div class="aw-foot"><b style="color:#afc4d9">AUTOWORTH AI / VALUATION STUDIO</b><br>Educational prototype using historical UK advertised prices. Estimates are not live-market appraisals, transaction prices or certified inspections. Unfamiliar vehicles and mismatched images may produce unreliable results.</div>',unsafe_allow_html=True)
