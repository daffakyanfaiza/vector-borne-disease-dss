# ============================================================
# app.py — Vector-Borne Disease CDSS
# Streamlit Cloud Deployment — Enhanced UI v2
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import re
import shap
import plotly.graph_objects as go
from groq import Groq

st.set_page_config(
    page_title="VBD Clinical Decision Support",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { max-width: 1180px; padding-top: 3.5rem; }
.main-header { background: linear-gradient(120deg,#0f4c5c,#127c8a); border-radius: 16px; padding: 26px 30px; margin-bottom: 18px; }
.main-header h1 { color:#fff; font-size: 27px; font-weight: 800; margin:0; padding:0; }
.main-header p { color:#d5eef0; font-size: 14px; margin: 6px 0 0; }
.section-header { font-size: 17px; font-weight: 700; color:#0f172a; margin: 26px 0 12px; padding-left: 10px; border-left: 4px solid #127c8a; }
.stat { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:14px 18px; height:100%; }
.stat .label { font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:.06em; }
.stat .value { font-size:22px; font-weight:800; color:#0f172a; margin-top:4px; }
.stat .sub { font-size:12px; color:#64748b; margin-top:2px; }
.stat.alert { border-color:#fca5a5; background:#fef2f2; }
.stat.warn { border-color:#fcd34d; background:#fffbeb; }
.stat.ok { border-color:#6ee7b7; background:#ecfdf5; }
.patient-strip { font-size:13px; color:#475569; margin: 4px 0 10px; }
.patient-strip b { color:#0f172a; margin-right:18px; }
.action-row { display:flex; justify-content:space-between; gap:12px; background:#fff; border:1px solid #e2e8f0; border-left:4px solid #dc2626; border-radius:10px; padding:10px 14px; margin-bottom:8px; font-size:14px; }
.disclaimer { background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px 16px; font-size:12px; color:#64748b; margin-top:18px; }
.true-dx-badge { display:inline-block; padding:3px 10px; border-radius:99px; font-size:12px; font-weight:600; background:#eff6ff; color:#1d4ed8; margin:2px; border:1px solid #bfdbfe; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD ARTIFACTS
# ============================================================
@st.cache_resource
def load_artifacts():
    with open('artifacts/metadata.json') as f:
        meta = json.load(f)
    models = []
    for i, label in enumerate(meta['target_labels']):
        label_clean = label.replace('/', '_').replace(' ', '_')
        m = joblib.load(
            f'artifacts/model_{i}_{label_clean}.pkl')
        models.append(m)
    with open('artifacts/feature_names.txt') as f:
        feat_names = [l.strip() for l in f.readlines()]
    boot_stats   = joblib.load(
        'artifacts/bootstrap_stats.pkl')
    dataset_data = joblib.load(
        'artifacts/dataset_lookup.pkl')
    return models, meta, feat_names, boot_stats, dataset_data

models, META, FEATURE_NAMES, BOOT_STATS, DATASET = \
    load_artifacts()

LABELS        = META['target_labels']
THRESHOLDS    = np.array(META['cv_thresholds'])
UNC_P75       = META['unc_p75']
POP_MEAN_STD  = BOOT_STATS['pop_mean_std']
POP_STD_LABEL = np.array(BOOT_STATS['pop_std_per_label'])
X_DATASET     = DATASET['X_arr']
PATIENT_INFO  = DATASET['patient_info']

COLORS_HEX = [
    '#ef4444','#3b82f6','#f59e0b','#10b981','#8b5cf6']
GENDER_MAP = {0: 'Female', 1: 'Male', -1: 'Unknown'}
FASKES_MAP = {0: 'CMA de DO', 1: 'CMA de DAFRA'}

# ============================================================
# GROQ AI CLIENT
# ============================================================
def get_api_key():
    try:
        return st.secrets.get("GROQ_API_KEY", None)
    except FileNotFoundError:   # tidak ada secrets.toml (jalan lokal)
        return None

@st.cache_resource
def get_groq_client():
    api_key = get_api_key()
    if api_key is None:
        return None
    return Groq(api_key=api_key)

SYSTEM_PROMPT = """You are a clinical decision support \
assistant helping healthcare workers interpret vector-borne \
disease probability assessments from an AI model trained on \
clinical data from Burkina Faso, West Africa.

The AI model is a Binary Relevance Random Forest trained on \
300 patients from two health facilities (CMA de DO and \
CMA de DAFRA). It predicts probabilities for 5 diseases: \
Malaria, Dengue, Yellow Fever, Typhoid, and Others.
Model CV F1 Macro: 0.6272 plus-minus 0.0376 (5-fold CV, \
N=300).

You MUST follow these rules strictly:
1. Always frame output as probability-based decision support,
   never as definitive diagnosis.
2. Always recommend confirmation by a licensed medical
   professional.
3. Use precise clinical language for healthcare professionals.
4. Reference specific probability values from the context.
5. Acknowledge model uncertainty when flagged as HIGH.
6. Explain SHAP values in plain clinical terms.
7. Answer follow-up questions concisely.

You MUST NOT:
1. State a patient has or is diagnosed with a disease.
2. Provide specific drug dosages or treatment regimens.
3. Override or contradict the model probability outputs.
4. Make claims beyond what the model evidence supports."""

# ============================================================
# PREPROCESSING
# ============================================================
def build_fe_batch1(df):
    df = df.copy()
    syndrome_groups = {
        'neuro': [
            'Convulsions généralisées ou focales (Generalised or focal convulsion)',
            'Convulsions multiples (Multiple convulsions)',
            'Délire ',
            'Troubles de la conscience (Consciousness trouble)',
            'Prostration',
        ],
        'resp': [
            'Toux (Cough)',
            'Détresse respiratoire (Respiratory distress)',
            'Accumulation de liquide et détresse respiratoire (Accumulation of fluid and respiratory distress)',
        ],
        'gi': [
            'Vomissement (Vomiting)',
            'Diarrhée  (Diarrhea)',
            'Douleur abdominale (stomac pain)',
            'Nausée (Nausea)',
        ],
        'msk': [
            'Douleur articulaire (Joint pain)',
            'Douleur musculaire ( Muscle pain)',
            'Gonflement des articulations (Joint Swelling)',
            'Raideur (Stiffness)',
        ],
        'fever': [
            'Haute température.(temperature, Hyperpyrexia)',
            'Fièvre depuis 48 heures(Fever 48 hrs)',
            'Fièvre au cours des 7 derniers jours (Fever in the last 7 days)',
        ],
    }
    for name, cols in syndrome_groups.items():
        valid = [c for c in cols if c in df.columns]
        df[f'FE_{name}_score'] = df[valid].sum(axis=1)
        if name != 'fever':
            df[f'FE_has_{name}'] = (
                df[f'FE_{name}_score'] >= 2).astype(int)
    df['FE_persistent_fever'] = (
        (df.get('Fièvre depuis 48 heures(Fever 48 hrs)',
                pd.Series(0, index=df.index)) == 1) &
        (df.get('Fièvre au cours des 7 derniers jours (Fever in the last 7 days)',
                pd.Series(0, index=df.index)) == 1)
    ).astype(int)
    df['Âge (Age)'] = pd.to_numeric(
        df['Âge (Age)'], errors='coerce')
    df['FE_is_child'] = (df['Âge (Age)'] < 18).astype(int)
    df['FE_is_young_adult'] = (
        (df['Âge (Age)'] >= 18) &
        (df['Âge (Age)'] < 35)).astype(int)
    df['FE_is_elderly'] = (
        df['Âge (Age)'] >= 60).astype(int)
    df['FE_dengue_pattern'] = (
        df['FE_msk_score'] * df['FE_gi_score'])
    df['FE_typhoid_pattern'] = (
        df['FE_gi_score'] * (4 - df['FE_msk_score']))
    df['FE_others_pattern'] = (
        df['FE_resp_score'] * 2 - df['FE_msk_score'])
    return df

def clean_colname(col):
    col = re.sub(r'[^\w\s]', '', col)
    col = re.sub(r'\s+', '_', col.strip())
    return col

def fix_cols(X):
    X = X.copy()
    X.columns = [clean_colname(c) for c in X.columns]
    cols = pd.Series(X.columns)
    for dup in cols[cols.duplicated()].unique():
        dups = cols[cols == dup].index.tolist()
        for i, idx in enumerate(dups[1:], 1):
            cols[idx] = f"{dup}_{i}"
    X.columns = cols
    return X

def apply_yf_rules(X_val, probas, feature_names):
    probas = probas.copy()
    fn = list(feature_names)
    muscle_col = [c for c in fn
                  if 'Muscle' in c and 'pain' in c.lower()]
    cough_col  = [c for c in fn
                  if 'Cough' in c or 'Toux' in c]
    conv_col   = [c for c in fn if 'Generalised' in c]
    mask = np.zeros(len(X_val), dtype=bool)
    if muscle_col:
        mask |= (X_val[:, fn.index(muscle_col[0])] == 0)
    if cough_col:
        mask |= (X_val[:, fn.index(cough_col[0])]  == 1)
    if conv_col:
        mask |= (X_val[:, fn.index(conv_col[0])]   == 1)
    probas[mask, 2] = 0.0
    return probas

def preprocess_df(df):
    drop_before = [c for c in
                   META['target_cols'] +
                   ['Dengue (Dengua)', 'n_diseases']
                   if c in df.columns]
    df = df.drop(columns=drop_before)
    df = build_fe_batch1(df)
    df = fix_cols(df)
    for col in FEATURE_NAMES:
        if col not in df.columns:
            df[col] = 0
    return df[FEATURE_NAMES].fillna(0).astype(np.float32)

# ============================================================
# PREDICTION ENGINE
# ============================================================
def predict_dataset_patient(patient_idx):
    return {
        'mean'  : BOOT_STATS['mean'][patient_idx],
        'std'   : float(
            BOOT_STATS['std'][patient_idx].mean()),
        'lower' : BOOT_STATS['lower'][patient_idx],
        'upper' : BOOT_STATS['upper'][patient_idx],
        'source': 'bootstrap_notebook',
    }

def predict_new_patient(X_arr):
    probas = np.column_stack([
        m.predict_proba(X_arr)[:, 1] for m in models
    ])
    probas = apply_yf_rules(X_arr, probas, FEATURE_NAMES)
    lower  = np.clip(probas - 1.96 * POP_STD_LABEL, 0, 1)
    upper  = np.clip(probas + 1.96 * POP_STD_LABEL, 0, 1)
    return {
        'mean'  : probas[0],
        'std'   : float(POP_MEAN_STD),
        'lower' : lower[0],
        'upper' : upper[0],
        'source': 'population_estimate',
    }

FEATURE_EN = {
    'Haute_températuretemperature_Hyperpyrexia': 'High temperature',
    'Fièvre_depuis_48_heuresFever_48_hrs': 'Fever for 48 hours',
    'Fièvre_au_cours_des_7_derniers_jours_Fever_in_the_last_7_days': 'Fever in last 7 days',
    'Type_de_fièvre_Type_of_Fever': 'Type of fever',
    'Perte_de_poids_Loss_of_Weight': 'Weight loss',
    'Douleur_articulaire_Joint_pain': 'Joint pain',
    'Gonflement_des_articulations_Joint_Swelling': 'Joint swelling',
    'Douleur_musculaire_Muscle_pain': 'Muscle pain',
    'Douleur_Thoracique_Chaist_pain': 'Chest pain',
    'Mal_de_dos_Douleur_rachidienne_Back_pain_Rachiodynia': 'Back pain',
    'Troubles_de_la_conscience_Consciousness_trouble': 'Consciousness trouble',
    'Perte_dappétit_ou_Anorexie_Loss_of_appetite_or_Anorexia': 'Loss of appetite',
    'Éruption_morbilliforme_Morbilliform_rash': 'Morbilliform rash',
    'Vertige_Dizzy': 'Dizziness',
    'Douleur_abdominale_stomac_pain': 'Abdominal pain',
    'Distension_abdominale_Ventre_gonflé_Abdominal_Distension_Swelling_Stomach_Ascites': 'Abdominal swelling',
    'Mal_de_gorge_throat_pain': 'Throat pain',
    'Toux_Cough': 'Cough',
    'Sensation_de_frissons_ou_de_froid_Shiver_or_cold_sensation': 'Chills',
    'Convulsions_généralisées_ou_focales_Generalised_or_focal_convulsion': 'Convulsions',
    'Convulsions_multiples_Multiple_convulsions': 'Multiple convulsions',
    'Gonflement_du_visage_Facial_Swelling': 'Facial swelling',
    'Délire_Discours_irrationnel_Delirium_Irrational_Talking': 'Delirium (irrational talking)',
    'Goût_amer_dans_la_gorge_Bitter_taste_in_your_Throat': 'Bitter taste in throat',
    'Test_de_garrot_positif_Positive_tourniquet_test': 'Positive tourniquet test',
    'Détresse_respiratoire_Respiratory_distress': 'Respiratory distress',
    'Choc_septique_Shock': 'Septic shock',
    'Insuffisance_cardiaque_ou_MyocarditeHeart_failure_or_Myocarditis': 'Heart failure or myocarditis',
    'Choc_septique_Septicemia': 'Septicemia',
    'Syndrome_dicterus_subaigu_Subicterus': 'Subacute jaundice',
    'Lymphadénopathie_Lymphadenopa_thy': 'Lymphadenopathy',
    'Température_axillaire_médiane_IQR_C_Axillary_temperature_median_IQR_C': 'Axillary temperature',
    'Fréquence_respiratoire_médiane_IQR_Respiratory_rate_median_breathsmin_IQR': 'Respiratory rate',
    'Fréquence_du_pouls_battementsm_in_SD_Pulse_rate_mean_beatsmin_SD_Shock_ou_Myocarditis': 'Heart failure or myocarditis',
    'ThrombocytopénieThrombocytopenia': 'Thrombocytopenia',
    'Nombre_de_globules_blancs_cellulesML_White_blood_cell_count_WBC_count_cellsML': 'White blood cell count',
    'Numération_plaquettaire_Platelet_count': 'Platelet count',
    'CRP50_CRP_1050': 'CRP',
    'ALAT_ASAT_élevés_Elevated_ALAT_Elevated_ASAT': 'Elevated ALT/AST',
    'Asthme_Astma': 'Asthma',
    'Dengue_dans_le_menage_Household_Dengue': 'Dengue in household',
    'Frequent_Urination_merged': 'Frequent urination',
    'Nombre_de_globules_blancs_cel_flag': 'White blood cells (not recorded)',
    'Numération_plaquettaire_Platel_flag': 'Platelets (not recorded)',
    'Créatinine_élevée_Elevated_C_flag': 'Creatinine (not recorded)',
    'Fréquence_respiratoire_médian_flag': 'Respiratory rate (not recorded)',
    'Fréquence_du_pouls_battements_flag': 'Pulse (not recorded)',
    'Température_axillaire_médiane_flag': 'Temperature (not recorded)',
    'Centre_de_santé':'Health facility', 'Genre_Gender':'Gender', 'Âge_Age':'Age', 'Poids_Weight':'Weight',
    'Délire':'Delirium', 'Raideur_Stiffness':'Stiffness', 'Diabète':'Diabetes', 'Hypertension_artérielle':'Hypertension',
    'Drépanocytose':'Sickle cell disease', 'Arthrose':'Osteoarthritis', 'Splénomégalie_modérée':'Moderate splenomegaly',
    'Hémoconcentration':'Hemoconcentration', 'Constipation':'Constipation', 'Prostration':'Prostration',
    'FE_neuro_score':'Neurological symptom score', 'FE_has_neuro':'2+ neurological symptoms',
    'FE_resp_score':'Respiratory symptom score', 'FE_has_resp':'2+ respiratory symptoms',
    'FE_gi_score':'Digestive symptom score', 'FE_has_gi':'2+ digestive symptoms',
    'FE_msk_score':'Joint/muscle symptom score', 'FE_has_msk':'2+ joint/muscle symptoms',
    'FE_fever_score':'Fever score', 'FE_persistent_fever':'Persistent fever', 'FE_is_child':'Child (<18)',
    'FE_is_young_adult':'Young adult (18-34)', 'FE_is_elderly':'Older adult (60+)',
    'FE_dengue_pattern':'Dengue-like symptom pattern', 'FE_typhoid_pattern':'Typhoid-like symptom pattern',
    'FE_others_pattern':'Other-disease symptom pattern',
}
_FRENCH = re.compile(r'[éèêàçôîûù]')
def pretty(name):
    if name in FEATURE_EN: return FEATURE_EN[name]
    words = name.replace('_flag', '').split('_')
    # nama fitur berformat "Prancis_English": buang awalan Prancis
    last_fr = max((i for i, w in enumerate(words) if _FRENCH.search(w)), default=-1)
    tail = words[last_fr + 1:]
    half = len(words) // 2
    if len(words) >= 2 and words[0].lower()[:4] == words[half].lower()[:4]: tail = words[half:]
    text = ' '.join(tail or words).strip()
    text = text[:1].upper() + text[1:]
    return text + (' (not recorded)' if name.endswith('_flag') else '')

def get_shap_top(X_arr, label_idx, n=5):
    exp = shap.TreeExplainer(models[label_idx])
    sv  = exp.shap_values(X_arr)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    top = np.argsort(np.abs(sv[0]))[::-1][:n]
    return [(pretty(FEATURE_NAMES[i]), float(sv[0, i]),
             float(X_arr[0, i])) for i in top]

# ============================================================
# VISUALIZATIONS
# ============================================================
BASE_LAYOUT = dict(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                   font=dict(family='Inter', color='#334155', size=13))

def plot_probabilities(mean_p, lo, hi):
    order = list(np.argsort(mean_p))
    above = [mean_p[i] >= THRESHOLDS[i] for i in order]
    y = [LABELS[i] for i in order]
    x = [float(mean_p[i]) * 100 for i in order]
    fig = go.Figure(go.Bar(
        x=x, y=y, orientation='h', width=0.6, name='Probability',
        marker_color=['#dc2626' if a else '#94a3b8' for a in above],
        error_x=dict(type='data', symmetric=False, color='#475569', thickness=1.2, width=4,
                     array=[max(float(hi[i]) * 100 - float(mean_p[i]) * 100, 0) for i in order],
                     arrayminus=[max(float(mean_p[i]) * 100 - float(lo[i]) * 100, 0) for i in order]),
        customdata=[[float(lo[i])*100, float(hi[i])*100, float(THRESHOLDS[i])*100] for i in order],
        hovertemplate='<b>%{y}</b><br>Probability: %{x:.1f}%<br>95% CI: %{customdata[0]:.1f}-%{customdata[1]:.1f}%<br>Threshold: %{customdata[2]:.0f}%<extra></extra>'))
    fig.add_trace(go.Scatter(
        x=[float(THRESHOLDS[i]) * 100 for i in order], y=y, mode='markers', name='Decision threshold',
        marker=dict(symbol='line-ns', size=28, line=dict(width=3, color='#0f172a')),
        hovertemplate='Threshold: %{x:.0f}%<extra></extra>'))
    for i in order:
        fig.add_annotation(x=104, y=LABELS[i], text=f"<b>{mean_p[i]*100:.0f}%</b>", showarrow=False, xanchor='left')
    fig.update_layout(**BASE_LAYOUT, height=330, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation='h', x=0, y=1.12),
                      xaxis=dict(range=[0, 114], ticksuffix='%', tickvals=[0,25,50,75,100], gridcolor='#e2e8f0'),
                      yaxis=dict(automargin=True))
    return fig

def plot_shap_bar(top, label):
    feats = [f[0][:34] for f in top][::-1]
    vals  = [f[1] for f in top][::-1]
    fvals = [f[2] for f in top][::-1]
    fig = go.Figure(go.Bar(
        x=vals, y=feats, orientation='h', width=0.6,
        marker_color=['#dc2626' if v > 0 else '#2563eb' for v in vals],
        customdata=fvals,
        hovertemplate='<b>%{y}</b><br>Value: %{customdata:.2f}<br>Impact: %{x:+.3f}<extra></extra>'))
    fig.update_layout(**BASE_LAYOUT, title=dict(text=f"<b>{label}</b>", font=dict(size=14)),
                      height=270, margin=dict(l=10, r=10, t=40, b=30),
                      xaxis=dict(title='Impact on probability', gridcolor='#e2e8f0', zerolinecolor='#64748b'),
                      yaxis=dict(automargin=True))
    return fig

# ============================================================
# REPORT RENDERER
# ============================================================
ACTIONS = {
    'Malaria'      : 'Confirm with RDT / blood smear',
    'Dengue'       : 'Observe, check platelet count',
    'Yellow Fever' : 'Isolate & notify health authority',
    'Typhoid'      : 'Blood culture & empirical antibiotics',
    'Others'       : 'Investigate further',
}
CHECK_ITEMS = {
    'Malaria'      : ['RDT positive',
                      'Blood smear positive',
                      'Fever pattern consistent'],
    'Dengue'       : ['Platelet < 150k confirmed',
                      'Positive tourniquet test',
                      'NS1/IgM/IgG positive'],
    'Yellow Fever' : ['Jaundice present',
                      'Hemorrhagic signs confirmed',
                      'Epidemiological exposure confirmed'],
    'Typhoid'      : ['Blood culture sent',
                      'Relative bradycardia observed',
                      'Rose spots observed'],
    'Others'       : ['Alternative diagnosis considered',
                      'Specialist referral planned'],
}

def render_report(pred, X_arr=None, show_shap=True,
                  true_dx=None, patient_info=None,
                  report_id=""):
    mean_p   = pred['mean']
    lo       = pred['lower']
    hi       = pred['upper']
    std      = pred['std']
    source   = pred['source']
    unc_flag = std > UNC_P75

    def stat(col, label, value, sub="", kind=""):
        col.markdown(f"<div class='stat {kind}'><div class='label'>{label}</div>"
                     f"<div class='value'>{value}</div><div class='sub'>{sub}</div></div>",
                     unsafe_allow_html=True)

    if patient_info:
        st.markdown("<div class='patient-strip'>" + "".join(
            f"{k}: <b>{patient_info.get(v, '—')}</b>" for k, v in
            [("Patient", "id"), ("Age", "age"), ("Gender", "gender"), ("Facility", "faskes")])
            + "</div>", unsafe_allow_html=True)

    flagged = [i for i in np.argsort(mean_p)[::-1] if mean_p[i] >= THRESHOLDS[i]]
    top = int(np.argmax(mean_p))
    k1, k2, k3 = st.columns(3)
    stat(k1, "Highest probability", LABELS[top], f"{mean_p[top]*100:.1f}%",
         "alert" if top in flagged else "")
    stat(k2, "Above threshold", f"{len(flagged)} of {len(LABELS)}",
         ", ".join(LABELS[i] for i in flagged) or "None", "alert" if flagged else "ok")
    stat(k3, "Uncertainty", "High" if unc_flag else "Normal",
         "Second opinion recommended" if unc_flag else f"std {std:.3f} (limit {UNC_P75:.3f})",
         "warn" if unc_flag else "ok")

    if true_dx:
        badges = "".join(f"<span class='true-dx-badge'>{d}</span>" for d in true_dx)
        st.markdown(f"<div class='patient-strip' style='margin-top:10px'>Recorded diagnosis (evaluation only): {badges}</div>",
                    unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Disease probabilities</div>", unsafe_allow_html=True)
    st.plotly_chart(plot_probabilities(mean_p, lo, hi), use_container_width=True,
                    config={'displayModeBar': False}, key=f"prob_{report_id}")
    st.caption("Red bars are above their threshold (black mark). Whiskers show the 95% CI"
               + (", estimated at population level." if source == 'population_estimate'
                  else " from 50 bootstrap runs."))

    if flagged:
        st.markdown("<div class='section-header'>Suggested next steps</div>", unsafe_allow_html=True)
        for i in flagged:
            st.markdown(f"<div class='action-row'><b>{LABELS[i]}</b><span>{ACTIONS[LABELS[i]]}</span></div>",
                        unsafe_allow_html=True)

    if show_shap and X_arr is not None and flagged:
        st.markdown("<div class='section-header'>Why the model says so (SHAP)</div>", unsafe_allow_html=True)
        tabs_shap = st.tabs([LABELS[i] for i in flagged])
        for tab, i in zip(tabs_shap, flagged):
            with tab:
                st.plotly_chart(plot_shap_bar(get_shap_top(X_arr, i), LABELS[i]),
                                use_container_width=True, config={'displayModeBar': False},
                                key=f"shap_{report_id}_{i}")
        st.caption("Red pushes the probability up, blue pushes it down.")

    # ── Clinical confirmation checklist ───────────────────
    st.markdown(
        "<div class='section-header'>"
        "Clinical Confirmation Checklist</div>",
        unsafe_allow_html=True)
    st.caption(
        "Check findings confirmed by clinical examination")

    above_check = [i for i in range(5)
                   if float(mean_p[i]) >= THRESHOLDS[i]]
    if above_check:
        chk_cols = st.columns(min(len(above_check), 3))
        for ci, i in enumerate(above_check[:3]):
            label = LABELS[i]
            with chk_cols[ci]:
                st.markdown(
                    f"<div style='font-size:13px;"
                    f"font-weight:600;color:#0f172a;"
                    f"margin-bottom:6px'>"
                    f"{label} "
                    f"({float(mean_p[i])*100:.1f}%)</div>",
                    unsafe_allow_html=True)
                for item in CHECK_ITEMS.get(label, []):
                    key = (f"chk_{report_id}_"
                           f"{label}_{item[:10]}")
                    st.checkbox(item, key=key)
    else:
        st.caption(
            "No labels above threshold.")

    # ── Disclaimer ────────────────────────────────────────
    st.markdown(
        "<div class='disclaimer'>⚕️ <b>DISCLAIMER:</b> "
        "This output is for clinical decision support only. "
        "It does not constitute medical advice or diagnosis. "
        "All clinical decisions must be confirmed by a "
        "licensed medical professional based on full "
        "clinical assessment and laboratory findings."
        "</div>",
        unsafe_allow_html=True)

# ============================================================
# AI CHAT
# ============================================================
def build_context_message(pred, shap_results,
                          patient_info):
    mean_p = pred['mean']
    std    = pred['std']
    lo     = pred['lower']
    hi     = pred['upper']
    source = pred['source']
    unc    = std > UNC_P75

    prob_lines = []
    for i in np.argsort(mean_p)[::-1]:
        above  = mean_p[i] >= THRESHOLDS[i]
        marker = ("ABOVE THRESHOLD" if above
                  else "below threshold")
        prob_lines.append(
            f"- {LABELS[i]}: {mean_p[i]*100:.1f}% "
            f"[95% CI: {lo[i]*100:.1f}%-{hi[i]*100:.1f}%] "
            f"({marker}, threshold={THRESHOLDS[i]:.2f})"
        )

    shap_lines = []
    for label, top3 in shap_results.items():
        shap_lines.append(f"\n{label}:")
        for feat, sv, fv in top3:
            direction = ("increases" if sv > 0
                         else "decreases")
            shap_lines.append(
                f"  - {feat}: value={fv:.2f}, "
                f"SHAP={sv:+.4f} "
                f"({direction} probability)"
            )

    ci_note = (
        "CI is population-level estimate (new patient)."
        if source == 'population_estimate'
        else "CI is exact individual bootstrap CI (N=50)."
    )

    return (
        f"Here is the full clinical assessment context.\n\n"
        f"PATIENT INFORMATION:\n"
        f"- ID: {patient_info.get('id', 'Unknown')}\n"
        f"- Age: {patient_info.get('age', 'Unknown')}\n"
        f"- Gender: {patient_info.get('gender', 'Unknown')}\n"
        f"- Facility: {patient_info.get('faskes', 'Unknown')}\n\n"
        f"MODEL OUTPUT (sorted by probability):\n"
        f"{chr(10).join(prob_lines)}\n\n"
        f"UNCERTAINTY:\n"
        f"- Mean prediction std: {std:.4f}\n"
        f"- P75 threshold: {UNC_P75:.4f}\n"
        f"- Flag: "
        f"{'HIGH - second opinion recommended' if unc else 'Within normal range'}\n"
        f"- {ci_note}\n\n"
        f"SHAP CONTRIBUTING FACTORS:\n"
        f"{chr(10).join(shap_lines) if shap_lines else 'Not available.'}\n\n"
        f"Please provide:\n"
        f"### Prediction Interpretation\n"
        f"### Recommended Clinical Actions\n"
        f"### Key Contributing Factors (SHAP)\n\n"
        f"After your initial response, I will ask "
        f"follow-up questions."
    )

def render_ai_chat(pred, X_arr, patient_info, chat_key):
    client = get_groq_client()
    if client is None:
        st.warning(
            "AI chat unavailable — "
            "GROQ_API_KEY not found in Streamlit secrets.")
        return

    hist_key    = f"chat_history_{chat_key}"
    context_key = f"chat_context_set_{chat_key}"

    if hist_key not in st.session_state:
        st.session_state[hist_key] = []
    if context_key not in st.session_state:
        st.session_state[context_key] = False

    st.markdown(
        "<div class='section-header'>"
        "🤖 AI Clinical Assistant</div>",
        unsafe_allow_html=True)
    st.caption(
        "Ask follow-up questions · For decision support only")

    col_init, col_reset = st.columns([3, 1])

    with col_init:
        if not st.session_state[context_key]:
            if st.button(
                    "Start AI consultation ↗",
                    type="primary",
                    key=f"start_{chat_key}"):

                mean_p       = pred['mean']
                above_labels = [
                    i for i in range(5)
                    if mean_p[i] >= THRESHOLDS[i]]
                shap_results = {}
                if X_arr is not None and above_labels:
                    with st.spinner("Computing SHAP..."):
                        for i in above_labels[:3]:
                            shap_results[LABELS[i]] = \
                                get_shap_top(X_arr, i, 3)

                context_msg = build_context_message(
                    pred, shap_results, patient_info)

                st.session_state[hist_key] = [
                    {"role": "user",
                     "content": context_msg}
                ]

                with st.spinner(
                        "Generating interpretation..."):
                    try:
                        resp = \
                            client.chat.completions.create(
                                model="openai/gpt-oss-120b",
                                messages=[
                                    {"role"   : "system",
                                     "content": SYSTEM_PROMPT},
                                ] + st.session_state[hist_key],
                                max_tokens=800,
                                temperature=0.3,
                            )
                        assistant_msg = \
                            resp.choices[0].message.content
                        st.session_state[hist_key].append({
                            "role"   : "assistant",
                            "content": assistant_msg,
                        })
                        st.session_state[context_key] = True
                        st.rerun()
                    except Exception as e:
                        st.error(f"API error: {e}")
                        return

    with col_reset:
        if st.session_state[context_key]:
            if st.button("Reset",
                         key=f"reset_{chat_key}"):
                st.session_state[hist_key]    = []
                st.session_state[context_key] = False
                st.rerun()

    if st.session_state[context_key]:
        display_history = st.session_state[hist_key][1:]
        for msg in display_history:
            role   = msg["role"]
            avatar = "⚕️" if role == "assistant" else "👤"
            with st.chat_message(role, avatar=avatar):
                st.markdown(msg["content"])

        user_input = st.chat_input(
            "Ask a follow-up question...",
            key=f"chat_input_{chat_key}")

        if user_input:
            st.session_state[hist_key].append({
                "role"   : "user",
                "content": user_input,
            })
            with st.chat_message("assistant", avatar="⚕️"):
                placeholder   = st.empty()
                full_response = ""
                try:
                    stream = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[
                            {"role"   : "system",
                             "content": SYSTEM_PROMPT},
                        ] + st.session_state[hist_key],
                        max_tokens=600,
                        temperature=0.3,
                        stream=True,
                    )
                    for chunk in stream:
                        delta = \
                            chunk.choices[0].delta.content
                        if delta:
                            full_response += delta
                            placeholder.markdown(
                                full_response + "▌")
                    placeholder.markdown(full_response)
                    st.session_state[hist_key].append({
                        "role"   : "assistant",
                        "content": full_response,
                    })
                except Exception as e:
                    st.error(f"API error: {e}")

        st.caption(
            "⚕️ AI responses for decision support only. "
            "Not medical advice.")

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;padding:12px 0'>"
        "<span style='font-size:36px'>⚕️</span>"
        "<div style='font-size:16px;font-weight:700;"
        "color:#1e293b;margin-top:6px'>VBD CDSS</div>"
        "<div style='font-size:11px;color:#64748b;"
        "margin-top:2px'>Clinical Decision Support</div>"
        "</div>",
        unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**🧠 Model**")
    st.caption("Binary Relevance Random Forest")
    st.caption("CV F1 Macro: **0.6272 ± 0.0376**")
    st.caption("N=300 · Burkina Faso · Seed=456")
    st.markdown("---")
    st.markdown("**🤖 AI Assistant**")
    grok_ok = get_api_key() is not None
    if grok_ok:
        st.success("Groq AI: connected")
    else:
        st.warning("Groq AI: not configured")

# ============================================================
# HEADER
# ============================================================
st.markdown(
    "<div class='main-header'>"
    "<h1>⚕️ Vector-Borne Disease CDSS</h1>"
    "<p>Multi-label Clinical Decision Support · "
    "Malaria, Dengue, Yellow Fever, Typhoid and others · "
    "Burkina Faso · "
    "Research prototype, not a diagnostic tool</p>"
    "</div>",
    unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📋 Manual Input",
    "📁 Upload CSV",
    "🔍 Dataset Lookup",
])

# ── TAB 1: MANUAL INPUT ───────────────────────────────────
with tab1:
    st.markdown(
        "<div class='section-header'>"
        "Patient Information</div>",
        unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input(
            "Age (years)", min_value=0,
            max_value=120, value=25, step=1)
    with c2:
        gender = st.selectbox(
            "Gender", ["Male", "Female"], index=0)
    with c3:
        faskes = st.selectbox(
            "Facility",
            ["CMA de DO", "CMA de DAFRA"], index=0)

    st.markdown(
        "<div class='section-header'>"
        "Clinical Symptoms</div>",
        unsafe_allow_html=True)
    st.caption("Check all symptoms present")

    symptoms = {
        'Fièvre depuis 48 heures(Fever 48 hrs)':
            'Fever ≥ 48h',
        'Fièvre au cours des 7 derniers jours (Fever in the last 7 days)':
            'Fever last 7 days',
        'Haute température.(temperature, Hyperpyrexia)':
            'High temperature',
        'Toux (Cough)': 'Cough',
        'Douleur musculaire ( Muscle pain)': 'Muscle pain',
        'Douleur articulaire (Joint pain)': 'Joint pain',
        'Vomissement (Vomiting)': 'Vomiting',
        'Diarrhée  (Diarrhea)': 'Diarrhea',
        'Douleur abdominale (stomac pain)': 'Abdominal pain',
        'Nausée (Nausea)': 'Nausea',
        'Convulsions généralisées ou focales (Generalised or focal convulsion)':
            'Convulsions',
        'Prostration': 'Prostration',
        'Ictère (Icterus)': 'Jaundice',
        'Saignement/ Manifestations hémorragiques (Bleeding)':
            'Bleeding',
        'Vertige (Dizzy)': 'Dizziness',
        'Détresse respiratoire (Respiratory distress)':
            'Respiratory distress',
        'Pâleur cutanéo muqueuse ou Anémie (Mucosal skin pallor or Anemia)':
            'Pallor / Anemia',
        'Troubles de la conscience (Consciousness trouble)':
            'Consciousness trouble',
    }

    groups = {
        "Fever": ['Fever ≥ 48h', 'Fever last 7 days', 'High temperature'],
        "Respiratory": ['Cough', 'Respiratory distress'],
        "Digestive": ['Nausea', 'Vomiting', 'Diarrhea', 'Abdominal pain'],
        "Joint and muscle": ['Muscle pain', 'Joint pain'],
        "Neurological": ['Convulsions', 'Prostration', 'Consciousness trouble', 'Dizziness'],
        "Blood and skin": ['Jaundice', 'Bleeding', 'Pallor / Anemia'],
    }
    by_label = {lbl: orig for orig, lbl in symptoms.items()}
    sym_vals = {}
    sym_cols = st.columns(3)
    for n, (group, labels) in enumerate(groups.items()):
        with sym_cols[n % 3].container(border=True):
            st.markdown(f"**{group}**")
            for lbl in labels:
                orig = by_label[lbl]
                sym_vals[orig] = st.checkbox(lbl, key=f"sym_{lbl}")

    st.markdown(
        "<div class='section-header'>"
        "Vitals and Lab Values</div>",
        unsafe_allow_html=True)
    lc1, lc2, lc3 = st.columns(3)
    with lc1:
        platelet = st.number_input(
            "Platelet (×10³/µL)",
            min_value=0, max_value=1000,
            value=None, placeholder="Not measured", step=1)
        wbc = st.number_input(
            "WBC (cells/µL)",
            min_value=0, max_value=50000,
            value=None, placeholder="Not measured", step=100)
    with lc2:
        temp_val = st.number_input(
            "Temperature (°C)",
            min_value=35.0, max_value=42.0,
            value=None, placeholder="Not measured", step=0.1)
        pulse = st.number_input(
            "Pulse (bpm)",
            min_value=40, max_value=200,
            value=None, placeholder="Not measured", step=1)
    with lc3:
        weight = st.number_input(
            "Weight (kg)",
            min_value=1, max_value=150,
            value=60, step=1)

    if st.button(
            "⚡ Generate Assessment",
            type="primary",
            use_container_width=True,
            key="btn_manual"):

        row = {col: 0.0 for col in FEATURE_NAMES}

        for orig_col, val in sym_vals.items():
            clean = clean_colname(orig_col)
            if clean in row:
                row[clean] = float(int(val))

        lab_map = {
            'Poids_Weight'                              : float(weight),
            'Âge_Age'                                   : float(age),
            'Genre_Gender'    : 1.0 if gender == 'Male' else 0.0,
            'Centre_de_santé' : 0.0 if faskes == 'CMA de DO' else 1.0,
        }
        for k, v in lab_map.items():
            if k in row:
                row[k] = v

        # A blank lab value is encoded as in the training data:
        # the median value, with its missing-value flag set.
        optional_labs = [
            (platelet, 377.0,
             'Numération_plaquettaire_Platelet_count',
             'Numération_plaquettaire_Platel_flag'),
            (wbc, 5050.0,
             'Nombre_de_globules_blancs_cellulesML_White_blood_cell_count_WBC_count_cellsML',
             'Nombre_de_globules_blancs_cel_flag'),
            (temp_val, 38.0,
             'Température_axillaire_médiane_IQR_C_Axillary_temperature_median_IQR_C',
             'Température_axillaire_médiane_flag'),
            (pulse, 108.0,
             'Fréquence_du_pouls_battementsm_in_SD_Pulse_rate_mean_beatsmin_SD_Shock_ou_Myocarditis',
             'Fréquence_du_pouls_battements_flag'),
        ]
        for value, median, col, flag in optional_labs:
            row[col]  = median if value is None else float(value)
            row[flag] = float(value is None)

        msk_score = float(sum([
            int(sym_vals.get(
                'Douleur articulaire (Joint pain)', False)),
            int(sym_vals.get(
                'Douleur musculaire ( Muscle pain)', False)),
        ]))
        gi_score = float(sum([
            int(sym_vals.get(
                'Vomissement (Vomiting)', False)),
            int(sym_vals.get(
                'Diarrhée  (Diarrhea)', False)),
            int(sym_vals.get(
                'Douleur abdominale (stomac pain)', False)),
            int(sym_vals.get('Nausée (Nausea)', False)),
        ]))
        resp_score = float(sum([
            int(sym_vals.get('Toux (Cough)', False)),
            int(sym_vals.get(
                'Détresse respiratoire (Respiratory distress)',
                False)),
        ]))
        neuro_score = float(sum([
            int(sym_vals.get(
                'Convulsions généralisées ou focales (Generalised or focal convulsion)',
                False)),
            int(sym_vals.get('Prostration', False)),
            int(sym_vals.get(
                'Troubles de la conscience (Consciousness trouble)',
                False)),
        ]))
        fever_score = float(sum([
            int(sym_vals.get(
                'Haute température.(temperature, Hyperpyrexia)',
                False)),
            int(sym_vals.get(
                'Fièvre depuis 48 heures(Fever 48 hrs)',
                False)),
            int(sym_vals.get(
                'Fièvre au cours des 7 derniers jours (Fever in the last 7 days)',
                False)),
        ]))

        row['FE_msk_score']        = msk_score
        row['FE_gi_score']         = gi_score
        row['FE_resp_score']       = resp_score
        row['FE_neuro_score']      = neuro_score
        row['FE_fever_score']      = fever_score
        row['FE_has_msk']          = float(msk_score   >= 2)
        row['FE_has_gi']           = float(gi_score    >= 2)
        row['FE_has_resp']         = float(resp_score  >= 2)
        row['FE_has_neuro']        = float(neuro_score >= 2)
        row['FE_dengue_pattern']   = msk_score * gi_score
        row['FE_typhoid_pattern']  = gi_score * (4 - msk_score)
        row['FE_others_pattern']   = resp_score * 2 - msk_score
        row['FE_is_child']         = float(age < 18)
        row['FE_is_young_adult']   = float(18 <= age < 35)
        row['FE_is_elderly']       = float(age >= 60)
        row['FE_persistent_fever'] = float(
            sym_vals.get(
                'Fièvre depuis 48 heures(Fever 48 hrs)',
                False) and
            sym_vals.get(
                'Fièvre au cours des 7 derniers jours (Fever in the last 7 days)',
                False))

        X_manual = np.array(
            [[row.get(f, 0.0) for f in FEATURE_NAMES]],
            dtype=np.float32)

        st.session_state['X_manual_tab1'] = X_manual
        st.session_state['pred_tab1']     = \
            predict_new_patient(X_manual)
        st.session_state['pinfo_tab1']    = {
            'id'    : 'Manual Input',
            'age'   : f"{age} years",
            'gender': gender,
            'faskes': faskes,
        }
        st.session_state['chat_history_tab1']     = []
        st.session_state['chat_context_set_tab1'] = False

    if 'pred_tab1' in st.session_state:
        st.markdown("---")
        render_report(
            st.session_state['pred_tab1'],
            X_arr=st.session_state['X_manual_tab1'],
            show_shap=True,
            patient_info=st.session_state['pinfo_tab1'],
            report_id="tab1")
        st.markdown("---")
        render_ai_chat(
            st.session_state['pred_tab1'],
            st.session_state['X_manual_tab1'],
            st.session_state['pinfo_tab1'],
            chat_key="tab1")

# ── TAB 2: UPLOAD CSV ─────────────────────────────────────
with tab2:
    st.markdown(
        "<div class='section-header'>"
        "Upload Patient CSV</div>",
        unsafe_allow_html=True)
    st.caption(
        "Upload a CSV with French column names matching "
        "the original dataset. Missing columns filled with 0.")

    uploaded = st.file_uploader(
        "Choose CSV file", type=['csv'])

    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            st.success(
                f"✓ Loaded **{len(df_up)} patients**, "
                f"{len(df_up.columns)} columns")

            with st.expander(
                    "Preview data", expanded=False):
                st.dataframe(df_up.head(5),
                             use_container_width=True)

            if st.button(
                    "⚡ Run Batch Assessment",
                    type="primary",
                    use_container_width=True,
                    key="btn_csv"):

                with st.spinner("Processing..."):
                    X_batch  = preprocess_df(df_up).values
                    probas_b = np.column_stack([
                        m.predict_proba(X_batch)[:, 1]
                        for m in models
                    ])
                    probas_b = apply_yf_rules(
                        X_batch, probas_b, FEATURE_NAMES)

                st.session_state['X_batch_tab2']  = X_batch
                st.session_state['probas_b_tab2'] = probas_b
                st.session_state['df_up_tab2']    = df_up

            if 'X_batch_tab2' in st.session_state:
                X_batch  = st.session_state['X_batch_tab2']
                probas_b = st.session_state['probas_b_tab2']
                df_up    = st.session_state['df_up_tab2']

                results = pd.DataFrame(
                    (probas_b >= THRESHOLDS).astype(int),
                    columns=LABELS)
                results.insert(0, 'Patient',
                               range(len(df_up)))
                results['n_diseases'] = \
                    results[LABELS].sum(axis=1)
                results['top_label'] = [
                    LABELS[np.argmax(probas_b[i])]
                    for i in range(len(probas_b))]
                results['top_prob'] = \
                    probas_b.max(axis=1).round(3)

                st.markdown(
                    "<div class='section-header'>"
                    "Batch Summary</div>",
                    unsafe_allow_html=True)

                mc = st.columns(5)
                metrics_data = [
                    ("Total", len(df_up), None),
                    ("Co-infections",
                     (results['n_diseases'] >= 2).sum(),
                     f"{(results['n_diseases']>=2).mean()*100:.1f}%"),
                    ("Malaria",
                     results['Malaria'].sum(), None),
                    ("Dengue",
                     results['Dengue'].sum(), None),
                    ("Yellow Fever",
                     results['Yellow Fever'].sum(), None),
                ]
                for col, (lbl, val, delta) in zip(
                        mc, metrics_data):
                    with col:
                        st.metric(lbl, val, delta)

                col_chart, col_table = st.columns([1, 1])
                with col_chart:
                    st.markdown("<div class='section-header'>Patients above threshold</div>",
                                unsafe_allow_html=True)
                    counts = results[LABELS].sum().sort_values()
                    fig_count = go.Figure(go.Bar(
                        x=counts.values, y=counts.index, orientation='h', marker_color='#127c8a',
                        text=counts.values, textposition='outside', cliponaxis=False,
                        hovertemplate='<b>%{y}</b><br>%{x} patients<extra></extra>'))
                    fig_count.update_layout(**BASE_LAYOUT, height=320, margin=dict(l=10, r=30, t=10, b=10),
                                            xaxis=dict(gridcolor='#e2e8f0'), yaxis=dict(automargin=True))
                    st.plotly_chart(fig_count, use_container_width=True, config={'displayModeBar': False})
                with col_table:
                    st.markdown("<div class='section-header'>Results table</div>",
                                unsafe_allow_html=True)
                    st.dataframe(results, use_container_width=True, height=320, hide_index=True)

                st.markdown(
                    "<div class='section-header'>"
                    "Per-Patient Detail</div>",
                    unsafe_allow_html=True)
                pat_sel = st.selectbox(
                    "Select patient",
                    range(len(df_up)),
                    format_func=lambda x: f"Patient #{x}",
                    key="pat_sel_tab2")

                pred_sel = predict_new_patient(
                    X_batch[pat_sel:pat_sel+1])

                render_report(
                    pred_sel,
                    X_arr=X_batch[pat_sel:pat_sel+1],
                    show_shap=True,
                    patient_info={
                        'id'    : f'#{pat_sel} (CSV)',
                        'age'   : 'From CSV',
                        'gender': 'From CSV',
                        'faskes': 'From CSV',
                    },
                    report_id=f"tab2_{pat_sel}")

                st.markdown("---")
                render_ai_chat(
                    pred_sel,
                    X_batch[pat_sel:pat_sel+1],
                    {'id'    : f'#{pat_sel}',
                     'age'   : 'From CSV',
                     'gender': 'From CSV',
                     'faskes': 'From CSV'},
                    chat_key=f"tab2_{pat_sel}")

                st.download_button(
                    "⬇️ Download Results CSV",
                    data=results.to_csv(index=False),
                    file_name="vbd_cdss_results.csv",
                    mime="text/csv",
                    use_container_width=True)

        except Exception as e:
            st.error(f"Error: {e}")
            st.caption(
                "Ensure CSV format matches the original "
                "dataset (French column names).")

# ── TAB 3: DATASET LOOKUP ─────────────────────────────────
with tab3:
    st.markdown(
        "<div class='section-header'>"
        "Dataset Patient Lookup</div>",
        unsafe_allow_html=True)
    st.caption(
        "Look up a patient from the original 300-patient "
        "dataset. Uses exact bootstrap CI from notebook "
        "(N=50 iterations). Includes real SHAP explanations.")

    pat_idx = st.number_input(
        "Patient index (0–299)",
        min_value=0, max_value=299,
        value=16, step=1)

    if st.button(
            "🔍 Lookup Patient",
            type="primary",
            use_container_width=True,
            key="btn_lookup"):

        idx       = int(pat_idx)
        pred      = predict_dataset_patient(idx)
        pinfo_raw = PATIENT_INFO[idx]
        age_str   = (f"{pinfo_raw['age']:.0f} years"
                     if pinfo_raw['age'] >= 0
                     else "Unknown")
        pinfo     = {
            'id'    : f"#{idx} (Dataset)",
            'age'   : age_str,
            'gender': GENDER_MAP.get(
                pinfo_raw['gender'], 'Unknown'),
            'faskes': FASKES_MAP.get(
                pinfo_raw['faskes'], 'Unknown'),
        }

        st.session_state['pred_tab3']    = pred
        st.session_state['patidx_tab3']  = idx
        st.session_state['pinfo_tab3']   = pinfo
        st.session_state['true_dx_tab3'] = \
            pinfo_raw['true_dx']
        st.session_state['chat_history_tab3']     = []
        st.session_state['chat_context_set_tab3'] = False

    if 'pred_tab3' in st.session_state:
        idx_shown = st.session_state['patidx_tab3']
        X_patient = X_DATASET[idx_shown:idx_shown+1]

        render_report(
            st.session_state['pred_tab3'],
            X_arr=X_patient,
            show_shap=True,
            true_dx=st.session_state['true_dx_tab3'],
            patient_info=st.session_state['pinfo_tab3'],
            report_id=f"tab3_{idx_shown}")

        st.markdown("---")
        render_ai_chat(
            st.session_state['pred_tab3'],
            X_patient,
            st.session_state['pinfo_tab3'],
            chat_key="tab3")
