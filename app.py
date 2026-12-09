# =============================================================================
# APLIKASI STREAMLIT - KLASIFIKASI STADIUM CKD DENGAN ADABOOST
# Jalankan:  streamlit run app.py
# Alur halaman mengikuti kode analisis: Dataset -> Atribut & Sebaran -> Korelasi
#            -> Agregasi -> Preprocessing -> Model AdaBoost -> Prediksi
# =============================================================================
import io
import math
import os
import random
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from cycler import cycler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, matthews_corrcoef, multilabel_confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import MinMaxScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Stadium CKD · AdaBoost", page_icon="🩺", layout="wide")

APP_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DEFAULT_FILE = os.path.join(APP_DIR, "updated_ckd_dataset_with_stages.csv")
ORDINAL_MAPS = {
    "physical_activity": {"rarely": 0, "weekly": 1, "daily": 2},
    "alcohol": {"never": 0, "occasionally": 1, "daily": 2},
    "stress_level": {"low": 0, "moderate": 1, "high": 2},
}
STAGE_DESC = {
    0: "Tanpa CKD (GFR normal)",
    1: "Stadium 1 – GFR ≥ 90 mL/min",
    2: "Stadium 2 – GFR 60–89 mL/min (penurunan ringan)",
    3: "Stadium 3 – GFR 30–59 mL/min (penurunan sedang)",
    4: "Stadium 4 – GFR 15–29 mL/min (penurunan berat)",
    5: "Stadium 5 – GFR < 15 mL/min (gagal ginjal)",
}


# ----------------------------------------------------------------- tampilan
INK, MUTED, RULE, PAPER, PRIMARY = "#1B2B34", "#5E727D", "#D5DFE4", "#F6F8F9", "#1D5C7A"
STAGE_COLORS = {0: "#8DA2AD", 1: "#3F9B6B", 2: "#9BB84A", 3: "#E2A62E", 4: "#D8692B", 5: "#A93545"}
STAGE_TEXT = {0: "#FFFFFF", 1: "#FFFFFF", 2: "#1B2B34", 3: "#1B2B34", 4: "#FFFFFF", 5: "#FFFFFF"}
STAGE_RANGE = {0: "Tanpa CKD", 1: "GFR ≥ 90", 2: "GFR 60–89", 3: "GFR 30–59", 4: "GFR 15–29", 5: "GFR < 15"}
SEQ3 = ["#1D5C7A", "#6FA0B8", "#B9D0DC"]
SEQ5 = ["#12384B", "#1D5C7A", "#4D86A0", "#86AEC2", "#BDD3DE"]
CMAP_SEQ = LinearSegmentedColormap.from_list("lab", ["#FFFFFF", "#B9D0DC", PRIMARY])
CMAP_DIV = sns.diverging_palette(225, 20, s=75, l=48, as_cmap=True)

NAV_COLORS = ["#6FB7D6", "#5CBF8A", "#C4DB6A", "#F0BF4F", "#EE8A4B", "#E0697A", "#B79CE0"]
TILE_COLORS = ["#1D5C7A", "#3F9B6B", "#9BB84A", "#E2A62E", "#D8692B", "#A93545"]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;600;700&family=Public+Sans:wght@400;500;600&display=swap');
:root{--ink:#1B2B34;--muted:#5E727D;--rule:#D5DFE4;--paper:#F6F8F9;--primary:#1D5C7A;--deep:#10293A;}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], button, input, textarea, select
 {font-family:'Public Sans','Segoe UI',system-ui,-apple-system,sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .hero-title, .brand b, [data-testid="stMetricValue"], .step b, .step .num, .res .big
 {font-family:'Bricolage Grotesque','Public Sans','Segoe UI',system-ui,sans-serif !important;letter-spacing:-0.015em;}
.stApp h3, .stApp h4{color:var(--ink);}
.block-container{max-width:1180px;padding-top:1.6rem;padding-bottom:4rem;}
header[data-testid="stHeader"]{background:transparent;}
footer{visibility:hidden;}
.stApp h3{font-size:1.3rem;font-weight:600;margin-top:1.8rem;}
.stApp h4{font-size:1.05rem;font-weight:600;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:#EDF2F4;border-right:1px solid var(--rule);}
.brand{margin:.1rem 0 1.1rem;}
.brand .mini{display:flex;gap:2px;margin-bottom:.6rem;}
.brand .mini i{height:5px;flex:1;border-radius:2px;display:block;}
.brand b{display:block;font-size:1.3rem;font-weight:700;line-height:1.15;color:var(--ink);}
.brand small{color:var(--muted);font-size:.82rem;}
.st-key-page [role="radiogroup"]{gap:3px;counter-reset:nav;}
.st-key-page label[data-testid="stRadioOption"]{display:flex;align-items:center;padding:.42rem .7rem .42rem .55rem;border-left:3px solid transparent;border-radius:0 8px 8px 0;cursor:pointer;width:100%;counter-increment:nav;transition:background .15s;}
.st-key-page label[data-testid="stRadioOption"]::before{content:counter(nav,decimal-leading-zero);display:inline-grid;place-items:center;flex:0 0 1.75rem;height:1.75rem;border-radius:50%;background:var(--nc,#CBD7DD);color:#12212A;font-size:.7rem;font-weight:700;margin-right:.65rem;opacity:.7;font-variant-numeric:tabular-nums;}
.st-key-page label[data-testid="stRadioOption"]:hover{background:#E0E9ED;}
.st-key-page label[data-testid="stRadioOption"] > div > div:first-child{display:none;}
.st-key-page label[data-testid="stRadioOption"]:has(input:checked){background:#FFFFFF;border-left-color:var(--nc);box-shadow:0 1px 2px rgba(16,41,58,.08);}
.st-key-page label[data-testid="stRadioOption"]:has(input:checked)::before{opacity:1;}
.st-key-page label[data-testid="stRadioOption"]:has(input:checked) p{font-weight:600;color:var(--ink);}
.side-title{font-family:'Bricolage Grotesque','Public Sans',sans-serif;font-weight:600;font-size:.95rem;color:var(--ink);margin:1.1rem 0 .3rem;}

/* ---------- banner halaman ---------- */
.banner{position:relative;background:var(--deep);color:#fff;border-radius:12px;padding:1.5rem 1.7rem 1.8rem;margin:0 0 1.5rem;overflow:hidden;display:flex;gap:1.5rem;align-items:center;justify-content:space-between;}
.banner::after{content:"";position:absolute;left:0;right:0;bottom:0;height:6px;background:linear-gradient(90deg,#8DA2AD 0 16.66%,#3F9B6B 0 33.33%,#9BB84A 0 50%,#E2A62E 0 66.66%,#D8692B 0 83.33%,#A93545 0);}
.b-main{display:flex;gap:1.2rem;align-items:flex-start;}
.b-step{font-family:'Bricolage Grotesque','Public Sans',sans-serif;font-weight:700;font-size:3rem;line-height:.95;color:var(--ac);font-variant-numeric:tabular-nums;}
.banner h2{color:#FFFFFF !important;font-size:2rem;margin:0 0 .35rem;padding:0;font-weight:700;line-height:1.12;}
.banner p{color:#B8CBD6;margin:0;max-width:62ch;line-height:1.55;}
.b-icon{flex:0 0 auto;color:var(--ac);}
.b-icon svg{width:84px;height:84px;display:block;}
@media (max-width:760px){.b-icon{display:none;}.b-step{font-size:2.2rem;}.banner h2{font-size:1.6rem;}}

/* hero halaman dataset */
.banner.hero{display:block;padding:2.1rem 2.1rem 2rem;}
.banner.hero::after{display:none;}
.hero-title{font-size:2.8rem;line-height:1.06;font-weight:700;margin:0 0 .75rem;color:#fff !important;}
.banner.hero p{max-width:60ch;font-size:1.06rem;}
.hero-top{display:flex;justify-content:space-between;align-items:flex-start;gap:1.5rem;}
.hero-top .b-icon svg{width:150px;height:auto;}
.hero-kid{animation:floaty 7s ease-in-out infinite;filter:drop-shadow(0 8px 14px rgba(0,0,0,.35));}
@keyframes floaty{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}

/* pita stadium */
.ribbon{display:flex;gap:3px;margin:1.4rem 0 .5rem;}
.seg{flex:var(--w) 1 0;min-width:88px;padding:.75rem .85rem .8rem;background:var(--bg);color:var(--fg);border-radius:4px;transform-origin:left;animation:grow .7s cubic-bezier(.2,.7,.2,1) both;}
.seg b{display:block;font-family:'Bricolage Grotesque','Public Sans',sans-serif;font-size:1.02rem;font-weight:600;}
.seg span{display:block;font-size:.8rem;opacity:.95;min-height:1.1em;}
.seg i{display:block;font-style:normal;font-size:.84rem;margin-top:.4rem;font-variant-numeric:tabular-nums;opacity:.92;font-weight:500;}
.ribbon.pred .seg{opacity:.5;}
.ribbon.pred .seg.on{opacity:1;outline:3px solid var(--ink);outline-offset:2px;}
.cap{color:var(--muted);font-size:.86rem;margin:0 0 .3rem;max-width:none;}
.banner .cap{color:#9FB6C3;}
@keyframes grow{from{transform:scaleX(.25)}to{transform:none}}
@media (max-width:760px){.ribbon{flex-wrap:wrap;}.seg{min-width:46%;}.hero-title{font-size:2.1rem;}}

/* langkah bernomor */
.step{display:flex;align-items:center;gap:.95rem;margin:1.7rem 0 .55rem;}
.step .num{flex:0 0 2.4rem;height:2.4rem;border-radius:50%;background:var(--c);color:var(--f,#12212A);display:grid;place-items:center;font-weight:700;font-size:1.05rem;}
.step b{font-size:1.18rem;display:block;color:var(--ink);line-height:1.2;}
.step p{margin:.1rem 0 0;color:var(--muted);font-size:.9rem;}
.step .tag{margin-left:auto;background:#fff;border:1px solid var(--rule);border-radius:999px;padding:.28rem .85rem;font-size:.82rem;font-weight:600;white-space:nowrap;font-variant-numeric:tabular-nums;color:var(--ink);}

/* hasil prediksi */
.res{display:grid;grid-template-columns:1fr minmax(240px,360px);gap:2rem;align-items:center;background:#fff;border:1px solid var(--rule);border-top:5px solid var(--sc);border-radius:12px;padding:1.4rem 1.6rem;margin:1.2rem 0 .8rem;}
.res .chip{display:inline-block;background:var(--sc);color:var(--sf);font-weight:600;padding:.28rem .75rem;border-radius:4px;font-size:.9rem;}
.res .big{font-size:2.8rem;font-weight:700;line-height:1.05;margin:.7rem 0 .35rem;color:var(--ink);display:flex;align-items:center;gap:.9rem;}
.res .big .kk svg{width:68px;height:68px;display:block;}
.res .desc{color:var(--muted);margin:.15rem 0 0;}
.res svg{width:100%;height:auto;display:block;}
.res.empty{border-top-color:#C3D0D7;}
@media (max-width:760px){.res{grid-template-columns:1fr;}}

/* komponen */
[data-testid="stMetric"]{background:#fff;border:1px solid var(--rule);border-top:4px solid var(--mc,var(--primary));border-radius:8px;padding:.8rem 1rem .85rem;}
[data-testid="stMetricLabel"] p{color:var(--muted);font-size:.86rem;}
[data-testid="stMetricValue"]{font-size:1.9rem;font-weight:600;font-variant-numeric:tabular-nums;color:var(--ink);}
.stApp [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"]{--mc:#1D5C7A;}
.stApp [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"]{--mc:#3F9B6B;}
.stApp [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"]{--mc:#9BB84A;}
.stApp [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"]{--mc:#E2A62E;}
.stApp [data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"]{--mc:#D8692B;}
.stApp [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"]{--mc:#A93545;}
[data-baseweb="tab-list"]{gap:.35rem;border-bottom:1px solid var(--rule);}
button[data-baseweb="tab"]{padding:.55rem 1rem;border-radius:8px 8px 0 0;font-weight:600;}
button[data-baseweb="tab"][aria-selected="true"]{background:#fff;}
[data-baseweb="tab-highlight"]{height:3px !important;}
[data-testid="stExpander"]{border:1px solid var(--rule);border-radius:10px;background:#FFFFFF;}
[data-testid="stAlert"]{border-radius:8px;}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button{border-radius:8px;font-weight:600;transition:transform .12s, box-shadow .12s;}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover{transform:translateY(-1px);box-shadow:0 4px 10px rgba(16,41,58,.15);}
[data-testid="stForm"]{border:1px solid var(--rule);border-radius:12px;background:#FFFFFF;padding:1.3rem 1.4rem;}
[data-testid="stDataFrame"]{border:1px solid var(--rule);border-radius:8px;overflow:hidden;}
[data-testid="stImage"] img{background:#FFFFFF;border:1px solid var(--rule);border-radius:12px;padding:10px;}
[data-testid="stVerticalBlockBorderWrapper"]{background:#FFFFFF;border-radius:12px;}

/* latar animasi: data analytics */
.block-container{position:relative;z-index:1;}
.stElementContainer:has(.fx), [data-testid="stElementContainer"]:has(.fx){position:absolute;width:0;height:0;}
.fx{position:fixed;inset:-40px;overflow:hidden;pointer-events:none;z-index:-1;filter:blur(var(--fx-blur,4px));opacity:var(--fx-op,.9);}
.fx .grid{position:absolute;inset:-60px;background-image:linear-gradient(rgba(29,92,122,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(29,92,122,.07) 1px,transparent 1px);background-size:56px 56px;animation:gridmove 34s linear infinite;-webkit-mask-image:radial-gradient(ellipse at 55% 35%,#000 25%,transparent 78%);mask-image:radial-gradient(ellipse at 55% 35%,#000 25%,transparent 78%);}
@keyframes gridmove{to{transform:translate3d(56px,56px,0)}}
.fx .blob{position:absolute;border-radius:50%;filter:blur(80px);opacity:.14;animation:drift 40s ease-in-out infinite alternate;}
.fx .b1{width:460px;height:460px;left:12%;top:8%;background:#6FB7D6;}
.fx .b2{width:520px;height:520px;right:-120px;bottom:-140px;background:#E2A62E;animation-duration:50s;animation-delay:-14s;}
@keyframes drift{from{transform:translate3d(0,0,0)}to{transform:translate3d(90px,-60px,0)}}
.fx .w{position:absolute;left:var(--x);top:var(--y);width:var(--wd);padding:8px 10px 6px;border-radius:12px;background:rgba(255,255,255,.62);border:1px solid rgba(29,92,122,.16);box-shadow:0 10px 26px rgba(16,41,58,.07);opacity:.8;transform:rotate(var(--r));will-change:transform;animation:bob var(--t) ease-in-out var(--d) infinite alternate;}
.fx .w svg{display:block;width:100%;height:auto;}
.fx .wt{display:flex;align-items:center;gap:6px;font-size:.62rem;font-weight:600;color:#5E727D;margin-bottom:2px;}
.fx .wt i{width:7px;height:7px;border-radius:50%;display:block;}
@keyframes bob{from{transform:translate3d(0,0,0) rotate(var(--r))}to{transform:translate3d(18px,-22px,0) rotate(calc(var(--r) * -1))}}
.fx .ax{stroke:#8DA2AD;stroke-width:1.2;fill:none;}
.fx .bar, .fx .vb{transform-box:fill-box;transform-origin:bottom;animation:barpulse 3.2s ease-in-out infinite alternate;animation-delay:calc(var(--i) * .22s);}
@keyframes barpulse{from{transform:scaleY(.3)}to{transform:scaleY(1)}}
.fx .draw, .banner .ln{fill:none;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:var(--L);stroke-dashoffset:var(--L);animation:draw 6s ease-in-out infinite alternate;}
@keyframes draw{to{stroke-dashoffset:0}}
.fx .dot, .fx .node{animation:twinkle 2.6s ease-in-out infinite alternate;animation-delay:calc(var(--i) * .3s);}
@keyframes twinkle{from{opacity:.25}to{opacity:1}}
.fx .spin{transform-box:view-box;transform-origin:45px 45px;animation:spinr 30s linear infinite;}
@keyframes spinr{to{transform:rotate(360deg)}}
.fx .cell{animation:twinkle 3s ease-in-out infinite alternate;animation-delay:calc(var(--i) * .35s);}
.fx .sk{animation:shimmer 2.4s ease-in-out infinite alternate;animation-delay:calc(var(--i) * .3s);}
@keyframes shimmer{from{opacity:.18}to{opacity:.7}}
.fx .flow{stroke-width:1.6;fill:none;stroke-dasharray:3 4;opacity:.7;animation:flowd 3s linear infinite;}
@keyframes flowd{to{stroke-dashoffset:-28}}
.fx .k{position:absolute;left:var(--x);bottom:-50px;font-size:.74rem;font-weight:600;color:#5E727D;padding:.15rem .6rem;border:1px solid var(--c);border-radius:999px;background:rgba(255,255,255,.7);opacity:0;white-space:nowrap;font-variant-numeric:tabular-nums;animation:rise var(--t) linear var(--d) infinite;}
@keyframes rise{0%{transform:translate3d(0,0,0);opacity:0}8%{opacity:.7}50%{transform:translate3d(26px,-56vh,0)}92%{opacity:.55}100%{transform:translate3d(-20px,-118vh,0);opacity:0}}
.fx .ds{position:absolute;left:var(--x);top:0;font-size:.7rem;line-height:1.7;color:#1D5C7A;opacity:.14;font-variant-numeric:tabular-nums;animation:fall var(--t) linear var(--d) infinite;-webkit-mask-image:linear-gradient(transparent,#000 20%,#000 70%,transparent);mask-image:linear-gradient(transparent,#000 20%,#000 70%,transparent);}
@keyframes fall{from{transform:translate3d(0,-60%,0)}to{transform:translate3d(0,60vh,0)}}

/* grafik di dalam banner */
.banner .viz{position:absolute;right:0;bottom:6px;width:64%;height:80%;pointer-events:none;opacity:.55;}
.banner .viz .area{fill:var(--ac);opacity:.14;}
.banner .viz .ln{stroke:var(--ac);vector-effect:non-scaling-stroke;}
.banner .viz .vb{fill:var(--ac);opacity:.28;}
.banner .b-main, .banner .b-icon, .banner .hero-top, .banner .ribbon, .banner .cap{position:relative;z-index:1;}
.banner.hero .viz{width:58%;height:62%;top:0;bottom:auto;}
.banner{animation:fadeup .55s cubic-bezier(.2,.7,.2,1) both;}

/* pita berpendar */
.ribbon{position:relative;overflow:hidden;}
.ribbon::after{content:"";position:absolute;top:0;bottom:0;width:90px;left:-120px;background:linear-gradient(90deg,transparent,rgba(255,255,255,.38),transparent);animation:scan 6s ease-in-out infinite;pointer-events:none;}
@keyframes scan{0%{left:-120px}55%,100%{left:105%}}

/* ticker data */
.ticker{overflow:hidden;border:1px solid var(--rule);border-radius:999px;background:#fff;margin:.3rem 0 1.3rem;-webkit-mask-image:linear-gradient(90deg,transparent,#000 5%,#000 95%,transparent);mask-image:linear-gradient(90deg,transparent,#000 5%,#000 95%,transparent);}
.ticker .track{display:flex;gap:2.4rem;width:max-content;padding:.62rem 1.2rem;animation:marquee 55s linear infinite;}
.ticker:hover .track{animation-play-state:paused;}
.ticker span{display:flex;align-items:center;gap:.5rem;white-space:nowrap;font-size:.88rem;color:var(--ink);font-variant-numeric:tabular-nums;}
.ticker i{width:9px;height:9px;border-radius:50%;background:var(--c);display:block;}
@keyframes marquee{to{transform:translateX(-50%)}}

/* batang animasi di logo sidebar */
.brand .mini{align-items:flex-end;height:18px;}
.brand .mini i{animation:eq 2.2s ease-in-out infinite alternate;animation-delay:calc(var(--i) * .22s);}
@keyframes eq{from{height:4px}to{height:17px}}

@media (prefers-reduced-motion:reduce){.fx *, .banner .viz *, .ticker .track, .brand .mini i, .ribbon::after, .banner, .kcard, .hero-kid, .seg{animation:none !important;}.fx .k{opacity:.4;bottom:20%;}.fx .ds{display:none;}}

/* kartu fakta CKD */
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.9rem;margin:.6rem 0 1.1rem;}
.fact{background:#fff;border:1px solid var(--rule);border-radius:12px;padding:1rem 1.1rem 1.1rem;transition:transform .18s, box-shadow .18s;}
.fact:hover{transform:translateY(-3px);box-shadow:0 10px 20px rgba(16,41,58,.10);}
.fact .ic{width:44px;height:44px;border-radius:12px;display:grid;place-items:center;background:var(--fc);color:#12212A;margin-bottom:.75rem;}
.fact .ic svg{width:24px;height:24px;}
.fact b{display:block;font-family:'Bricolage Grotesque','Public Sans',sans-serif;font-size:1.08rem;margin-bottom:.3rem;color:var(--ink);}
.fact p{margin:0;color:var(--muted);font-size:.9rem;line-height:1.5;}

/* kartu fungsi ginjal per stadium */
.kidneys{display:grid;grid-template-columns:repeat(6,1fr);gap:.8rem;margin:.4rem 0 .4rem;}
.kcard{background:#fff;border:1px solid var(--rule);border-top:5px solid var(--sc);border-radius:12px;padding:.9rem .5rem 1rem;text-align:center;animation:fadeup .6s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--i) * 90ms);}
.kcard svg{width:72px;height:72px;display:block;margin:0 auto .35rem;}
.kcard b{display:block;font-family:'Bricolage Grotesque','Public Sans',sans-serif;font-size:1.05rem;color:var(--ink);}
.kcard span{display:block;font-size:.8rem;color:var(--muted);}
.kcard .fn{font-size:.8rem;font-weight:600;color:var(--ink);margin-top:.4rem;}
@keyframes fadeup{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@media (max-width:900px){.kidneys{grid-template-columns:repeat(3,1fr);}}

/* kamus atribut */
.gloss{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:.7rem;}
.gi{background:#fff;border:1px solid var(--rule);border-left:5px solid var(--gc);border-radius:8px;padding:.7rem .9rem .8rem;}
.gi b{font-size:.95rem;color:var(--ink);}
.gi em{font-style:normal;font-size:.7rem;font-weight:600;background:var(--gc);color:#12212A;border-radius:999px;padding:.12rem .55rem;margin-left:.5rem;vertical-align:middle;}
.gi p{margin:.35rem 0 0;font-size:.86rem;color:var(--muted);line-height:1.45;}
"""

CSS += ".st-key-page [role=radiogroup] > div:nth-child(1) label{--nc:#6FB7D6;}\n"
CSS += ".st-key-page [role=radiogroup] > div:nth-child(2) label{--nc:#5CBF8A;}\n"
CSS += ".st-key-page [role=radiogroup] > div:nth-child(3) label{--nc:#C4DB6A;}\n"
CSS += ".st-key-page [role=radiogroup] > div:nth-child(4) label{--nc:#F0BF4F;}\n"
CSS += ".st-key-page [role=radiogroup] > div:nth-child(5) label{--nc:#EE8A4B;}\n"
CSS += ".st-key-page [role=radiogroup] > div:nth-child(6) label{--nc:#E0697A;}\n"
CSS += ".st-key-page [role=radiogroup] > div:nth-child(7) label{--nc:#B79CE0;}\n"


def inject_css():
    st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)


def style_charts():
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": RULE, "grid.color": "#E1E8EC", "text.color": INK,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 9.5,
        "legend.frameon": False, "figure.dpi": 110,
        "font.sans-serif": ["Public Sans", "Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "axes.prop_cycle": cycler("color", [PRIMARY, "#D8692B", "#3F9B6B", "#E2A62E", "#6D597A", "#8DA2AD"])})


style_charts()


def class_colors(classes, target):
    if target == "ckd_stage" and all(c in STAGE_COLORS for c in classes):
        return [STAGE_COLORS[c] for c in classes]
    return list(sns.color_palette("crest", len(classes)).as_hex())


def fmt_int(n):
    return f"{int(n):,}".replace(",", ".")


def ribbon_html(classes, target, counts=None, probs=None, top=None, vals=None):
    cols = class_colors(classes, target)
    stage = target == "ckd_stage"
    out = ""
    for i, c in enumerate(classes):
        fg = STAGE_TEXT.get(c, "#FFFFFF") if stage else "#FFFFFF"
        sub = STAGE_RANGE.get(c, "") if stage else ""
        w = counts[i] if counts is not None else 1
        extra = ""
        if counts is not None:
            extra = f"<i>{fmt_int(counts[i])} pasien</i>"
        if probs is not None:
            extra = f"<i>{probs[i] * 100:.1f}%</i>"
        if vals is not None:
            extra = f"<i>{vals[i] * 100:.0f}%</i>"
        on = " on" if top is not None and i == top else ""
        out += (f'<div class="seg{on}" style="--w:{w};--bg:{cols[i]};--fg:{fg}">'
                f'<b>{label_of(target, c)}</b><span>{sub}</span>{extra}</div>')
    return f'<div class="ribbon{" pred" if probs is not None else ""}">{out}</div>'


def _icon(paths):
    return ('<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" '
            'stroke-linejoin="round">' + paths + "</svg>")


ICONS = [
    _icon('<ellipse cx="24" cy="12" rx="14" ry="5"/><path d="M10 12v12c0 2.8 6.3 5 14 5s14-2.2 14-5V12"/><path d="M10 24v12c0 2.8 6.3 5 14 5s14-2.2 14-5V24"/>'),
    _icon('<path d="M8 40V8"/><path d="M8 40h34"/><rect x="14" y="24" width="6" height="12" rx="1"/><rect x="24" y="14" width="6" height="22" rx="1"/><rect x="34" y="20" width="6" height="16" rx="1"/>'),
    _icon('<circle cx="12" cy="34" r="2.5"/><circle cx="20" cy="26" r="2.5"/><circle cx="28" cy="28" r="2.5"/><circle cx="36" cy="14" r="2.5"/><path d="M8 40L40 10" stroke-dasharray="3 4"/>'),
    _icon('<path d="M24 6l18 9-18 9-18-9z"/><path d="M6 24l18 9 18-9"/><path d="M6 33l18 9 18-9"/>'),
    _icon('<path d="M6 8h36L28 26v12l-8 4V26z"/>'),
    _icon('<circle cx="24" cy="9" r="4"/><circle cx="12" cy="26" r="4"/><circle cx="36" cy="26" r="4"/><circle cx="6" cy="41" r="3"/><circle cx="18" cy="41" r="3"/><path d="M22 12.5L14 22.5M26 12.5L34 22.5M10 29.5L7 38M14 29.5L17 38"/>'),
    _icon('<circle cx="24" cy="24" r="16"/><circle cx="24" cy="24" r="8"/><circle cx="24" cy="24" r="1.5" fill="currentColor"/><path d="M24 4v8M24 36v8M4 24h8M36 24h8"/>'),
]


def page_head(title, desc):
    pages = st.session_state.get("page")
    idx = PAGES.index(pages) if pages in PAGES else 0
    ac = NAV_COLORS[idx]
    st.markdown(
        f'<div class="banner" style="--ac:{ac}">{viz_svg(idx)}<div class="b-main"><span class="b-step">{idx + 1:02d}</span>'
        f'<div><h2>{title}</h2><p>{desc}</p></div></div><div class="b-icon">{ICONS[idx]}</div></div>',
        unsafe_allow_html=True)


def step_head(n, title, tag, text=""):
    c = TILE_COLORS[(n - 1) % len(TILE_COLORS)]
    f = "#FFFFFF" if (n - 1) % len(TILE_COLORS) in (0, 4, 5) else "#12212A"
    st.markdown(f'<div class="step"><span class="num" style="--c:{c};--f:{f}">{n}</span>'
                f'<div><b>{title}</b><p>{text}</p></div><span class="tag">{tag}</span></div>', unsafe_allow_html=True)


def step(n, title, tag, text=""):
    step_head(n, title, tag, text)
    return st.container(border=True)


def gauge_svg(classes, target, top=None):
    """Busur GFR: stadium terburuk di kiri, terbaik di kanan; jarum menunjuk hasil prediksi."""
    cols = class_colors(classes, target)
    n = len(classes)
    order = list(reversed(range(n)))
    cx, cy, R, r = 160, 158, 140, 92

    def pt(rad, ang):
        return cx + rad * math.cos(math.radians(ang)), cy - rad * math.sin(math.radians(ang))

    svg, labels = "", ""
    for k, i in enumerate(order):
        a0, a1 = 180 - 180 * k / n, 180 - 180 * (k + 1) / n
        x0, y0, x1, y1 = (*pt(R, a0), *pt(R, a1))
        x2, y2, x3, y3 = (*pt(r, a1), *pt(r, a0))
        op = 1 if top is None or i == top else 0.28
        svg += (f'<path d="M{x0:.1f} {y0:.1f} A{R} {R} 0 0 1 {x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f} '
                f'A{r} {r} 0 0 0 {x3:.1f} {y3:.1f}Z" fill="{cols[i]}" opacity="{op}" stroke="#fff" stroke-width="2.5"/>')
        mx, my = pt((R + r) / 2, (a0 + a1) / 2)
        fg = STAGE_TEXT.get(classes[i], "#FFFFFF") if target == "ckd_stage" else "#FFFFFF"
        labels += (f'<text x="{mx:.1f}" y="{my + 5:.1f}" text-anchor="middle" font-size="15" font-weight="700" '
                   f'fill="{fg}" opacity="{op}">{classes[i]}</text>')
    needle = ""
    if top is not None:
        am = 180 - 180 * (order.index(top) + 0.5) / n
        tx, ty = pt(r - 10, am)
        needle = (f'<line x1="{cx}" y1="{cy}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{INK}" stroke-width="5" stroke-linecap="round"/>'
                  f'<circle cx="{cx}" cy="{cy}" r="10" fill="{INK}"/>')
    cap = ('<text x="26" y="176" font-size="11" fill="#5E727D">GFR rendah</text>'
           '<text x="294" y="176" font-size="11" fill="#5E727D" text-anchor="end">GFR tinggi</text>')
    return f'<svg viewBox="0 0 320 184" role="img" aria-label="Gauge stadium">{svg}{labels}{needle}{cap}</svg>'


KIDNEY_D = ("M98 12 C135 10 156 38 153 76 C150 114 132 146 100 150 C82 152 72 140 79 127 "
            "C85 115 83 105 70 99 C50 90 38 72 44 52 C50 32 72 14 98 12Z")
STAGE_FN = {0: (1.0, "Normal"), 1: (0.95, "≥ 90%"), 2: (0.75, "60–89%"), 3: (0.45, "30–59%"),
            4: (0.22, "15–29%"), 5: (0.08, "< 15%")}


def kidney_hero_svg():
    return (
        '<svg viewBox="0 0 160 170" role="img" aria-label="Ilustrasi ginjal">'
        '<defs><linearGradient id="kgh" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F59A78"/>'
        '<stop offset="1" stop-color="#B2394A"/></linearGradient></defs>'
        '<path d="M80 126 C78 142 86 152 80 166" stroke="#F0CE7A" stroke-width="7" fill="none" stroke-linecap="round"/>'
        '<path d="M74 104 C58 98 42 104 26 118" stroke="#C0392B" stroke-width="6" fill="none" stroke-linecap="round"/>'
        '<path d="M76 114 C62 116 50 126 38 142" stroke="#5B8FC0" stroke-width="6" fill="none" stroke-linecap="round"/>'
        f'<path d="{KIDNEY_D}" fill="url(#kgh)"/>'
        '<path d="M98 22 C128 21 146 42 143 76 C140 108 126 136 100 140 C90 141 86 134 90 126 C96 112 92 100 78 92 '
        'C60 84 52 70 56 54 C60 38 78 23 98 22Z" fill="#F7B49A" opacity=".45"/>'
        '<g fill="#8E2A3B" opacity=".55"><ellipse cx="118" cy="48" rx="13" ry="8" transform="rotate(-25 118 48)"/>'
        '<ellipse cx="134" cy="82" rx="12" ry="8" transform="rotate(-80 134 82)"/>'
        '<ellipse cx="124" cy="116" rx="12" ry="8" transform="rotate(-125 124 116)"/>'
        '<ellipse cx="90" cy="38" rx="11" ry="7" transform="rotate(10 90 38)"/></g>'
        '<path d="M72 108 C84 104 94 98 102 90 M94 98 C100 106 102 114 100 124 M102 90 C110 86 118 84 126 82" '
        'stroke="#F6E3B0" stroke-width="3.2" fill="none" stroke-linecap="round"/>'
        '<path d="M18 34 C12 44 10 50 18 54 C26 50 24 44 18 34Z" fill="#6FB7D6"/>'
        '<path d="M140 14 C136 20 135 24 140 27 C145 24 144 20 140 14Z" fill="#F0BF4F"/></svg>')


def kidney_icon_svg(pct, color, uid):
    y0 = 150 - 138 * pct
    return (f'<svg viewBox="0 0 160 160" aria-hidden="true"><clipPath id="kc{uid}"><rect x="0" y="{y0:.1f}" width="160" height="160"/>'
            f'</clipPath><path d="{KIDNEY_D}" fill="#E3EAEE" stroke="#C9D5DB" stroke-width="2"/>'
            f'<path d="{KIDNEY_D}" clip-path="url(#kc{uid})" fill="{color}"/></svg>')


def _plen(pts):
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _poly(pts):
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)


def _w_bars(c, rnd):
    bars = "".join(
        f'<rect class="bar" x="{12 + i * 17}" y="{78 - h}" width="11" height="{h}" rx="2" fill="{c}" style="--i:{i}"/>'
        for i, h in enumerate(rnd.randint(18, 62) for _ in range(7)))
    return f'<svg viewBox="0 0 140 90"><path class="ax" d="M8 80H134M8 8V80"/>{bars}</svg>'


def _w_line(c, rnd):
    pts = [(10 + i * 17, 74 - rnd.randint(10, 58)) for i in range(8)]
    d = _poly(pts)
    dots = "".join(f'<circle class="dot" cx="{x}" cy="{y}" r="2.8" fill="{c}" style="--i:{i}"/>' for i, (x, y) in enumerate(pts))
    return (f'<svg viewBox="0 0 140 90"><path class="ax" d="M8 80H134M8 8V80"/><path d="{d} L129 80 L10 80Z" fill="{c}" opacity=".13"/>'
            f'<path class="draw" d="{d}" stroke="{c}" style="--L:{_plen(pts):.0f}"/>{dots}</svg>')


def _w_donut(c, rnd):
    cols, segs, off, out = [c, "#E2A62E", "#5CBF8A", "#B79CE0"], [38, 27, 21, 14], 0, ""
    circ = 2 * math.pi * 26
    for col, sg in zip(cols, segs):
        ln = circ * sg / 100
        out += (f'<circle cx="45" cy="45" r="26" fill="none" stroke="{col}" stroke-width="14" '
                f'stroke-dasharray="{ln - 1.5:.1f} {circ - ln + 1.5:.1f}" stroke-dashoffset="{-off:.1f}"/>')
        off += ln
    leg = "".join(f'<rect x="92" y="{26 + i * 14}" width="{30 - i * 6}" height="6" rx="3" fill="{col}" opacity=".7"/>' for i, col in enumerate(cols))
    return f'<svg viewBox="0 0 140 90"><g class="spin">{out}</g>{leg}</svg>'


def _w_scatter(c, rnd):
    pts = [(14 + i * 6.4, 70 - i * 2.9 + rnd.uniform(-12, 12)) for i in range(18)]
    dots = "".join(f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{c}" style="--i:{i % 6}"/>' for i, (x, y) in enumerate(pts))
    line = [(12, 72), (128, 20)]
    return (f'<svg viewBox="0 0 140 90"><path class="ax" d="M8 80H134M8 8V80"/>{dots}'
            f'<path class="draw" d="{_poly(line)}" stroke="#D8692B" style="--L:{_plen(line):.0f}"/></svg>')


def _w_hist(c, rnd):
    hs = [6, 12, 22, 38, 52, 46, 30, 16, 8]
    bars = "".join(f'<rect class="bar" x="{12 + i * 13}" y="{78 - h}" width="10" height="{h}" rx="1.5" fill="{c}" opacity=".75" style="--i:{i}"/>' for i, h in enumerate(hs))
    curve = [(10 + t * 4.9, 78 - 56 * math.exp(-((t - 12) ** 2) / 34)) for t in range(25)]
    return (f'<svg viewBox="0 0 140 90"><path class="ax" d="M8 80H134"/>{bars}'
            f'<path class="draw" d="{_poly(curve)}" stroke="#1B2B34" style="--L:{_plen(curve):.0f}"/></svg>')


def _w_heat(c, rnd):
    cells = ""
    for r in range(4):
        for k in range(8):
            cells += (f'<rect class="cell" x="{10 + k * 15}" y="{10 + r * 17}" width="12" height="14" rx="2" fill="{c}" '
                      f'style="--i:{(r * 3 + k * 2) % 9}"/>')
    return f'<svg viewBox="0 0 140 90">{cells}</svg>'


def _w_table(c, rnd):
    rows = '<rect x="10" y="10" width="120" height="9" rx="2" fill="#8DA2AD" opacity=".4"/>'
    for i in range(5):
        rows += (f'<rect class="sk" x="10" y="{26 + i * 12}" width="{rnd.randint(40, 70)}" height="6" rx="3" fill="{c}" style="--i:{i}"/>'
                 f'<rect class="sk" x="{90 + rnd.randint(0, 10)}" y="{26 + i * 12}" width="{rnd.randint(18, 30)}" height="6" rx="3" fill="#8DA2AD" style="--i:{i + 2}"/>')
    return f'<svg viewBox="0 0 140 90">{rows}</svg>'


def _w_box(c, rnd):
    out = '<path class="ax" d="M8 80H134"/>'
    for i, (lo, q1, md, q3, hi) in enumerate([(62, 52, 42, 30, 14), (68, 56, 50, 40, 26), (58, 46, 36, 26, 10)]):
        x = 24 + i * 38
        out += (f'<path d="M{x} {lo}V{q1}M{x} {q3}V{hi}M{x - 6} {lo}H{x + 6}M{x - 6} {hi}H{x + 6}" stroke="{c}" stroke-width="2" fill="none"/>'
                f'<rect class="bar" x="{x - 10}" y="{q3}" width="20" height="{q1 - q3}" rx="2" fill="{c}" opacity=".35" stroke="{c}" stroke-width="1.6" style="--i:{i}"/>'
                f'<path d="M{x - 10} {md}H{x + 10}" stroke="#1B2B34" stroke-width="2"/>')
    return f'<svg viewBox="0 0 140 90">{out}</svg>'


def _w_kpi(c, rnd):
    pts = [(14 + i * 14, 72 - rnd.randint(6, 26)) for i in range(9)]
    return (f'<svg viewBox="0 0 140 90"><text x="12" y="34" font-size="26" font-weight="700" fill="#1B2B34">98,7%</text>'
            f'<text x="14" y="50" font-size="9" fill="#5E727D">akurasi validasi</text>'
            f'<path class="draw" d="{_poly(pts)}" stroke="{c}" style="--L:{_plen(pts):.0f}"/></svg>')


def _w_net(c, rnd):
    nodes = [(20, 50), (46, 20), (50, 66), (78, 38), (100, 70), (112, 24), (70, 10), (30, 82), (124, 52)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (1, 6), (2, 7), (4, 8), (5, 8), (6, 3)]
    lines = "".join(f'<path class="flow" d="M{nodes[a][0]} {nodes[a][1]}L{nodes[b][0]} {nodes[b][1]}" stroke="{c}"/>' for a, b in edges)
    dots = "".join(f'<circle class="node" cx="{x}" cy="{y}" r="{4.5 if i == 3 else 3.2}" fill="{c}" style="--i:{i}"/>' for i, (x, y) in enumerate(nodes))
    return f'<svg viewBox="0 0 140 90">{lines}{dots}</svg>'


def bg_fx():
    """Latar animasi bertema data analytics: widget grafik melayang, simbol statistik, aliran angka, dan jaringan simpul."""
    rnd = random.Random(11)
    cols = ["#6FB7D6", "#5CBF8A", "#E2A62E", "#EE8A4B", "#B79CE0", "#E0697A"]
    widgets = [  # (builder, label, x, y, lebar, rotasi, durasi, delay, warna)
        (_w_bars, "perbandingan", 21, 58, 176, -3, 15, 0, 0), (_w_line, "tren", 80, 9, 196, 2, 18, -4, 1),
        (_w_donut, "komposisi", 72, 64, 168, -2, 16, -7, 2), (_w_scatter, "regresi", 41, 80, 184, 3, 19, -2, 3),
        (_w_hist, "distribusi", 55, 4, 184, -2, 17, -9, 0), (_w_heat, "korelasi", 27, 10, 150, 2, 14, -5, 4),
        (_w_table, "tabel data", 89, 41, 150, 3, 20, -11, 5), (_w_kpi, "metrik", 25, 36, 140, -2, 13, -3, 1),
        (_w_box, "boxplot", 62, 36, 160, 2, 21, -8, 2), (_w_net, "jaringan", 47, 55, 158, -3, 22, -6, 4)]
    out = '<div class="fx" aria-hidden="true"><span class="grid"></span><span class="blob b1"></span><span class="blob b2"></span>'
    for fn, label, x, y, w, r, t, d, ci in widgets:
        c = cols[ci]
        out += (f'<div class="w" style="--x:{x}%;--y:{y}%;--wd:{w}px;--r:{r}deg;--t:{t}s;--d:{d}s">'
                f'<div class="wt"><i style="background:{c}"></i>{label}</div>{fn(c, rnd)}</div>')
    chips = ["μ", "σ²", "R² = 0,97", "p < 0,05", "n = 4.000", "+12,4%", "AUC 0,99", "Σ", "x̄", "F1 = 0,98", "k = 5", "IQR", "ρ = −0,97", "∫", "Q1", "β"]
    for i, ch in enumerate(chips):
        out += (f'<span class="k" style="--x:{(i * 6.3 + 4) % 96:.0f}%;--t:{26 + (i * 7) % 20}s;--d:{-((i * 9) % 30)}s;--c:{cols[i % 6]}">{ch}</span>')
    for i in range(6):
        lines = "<br>".join(f"{rnd.choice(['0,','1,','−0,','2,','9'])}{rnd.randint(10, 99)}" for _ in range(46))
        out += f'<div class="ds" style="--x:{12 + i * 16}%;--t:{70 + i * 9}s;--d:{-i * 17}s">{lines}</div>'
    st.markdown(out + "</div>", unsafe_allow_html=True)


def viz_svg(idx, hero=False):
    """Grafik animasi tipis di dalam banner halaman (garis + area atau batang)."""
    rnd = random.Random(40 + idx)
    if idx % 2 == 0 or hero:
        pts = [(i * 25, 78 - rnd.randint(8, 62) - (i * 1.4)) for i in range(25)]
        d = _poly(pts)
        return (f'<svg class="viz" viewBox="0 0 600 100" preserveAspectRatio="none"><path class="area" d="{d} L600 100 L0 100Z"/>'
                f'<path class="ln" d="{d}" style="--L:{_plen(pts):.0f}"/></svg>')
    bars = "".join(f'<rect class="vb" x="{i * 24 + 4}" y="{100 - h}" width="16" height="{h}" rx="2" style="--i:{i}"/>'
                   for i, h in enumerate(rnd.randint(14, 80) for _ in range(25)))
    return f'<svg class="viz" viewBox="0 0 600 100" preserveAspectRatio="none">{bars}</svg>'


def ticker_html(items):
    chips = "".join(f'<span><i style="--c:{c}"></i>{t}</span>' for c, t in items)
    return f'<div class="ticker"><div class="track">{chips}{chips}</div></div>'


def dataset_ticker(df, cfg):
    types = classify_columns(df, cfg["target"], cfg["drop"])
    tg = df[cfg["target"]]
    vc = tg.value_counts()
    tnum = tg if pd.api.types.is_numeric_dtype(tg) else tg.astype("category").cat.codes
    items = [("#6FB7D6", f"{fmt_int(len(df))} baris"), ("#5CBF8A", f"{df.shape[1]} kolom"),
             ("#9BB84A", f"{len(types['numerik'])} fitur numerik"), ("#E2A62E", f"{len(types['kategorikal'])} fitur kategorikal"),
             ("#EE8A4B", f"{int(df.isnull().sum().sum())} nilai kosong"), ("#E0697A", f"{int(df.duplicated().sum())} baris duplikat"),
             ("#B79CE0", f"{tg.nunique()} kelas target"),
             ("#6FB7D6", f"rasio imbalance {vc.max() / vc.min():.1f} : 1".replace(".", ","))]
    if types["numerik"]:
        r = df[types["numerik"]].corrwith(tnum).dropna()
        if len(r):
            b = r.abs().idxmax()
            items.append(("#5CBF8A", f"korelasi terkuat: {b} (r = {r[b]:+.2f})".replace(".", ",")))
    items.append(("#E2A62E", f"kelas terbanyak: {label_of(cfg['target'], vc.idxmax())} ({fmt_int(vc.max())})"))
    return items


_SV = 'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
FACTS = [
    ("#6FB7D6", '<svg ' + _SV + '><path d="M12 3c3.5 4.2 6 7 6 10.2A6 6 0 0 1 6 13.2C6 10 8.5 7.2 12 3z"/></svg>',
     "Apa itu GFR?", "Laju filtrasi glomerulus menunjukkan seberapa baik ginjal menyaring darah (mL/min). Stadium CKD ditentukan terutama dari nilai ini."),
    ("#F0BF4F", '<svg ' + _SV + '><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
     "Kapan disebut CKD?", "Bila ada kerusakan ginjal atau GFR di bawah 60 yang bertahan paling sedikit 3 bulan."),
    ("#EE8A4B", '<svg ' + _SV + '><path d="M20.8 5.6a5 5 0 0 0-7.1 0L12 7.3l-1.7-1.7a5 5 0 0 0-7.1 7.1L12 21l8.8-8.3a5 5 0 0 0 0-7.1z"/></svg>',
     "Faktor risiko", "Diabetes dan tekanan darah tinggi adalah dua penyebab CKD yang paling umum."),
    ("#5CBF8A", '<svg ' + _SV + '><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>',
     "Sering tanpa gejala", "Pada stadium awal CKD biasanya belum terasa, jadi pemeriksaan laboratorium penting untuk deteksi dini."),
]


def facts_html():
    out = ""
    for c, ic, t, d in FACTS:
        out += f'<div class="fact" style="--fc:{c}"><div class="ic">{ic}</div><b>{t}</b><p>{d}</p></div>'
    return f'<div class="facts">{out}</div>'


def stage_function_row_html():
    out = ""
    for k in range(6):
        pct, txt = STAGE_FN[k]
        out += (f'<div class="kcard" style="--sc:{STAGE_COLORS[k]};--i:{k}">{kidney_icon_svg(pct, STAGE_COLORS[k], f"s{k}")}'
                f'<b>Stage {k}</b><span>{STAGE_RANGE[k]}</span><div class="fn">Sisa fungsi ≈ {txt}</div></div>')
    return f'<div class="kidneys">{out}</div>'


GLOSS_COLORS = {"Laboratorium": "#6FB7D6", "Imun": "#B79CE0", "Urin": "#F0BF4F", "Gaya hidup": "#5CBF8A", "Riwayat": "#EE8A4B", "Lain": "#C3D0D7"}
GLOSSARY = {
    "serum_creatinine": ("Laboratorium", "Kreatinin dalam darah. Limbah otot yang disaring ginjal; naik saat fungsi ginjal menurun."),
    "gfr": ("Laboratorium", "Estimasi laju filtrasi glomerulus (mL/min). Dasar penentuan stadium CKD."),
    "bun": ("Laboratorium", "Blood urea nitrogen. Penanda limbah protein yang menumpuk bila ginjal kurang bekerja."),
    "serum_calcium": ("Laboratorium", "Kalsium dalam darah. Keseimbangannya sering terganggu pada penyakit ginjal."),
    "ana": ("Imun", "Antinuclear antibody (0/1). Penanda autoimun; positif dapat terkait peradangan ginjal seperti pada lupus."),
    "c3_c4": ("Imun", "Kadar protein komplemen C3/C4. Penanda aktivitas imun yang bisa berubah pada penyakit ginjal autoimun."),
    "hematuria": ("Urin", "Darah dalam urin (0/1)."),
    "oxalate_levels": ("Urin", "Kadar oksalat. Kadar tinggi berkaitan dengan pembentukan batu ginjal."),
    "urine_ph": ("Urin", "Tingkat keasaman urin."),
    "blood_pressure": ("Laboratorium", "Tekanan darah. Hipertensi bisa menjadi penyebab sekaligus akibat CKD."),
    "water_intake": ("Gaya hidup", "Asupan air."),
    "months": ("Lain", "Nilai bulan (1–12) pada data."),
    "physical_activity": ("Gaya hidup", "Frekuensi aktivitas fisik: jarang, mingguan, atau harian."),
    "diet": ("Gaya hidup", "Pola makan."),
    "smoking": ("Gaya hidup", "Status merokok."),
    "alcohol": ("Gaya hidup", "Frekuensi konsumsi alkohol."),
    "painkiller_usage": ("Gaya hidup", "Pemakaian obat pereda nyeri. Pemakaian jangka panjang tertentu dapat membebani ginjal."),
    "family_history": ("Riwayat", "Riwayat penyakit ginjal dalam keluarga."),
    "weight_changes": ("Riwayat", "Perubahan berat badan: naik, turun, atau stabil."),
    "stress_level": ("Gaya hidup", "Tingkat stres."),
    "cluster": ("Lain", "Label kelompok hasil pengelompokan pada dataset."),
}


def glossary_html(cols):
    out = ""
    for c in cols:
        if c in GLOSSARY:
            cat, d = GLOSSARY[c]
            out += (f'<div class="gi" style="--gc:{GLOSS_COLORS[cat]}"><b>{c}</b><em>{cat}</em><p>{d}</p></div>')
    return f'<div class="gloss">{out}</div>' if out else ""


def hero(df, cfg):
    intro = ("Unggah data pasien, periksa kualitas datanya, latih model AdaBoost, lalu perkirakan stadium "
             "penyakit ginjal kronis dari hasil laboratorium.")
    html = (f'<div class="banner hero" style="--ac:{NAV_COLORS[0]}">{viz_svg(0, hero=True)}<div class="hero-top"><div>'
            f'<h1 class="hero-title">Klasifikasi stadium CKD</h1><p>{intro}</p></div>'
            f'<div class="b-icon hero-kid">{kidney_hero_svg()}</div></div>')
    if df is not None and cfg is not None and cfg["target"] in df.columns:
        vc = df[cfg["target"]].value_counts().sort_index()
        html += ribbon_html(list(vc.index), cfg["target"], counts=[int(v) for v in vc.values])
        html += f'<p class="cap">Sebaran {cfg["target"]} pada dataset aktif: {fmt_int(vc.sum())} baris.</p>'
    else:
        html += ribbon_html(list(STAGE_RANGE), "ckd_stage")
        html += ('<p class="cap">Stadium CKD menurut laju filtrasi glomerulus (GFR, mL/min). '
                 'Pilih dataset di sidebar untuk melihat sebaran datanya.</p>')
    st.markdown(html + "</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ utilitas
def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def label_of(target, v):
    return f"Stage {v}" if target == "ckd_stage" else str(v)


def norm_cat(s):
    return s.astype("string").str.strip().str.lower()


def as_cat(s):
    """Nominal numerik (mis. cluster) -> teks bilangan bulat; kategorikal -> teks huruf kecil."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float).round().astype(int).astype(str)
    return norm_cat(s).astype(str)


@st.cache_data(show_spinner=False)
def read_table(raw: bytes, name: str) -> pd.DataFrame:
    ext = os.path.splitext(name)[1].lower()
    bio = io.BytesIO(raw)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(bio)
    if ext == ".tsv":
        return pd.read_csv(bio, sep="\t")
    d = pd.read_csv(bio)
    if d.shape[1] == 1:
        bio.seek(0)
        d = pd.read_csv(bio, sep=None, engine="python")
    return d


def classify_columns(df, target, drop_cols):
    feats = [c for c in df.columns if c != target and c not in drop_cols]
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    kat = [c for c in feats if c not in num]
    biner = [c for c in num if df[c].nunique(dropna=True) == 2]
    nominal_num = [c for c in num if "cluster" in c.lower()]
    diskret = [c for c in num if c not in biner + nominal_num
               and pd.api.types.is_integer_dtype(df[c]) and df[c].nunique() <= 15]
    kontinu = [c for c in num if c not in biner + nominal_num + diskret]
    return {"fitur": feats, "numerik": num, "kategorikal": kat, "biner": biner,
            "nominal_num": nominal_num, "diskret": diskret, "kontinu": kontinu}


def describe_numeric(df, cols):
    rows = []
    for c in cols:
        x = df[c].dropna()
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        rows.append({"atribut": c, "count": x.count(), "unique": x.nunique(), "mean": x.mean(),
                     "median": x.median(), "modus": x.mode().iloc[0], "std": x.std(), "variance": x.var(),
                     "min": x.min(), "Q1": q1, "Q3": q3, "max": x.max(), "range": x.max() - x.min(),
                     "IQR": q3 - q1, "CV(%)": x.std() / x.mean() * 100 if x.mean() != 0 else np.nan,
                     "skewness": x.skew(), "kurtosis": x.kurt()})
    return pd.DataFrame(rows).set_index("atribut").round(4)


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    return chi2, p, dof, np.sqrt((chi2 / n) / max(min(ct.shape) - 1, 1))


# --------------------------------------------------------------- preprocessing
def apply_prep(Xr, s):
    """Menerapkan preprocessing yang SAMA untuk data latih maupun data baru (prediksi)."""
    X = Xr[s["raw_cols"]].copy()
    t = s["types"]
    for c in t["numerik"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in t["kategorikal"]:
        X[c] = norm_cat(X[c])
    for c, v in s["fill"].items():
        X[c] = X[c].fillna(v)
    if s["do_outlier"]:
        for c, (lo, hi) in s["bounds"].items():
            X[c] = X[c].clip(lo, hi)
    for c, (kind, p) in s["transform"].items():
        X[c] = np.log1p(X[c] - p) if kind == "log1p" else -np.log1p(np.clip(p - X[c], 0, None))
    for c, m in s["maps"].items():
        X[c] = X[c].astype(str).map(m).fillna(0).astype(int)
    for c, cats in s["nominal"].items():
        v = as_cat(X[c])
        for cat in cats[1:]:
            X[f"{c}_{cat}"] = (v == cat).astype(int)
        X = X.drop(columns=c)
    if s["final_cols"] is not None:
        X = X.reindex(columns=s["final_cols"], fill_value=0)
    return X


def fit_prep(df, target, drop_cols, do_outlier=True, do_transform=True):
    rep = {}
    d = df.drop(columns=[c for c in drop_cols if c in df.columns]).dropna(subset=[target]).copy()
    feats = [c for c in d.columns if c != target]
    types = classify_columns(d, target, [])
    rep["n_awal"] = len(df)
    rep["missing"] = d[feats].isnull().sum()

    # normalisasi teks + imputasi (median numerik / modus kategorikal)
    ui, fill = {}, {}
    for c in feats:
        if c in types["numerik"]:
            ui[c] = {"kind": "num", "min": float(d[c].min()), "max": float(d[c].max()),
                     "median": float(d[c].median()),
                     "int": bool(pd.api.types.is_integer_dtype(d[c])),
                     "options": sorted(d[c].dropna().unique().tolist()) if c in types["biner"] + types["nominal_num"] else None}
            fill[c] = d[c].median()
        else:
            ui[c] = {"kind": "cat", "options": sorted(d[c].dropna().astype(str).unique().tolist())}
            d[c] = norm_cat(d[c])
            fill[c] = d[c].mode().iloc[0]
        d[c] = d[c].fillna(fill[c])
    for c in types["kategorikal"]:
        d[c] = d[c].astype(str)

    # duplikat
    rep["n_dup"] = int(d.duplicated().sum())
    d = d.drop_duplicates().reset_index(drop=True)
    rep["n_akhir"] = len(d)

    # outlier (IQR)
    X0 = d[feats].copy()
    bounds, rows = {}, []
    for c in types["kontinu"]:
        q1, q3 = X0[c].quantile(0.25), X0[c].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        bounds[c] = (float(lo), float(hi))
        nl, nh = int((X0[c] < lo).sum()), int((X0[c] > hi).sum())
        rows.append({"atribut": c, "Q1": q1, "Q3": q3, "IQR": iqr, "batas_bawah": lo, "batas_atas": hi,
                     "outlier_bawah": nl, "outlier_atas": nh, "total": nl + nh,
                     "persen(%)": (nl + nh) / len(X0) * 100,
                     "outlier_Zscore>3": int((np.abs(stats.zscore(X0[c])) > 3).sum())})
    rep["outlier"] = pd.DataFrame(rows).set_index("atribut") if rows else pd.DataFrame()
    Xc = X0.copy()
    if do_outlier:
        for c, (lo, hi) in bounds.items():
            Xc[c] = Xc[c].clip(lo, hi)

    # transformasi
    skew_before = Xc[types["kontinu"]].skew() if types["kontinu"] else pd.Series(dtype=float)
    transform = {}
    if do_transform:
        for c in types["kontinu"]:
            sk = skew_before[c]
            if sk > 0.75:
                transform[c] = ("log1p", float(min(0, Xc[c].min())))
            elif sk < -0.75:
                transform[c] = ("reflect", float(Xc[c].max()))

    # encoding
    maps, nominal, enc = {}, {}, []
    for c in types["kategorikal"]:
        vals = sorted(d[c].unique())
        if c in ORDINAL_MAPS and set(vals) <= set(ORDINAL_MAPS[c]):
            maps[c] = ORDINAL_MAPS[c]
            enc.append({"atribut": c, "metode": "Ordinal", "detail": str(ORDINAL_MAPS[c])})
        elif len(vals) == 2:
            maps[c] = {"no": 0, "yes": 1} if set(vals) == {"no", "yes"} else {v: i for i, v in enumerate(vals)}
            enc.append({"atribut": c, "metode": "Biner (0/1)", "detail": str(maps[c])})
        else:
            nominal[c] = vals
            enc.append({"atribut": c, "metode": "One-Hot (drop_first)", "detail": f"acuan dibuang: {vals[0]}"})
    for c in types["nominal_num"]:
        cats = sorted(as_cat(d[c]).unique(), key=lambda v: (len(v), v))
        nominal[c] = cats
        enc.append({"atribut": c, "metode": "One-Hot (drop_first)", "detail": f"acuan dibuang: {cats[0]}"})
    rep["enc"] = pd.DataFrame(enc).set_index("atribut") if enc else pd.DataFrame()

    state = {"raw_cols": feats, "types": types, "fill": fill, "bounds": bounds, "do_outlier": do_outlier,
             "transform": transform, "maps": maps, "nominal": nominal, "final_cols": None, "ui": ui,
             "target": target}
    X = apply_prep(d[feats], state)
    state["final_cols"] = list(X.columns)

    classes = sorted(d[target].unique().tolist())
    state["classes"] = classes
    y = d[target].map({c: i for i, c in enumerate(classes)}).astype(int)

    skew_after = X[types["kontinu"]].skew() if types["kontinu"] else pd.Series(dtype=float)
    rep["skew"] = pd.DataFrame({"skew_sebelum": skew_before, "skew_sesudah": skew_after,
                                "transformasi": pd.Series({c: v[0] for c, v in transform.items()})}
                               ).fillna({"transformasi": "-"}).round(4)
    rep["raw_head"] = d[feats].head(8)
    rep["X_head"] = X.head(8)
    rep["X0"], rep["Xc"] = X0, Xc
    return state, X, y, rep


@st.cache_data(show_spinner="Menjalankan preprocessing...")
def run_prep(df, target, drop_cols, do_outlier, do_transform):
    return fit_prep(df, target, list(drop_cols), do_outlier, do_transform)


@st.cache_data(show_spinner="Membuat data bersih (SMOTE + Min-Max)...")
def build_clean(X, y, classes, use_smote, seed):
    Xb, yb = X.copy(), y.copy()
    if use_smote:
        k = max(1, min(5, int(y.value_counts().min()) - 1))
        Xb, yb = SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y)
        Xb = pd.DataFrame(Xb, columns=X.columns)
        for c in X.columns:
            if pd.api.types.is_integer_dtype(X[c]):
                Xb[c] = Xb[c].round().astype(int)
    Xs = pd.DataFrame(MinMaxScaler().fit_transform(Xb), columns=X.columns)
    lab = pd.Series(np.asarray(yb)).map(dict(enumerate(classes)))
    return Xb.assign(target=lab.values), Xs.assign(target=lab.values), y.value_counts().sort_index(), \
        pd.Series(np.asarray(yb)).value_counts().sort_index()


# ----------------------------------------------------------------------- model
def ada(n, lr, depth, seed):
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, random_state=seed),
                              n_estimators=n, learning_rate=lr, random_state=seed)


def make_pipe(clf, use_smote, k, seed):
    steps = []
    if use_smote and k >= 1:
        steps.append(("smote", SMOTE(k_neighbors=k, random_state=seed)))
    steps += [("scaler", MinMaxScaler()), ("clf", clf)]
    return ImbPipeline(steps)


def metrics_dict(yt, yp, proba, K):
    pm, rm, fm, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    try:
        auc = (roc_auc_score(yt, proba[:, 1]) if K == 2 else
               roc_auc_score(label_binarize(yt, classes=list(range(K))), proba, average="macro", multi_class="ovr"))
    except Exception:
        auc = np.nan
    return {"Accuracy": accuracy_score(yt, yp), "Balanced Accuracy": balanced_accuracy_score(yt, yp),
            "Precision (macro)": pm, "Recall (macro)": rm, "F1 (macro)": fm,
            "Precision (weighted)": pw, "Recall (weighted)": rw, "F1 (weighted)": fw,
            "ROC-AUC (OvR macro)": auc, "Cohen's Kappa": cohen_kappa_score(yt, yp),
            "Matthews Corr. Coef.": matthews_corrcoef(yt, yp)}


def manual_samme(Xs, y, names, K, n_iter=5, seed=42):
    y = np.asarray(y)
    w = np.full(len(y), 1 / len(y))
    rows = []
    for t in range(1, n_iter + 1):
        stump = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(Xs, y, sample_weight=w)
        salah = stump.predict(Xs) != y
        eps = w[salah].sum() / w.sum()
        alpha = np.log((1 - eps) / eps) + np.log(K - 1) if 0 < eps < 1 else np.nan
        wmax_before = w.max()
        w = w * np.exp(alpha * salah)
        w = w / w.sum()
        rows.append({"iterasi": t, "fitur_split": names[stump.tree_.feature[0]],
                     "threshold": round(float(stump.tree_.threshold[0]), 4), "n_salah": int(salah.sum()),
                     "epsilon": round(float(eps), 4), "alpha": round(float(alpha), 4),
                     "bobot_maks_sebelum": f"{wmax_before:.2e}", "bobot_maks_sesudah": f"{w.max():.2e}",
                     "total_bobot_salah": round(float(w[salah].sum()), 4)})
    return pd.DataFrame(rows).set_index("iterasi")


def train_model(X, y, cfg, mcfg, classes):
    seed, folds = cfg["seed"], cfg["folds"]
    K = len(classes)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg["test_size"], stratify=y, random_state=seed)
    min_cls = int(y_tr.value_counts().min())
    if min_cls < folds:
        raise ValueError(f"Kelas terkecil di data latih hanya {min_cls} sampel (< {folds} fold). "
                         "Kurangi jumlah fold atau ukuran data uji.")
    k = min(5, int(min_cls * (folds - 1) / folds) - 1)
    use_smote = cfg["use_smote"] and k >= 1
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    res = {"cfg": cfg, "mcfg": mcfg, "classes": classes, "use_smote": use_smote, "k": k,
           "split": pd.DataFrame({"train": y_tr.value_counts().sort_index(), "test": y_te.value_counts().sort_index()}),
           "n_train": len(X_tr), "n_test": len(X_te), "features": list(X.columns)}

    # baseline
    base = {}
    for nama, clf in {"Decision Stump (depth=1)": DecisionTreeClassifier(max_depth=1, random_state=seed),
                      "Decision Tree (depth=5)": DecisionTreeClassifier(max_depth=5, random_state=seed)}.items():
        p = make_pipe(clf, use_smote, k, seed).fit(X_tr, y_tr).predict(X_te)
        base[nama] = {"Accuracy": accuracy_score(y_te, p), "Balanced Acc": balanced_accuracy_score(y_te, p),
                      "F1 (macro)": precision_recall_fscore_support(y_te, p, average="macro", zero_division=0)[2]}

    # model utama
    if mcfg["tune"]:
        grid = GridSearchCV(make_pipe(ada(100, 1.0, 1, seed), use_smote, k, seed),
                            {"clf__n_estimators": mcfg["g_n"], "clf__learning_rate": mcfg["g_lr"],
                             "clf__estimator__max_depth": mcfg["g_d"]},
                            scoring="f1_macro", cv=cv, n_jobs=1, refit=True)
        grid.fit(X_tr, y_tr)
        model = grid.best_estimator_
        t = pd.DataFrame(grid.cv_results_)[["param_clf__n_estimators", "param_clf__learning_rate",
                                           "param_clf__estimator__max_depth", "mean_test_score",
                                           "std_test_score", "rank_test_score"]].sort_values("rank_test_score")
        t.columns = ["n_estimators", "learning_rate", "max_depth", "mean_f1_macro", "std", "rank"]
        res["grid"], res["best_params"] = t.reset_index(drop=True), grid.best_params_
    else:
        model = make_pipe(ada(mcfg["n"], mcfg["lr"], mcfg["depth"], seed), use_smote, k, seed).fit(X_tr, y_tr)
        res["best_params"] = {"clf__n_estimators": mcfg["n"], "clf__learning_rate": mcfg["lr"],
                              "clf__estimator__max_depth": mcfg["depth"]}
    res["model"] = model

    # evaluasi hold-out
    y_pred = model.predict(X_te)
    proba = model.predict_proba(X_te)
    res["y_te"], res["y_pred"] = y_te.values, y_pred
    res["metrics"] = metrics_dict(y_te.values, y_pred, proba, K)
    res["acc_train"] = accuracy_score(y_tr, model.predict(X_tr))
    res["report"] = pd.DataFrame(classification_report(
        y_te, y_pred, labels=list(range(K)), target_names=[label_of(cfg["target"], c) for c in classes],
        output_dict=True, zero_division=0)).T.round(4)
    res["cm"] = confusion_matrix(y_te, y_pred, labels=list(range(K)))
    base["AdaBoost"] = {"Accuracy": res["metrics"]["Accuracy"], "Balanced Acc": res["metrics"]["Balanced Accuracy"],
                        "F1 (macro)": res["metrics"]["F1 (macro)"]}
    res["baseline"] = pd.DataFrame(base).T

    # CV pada data training
    scoring = {"accuracy": "accuracy", "balanced_acc": "balanced_accuracy", "precision_macro": "precision_macro",
               "recall_macro": "recall_macro", "f1_macro": "f1_macro"}
    r = cross_validate(model, X_tr, y_tr, cv=cv, scoring=scoring, return_train_score=True, n_jobs=1)
    res["cv_train"] = pd.DataFrame({
        "train_accuracy": r["train_accuracy"], "val_accuracy": r["test_accuracy"],
        "val_balanced_acc": r["test_balanced_acc"], "val_precision_macro": r["test_precision_macro"],
        "val_recall_macro": r["test_recall_macro"], "train_f1_macro": r["train_f1_macro"],
        "val_f1_macro": r["test_f1_macro"], "waktu_fit(detik)": r["fit_time"]},
        index=pd.RangeIndex(1, folds + 1, name="fold"))

    # CV pada data testing (model tidak dilatih ulang) + bootstrap
    rows = []
    for i, (_, idx) in enumerate(cv.split(X_te, y_te), 1):
        yt, yp = y_te.values[idx], y_pred[idx]
        pm, rm, fm, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        rows.append({"fold": i, "n_sampel": len(idx), "accuracy": accuracy_score(yt, yp),
                     "balanced_acc": balanced_accuracy_score(yt, yp), "precision_macro": pm,
                     "recall_macro": rm, "f1_macro": fm})
    res["cv_test"] = pd.DataFrame(rows).set_index("fold")
    rng = np.random.default_rng(seed)
    ba, bf = [], []
    for _ in range(1000):
        ib = rng.integers(0, len(y_te), len(y_te))
        ba.append(accuracy_score(y_te.values[ib], y_pred[ib]))
        bf.append(precision_recall_fscore_support(y_te.values[ib], y_pred[ib], average="macro", zero_division=0)[2])
    res["boot_acc"], res["boot_f1"] = np.array(ba), np.array(bf)

    # CV seluruh data
    if mcfg["cv_all"]:
        r2 = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=1)
        res["cv_all"] = pd.DataFrame({k_.replace("test_", ""): v for k_, v in r2.items() if k_.startswith("test_")},
                                     index=pd.RangeIndex(1, folds + 1, name="fold"))

    # dinamika AdaBoost
    clf, scaler = model.named_steps["clf"], model.named_steps["scaler"]
    Xte_s, Xtr_s0 = scaler.transform(X_te), scaler.transform(X_tr)
    res["staged_test"] = list(clf.staged_score(Xte_s, y_te))
    res["staged_train"] = list(clf.staged_score(Xtr_s0, y_tr))
    n_used = len(clf.estimators_)
    res["alpha_eps"] = pd.DataFrame({"alpha": clf.estimator_weights_[:n_used], "epsilon": clf.estimator_errors_[:n_used]},
                                    index=pd.RangeIndex(1, n_used + 1, name="estimator"))
    res["fi"] = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)

    # demonstrasi manual SAMME pada data latih (SMOTE + Min-Max)
    if use_smote:
        Xr, yr = SMOTE(k_neighbors=k, random_state=seed).fit_resample(X_tr, y_tr)
    else:
        Xr, yr = X_tr, y_tr
    Xr_s = MinMaxScaler().fit_transform(Xr)
    res["manual"] = manual_samme(Xr_s, yr, list(X.columns), K, 5, seed)
    return res


# ------------------------------------------------------------------- sidebar
def sidebar_data():
    with st.sidebar:
        st.markdown('<div class="side-title">Dataset</div>', unsafe_allow_html=True)
        src = st.radio("Sumber data", ["Unggah file", "Dataset contoh"], horizontal=True, key="src",
                       label_visibility="collapsed")
        if src == "Unggah file":
            up = st.file_uploader("Pilih file dataset (CSV, TSV, atau Excel)", type=["csv", "tsv", "xlsx", "xls"], key="upload")
            if up is not None:
                st.session_state["df"] = read_table(up.getvalue(), up.name)
                st.session_state["fname"] = up.name
        elif os.path.exists(DEFAULT_FILE):
            with open(DEFAULT_FILE, "rb") as f:
                st.session_state["df"] = read_table(f.read(), os.path.basename(DEFAULT_FILE))
            st.session_state["fname"] = os.path.basename(DEFAULT_FILE)
        else:
            st.warning("Dataset contoh tidak ada di folder aplikasi. Unggah file sendiri.")


def sidebar_settings(df):
    sb = st.sidebar
    cols = list(df.columns)
    sb.markdown('<div class="side-title">Pengaturan</div>', unsafe_allow_html=True)
    with sb.expander("Target dan preprocessing"):
        target = st.selectbox("Kolom target", cols, index=cols.index("ckd_stage") if "ckd_stage" in cols else len(cols) - 1,
                              key="target")
        leak = [c for c in ["ckd_pred"] if c in cols and c != target]
        drop = st.multiselect("Kolom dibuang (bocor target / ID)", [c for c in cols if c != target],
                              default=leak, key=f"drop_{target}",
                              help="'ckd_pred' identik dengan ckd_stage > 0, sehingga membocorkan jawaban.")
        drop_gfr = st.checkbox("Buang fitur 'gfr'", value=False, key="drop_gfr", disabled="gfr" not in cols,
                               help="Stadium CKD ditentukan dari GFR. Membuangnya membuat model tidak sekadar mengulang aturan klinis.")
        if drop_gfr and "gfr" in cols and "gfr" != target and "gfr" not in drop:
            drop = drop + ["gfr"]
        do_outlier = st.checkbox("Tangani outlier (IQR + capping)", value=True, key="do_outlier")
        do_transform = st.checkbox("Transformasi skewness (log1p)", value=True, key="do_transform")
        use_smote = st.checkbox("Seimbangkan kelas dengan SMOTE", value=True, key="use_smote")
    with sb.expander("Pembagian data dan validasi"):
        test_pct = st.slider("Data uji (%)", 10, 40, 20, 5, key="test_pct")
        folds = st.slider("Jumlah fold CV", 3, 10, 5, key="folds")
        seed = int(st.number_input("Random state", 0, 9999, 42, key="seed"))
    return {"target": target, "drop": tuple(drop), "do_outlier": do_outlier, "do_transform": do_transform,
            "use_smote": use_smote, "test_size": test_pct / 100, "folds": folds, "seed": seed}


# --------------------------------------------------------------------- halaman
def page_dataset(df, cfg):
    hero(df, cfg)
    st.caption(f"File aktif: {st.session_state.get('fname', '-')}")
    types = classify_columns(df, cfg["target"], cfg["drop"])
    c = st.columns(5)
    c[0].metric("Baris", fmt_int(df.shape[0]))
    c[1].metric("Kolom", df.shape[1])
    c[2].metric("Missing value", int(df.isnull().sum().sum()))
    c[3].metric("Baris duplikat", int(df.duplicated().sum()))
    c[4].metric("Memori", f"{df.memory_usage(deep=True).sum() / 1024:.0f} KB")

    st.markdown(ticker_html(dataset_ticker(df, cfg)), unsafe_allow_html=True)
    st.subheader("Mengenal CKD dan stadiumnya")
    st.markdown(facts_html(), unsafe_allow_html=True)
    st.markdown(stage_function_row_html(), unsafe_allow_html=True)
    st.caption("Sisa fungsi adalah perkiraan kasar dari rentang GFR, hanya untuk ilustrasi. "
               "Informasi umum untuk pembelajaran, bukan saran medis.")
    st.subheader("Cuplikan data")
    n = st.slider("Jumlah baris ditampilkan", 5, 50, 10, key="nhead")
    a, b = st.tabs(["Teratas", "Terbawah"])
    a.dataframe(df.head(n))
    b.dataframe(df.tail(n))

    st.subheader("Informasi kolom")
    info = pd.DataFrame({"dtype": df.dtypes.astype(str), "non-null": df.count(), "missing": df.isnull().sum(),
                         "missing(%)": (df.isnull().mean() * 100).round(2), "unique": df.nunique()})
    peran = {}
    for col in df.columns:
        if col == cfg["target"]:
            peran[col] = "target"
        elif col in cfg["drop"]:
            peran[col] = "dibuang"
        elif col in types["kontinu"]:
            peran[col] = "numerik kontinu"
        elif col in types["biner"]:
            peran[col] = "biner 0/1"
        elif col in types["diskret"]:
            peran[col] = "numerik diskret"
        elif col in types["nominal_num"]:
            peran[col] = "nominal (label angka)"
        else:
            peran[col] = "kategorikal"
    info["peran"] = pd.Series(peran)
    st.dataframe(info)
    st.subheader("Statistik ringkas")
    st.dataframe(df.describe(include="all").T)


def page_atribut(df, cfg):
    page_head("Atribut dan sebaran data", "Kenali tiap atribut: ringkasan statistik, bentuk sebaran, dan keseimbangan kelas target.")
    types = classify_columns(df, cfg["target"], cfg["drop"])
    with st.expander("Kamus atribut klinis: apa arti tiap kolom?"):
        st.markdown(glossary_html([c for c in df.columns if c != cfg["target"]]), unsafe_allow_html=True)
        st.caption("Keterangan umum untuk membantu membaca data, bukan definisi resmi dari pembuat dataset.")
    sub = st.radio("Bagian", ["Numerik", "Kategorikal", "Target"], horizontal=True, key="sub_atribut")

    if sub == "Numerik":
        cols = types["kontinu"] + types["diskret"] + types["biner"]
        if not cols:
            st.info("Tidak ada atribut numerik.")
            return
        sk = df[cols].skew().abs()
        nn = sum(stats.normaltest(df[c].dropna())[1] <= 0.05 for c in types["kontinu"] + types["diskret"])
        t = st.columns(3)
        t[0].metric("Atribut numerik", len(cols))
        t[1].metric("Tidak normal (α = 0,05)", f"{nn} dari {len(types['kontinu'] + types['diskret'])}")
        t[2].metric("Miring (|skew| > 0,75)", int((sk > 0.75).sum()))
        st.subheader("Statistik deskriptif terperinci")
        st.dataframe(describe_numeric(df, cols).T)
        st.caption("CV = std/mean×100. Skewness ≈ 0 simetris; |skew| > 0.75 dianggap miring (ditransformasi pada preprocessing).")
        st.subheader("Uji normalitas (D'Agostino–Pearson, α = 0,05)")
        nr = []
        for c in types["kontinu"] + types["diskret"]:
            s_, p_ = stats.normaltest(df[c].dropna())
            nr.append({"atribut": c, "statistik": s_, "p-value": p_, "keputusan": "Normal" if p_ > 0.05 else "Tidak normal"})
        st.dataframe(pd.DataFrame(nr).set_index("atribut").round(6))
        st.subheader("Sebaran satu atribut")
        col = st.selectbox("Pilih atribut", cols, key="num_col")
        fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
        sns.histplot(df[col], kde=True, ax=ax[0])
        ax[0].axvline(df[col].mean(), color="#D8692B", ls="--", label="mean")
        ax[0].axvline(df[col].median(), color="#3F9B6B", ls="-.", label="median")
        ax[0].legend()
        ax[0].set_title(f"Histogram + KDE (skew={df[col].skew():.2f})")
        sns.boxplot(x=df[col], ax=ax[1], color="#9DC3D1")
        ax[1].set_title("Boxplot")
        stats.probplot(df[col].dropna(), plot=ax[2])
        ax[2].set_title("Q-Q plot (garis lurus = normal)")
        plt.tight_layout()
        show(fig)
        with st.expander("Semua histogram atribut kontinu"):
            kc = types["kontinu"]
            if kc:
                rws = int(np.ceil(len(kc) / 3))
                fig, axes = plt.subplots(rws, 3, figsize=(15, 3.6 * rws))
                for ax_, c_ in zip(np.atleast_1d(axes).ravel(), kc):
                    sns.histplot(df[c_], kde=True, ax=ax_)
                    ax_.set_title(f"{c_} (skew={df[c_].skew():.2f})")
                for ax_ in np.atleast_1d(axes).ravel()[len(kc):]:
                    ax_.axis("off")
                plt.tight_layout()
                show(fig)

    elif sub == "Kategorikal":
        cols = types["kategorikal"] + types["biner"] + types["nominal_num"] + types["diskret"]
        if not cols:
            st.info("Tidak ada atribut kategorikal.")
            return
        col = st.selectbox("Pilih atribut", cols, key="kat_col")
        vc = df[col].value_counts()
        pr = df[col].value_counts(normalize=True)
        ent = stats.entropy(pr, base=2)
        m = st.columns(4)
        m[0].metric("Kategori", df[col].nunique())
        m[1].metric("Modus", str(df[col].mode().iloc[0]))
        m[2].metric("Entropi (bit)", f"{ent:.4f}")
        m[3].metric("Entropi maks", f"{np.log2(df[col].nunique()):.4f}")
        l, r = st.columns([1, 2])
        l.dataframe(pd.DataFrame({"frekuensi": vc, "persentase(%)": (pr * 100).round(2)}))
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.countplot(x=df[col], ax=ax, order=vc.index)
        ax.tick_params(axis="x", rotation=20)
        show_fig = fig
        with r:
            show(show_fig)
        st.caption("Entropi mendekati nilai maksimum = kategori tersebar merata; jauh di bawah = didominasi satu kategori.")

    else:
        tg = df[cfg["target"]]
        vc = tg.value_counts().sort_index()
        tbl = pd.DataFrame({"jumlah": vc, "persen(%)": (vc / len(tg) * 100).round(2)})
        c1, c2 = st.columns([1, 2])
        c1.dataframe(tbl)
        c1.metric("Rasio imbalance (maks : min)", f"{vc.max() / vc.min():.2f} : 1")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(vc.index.astype(str), vc.values, color=class_colors(list(vc.index), cfg["target"]))
        ax.set_title(f"Distribusi {cfg['target']}")
        with c2:
            show(fig)
        if types["kontinu"]:
            f = st.selectbox("Sebaran atribut per kelas target (violin)", types["kontinu"], key="viol")
            fig, ax = plt.subplots(figsize=(9, 4))
            cls_ = sorted(df[cfg["target"]].unique())
            sns.violinplot(data=df, x=cfg["target"], y=f, hue=cfg["target"], ax=ax, legend=False,
                           palette=dict(zip(cls_, class_colors(cls_, cfg["target"]))))
            show(fig)


def page_korelasi(df, cfg):
    page_head("Korelasi", "Lihat hubungan antar fitur dan dengan target, serta pasangan fitur yang saling tumpang tindih.")
    types = classify_columns(df, cfg["target"], cfg["drop"])
    d = df.copy()
    tnum = d[cfg["target"]] if pd.api.types.is_numeric_dtype(d[cfg["target"]]) else d[cfg["target"]].astype("category").cat.codes
    d["__target__"] = tnum
    nums = types["numerik"]
    if len(nums) < 2:
        st.info("Atribut numerik kurang dari 2.")
        return
    method = st.radio("Metode", ["pearson", "spearman"], horizontal=True, key="cor_m",
                      help="Pearson = hubungan linear. Spearman = monotonik, tahan outlier.")
    corr = d[nums + ["__target__"]].corr(method=method).rename(index={"__target__": cfg["target"]},
                                                              columns={"__target__": cfg["target"]})
    _r = {c: stats.pearsonr(d[c], d["__target__"]) for c in nums}
    _best = max(_r, key=lambda c: abs(_r[c][0]))
    _hi = sum(abs(d[nums].corr(method=method).loc[a_, b_]) >= 0.7 for i_, a_ in enumerate(nums) for b_ in nums[i_ + 1:])
    t = st.columns(3)
    t[0].metric(f"Korelasi terkuat dengan target (r = {_r[_best][0]:+.2f})", _best)
    t[1].metric("Fitur signifikan (p < 0,05)", f"{sum(v[1] < 0.05 for v in _r.values())} dari {len(nums)}")
    t[2].metric("Pasangan fitur |r| ≥ 0,7", int(_hi))
    annot = st.checkbox("Tampilkan angka", True, key="cor_annot")
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(corr, annot=annot, fmt=".2f", cmap=CMAP_DIV, center=0, ax=ax, annot_kws={"size": 7})
    show(fig)

    st.subheader("Korelasi atribut numerik terhadap target")
    kt = []
    for c in nums:
        r, p = stats.pearsonr(d[c], d["__target__"])
        rho, p2 = stats.spearmanr(d[c], d["__target__"])
        kt.append({"fitur": c, "pearson_r": r, "p_pearson": p, "spearman_rho": rho, "p_spearman": p2,
                   "signifikan(0.05)": p < 0.05})
    st.dataframe(pd.DataFrame(kt).set_index("fitur").sort_values("pearson_r", key=np.abs, ascending=False).round(4))

    st.subheader("Pasangan fitur berkorelasi tinggi (indikasi multikolinearitas)")
    thr = st.slider("Ambang |r|", 0.3, 0.95, 0.7, 0.05, key="cor_thr")
    cp = d[nums].corr(method=method)
    pairs = [(a, b, cp.loc[a, b]) for i, a in enumerate(nums) for b in nums[i + 1:] if abs(cp.loc[a, b]) >= thr]
    if pairs:
        st.dataframe(pd.DataFrame(pairs, columns=["fitur_1", "fitur_2", "r"]).round(4))
    else:
        st.write("Tidak ada pasangan di atas ambang.")

    kat = types["kategorikal"] + types["biner"] + types["nominal_num"]
    if kat:
        st.subheader("Atribut kategorikal vs target (Chi-square & Cramér's V)")
        rows = []
        for c in kat:
            chi2, p, dof, v = cramers_v(d[c], d[cfg["target"]])
            rows.append({"atribut": c, "chi2": chi2, "dof": dof, "p-value": p, "Cramer_V": v, "signifikan(0.05)": p < 0.05})
        st.dataframe(pd.DataFrame(rows).set_index("atribut").round(4))
        st.caption("Cramér's V: <0,1 sangat lemah, 0,1–0,3 lemah, 0,3–0,5 sedang, >0,5 kuat.")
    if types["kontinu"]:
        st.subheader("ANOVA: apakah rata-rata fitur berbeda antar kelas target?")
        rows = []
        for c in types["kontinu"]:
            grp = [g[c].values for _, g in d.groupby(cfg["target"])]
            f, p = stats.f_oneway(*grp)
            ssb = sum(len(g) * (g.mean() - d[c].mean()) ** 2 for g in grp)
            sst = ((d[c] - d[c].mean()) ** 2).sum()
            rows.append({"fitur": c, "F": f, "p-value": p, "eta_squared": ssb / sst})
        st.dataframe(pd.DataFrame(rows).set_index("fitur").sort_values("F", ascending=False).round(4))
        if "gfr" in df.columns and cfg["target"] == "ckd_stage":
            st.warning("Stadium CKD ditentukan dari GFR, sehingga 'gfr' berkorelasi sangat kuat dengan target "
                       "(potensi kebocoran informasi). Gunakan opsi 'Buang fitur gfr' di sidebar untuk membandingkan.")


def page_agregasi(df, cfg):
    page_head("Agregasi", "Bandingkan rata-rata dan sebaran fitur antar kelas, atau susun pivot table sendiri.")
    types = classify_columns(df, cfg["target"], cfg["drop"])
    tg = cfg["target"]
    num_opts = types["kontinu"] + types["diskret"]
    st.subheader("Statistik per kelas target")
    pick = st.multiselect("Atribut", num_opts, default=num_opts[:4], key="agg_cols")
    fns = st.multiselect("Fungsi agregasi", ["count", "mean", "median", "std", "min", "max"],
                         default=["mean", "median", "std"], key="agg_fns")
    if pick and fns:
        st.dataframe(df.groupby(tg)[pick].agg(fns).round(3).T)
        if types["kontinu"]:
            zm = df.groupby(tg)[types["kontinu"]].mean()
            zm = (zm - zm.mean()) / zm.std().replace(0, np.nan)
            fig, ax = plt.subplots(figsize=(9, 4.5))
            sns.heatmap(zm.T, annot=True, fmt=".2f", cmap=CMAP_DIV, center=0, ax=ax)
            ax.set_title("Rata-rata fitur per kelas (z-score antar kelas)")
            show(fig)
    cats = types["kategorikal"] + types["biner"]
    if cats:
        st.subheader("Proporsi kategori per kelas (%)")
        c = st.selectbox("Atribut kategorikal", cats, key="agg_cat")
        st.dataframe((pd.crosstab(df[tg], df[c], normalize="index") * 100).round(2))
    st.subheader("Pivot table")
    allc = list(df.columns)
    cols = st.columns(4)
    val = cols[0].selectbox("Nilai", num_opts or allc, key="pv_val")
    idx = cols[1].selectbox("Baris", [c for c in allc if c != val], key="pv_idx")
    col = cols[2].selectbox("Kolom", [c for c in allc if c not in (val, idx)], key="pv_col")
    fn = cols[3].selectbox("Fungsi", ["mean", "median", "std", "min", "max", "count"], key="pv_fn")
    try:
        st.dataframe(pd.pivot_table(df, values=val, index=idx, columns=col, aggfunc=fn).round(3))
    except Exception as e:
        st.info(f"Pivot tidak dapat dibuat: {e}")


def page_preprocessing(df, cfg):
    page_head("Preprocessing", "Bersihkan dan siapkan data langkah demi langkah sebelum dipakai melatih model.")
    state, X, y, rep = run_prep(df, cfg["target"], cfg["drop"], cfg["do_outlier"], cfg["do_transform"])
    types = state["types"]
    _tot_out = int(rep["outlier"]["total"].sum()) if not rep["outlier"].empty else 0
    st.caption("Urutan: missing value → duplikat → outlier → transformasi → encoding → (split) → SMOTE → Min-Max.")

    with step(1, "Missing value", f"{int(rep['missing'].sum())} nilai kosong", "Nilai kosong diimputasi: median untuk numerik, modus untuk kategorikal."):
        mv = pd.DataFrame({"missing": rep["missing"], "persen(%)": (rep["missing"] / rep["n_awal"] * 100).round(3)})
        tot = int(rep["missing"].sum())
        if tot == 0:
            st.success("Tidak ada nilai kosong pada semua kolom, jadi tidak perlu imputasi.")
            with st.expander("Rincian per kolom"):
                st.dataframe(mv)
        else:
            st.dataframe(mv[mv["missing"] > 0])
            st.write(f"Total {tot} nilai kosong → diimputasi (median untuk numerik, modus untuk kategorikal).")
    with step(2, "Duplikat", f"{rep['n_dup']} baris duplikat", "Baris yang sama persis dihapus agar tidak memberi bobot berlebih."):
        st.write(f"Baris duplikat: **{rep['n_dup']}**. Baris setelah pembersihan: **{rep['n_akhir']}** (awal {rep['n_awal']}).")
    with step(3, "Outlier", f"{_tot_out} outlier", "Nilai di luar batas IQR dibatasi (capping) ke batas terdekat."):
        st.latex(r"\text{batas} = Q_1 - 1.5\,IQR \;\; \text{dan} \;\; Q_3 + 1.5\,IQR")
        if rep["outlier"].empty:
            st.write("Tidak ada atribut kontinu.")
        else:
            st.dataframe(rep["outlier"].round(4))
            tot = int(rep["outlier"]["total"].sum())
            st.write(f"Total outlier (IQR): **{tot}**. " +
                     ("Ditangani dengan capping/winsorizing ke batas IQR (jumlah baris tetap)." if cfg["do_outlier"] and tot
                      else "Tidak ada data yang diubah."))
            col = st.selectbox("Lihat sebelum/sesudah", rep["outlier"].index.tolist(), key="out_col")
            fig, ax = plt.subplots(1, 2, figsize=(12, 3))
            sns.boxplot(x=rep["X0"][col], ax=ax[0], color="#E8A598")
            ax[0].set_title("Sebelum")
            sns.boxplot(x=rep["Xc"][col], ax=ax[1], color="#9DC3D1")
            ax[1].set_title("Sesudah capping" if cfg["do_outlier"] else "Tanpa penanganan")
            plt.tight_layout()
            show(fig)
    with step(4, "Transformasi skewness", f"{len(state['transform'])} kolom diubah", "Sebaran yang miring dirapikan dengan log1p."):
        st.write("Aturan: skew > 0,75 → log1p(x); skew < −0,75 → −log1p(max − x).")
        st.dataframe(rep["skew"])
    with step(5, "Encoding kategorikal", f"{X.shape[1]} kolom akhir", "Dilakukan sebelum SMOTE dan Min-Max karena keduanya hanya memproses angka."):
        st.write("Biner → 0/1, ordinal → kode berurutan, nominal → one-hot (drop_first). "
                 "Dilakukan sebelum SMOTE dan scaling karena keduanya hanya bisa memproses angka.")
        if rep["enc"].empty:
            st.write("Tidak ada atribut kategorikal.")
        else:
            st.dataframe(rep["enc"])
        a, b = st.columns(2)
        a.caption("Sebelum")
        a.dataframe(rep["raw_head"])
        b.caption(f"Sesudah ({X.shape[1]} kolom)")
        b.dataframe(rep["X_head"])

    step_head(6, "SMOTE dan Min-Max", "siap diunduh", "Kelas diseimbangkan lalu semua fitur diskalakan ke rentang 0 sampai 1.")
    st.info("File ini memakai SMOTE & scaling pada seluruh data agar menjadi satu dataset bersih. "
            "Untuk melatih model, aplikasi memisahkan train/test lebih dulu agar tidak terjadi kebocoran data.")
    dfu, dfs, before, after = build_clean(X, y, tuple(state["classes"]), cfg["use_smote"], cfg["seed"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].bar([label_of(cfg["target"], state["classes"][i]) for i in before.index], before.values, color=class_colors([state["classes"][i] for i in before.index], cfg["target"]))
    ax[0].set_title("Sebelum SMOTE")
    ax[1].bar([label_of(cfg["target"], state["classes"][i]) for i in after.index], after.values, color=class_colors([state["classes"][i] for i in after.index], cfg["target"]))
    ax[1].set_title("Sesudah SMOTE" if cfg["use_smote"] else "SMOTE dimatikan")
    plt.tight_layout()
    show(fig)
    chk = pd.DataFrame({"nilai": {"Ukuran data akhir": str(dfs.shape),
                                  "Missing value": int(dfs.isnull().sum().sum()),
                                  "Duplikat": int(dfs.duplicated().sum()),
                                  "Kolom non-numerik (fitur)": 0,
                                  "Rentang fitur": f"{dfs.drop(columns='target').min().min():.2f} – {dfs.drop(columns='target').max().max():.2f}"}})
    st.write("Pemeriksaan akhir")
    st.dataframe(chk.astype(str))
    c1, c2 = st.columns(2)
    c1.download_button("Unduh data bersih (Min-Max)", dfs.to_csv(index=False).encode(), "ckd_clean_preprocessed.csv", "text/csv")
    c2.download_button("Unduh data bersih (tanpa scaling)", dfu.to_csv(index=False).encode(), "ckd_clean_unscaled.csv", "text/csv")


def render_results(res, df, state):
    cfg, mcfg, tg = res["cfg"], res["mcfg"], res["cfg"]["target"]
    labels = [label_of(tg, c) for c in res["classes"]]
    m = res["metrics"]
    tabs = st.tabs(["Ringkasan", "Cross-validation", "Evaluasi", "Analisis AdaBoost", "Cara kerja SAMME"])

    with tabs[0]:
        c = st.columns(5)
        c[0].metric("Accuracy", f"{m['Accuracy']:.4f}")
        c[1].metric("Balanced Acc", f"{m['Balanced Accuracy']:.4f}")
        c[2].metric("F1 (macro)", f"{m['F1 (macro)']:.4f}")
        c[3].metric("ROC-AUC", "-" if np.isnan(m["ROC-AUC (OvR macro)"]) else f"{m['ROC-AUC (OvR macro)']:.4f}")
        c[4].metric("Cohen's Kappa", f"{m['Cohen' + chr(39) + 's Kappa']:.4f}")
        bp = res["best_params"]
        st.write(f"**Parameter model:** n_estimators = {bp['clf__n_estimators']}, learning_rate = {bp['clf__learning_rate']}, "
                 f"max_depth = {bp['clf__estimator__max_depth']}" + (" (hasil tuning)" if mcfg["tune"] else ""))
        st.write(f"**Split:** {res['n_train']} latih / {res['n_test']} uji "
                 f"({(1 - cfg['test_size']) * 100:.0f}:{cfg['test_size'] * 100:.0f}, stratified) · "
                 f"SMOTE hanya pada data latih: {'ya (k=' + str(res['k']) + ')' if res['use_smote'] else 'tidak'}")
        st.write(f"Akurasi train = {res['acc_train']:.4f} · akurasi test = {m['Accuracy']:.4f}")
        st.dataframe(res["split"].rename(index=lambda i: label_of(tg, res["classes"][i])))

        st.subheader("Ringkasan semua skema validasi")
        rows = {"CV training (validasi)": [res["cv_train"]["val_accuracy"].mean(), res["cv_train"]["val_balanced_acc"].mean(), res["cv_train"]["val_f1_macro"].mean()],
                "Hold-out test": [m["Accuracy"], m["Balanced Accuracy"], m["F1 (macro)"]],
                "CV data testing": [res["cv_test"]["accuracy"].mean(), res["cv_test"]["balanced_acc"].mean(), res["cv_test"]["f1_macro"].mean()]}
        if "cv_all" in res:
            rows["CV seluruh data"] = [res["cv_all"]["accuracy"].mean(), res["cv_all"]["balanced_acc"].mean(), res["cv_all"]["f1_macro"].mean()]
        summ = pd.DataFrame(rows, index=["Accuracy", "Balanced Acc", "F1-macro"])
        st.dataframe(summ.round(4))
        st.caption("Angka antar skema yang berdekatan menandakan model konsisten.")

        st.subheader("Perbandingan dengan baseline")
        st.dataframe(res["baseline"].round(4))
        fig, ax = plt.subplots(figsize=(9, 3.6))
        res["baseline"].plot(kind="bar", ax=ax, rot=10, color=SEQ3)
        ax.set_ylim(0, 1.05)
        show(fig)

        st.subheader("Unduh")
        buf = io.BytesIO()
        joblib.dump({"model": res["model"], "prep": state, "classes": res["classes"], "target": tg}, buf)
        d1, d2, d3 = st.columns(3)
        d1.download_button("Model (.joblib)", buf.getvalue(), "adaboost_ckd_model.joblib")
        d2.download_button("Metrik (.csv)", pd.Series(m, name="nilai").round(4).to_csv().encode(), "metrik_adaboost.csv")
        pr = pd.DataFrame({"aktual": [res["classes"][i] for i in res["y_te"]], "prediksi": [res["classes"][i] for i in res["y_pred"]]})
        d3.download_button("Prediksi data uji (.csv)", pr.assign(benar=pr.aktual == pr.prediksi).to_csv(index=False).encode(), "prediksi_data_uji.csv")
        st.caption("Memakai model: `b = joblib.load('adaboost_ckd_model.joblib')`; data mentah diproses dengan b['prep'] "
                   "(fungsi apply_prep di app.py), lalu `b['model'].predict(X)`.")

    with tabs[1]:
        st.subheader(f"CV pada data training ({cfg['folds']}-fold stratified)")
        st.write("Tiap iterasi: K−1 fold melatih (SMOTE + Min-Max dipasang ulang di dalam fold), 1 fold validasi tanpa data sintetis.")
        ct = res["cv_train"]
        st.dataframe(ct.round(4))
        st.dataframe(pd.DataFrame({"mean": ct.mean(), "std": ct.std(), "min": ct.min(), "max": ct.max()}).round(4))
        gap = ct["train_accuracy"].mean() - ct["val_accuracy"].mean()
        st.write(f"Gap akurasi train − validasi = **{gap:.4f}** ({'indikasi overfitting' if gap > 0.05 else 'overfitting rendah'}; ambang 0,05).")
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
        for a, (kt_, kv, j) in zip(ax, [("train_accuracy", "val_accuracy", "Akurasi"), ("train_f1_macro", "val_f1_macro", "F1-macro")]):
            a.plot(ct.index, ct[kt_], "o-", label="Train")
            a.plot(ct.index, ct[kv], "s-", label="Validasi")
            a.set_xticks(ct.index)
            a.set_xlabel("Fold")
            a.set_title(j)
            a.legend()
        plt.tight_layout()
        show(fig)

        st.subheader("CV pada data testing")
        st.write("Model tidak dilatih ulang: data uji dibagi K fold berstrata dan dinilai per fold. Bootstrap (1000×) memberi CI 95%.")
        cte = res["cv_test"]
        st.dataframe(cte.round(4))
        mc = ["accuracy", "balanced_acc", "precision_macro", "recall_macro", "f1_macro"]
        tk = stats.t.ppf(0.975, df=cfg["folds"] - 1)
        sm = pd.DataFrame({"mean": cte[mc].mean(), "std": cte[mc].std()})
        sm["CI95_bawah"] = sm["mean"] - tk * sm["std"] / np.sqrt(cfg["folds"])
        sm["CI95_atas"] = sm["mean"] + tk * sm["std"] / np.sqrt(cfg["folds"])
        st.dataframe(sm.round(4))
        st.write(f"Bootstrap CI 95%: akurasi [{np.percentile(res['boot_acc'], 2.5):.4f}, {np.percentile(res['boot_acc'], 97.5):.4f}] · "
                 f"F1-macro [{np.percentile(res['boot_f1'], 2.5):.4f}, {np.percentile(res['boot_f1'], 97.5):.4f}]")
        st.caption("CI t-distribusi dari fold kecil bisa melewati 1,0; CI bootstrap lebih masuk akal untuk metrik yang dibatasi 0–1.")
        fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
        cte[mc].plot(kind="bar", ax=ax[0], rot=0, color=SEQ5)
        ax[0].set_ylim(0, 1.05)
        ax[0].legend(fontsize=7)
        sns.histplot(res["boot_acc"], kde=True, ax=ax[1])
        ax[1].axvline(np.percentile(res["boot_acc"], 2.5), color="#D8692B", ls="--")
        ax[1].axvline(np.percentile(res["boot_acc"], 97.5), color="#D8692B", ls="--")
        ax[1].set_title("Akurasi bootstrap")
        plt.tight_layout()
        show(fig)
        if "cv_all" in res:
            st.subheader("CV seluruh data")
            st.dataframe(res["cv_all"].round(4))
            st.dataframe(pd.DataFrame({"mean": res["cv_all"].mean(), "std": res["cv_all"].std()}).round(4))

    with tabs[2]:
        rec = [float(res["report"].loc[lb, "recall"]) for lb in labels]
        st.subheader("Recall per stadium")
        st.markdown(ribbon_html(res["classes"], tg, vals=rec), unsafe_allow_html=True)
        st.caption("Persentase pasien tiap stadium yang berhasil dikenali model pada data uji.")
        st.subheader("Metrik lengkap (data uji)")
        st.dataframe(pd.Series(m, name="nilai").round(4).to_frame())
        st.subheader("Classification report per kelas")
        st.dataframe(res["report"])
        st.subheader("Confusion matrix")
        cm = res["cm"]
        cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap=CMAP_SEQ, xticklabels=labels, yticklabels=labels, cbar=False, ax=ax[0])
        ax[0].set_title("Jumlah (baris = aktual, kolom = prediksi)")
        sns.heatmap(cmn, annot=True, fmt=".2f", cmap=CMAP_SEQ, xticklabels=labels, yticklabels=labels, cbar=False, ax=ax[1])
        ax[1].set_title("Dinormalisasi per kelas aktual")
        plt.tight_layout()
        show(fig)

        st.subheader("TP, FP, FN, dan TN per stadium")
        st.write("Target ini punya banyak kelas, sehingga tiap stadium dianggap kelas **positif** dan stadium lainnya **negatif** "
                 "(one-vs-rest). Pada target dua kelas, angkanya sama dengan yang terbaca langsung dari confusion matrix.")
        _k = len(labels)
        _m = multilabel_confusion_matrix(res["y_te"], res["y_pred"], labels=list(range(_k)))
        _tn, _fp, _fn, _tp = _m[:, 0, 0], _m[:, 0, 1], _m[:, 1, 0], _m[:, 1, 1]

        def _div(a, b):
            return np.where(b > 0, a / np.maximum(b, 1), np.nan)

        ovr = pd.DataFrame({"TP": _tp, "FP": _fp, "FN": _fn, "TN": _tn,
                            "Sensitivitas (recall)": _div(_tp, _tp + _fn), "Spesifisitas": _div(_tn, _tn + _fp),
                            "Presisi": _div(_tp, _tp + _fp), "NPV": _div(_tn, _tn + _fn)}, index=labels)
        st.dataframe(ovr.round(4))
        t = st.columns(4)
        t[0].metric("Total TP (prediksi benar)", int(_tp.sum()))
        t[1].metric("Total FP", int(_fp.sum()))
        t[2].metric("Total FN", int(_fn.sum()))
        t[3].metric("Spesifisitas rata-rata", f"{np.nanmean(_div(_tn, _tn + _fp)):.4f}")
        st.caption("Dalam one-vs-rest, setiap kesalahan prediksi dihitung sekali sebagai FP (untuk stadium yang salah diprediksi) "
                   "dan sekali sebagai FN (untuk stadium yang sebenarnya), sehingga total FP = total FN.")
        fig, ax = plt.subplots(figsize=(9, 3.6))
        xs = np.arange(_k)
        ax.bar(xs - 0.27, _tp, 0.27, label="TP", color="#3F9B6B")
        ax.bar(xs, _fp, 0.27, label="FP", color="#E2A62E")
        ax.bar(xs + 0.27, _fn, 0.27, label="FN", color="#A93545")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_title("TP, FP, dan FN per stadium (data uji)")
        ax.legend()
        plt.tight_layout()
        show(fig)
        with st.expander("Rumus"):
            st.latex(r"\text{Sensitivitas} = \frac{TP}{TP+FN}\quad \text{Spesifisitas} = \frac{TN}{TN+FP}")
            st.latex(r"\text{Presisi} = \frac{TP}{TP+FP}\quad \text{NPV} = \frac{TN}{TN+FN}")
            st.write("TP: stadium benar dikenali. FP: stadium lain salah dikenali sebagai stadium ini. "
                     "FN: stadium ini salah dikenali sebagai stadium lain. TN: bukan stadium ini dan memang tidak diprediksi sebagai stadium ini.")

    with tabs[3]:
        if "grid" in res:
            st.subheader("Hasil tuning (GridSearchCV, F1-macro)")
            st.dataframe(res["grid"].head(15).round(4))
        ae = res["alpha_eps"]
        fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
        ax[0].plot(range(1, len(res["staged_train"]) + 1), res["staged_train"], label="Train")
        ax[0].plot(range(1, len(res["staged_test"]) + 1), res["staged_test"], label="Test")
        ax[0].set_xlabel("Jumlah estimator")
        ax[0].set_title("Akurasi vs jumlah estimator")
        ax[0].legend()
        ax[1].plot(ae.index, ae["epsilon"], color="#D8692B")
        ax[1].set_title("Error berbobot (ε) tiap estimator")
        ax[2].plot(ae.index, ae["alpha"], color="#3F9B6B")
        ax[2].set_title("Bobot suara (α) tiap estimator")
        plt.tight_layout()
        show(fig)
        topn = st.slider("Jumlah fitur teratas", 5, min(30, len(res["fi"])), min(15, len(res["fi"])), key="topn")
        fig, ax = plt.subplots(figsize=(8, 0.34 * topn + 1))
        sns.barplot(x=res["fi"].head(topn).values, y=res["fi"].head(topn).index, ax=ax, color="#1D5C7A")
        ax.set_title("Feature importance")
        show(fig)
        if res["fi"].index[0] == "gfr" and res["fi"].iloc[0] > 0.3:
            st.warning("'gfr' mendominasi importance. Stadium CKD ditentukan dari GFR, jadi skor tinggi sebagian berasal dari aturan klinis itu. "
                       "Coba aktifkan 'Buang fitur gfr' untuk melihat kemampuan fitur lain.")

    with tabs[4]:
        st.markdown("AdaBoost multikelas (**SAMME**) dengan *K* kelas:")
        st.latex(r"w_i = \tfrac{1}{N}")
        st.latex(r"\varepsilon_t = \frac{\sum_i w_i\,[h_t(x_i)\neq y_i]}{\sum_i w_i}")
        st.latex(r"\alpha_t = \eta\left(\ln\frac{1-\varepsilon_t}{\varepsilon_t} + \ln(K-1)\right)")
        st.latex(r"w_i \leftarrow w_i\, e^{\alpha_t [h_t(x_i)\neq y_i]} \;\;\text{lalu dinormalisasi}")
        st.latex(r"H(x) = \arg\max_k \sum_t \alpha_t\,[h_t(x)=k]")
        st.write("Contoh 5 iterasi pertama dengan decision stump pada data latih (SMOTE + Min-Max):")
        st.dataframe(res["manual"])
        st.caption("Sampel yang salah ditebak mendapat bobot lebih besar, sehingga learner berikutnya fokus pada sampel sulit.")


def page_model(df, cfg):
    page_head("Model AdaBoost", "Latih AdaBoost, periksa kestabilannya dengan cross-validation, lalu unduh modelnya.")
    state, X, y, rep = run_prep(df, cfg["target"], cfg["drop"], cfg["do_outlier"], cfg["do_transform"])
    st.write(f"Fitur setelah preprocessing: **{X.shape[1]}** · sampel: **{len(X)}** · kelas: **{len(state['classes'])}**")
    st.caption("Alur: split stratified → (di dalam pipeline) SMOTE hanya pada data latih → Min-Max → AdaBoost.")

    with st.container(border=True):
        st.markdown("#### Pengaturan model")
        c = st.columns(3)
        tune = st.checkbox("Tuning otomatis (GridSearchCV)", value=False, key="tune",
                           help="Lebih lama: setiap kombinasi dilatih × jumlah fold.")
        if tune:
            g1, g2, g3 = st.columns(3)
            g_n = g1.multiselect("n_estimators", [25, 50, 100, 200, 300], [50, 100, 200], key="g_n")
            g_lr = g2.multiselect("learning_rate", [0.1, 0.3, 0.5, 1.0], [0.5, 1.0], key="g_lr")
            g_d = g3.multiselect("max_depth", [1, 2, 3, 4, 5], [2, 3], key="g_d")
            ncomb = len(g_n) * len(g_lr) * len(g_d)
            st.caption(f"{ncomb} kombinasi × {cfg['folds']} fold = {ncomb * cfg['folds']} pelatihan.")
            n, lr, depth = 100, 1.0, 1
        else:
            n = c[0].slider("n_estimators", 10, 500, 200, 10, key="m_n")
            lr = c[1].select_slider("learning_rate", [0.05, 0.1, 0.3, 0.5, 1.0, 1.5], 1.0, key="m_lr")
            depth = c[2].slider("max_depth (weak learner)", 1, 6, 3, key="m_d")
            g_n = g_lr = g_d = []
            if depth == 1:
                st.info("Stump (depth=1) hanya memisahkan dua kelompok sehingga lemah untuk target banyak kelas; coba depth 2–3.")
        cv_all = st.checkbox("Sertakan CV pada seluruh data", value=True, key="cv_all_chk")
        mcfg = {"tune": tune, "n": n, "lr": lr, "depth": depth, "g_n": g_n, "g_lr": g_lr, "g_d": g_d, "cv_all": cv_all}

    if st.button("Latih model", type="primary", key="train_btn"):
        if tune and not (g_n and g_lr and g_d):
            st.error("Pilih minimal satu nilai untuk tiap parameter grid.")
        else:
            try:
                with st.spinner("Melatih model, cross-validation, dan evaluasi..."):
                    res = train_model(X, y, cfg, mcfg, state["classes"])
                st.session_state["result"] = res
                st.session_state["state"] = state
                st.session_state["sig"] = (cfg, mcfg)
            except Exception as e:
                st.error(f"Gagal melatih: {e}")
    res = st.session_state.get("result")
    if res is None:
        st.info("Atur parameter lalu klik **Latih model**.")
        return
    if st.session_state.get("sig") != (cfg, mcfg):
        st.warning("Pengaturan berubah sejak pelatihan terakhir. Klik **Latih model** untuk memperbarui hasil di bawah.")
    render_results(res, df, st.session_state["state"])


def page_prediksi(df, cfg):
    page_head("Prediksi", "Masukkan hasil laboratorium satu pasien, atau unggah banyak data sekaligus, untuk memperkirakan stadium CKD.")
    res, state = st.session_state.get("result"), st.session_state.get("state")
    if res is None:
        st.markdown(
            '<div class="res empty"><div><span class="chip" style="background:#C3D0D7;color:#1B2B34">Belum ada model</span>'
            '<div class="big">Latih model dulu</div><p class="desc">Buka menu Model AdaBoost, atur parameter, lalu klik Latih model. '
            'Setelah itu form prediksi muncul di sini.</p></div>' + gauge_svg(list(range(6)), "ckd_stage") + '</div>',
            unsafe_allow_html=True)
        return
    tg = res["cfg"]["target"]
    classes = res["classes"]
    st.caption("Hasil ini berasal dari model statistik untuk pembelajaran, bukan diagnosis medis.")

    def predict_frame(raw):
        return res["model"].predict_proba(apply_prep(raw, state))

    tab1, tab2 = st.tabs(["Satu pasien", "Banyak data dari file"])
    with tab1:
        ui, types = state["ui"], state["types"]
        lab_cols = [c for c in state["raw_cols"] if c in types["kontinu"] + types["diskret"]]
        other_cols = [c for c in state["raw_cols"] if c not in lab_cols]

        def field(c, box):
            u = ui[c]
            if u["kind"] == "cat" or u.get("options"):
                return box.selectbox(c, u["options"], key=f"in_{c}")
            if u["int"]:
                return box.number_input(c, value=int(round(u["median"])), step=1, key=f"in_{c}",
                                        help=f"Rentang data: {u['min']:.0f} – {u['max']:.0f}")
            return box.number_input(c, value=float(round(u["median"], 3)), format="%.3f", key=f"in_{c}",
                                    help=f"Rentang data: {u['min']:.3f} – {u['max']:.3f}")

        with st.form("form_pred"):
            vals = {}
            if lab_cols:
                st.markdown("#### Hasil laboratorium dan pengukuran")
                cols = st.columns(3)
                for i, c in enumerate(lab_cols):
                    vals[c] = field(c, cols[i % 3])
            if other_cols:
                st.markdown("#### Gaya hidup, riwayat, dan kelompok")
                cols = st.columns(3)
                for i, c in enumerate(other_cols):
                    vals[c] = field(c, cols[i % 3])
            go = st.form_submit_button("Prediksi stadium", type="primary")
        if go:
            pr = predict_frame(pd.DataFrame([vals])[state["raw_cols"]])[0]
            top = int(np.argmax(pr))
            lab = classes[top]
            stage = tg == "ckd_stage" and lab in STAGE_COLORS
            sc = STAGE_COLORS[lab] if stage else PRIMARY
            sf = STAGE_TEXT[lab] if stage else "#FFFFFF"
            desc = STAGE_DESC.get(lab, "") if stage else ""
            kid, fn_txt = "", ""
            if stage:
                pct, txt = STAGE_FN[lab]
                kid = f'<span class="kk">{kidney_icon_svg(pct, sc, "res")}</span>'
                fn_txt = f'<p class="desc">Perkiraan sisa fungsi filtrasi ginjal: {txt}.</p>'
            st.markdown(
                f'<div class="res" style="--sc:{sc};--sf:{sf}"><div><span class="chip">Hasil prediksi</span>'
                f'<div class="big">{kid}{label_of(tg, lab)}</div><p class="desc">{desc}</p>{fn_txt}'
                f'<p class="desc">Skor relatif model {pr[top] * 100:.1f}% (skor tertinggi kedua {np.sort(pr)[-2] * 100:.1f}%).</p></div>'
                f'{gauge_svg(classes, tg, top) if stage else ""}</div>'
                + ribbon_html(classes, tg, probs=pr, top=top), unsafe_allow_html=True)
            st.caption("Persentase adalah skor relatif AdaBoost dan tidak terkalibrasi, sehingga cenderung datar. "
                       "Gunakan untuk membandingkan antar stadium, bukan sebagai peluang absolut.")
            with st.expander("Rincian skor per stadium"):
                st.dataframe((pd.DataFrame({"probabilitas (%)": pr * 100}, index=[label_of(tg, c) for c in classes])).round(2))
    with tab2:
        st.write("Unggah file dengan kolom fitur yang sama seperti dataset. Kolom target boleh ada atau tidak.")
        up = st.file_uploader("File data baru", type=["csv", "tsv", "xlsx", "xls"], key="batch_up")
        if up is not None:
            new = read_table(up.getvalue(), up.name)
            miss = [c for c in state["raw_cols"] if c not in new.columns]
            if miss:
                st.error(f"Kolom berikut tidak ada di file: {miss}. Tambahkan kolom tersebut lalu unggah ulang.")
            else:
                pr = predict_frame(new)
                out = new.copy()
                out["prediksi"] = [classes[i] for i in pr.argmax(axis=1)]
                out["skor_relatif(%)"] = (pr.max(axis=1) * 100).round(2)
                st.dataframe(out.head(100))
                st.download_button("Unduh hasil prediksi", out.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")


# ------------------------------------------------------------------ navigasi
PAGES = ["Dataset", "Atribut dan sebaran", "Korelasi", "Agregasi", "Preprocessing", "Model AdaBoost", "Prediksi"]
inject_css()
bg_fx()
with st.sidebar:
    mini = "".join(f'<i style="background:{STAGE_COLORS[k]};--i:{k}"></i>' for k in range(6))
    st.markdown(f'<div class="brand"><div class="mini">{mini}</div><b>Stadium CKD</b><small>Klasifikasi dengan AdaBoost</small></div>',
                unsafe_allow_html=True)
    page = st.radio("Menu", PAGES, key="page", label_visibility="collapsed")
sidebar_data()
FX_LEVELS = {"Blur sedang": (4, 0.9), "Blur kuat": (9, 0.85), "Tajam": (0, 1.0), "Mati": (0, 0)}
with st.sidebar:
    fx_level = st.selectbox("Latar animasi", list(FX_LEVELS), key="fx_level",
                            help="Blur membuat konten utama lebih mudah dibaca. Pilih 'Mati' bila komputer terasa berat.")
_blur, _op = FX_LEVELS[fx_level]
st.markdown(f"<style>:root{{--fx-blur:{_blur}px;--fx-op:{_op};}}" + (".fx{display:none !important;}" if fx_level == "Mati" else "") + "</style>",
            unsafe_allow_html=True)
df_main = st.session_state.get("df")
if df_main is None:
    if page == PAGES[0]:
        hero(None, None)
        st.info("Unggah file lewat tombol di sidebar, atau ganti sumber ke **Dataset contoh** untuk mencoba aplikasinya.")
    else:
        st.info("Muat dataset terlebih dahulu di sidebar.")
    st.stop()

cfg_main = sidebar_settings(df_main)
if cfg_main["target"] not in df_main.columns:
    st.error("Kolom target tidak ditemukan pada dataset.")
    st.stop()

if page == PAGES[0]:
    page_dataset(df_main, cfg_main)
elif page == PAGES[1]:
    page_atribut(df_main, cfg_main)
elif page == PAGES[2]:
    page_korelasi(df_main, cfg_main)
elif page == PAGES[3]:
    page_agregasi(df_main, cfg_main)
elif page == PAGES[4]:
    page_preprocessing(df_main, cfg_main)
elif page == PAGES[5]:
    page_model(df_main, cfg_main)
else:
    page_prediksi(df_main, cfg_main)
