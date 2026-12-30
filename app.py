# -*- coding: utf-8 -*-
"""Streamlit Community Cloud · Python 3.11 · 仓库入口 app.py · 仅供科研。"""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from html import escape
from math import isfinite

import joblib
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV

st.set_page_config(page_title="术后第1日 VTE 风险计算器", layout="wide",
                   initial_sidebar_state="collapsed")
MODEL_PATH = Path(__file__).resolve().with_name("RF_Calibrated.pkl")
# 仅加载随程序核对过的可信模型；不要从网页上传或读取陌生来源的 pickle。
EXPECTED_SHA256 = "bcccd61e3a96adc1c158bb8ddb323cd60189fe79b82578a99180c8cef6ce2d52"
FEATURES = ["SMD", "SMI", "age", "dimer", "albumin", "FIB", "CYFRA211"]
# 标签、小数位。输入顺序独立于训练顺序。实验室指标按训练时的单位输入。
FIELDS = {
    "age": ("年龄（岁）", 0),
    "SMI": ("SMI（cm²/m²）", 2),
    "SMD": ("SMD（HU）", 2),
    "FIB": ("纤维蛋白原 FIB（g/L）", 3),
    "albumin": ("白蛋白 ALB（g/L）", 2),
    "CYFRA211": ("CYFRA21-1（ng/mL）", 3),
    "dimer": ("D-二聚体（mg/L）", 3),
}

@st.cache_resource(show_spinner=False)
def load_model(model_stamp):
    if not MODEL_PATH.is_file():
        raise ValueError("仓库中 app.py 同级目录缺少 RF_Calibrated.pkl，请检查文件名和大小写。")
    raw = MODEL_PATH.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED_SHA256:
        raise ValueError("模型文件与已核对的版本不一致。请使用压缩包中的 RF_Calibrated.pkl。")
    model = joblib.load(BytesIO(raw))
    if not isinstance(model, CalibratedClassifierCV) or model.method != "sigmoid":
        raise ValueError("模型缺少所需的 Sigmoid 校准。")
    if list(model.feature_names_in_) != FEATURES or set(model.classes_) != {0, 1}:
        raise ValueError("模型的输入列或结局编码不匹配。")
    return model

def predict(data):
    model = load_model(MODEL_PATH.stat().st_mtime_ns)
    # 管道内置 StandardScaler 和校准器，不额外进行变换。
    x = pd.DataFrame([data], columns=FEATURES, dtype=float)
    p = float(model.predict_proba(x)[0, list(model.classes_).index(1)])
    if not isfinite(p) or not 0 <= p <= 1:
        raise ValueError("模型返回的概率无效。")
    return p

def clear_result():
    st.session_state.pop("probability", None)
    st.session_state.pop("message", None)

def reset():
    for name in FIELDS:
        st.session_state[name] = ""
    clear_result()

def parse_values():
    result = {}
    for key, (label, digits) in FIELDS.items():
        text = st.session_state[key].strip()
        if not text:
            raise ValueError("请填写全部7项指标。")
        try:
            x = float(text)
        except (ValueError, OverflowError):
            raise ValueError(f"请核对{label}，仅输入数值。") from None
        if not isfinite(x):
            raise ValueError(f"请核对{label}。")
        if key == "age" and (x < 18 or not x.is_integer() or x > 120):
            raise ValueError("年龄请输入18至120之间的整数。")
        if key == "SMD" and not -29 <= x <= 150:
            raise ValueError("SMD 超出本研究肌肉分割范围（−29～150 HU）。")
        if key in ("SMI", "albumin") and x <= 0:
            raise ValueError(f"{label}须大于0。")
        if key in ("dimer", "FIB", "CYFRA211") and x < 0:
            raise ValueError(f"{label}不能为负值。")
        result[key] = x
    return result

def calculate():
    clear_result()
    try:
        data = parse_values()
        st.session_state.probability = predict(data)
    except FileNotFoundError:
        st.session_state.message = "请将 RF_Calibrated.pkl 放在 app.py 同一目录。"
    except ValueError as e:
        st.session_state.message = str(e)
    except Exception:
        st.session_state.message = "无法运行模型。请使用 Python 3.11 并按 requirements.txt 安装依赖。"

st.markdown("""
<style>
:root,.stApp {color-scheme:light;}
.stApp input{caret-color:#14181d!important;-webkit-text-fill-color:#14181d!important;}
.stApp div[data-testid="stButton"] button[kind="primary"] p{color:white;}
.stApp div[data-testid="stButton"] button[kind="secondary"] p{color:#191d21;}
[data-testid="stAppViewContainer"],.stApp, [data-testid="stMain"]{background:#fff;color:#14181d;}
[data-testid="stHeader"],[data-testid="stToolbar"], #MainMenu,footer{display:none!important}
[data-testid="stMainBlockContainer"],.block-container{max-width:1370px;padding:35px 42px 24px;}
.stApp, .stApp p, .stApp input,.stApp button,.stApp label, .stApp div{
 font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC","Source Han Sans SC",Arial,sans-serif;}
[data-testid="stVerticalBlock"]{gap:0.8rem;}
.page-title{font-size:clamp(26px,3vw,39px);color:#101317;font-weight:700;line-height:1.4;}
.intro{font-size:clamp(15px,1.44vw,18px);line-height:1.7;color:#545d66;margin:8px 0 0;
 border-bottom:1px solid #a6abb1;padding:0 0 18px;}
.section{font-weight:700;color:#15191e;font-size:clamp(20px,2.05vw,26px);line-height:1.5;margin:17px 0 12px;}
.section.lab{margin-top:25px}
[data-testid="stTextInput"] label p{font-size:clamp(14px,1.35vw,17px);font-weight:500;color:#191d21;line-height:1.55;}
[data-testid="stTextInput"] label{margin-bottom:6px;}
[data-testid="stTextInput"] [data-baseweb="input"]{border-radius:4px;border:1px solid #9199a1;background:#fff;}
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within{border-color:#004689;box-shadow:0 0 0 1px #004689}
[data-testid="stTextInput"] [data-baseweb="base-input"],[data-testid="stTextInput"] input{
 background-color:#fff;color:#111820;font-size:18px;}
[data-testid="stTextInput"] input{min-height:46px;padding:8px 12px;}
[data-testid="stButton"] button{min-height:47px;border-radius:4px;margin-top:14px;}
[data-testid="stButton"] button p{font-size:18px;font-weight:600}
[data-testid="stButton"] button[kind="primary"]{color:#fff;background:#06488e;border:1px solid #06488e;}
[data-testid="stButton"] button[kind="primary"]:hover{background:#03366f;}
[data-testid="stButton"] button[kind="secondary"]{background:white;color:#191d21;border:1px solid #929ba3;}
[data-testid="stButton"] button[kind="secondary"]:hover{border-color:#06488e;color:#06488e;}
.result{border-left:1px solid #a6abb1;padding:1px 0 12px 32px;margin:10px 0 0 4px;}
.result>.section:first-child{margin-top:6px}.outcome{font-size:clamp(16px,1.6vw,20px);color:#161b21;margin-top:21px;}
.prob{font-size:clamp(40px,4vw,55px);color:#06488e;text-align:center;font-weight:600;
 padding:18px 0 4px;font-variant-numeric:tabular-nums;line-height:1.25;}
.hint{text-align:center;font-size:16px;line-height:1.6;color:#606871;min-height:26px;margin:7px 0 23px;}
.hint.error{color:#a72b21;}
.info{border-top:1px solid #a6abb1;padding:11px 0 7px;}
.item{display:flex;justify-content:space-between;align-items:baseline;gap:8px;padding:11px 0;
 border-bottom:1px solid #d4d8dc;color:#5b636c;font-size:clamp(14px,1.37vw,17px);line-height:1.5;}
.item:last-child{border-bottom:0;}
.item span:last-child{color:#15191e;text-align:right;}
.foot{border-top:1px solid #a6abb1;margin-top:13px;padding-top:11px;color:#636b73;font-size:15px;}
@media(max-width:900px){[data-testid="stMainBlockContainer"],.block-container{padding:24px 20px;}
.result{padding-left:15px;margin-left:0;}}
@media(max-width:640px){.result{border-left:0;border-top:1px solid #a6abb1;padding:14px 0;}
[data-testid="stButton"] button{margin-top:2px;}.section.lab{margin-top:10px;}}
</style>
<div class="page-title">非小细胞肺癌术后第1日VTE风险计算器</div>
<div class="intro">根据术前胸部CT及实验室检查结果，估计术后第1日下肢静脉超声检出DVT的概率。</div>
""", unsafe_allow_html=True)

def inputs(names):
    cols = st.columns(len(names),gap="medium")
    for col,key in zip(cols,names):
        col.text_input(FIELDS[key][0], key=key, on_change=clear_result,
                       autocomplete="off", max_chars=16)

left,right = st.columns([1.75,1], gap="large")
with left:
    st.markdown('<div class="section">年龄及T12水平骨骼肌参数</div>',unsafe_allow_html=True)
    inputs(["age","SMI","SMD"])
    st.markdown('<div class="section lab">术前实验室指标</div>',unsafe_allow_html=True)
    inputs(["FIB","albumin"])
    inputs(["CYFRA211","dimer"])
    run_col,reset_col,spacer=st.columns([1.1,1,0.55],gap="medium")
    run_col.button("计算风险",type="primary",on_click=calculate,use_container_width=True)
    reset_col.button("重置",on_click=reset,use_container_width=True)

with right:
    p=st.session_state.get("probability")
    error=st.session_state.get("message","")
    value="—" if p is None else f"{p:.2%}"
    hint=error or ("请输入全部7项指标后计算。" if p is None else "仅供科研，不作为诊疗依据。")
    st.markdown(f"""
<div class="result">
<div class="section">预测结果</div>
<div class="outcome">术后第1日VTE检出概率</div>
<div class="prob" role="status" aria-live="polite">{value}</div>
<div class="hint {'error' if error else ''}">{escape(hint)}</div>
<div class="section info">模型信息</div>
<div class="item"><span>研究人群</span><span>成人NSCLC手术患者</span></div>
<div class="item"><span>筛查时间</span><span>术后第1日</span></div>
<div class="item"><span>预测模型</span><span>随机森林（RF）</span></div>
<div class="item"><span>概率校准</span><span>Sigmoid校准</span></div>
</div>
""",unsafe_allow_html=True)
st.markdown('<div class="foot">仅供科研使用</div>',unsafe_allow_html=True)
