import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# ------------------------------------------------------------------
# 1. PAGE CONFIG & CLEAN BANKING CSS (Light YONO-Purple + Green Theme)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="CreditRisk Desk | Loan Default Underwriting",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F5F6FA !important;
        color: #0F172A !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    #MainMenu, footer { visibility: hidden; }

    .block-container {
        max-width: 920px !important;
        padding-top: 1.2rem !important;
        padding-bottom: 3rem !important;
    }

    /* Force crisp white card styling on st.container(border=True) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 14px 18px !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
    }

    /* Force light readable labels and clean inputs */
    label, [data-testid="stWidgetLabel"] p {
        color: #334155 !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
    }

    /* Slim YONO-inspired Purple Gradient Header */
    .bank-header {
        background: linear-gradient(90deg, #2B0954 0%, #5B1B6F 55%, #7B2869 100%);
        padding: 18px 26px;
        border-radius: 12px;
        color: #FFFFFF;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
        box-shadow: 0 4px 14px rgba(43, 9, 84, 0.14);
    }
    .bank-title { font-size: 20px; font-weight: 700; margin: 0; color: #FFFFFF; }
    .bank-sub { font-size: 12.5px; color: #E9D5FF; margin-top: 3px; }
    .bank-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(233, 213, 255, 0.35);
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 12.5px;
        font-weight: 600;
        color: #F3E8FF;
        white-space: nowrap;
    }

    .section-title { font-size: 19px; font-weight: 700; color: #0F172A; margin-bottom: 2px; }
    .section-desc { font-size: 13.5px; color: #64748B; margin-bottom: 14px; }

    /* Result Status Banners */
    .res-box-safe {
        background: #ECFDF5; border: 1px solid #86EFAC;
        border-radius: 12px; padding: 20px 22px;
    }
    .res-box-risk {
        background: #FEF2F2; border: 1px solid #FECACA;
        border-radius: 12px; padding: 20px 22px;
    }
    .res-kicker-safe { font-size: 11px; font-weight: 700; color: #166534; letter-spacing: 0.6px; }
    .res-kicker-risk { font-size: 11px; font-weight: 700; color: #991B1B; letter-spacing: 0.6px; }
    .res-headline-safe { font-size: 19px; font-weight: 800; color: #14532D; margin: 4px 0 8px 0; }
    .res-headline-risk { font-size: 19px; font-weight: 800; color: #7F1D1D; margin: 4px 0 8px 0; }
    .res-prob-safe { font-size: 40px; font-weight: 800; color: #15803D; line-height: 1.05; }
    .res-prob-risk { font-size: 40px; font-weight: 800; color: #DC2626; line-height: 1.05; }

    /* SHAP Reason Pill Rows */
    .reason-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 9px 0; border-bottom: 1px solid #F1F5F9; font-size: 13.5px;
    }
    .reason-name { font-weight: 600; color: #334155; }
    .pill-green {
        background: #DCFCE7; color: #166534; font-weight: 700;
        padding: 4px 10px; border-radius: 6px; font-size: 12.5px;
    }
    .pill-red {
        background: #FEE2E2; color: #991B1B; font-weight: 700;
        padding: 4px 10px; border-radius: 6px; font-size: 12.5px;
    }

    /* Clean Light Secondary Buttons (Stepper & Back) */
    div.stButton > button[kind="secondary"] {
        background-color: #ECEEF4 !important;
        color: #334155 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
        border-color: #94A3B8 !important;
    }

    /* Forest Green Primary Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #15803D 0%, #166534 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #14532D !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #166534 0%, #14532D 100%) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 2. LOAD SAVED MODEL ARTIFACTS
# ------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("loan_default_xgb_model.pkl")
    scaler = joblib.load("loan_scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    return model, scaler, feature_names

model, scaler, feature_names = load_artifacts()

# ------------------------------------------------------------------
# 3. PERSISTENT SESSION STATE
# ------------------------------------------------------------------
if "step" not in st.session_state:
    st.session_state.step = 1

if "policy" not in st.session_state:
    st.session_state.policy = "Conservative (0.50 Cutoff)"

if "form_data" not in st.session_state:
    st.session_state.form_data = {
        "Age": 38,
        "Education": "Bachelor's",
        "MaritalStatus": "Married",
        "HasDependents": "Yes",
        "Income": 82500,
        "EmploymentType": "Full-time",
        "MonthsEmployed": 60,
        "CreditScore": 710,
        "NumCreditLines": 2,
        "DTIRatio": 0.32,
        "HasMortgage": "No",
        "LoanAmount": 110000,
        "InterestRate": 9.4,
        "LoanTerm": 36,
        "LoanPurpose": "Home",
        "HasCoSigner": "Yes",
    }

fd = st.session_state.form_data

# ------------------------------------------------------------------
# 4. TOP HEADER BAR & POLICY TOGGLE
# ------------------------------------------------------------------
cutoff_val = 0.50 if "0.50" in st.session_state.policy else 0.65

st.markdown(
    f"""
    <div class="bank-header">
        <div>
            <div class="bank-title">CreditRisk Desk &nbsp;|&nbsp; Loan Default Underwriting</div>
            <div class="bank-sub">Tuned XGBoost (ROC-AUC 0.7604) &bull; Trained on 255,347 Records</div>
        </div>
        <div class="bank-badge">Active Cutoff: {cutoff_val:.2f}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_p1, col_p2 = st.columns([2.2, 1.3])
with col_p2:
    st.session_state.policy = st.selectbox(
        "Underwriting Policy Mode",
        ["Conservative (0.50 Cutoff)", "Balanced F1-Optimal (0.65 Cutoff)"],
        index=0 if "0.50" in st.session_state.policy else 1,
        label_visibility="collapsed",
    )
    cutoff_val = 0.50 if "0.50" in st.session_state.policy else 0.65

# ------------------------------------------------------------------
# 5. STEPPER NAVIGATION PILLS
# ------------------------------------------------------------------
step_labels = [
    (1, "1. Applicant Profile"),
    (2, "2. Income & Credit"),
    (3, "3. Loan & Evaluate"),
    (4, "4. Risk Report"),
]
nav_cols = st.columns(4)
for col, (s_num, s_txt) in zip(nav_cols, step_labels):
    with col:
        btn_type = "primary" if st.session_state.step == s_num else "secondary"
        if st.button(s_txt, type=btn_type, width="stretch"):
            st.session_state.step = s_num
            st.rerun()

# ------------------------------------------------------------------
# 6. FEATURE ENCODING & PREDICTION HELPER
# ------------------------------------------------------------------
def evaluate_borrower(data):
    edu_map = {"High School": 0, "Bachelor's": 1, "Master's": 2, "PhD": 3}
    yn_map = {"Yes": 1, "No": 0}

    row = {
        "Age": int(data["Age"]),
        "Income": float(data["Income"]),
        "LoanAmount": float(data["LoanAmount"]),
        "CreditScore": int(data["CreditScore"]),
        "MonthsEmployed": int(data["MonthsEmployed"]),
        "NumCreditLines": int(data["NumCreditLines"]),
        "InterestRate": float(data["InterestRate"]),
        "LoanTerm": int(data["LoanTerm"]),
        "DTIRatio": float(data["DTIRatio"]),
        "Education": edu_map[data["Education"]],
        "HasMortgage": yn_map[data["HasMortgage"]],
        "HasDependents": yn_map[data["HasDependents"]],
        "HasCoSigner": yn_map[data["HasCoSigner"]],
        "EmploymentType_Part-time": 1 if data["EmploymentType"] == "Part-time" else 0,
        "EmploymentType_Self-employed": 1 if data["EmploymentType"] == "Self-employed" else 0,
        "EmploymentType_Unemployed": 1 if data["EmploymentType"] == "Unemployed" else 0,
        "MaritalStatus_Married": 1 if data["MaritalStatus"] == "Married" else 0,
        "MaritalStatus_Single": 1 if data["MaritalStatus"] == "Single" else 0,
        "LoanPurpose_Business": 1 if data["LoanPurpose"] == "Business" else 0,
        "LoanPurpose_Education": 1 if data["LoanPurpose"] == "Education" else 0,
        "LoanPurpose_Home": 1 if data["LoanPurpose"] == "Home" else 0,
        "LoanPurpose_Other": 1 if data["LoanPurpose"] == "Other" else 0,
        "LoanToIncome": float(data["LoanAmount"]) / float(data["Income"]),
        "IncomePerMonthEmployed": float(data["Income"]) / (float(data["MonthsEmployed"]) + 1.0),
        "InterestBurden": float(data["LoanAmount"]) * float(data["InterestRate"]),
    }

    df_in = pd.DataFrame([row])[feature_names]
    X_scaled = scaler.transform(df_in)
    prob = float(model.predict_proba(X_scaled)[0, 1])

    dmat = xgb.DMatrix(X_scaled, feature_names=feature_names)
    shap_vals = model.get_booster().predict(dmat, pred_contribs=True)[0, :-1]

    friendly_map = {
        "InterestRate": f"Interest Rate ({data['InterestRate']:.1f}%)",
        "Age": f"Applicant Age ({data['Age']} yrs)",
        "MonthsEmployed": f"Job Tenure ({data['MonthsEmployed']} mos)",
        "LoanToIncome": f"Loan / Income ({row['LoanToIncome']:.2f}x)",
        "InterestBurden": f"Interest Burden (${row['InterestBurden']:,.0f})",
        "Income": f"Annual Income (${data['Income']:,})",
        "CreditScore": f"Credit Score ({data['CreditScore']})",
        "HasCoSigner": f"Co-Signer ({data['HasCoSigner']})",
        "HasDependents": f"Dependents ({data['HasDependents']})",
        "HasMortgage": f"Mortgage ({data['HasMortgage']})",
        "EmploymentType_Unemployed": f"Employment ({data['EmploymentType']})",
        "DTIRatio": f"DTI Ratio ({data['DTIRatio']:.2f})",
        "Education": f"Education ({data['Education']})",
        "LoanAmount": f"Loan Amount (${data['LoanAmount']:,})",
        "NumCreditLines": f"Credit Lines ({data['NumCreditLines']})",
        "LoanPurpose_Home": f"Loan Purpose ({data['LoanPurpose']})",
    }

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Label": [friendly_map.get(f, f) for f in feature_names],
        "SHAP": shap_vals,
        "AbsSHAP": np.abs(shap_vals),
    }).sort_values("AbsSHAP", ascending=False)

    p = float(data["LoanAmount"])
    n = int(data["LoanTerm"])
    r = (float(data["InterestRate"]) / 100.0) / 12.0
    emi = p / n if r == 0 else p * (r * (1 + r) ** n) / ((1 + r) ** n - 1)

    return prob, row, shap_df, emi

# ------------------------------------------------------------------
# 7. STEP VIEWS (Inside real bordered white cards)
# ------------------------------------------------------------------
if st.session_state.step == 1:
    with st.container(border=True):
        st.markdown('<div class="section-title">Applicant Profile</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Step 1 of 3 — Enter personal and household details.</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            fd["Age"] = st.number_input("Age (Years)", min_value=18, max_value=75, value=int(fd["Age"]), step=1)
            edu_opts = ["High School", "Bachelor's", "Master's", "PhD"]
            fd["Education"] = st.selectbox("Education Level", edu_opts, index=edu_opts.index(fd["Education"]))
        with c2:
            mar_opts = ["Single", "Married", "Divorced"]
            fd["MaritalStatus"] = st.selectbox("Marital Status", mar_opts, index=mar_opts.index(fd["MaritalStatus"]))
            yn_opts = ["No", "Yes"]
            fd["HasDependents"] = st.selectbox("Has Dependents", yn_opts, index=yn_opts.index(fd["HasDependents"]))

    _, btn_next = st.columns([3, 1.3])
    with btn_next:
        if st.button("Next: Income & Credit →", type="primary", width="stretch"):
            st.session_state.step = 2
            st.rerun()

elif st.session_state.step == 2:
    with st.container(border=True):
        st.markdown('<div class="section-title">Income & Credit Health</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Step 2 of 3 — Provide employment stability, income, and existing credit obligations.</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            fd["Income"] = st.number_input("Annual Income (USD)", min_value=10000, max_value=500000, value=int(fd["Income"]), step=1000)
            fd["NumCreditLines"] = st.number_input("Active Credit Lines", min_value=1, max_value=15, value=int(fd["NumCreditLines"]), step=1)
        with c2:
            emp_opts = ["Full-time", "Part-time", "Self-employed", "Unemployed"]
            fd["EmploymentType"] = st.selectbox("Employment Type", emp_opts, index=emp_opts.index(fd["EmploymentType"]))
            fd["DTIRatio"] = st.number_input("Debt-to-Income Ratio (DTI)", min_value=0.05, max_value=0.95, value=float(fd["DTIRatio"]), step=0.01, format="%.2f")
        with c3:
            fd["MonthsEmployed"] = st.number_input("Months Employed", min_value=0, max_value=360, value=int(fd["MonthsEmployed"]), step=1)
            fd["CreditScore"] = st.number_input("FICO Credit Score", min_value=300, max_value=850, value=int(fd["CreditScore"]), step=5)

        mort_opts = ["No", "Yes"]
        c_m, _ = st.columns([1, 2])
        with c_m:
            fd["HasMortgage"] = st.selectbox("Existing Mortgage", mort_opts, index=mort_opts.index(fd["HasMortgage"]))

    b_back, _, b_next = st.columns([1.2, 1.8, 1.3])
    with b_back:
        if st.button("← Back", width="stretch"):
            st.session_state.step = 1
            st.rerun()
    with b_next:
        if st.button("Next: Loan Details →", type="primary", width="stretch"):
            st.session_state.step = 3
            st.rerun()

elif st.session_state.step == 3:
    with st.container(border=True):
        st.markdown('<div class="section-title">Loan Contract Details</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Step 3 of 3 — Specify loan amount, interest rate, and repayment terms.</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            fd["LoanAmount"] = st.number_input("Loan Amount (USD)", min_value=1000, max_value=500000, value=int(fd["LoanAmount"]), step=1000)
            purp_opts = ["Auto", "Business", "Education", "Home", "Other"]
            fd["LoanPurpose"] = st.selectbox("Loan Purpose", purp_opts, index=purp_opts.index(fd["LoanPurpose"]))
        with c2:
            fd["InterestRate"] = st.number_input("Interest Rate (%)", min_value=1.0, max_value=30.0, value=float(fd["InterestRate"]), step=0.1, format="%.2f")
            cs_opts = ["No", "Yes"]
            fd["HasCoSigner"] = st.selectbox("Co-Signer Available", cs_opts, index=cs_opts.index(fd["HasCoSigner"]))
        with c3:
            term_opts = [12, 24, 36, 48, 60]
            fd["LoanTerm"] = st.selectbox("Loan Term (Months)", term_opts, index=term_opts.index(int(fd["LoanTerm"])))

    b_back, _, b_eval = st.columns([1.2, 1.8, 1.4])
    with b_back:
        if st.button("← Back", width="stretch"):
            st.session_state.step = 2
            st.rerun()
    with b_eval:
        if st.button("Evaluate Default Risk →", type="primary", width="stretch"):
            st.session_state.step = 4
            st.rerun()

elif st.session_state.step == 4:
    prob, derived_row, shap_df, emi = evaluate_borrower(fd)
    is_default = prob >= cutoff_val
    pct = prob * 100.0

    with st.container(border=True):
        left_res, right_res = st.columns([1.05, 1.25], gap="large")

        with left_res:
            if not is_default:
                st.markdown(
                    f"""
                    <div class="res-box-safe">
                        <div class="res-kicker-safe">UNDERWRITING DECISION</div>
                        <div class="res-headline-safe">LOW RISK — APPROVE LOAN</div>
                        <div class="res-prob-safe">{pct:.1f}%</div>
                        <div style="font-size:13px; color:#166534; margin-top:6px;">
                            Default Probability (Below {cutoff_val*100:.0f}% Policy Cutoff)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="res-box-risk">
                        <div class="res-kicker-risk">UNDERWRITING DECISION</div>
                        <div class="res-headline-risk">HIGH RISK — REVIEW / DECLINE</div>
                        <div class="res-prob-risk">{pct:.1f}%</div>
                        <div style="font-size:13px; color:#991B1B; margin-top:6px;">
                            Default Probability (Above {cutoff_val*100:.0f}% Policy Cutoff)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with right_res:
            st.markdown('<div style="font-size:16px; font-weight:700; color:#0F172A;">Top 3 Decision Factors (TreeSHAP)</div>', unsafe_allow_html=True)
            st.markdown('<div style="font-size:12.5px; color:#64748B; margin-bottom:10px;">Primary drivers behind this applicant\'s risk score:</div>', unsafe_allow_html=True)

            top3 = shap_df.head(3)
            rows_html = ""
            for _, r in top3.iterrows():
                val = r["SHAP"]
                if val < 0:
                    badge = f'<span class="pill-green">{val:+.2f} (Lowers Risk)</span>'
                else:
                    badge = f'<span class="pill-red">{val:+.2f} (Raises Risk)</span>'
                rows_html += f'<div class="reason-row"><span class="reason-name">{r["Label"]}</span>{badge}</div>'
            st.markdown(rows_html, unsafe_allow_html=True)

    with st.expander("View Detailed Financial Ratios & Full Feature Breakdown"):
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Monthly EMI", f"${emi:,.2f}")
        m2.metric("Loan-to-Income Ratio", f"{derived_row['LoanToIncome']:.2f}x")
        m3.metric("Annual Interest Burden", f"${derived_row['InterestBurden']:,.0f}")

        st.markdown("**Top 10 Applicant TreeSHAP Contributions (Log-Odds Impact)**")
        disp_shap = shap_df.head(10)[["Label", "SHAP"]].copy()
        disp_shap.columns = ["Applicant Attribute", "SHAP Contribution (+ Raises Risk / - Lowers Risk)"]
        st.dataframe(disp_shap, hide_index=True, width="stretch")

        st.caption(
            "Model Validation Summary: 5-Fold GPU-Tuned XGBoost | 255,347 Kaggle Loan Default Records | "
            "ROC-AUC: 0.7604 | PR-AUC: 0.3355 | Recall: 69.30% (at 0.50 cutoff)."
        )

    b_edit, _, b_new = st.columns([1.3, 1.7, 1.4])
    with b_edit:
        if st.button("← Edit Loan Details", width="stretch"):
            st.session_state.step = 3
            st.rerun()
    with b_new:
        if st.button("Start New Assessment", type="primary", width="stretch"):
            st.session_state.step = 1
            st.rerun()