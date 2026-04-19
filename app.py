import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib
import os

# ---------------------------------------------------------------------------
# Konfiguracja strony
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="System oceny kredytowej",
    page_icon="🏦",
    layout="wide",
)

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, ".data", "Loan_default.csv")
MODEL_DIR = os.path.join(BASE_DIR, ".model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
ENCODERS_PATH = os.path.join(MODEL_DIR, "encoders.pkl")
CAT_OPTIONS_PATH = os.path.join(MODEL_DIR, "cat_options.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.pkl")
IMPORTANCES_PATH = os.path.join(MODEL_DIR, "importances.pkl")

# ---------------------------------------------------------------------------
# Trenowanie modelu (raz) / wczytanie z pliku
# ---------------------------------------------------------------------------
CATEGORICAL_COLS = [
    "Education", "EmploymentType", "MaritalStatus",
    "HasMortgage", "HasDependents", "LoanPurpose", "HasCoSigner",
]

FEATURE_COLS = [
    "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed",
    "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio",
] + CATEGORICAL_COLS


def _train_and_save():
    """Trenuje model od zera i zapisuje artefakty do .model/."""
    df = pd.read_csv(DATA_PATH)

    encoders: dict[str, LabelEncoder] = {}
    cat_options: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        cat_options[col] = list(le.classes_)

    X = df[FEATURE_COLS]
    y = df["Default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "report": classification_report(y_test, y_pred, output_dict=True),
    }

    importances = pd.Series(
        model.feature_importances_, index=FEATURE_COLS
    ).sort_values(ascending=True)

    # Zapis do plików
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoders, ENCODERS_PATH)
    joblib.dump(cat_options, CAT_OPTIONS_PATH)
    joblib.dump(metrics, METRICS_PATH)
    joblib.dump(importances, IMPORTANCES_PATH)

    return model, encoders, cat_options, metrics, importances


def load_or_train():
    """Wczytuje model z pliku jeśli istnieje, w przeciwnym razie trenuje."""
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        cat_options = joblib.load(CAT_OPTIONS_PATH)
        metrics = joblib.load(METRICS_PATH)
        importances = joblib.load(IMPORTANCES_PATH)
        return model, encoders, cat_options, metrics, importances
    return _train_and_save()


model, encoders, cat_options, metrics, importances = load_or_train()

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🏦 System wspomagania decyzji kredytowych")
st.caption("Model Gradient Boosting wytrenowany na danych historycznych klientów")

tab_predict, tab_model = st.tabs(["📋 Ocena klienta", "📊 Model"])

# ---- Zakładka: Ocena klienta ----
with tab_predict:
    st.subheader("Dane klienta")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Wiek", min_value=18, max_value=100, value=35)
        income = st.number_input("Roczny dochód ($)", min_value=0, value=50000, step=1000)
        loan_amount = st.number_input("Kwota kredytu ($)", min_value=0, value=100000, step=1000)

    with col2:
        credit_score = st.slider("Credit Score", 300, 850, 650)
        months_employed = st.number_input("Miesiące zatrudnienia", min_value=0, max_value=500, value=36)
        num_credit_lines = st.number_input("Liczba linii kredytowych", min_value=0, max_value=20, value=2)

    with col3:
        interest_rate = st.number_input("Oprocentowanie (%)", min_value=0.0, max_value=30.0, value=8.0, step=0.1)
        loan_term = st.selectbox("Okres kredytu (mies.)", [12, 24, 36, 48, 60])
        dti_ratio = st.slider("DTI (Debt-to-Income)", 0.0, 1.0, 0.35, step=0.01)

    st.subheader("Profil klienta")
    col4, col5 = st.columns(2)

    with col4:
        education = st.selectbox("Wykształcenie", cat_options["Education"])
        employment = st.selectbox("Typ zatrudnienia", cat_options["EmploymentType"])
        marital = st.selectbox("Stan cywilny", cat_options["MaritalStatus"])
        loan_purpose = st.selectbox("Cel kredytu", cat_options["LoanPurpose"])

    with col5:
        has_mortgage = st.selectbox("Posiada hipotekę?", cat_options["HasMortgage"])
        has_dependents = st.selectbox("Ma osoby na utrzymaniu?", cat_options["HasDependents"])
        has_cosigner = st.selectbox("Posiada współkredytobiorcę?", cat_options["HasCoSigner"])

    # ---- Predykcja ----
    if st.button("🔍 Oceń klienta", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "Age": age,
            "Income": income,
            "LoanAmount": loan_amount,
            "CreditScore": credit_score,
            "MonthsEmployed": months_employed,
            "NumCreditLines": num_credit_lines,
            "InterestRate": interest_rate,
            "LoanTerm": loan_term,
            "DTIRatio": dti_ratio,
            "Education": education,
            "EmploymentType": employment,
            "MaritalStatus": marital,
            "HasMortgage": has_mortgage,
            "HasDependents": has_dependents,
            "LoanPurpose": loan_purpose,
            "HasCoSigner": has_cosigner,
        }])

        for col in CATEGORICAL_COLS:
            input_data[col] = encoders[col].transform(input_data[col])

        proba = model.predict_proba(input_data[FEATURE_COLS])[0]
        default_prob = proba[1]
        repay_prob = proba[0]

        st.divider()

        # Klasyfikacja ryzyka
        if default_prob < 0.3:
            risk_level = "NISKIE"
            risk_color = "green"
            recommendation = "✅ **REKOMENDACJA: PRZYZNAĆ KREDYT**"
        elif default_prob < 0.5:
            risk_level = "ŚREDNIE"
            risk_color = "orange"
            recommendation = "⚠️ **REKOMENDACJA: ROZWAŻYĆ – wymagana dodatkowa analiza**"
        else:
            risk_level = "WYSOKIE"
            risk_color = "red"
            recommendation = "❌ **REKOMENDACJA: ODMÓWIĆ KREDYTU**"

        m1, m2, m3 = st.columns(3)
        m1.metric("Prawdopodobieństwo spłaty", f"{repay_prob:.1%}")
        m2.metric("Prawdopodobieństwo niespłacenia", f"{default_prob:.1%}")
        m3.metric("Poziom ryzyka", risk_level)

        st.markdown(recommendation)

        # Podsumowanie czynników
        st.subheader("Kluczowe czynniki oceny")
        factors = []
        if credit_score >= 700:
            factors.append(("✅", "Wysoki Credit Score"))
        elif credit_score < 500:
            factors.append(("❌", "Niski Credit Score"))

        if dti_ratio > 0.5:
            factors.append(("❌", "Wysoki wskaźnik DTI"))
        elif dti_ratio < 0.3:
            factors.append(("✅", "Niski wskaźnik DTI"))

        if months_employed > 24:
            factors.append(("✅", "Stabilne zatrudnienie"))
        elif months_employed < 6:
            factors.append(("❌", "Krótki staż pracy"))

        if income > 0 and loan_amount / income > 3:
            factors.append(("⚠️", "Wysoki stosunek kredytu do dochodu"))

        if has_cosigner == "Yes":
            factors.append(("✅", "Posiada współkredytobiorcę"))

        if interest_rate > 15:
            factors.append(("⚠️", "Wysokie oprocentowanie"))

        if factors:
            for icon, text in factors:
                st.write(f"{icon} {text}")
        else:
            st.info("Brak wyraźnych czynników ryzyka – profil neutralny.")

# ---- Zakładka: Model ----
with tab_model:
    st.subheader("Wydajność modelu")

    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("ROC AUC", f"{metrics['roc_auc']:.2%}")

    st.subheader("Raport klasyfikacji")
    report_df = pd.DataFrame(metrics["report"]).T
    st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)

    st.subheader("Ważność cech (Feature Importance)")
    st.bar_chart(importances)
