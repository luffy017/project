import sys, datetime as dt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import streamlit as st
from predict import Predictor
from features import GENRES

st.set_page_config(page_title="Pre-release movie forecast", page_icon="🎬")

@st.cache_resource
def get(): return Predictor()

P = get()
st.title("Will this film earn back twice its budget?")
st.write("Describe a film as it is known before release. Two CatBoost models estimate its chance of "
         "commercial success and its worldwide box-office revenue.")
with st.form("movie"):
    title = st.text_input("Working title", "Untitled project")
    a, b, c = st.columns(3)
    budget = a.number_input("Budget (US$)", min_value=0, value=40_000_000, step=1_000_000)
    runtime = b.number_input("Runtime (minutes)", 40, 300, 110)
    date = c.date_input("Release date", dt.date(2017, 6, 16), min_value=dt.date(1980,1,1), max_value=dt.date(2030,12,31))
    genres = st.multiselect("Genres", GENRES, ["Action", "Adventure"])
    directors = st.multiselect("Director(s)", P.options("directors"), accept_new_options=True)
    cast = st.multiselect("Lead cast, in billing order", P.options("cast"), max_selections=5, accept_new_options=True)
    companies = st.multiselect("Production companies", P.options("production_companies"), accept_new_options=True)
    countries = st.multiselect("Production countries", P.options("countries"), ["United States of America"])
    a, b = st.columns(2)
    langs = sorted(P.data.original_language.unique())
    language = a.selectbox("Original language (ISO code)", langs, langs.index("en"))
    n_lang = b.number_input("Number of spoken languages", 1, 10, 1)
    go = st.form_submit_button("Forecast", type="primary")

if go:
    try:
        r = P.predict({"title": title, "budget": budget, "runtime": runtime, "release_date": date, "genres": genres,
            "directors": directors, "cast": cast, "production_companies": companies, "countries": countries,
            "original_language": language, "n_languages": n_lang})
    except ValueError as e:
        st.error(str(e)); st.stop()
    st.subheader(title)
    if str(date) > P.meta["data_end"]:
        st.warning(f"The models were fitted on films released before the test period (up to late 2012), and track records "
                   f"end on {P.meta['data_end']}. A later release date is an extrapolation, with no inflation adjustment.")
    a, b = st.columns(2)
    a.metric("Chance of success", f"{r['probability']:.0%}")
    a.write(f"Verdict: **{'likely successful' if r['success'] else 'likely unsuccessful'}** (cut-off {P.meta['threshold']:.0%})")
    b.metric("Typical revenue estimate", f"${r['revenue']/1e6:,.1f}M")
    b.write(f"Rough 80% range: ${r['low']/1e6:,.1f}M to ${r['high']/1e6:,.1f}M")
    if r["success"] != (r["revenue"] > 2*budget):
        st.info("The two models disagree for this film. Treat it as a borderline case.")
    st.write("What moved the success score (positive raises it, negative lowers it):")
    names = lambda k: k.replace("genre_", "genre: ").replace("_", " ")
    st.table(r["drivers"].rename(index=names).round(3).rename("SHAP value"))
    st.caption("These are patterns in past data, not causes. The classifier is only moderately accurate, "
               "so do not use it alone for investment decisions.")
