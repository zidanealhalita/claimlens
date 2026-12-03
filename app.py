"""ClaimLens - claim triage (category / priority / suspicious) + multilingual clause search.

Author: Muhammad Zidane Alhalita
Run:    streamlit run app.py
"""
from __future__ import annotations

import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from claimlens import __author__  # noqa: E402
from claimlens.i18n import STRINGS, label_name  # noqa: E402
from claimlens.models import (  # noqa: E402
    ABSOLUTE_CUTOFF,
    PRIORITY_ORDER,
    REFERENCE_F1,
    RELATIVE_CUTOFF,
    TASKS,
    ClaimModels,
    evaluate,
    load_claims,
    load_metrics,
)
from claimlens.samples import (  # noqa: E402
    CLAIM_SAMPLES_EN,
    CLAIM_SAMPLES_ID,
    QUERY_SAMPLES_EN,
    QUERY_SAMPLES_ID,
)
from claimlens.search import ClauseSearch, create_backend, load_clauses  # noqa: E402
from claimlens.text import detect_language  # noqa: E402

MAX_CHARS = 3000
MAX_BATCH_ROWS = 5000

st.set_page_config(page_title="ClaimLens · Claim Triage & Policy Search", page_icon="🛡️", layout="wide")


# ------------------------------------------------------------------ cached loaders
@st.cache_data(show_spinner=False)
def get_claims() -> pd.DataFrame:
    return load_claims()


@st.cache_resource(show_spinner="Training models…")
def get_models() -> ClaimModels:
    return ClaimModels.fit(get_claims())


@st.cache_data(show_spinner="Computing evaluation…")
def get_metrics() -> dict:
    return load_metrics() or evaluate(get_claims())


@st.cache_resource(show_spinner=False)
def _search_state() -> dict:
    """Process-wide flag: once one visitor has loaded the embedding model, it is ready for all."""
    return {"ready": False}


@st.cache_resource(show_spinner=False)
def get_search() -> ClauseSearch:
    backend, status = create_backend()
    return ClauseSearch(load_clauses(), backend, status)


# ------------------------------------------------------------------------ helpers
def t(key: str, **kw) -> str:
    s = STRINGS[LANG][key]
    return s.format(**kw) if kw else s


def pct(x: float) -> str:
    return f"{x:.0%}"


def highlight_html(text: str, tokens: list[dict], show_calming: bool) -> str:
    """Paint tokens red (pushes suspicion up) / green (reassuring), proportional to their share
    of the strongest push. Weak contributors stay unpainted so the highlight stays meaningful."""
    pos_max = max([tk["score"] for tk in tokens if tk["score"] > 0] or [0.0])
    neg_min = min([tk["score"] for tk in tokens if tk["score"] < 0] or [0.0])
    scale = max(pos_max, -neg_min)
    cutoff = max(RELATIVE_CUTOFF * scale, ABSOLUTE_CUTOFF)
    parts, last = [], 0
    for tk in tokens:
        parts.append(html.escape(text[last:tk["start"]]))
        word, s = html.escape(tk["text"]), tk["score"]
        if scale > 0 and s >= cutoff:
            a = 0.15 + 0.60 * min(1.0, s / scale)
            parts.append(
                f'<mark style="background:rgba(239,68,68,{a:.2f});color:inherit;'
                f'padding:1px 4px;border-radius:4px">{word}</mark>'
            )
        elif show_calming and scale > 0 and s <= -cutoff:
            a = 0.15 + 0.50 * min(1.0, -s / scale)
            parts.append(
                f'<mark style="background:rgba(34,197,94,{a:.2f});color:inherit;'
                f'padding:1px 4px;border-radius:4px">{word}</mark>'
            )
        else:
            parts.append(word)
        last = tk["end"]
    parts.append(html.escape(text[last:]))
    body = "".join(parts).replace("\n", "<br>")
    return (
        '<div style="line-height:2.1;font-size:1.05rem;padding:14px 16px;'
        'border:1px solid rgba(128,128,128,.35);border-radius:10px">' + body + "</div>"
    )


def triage_message(priority: str, flagged: bool) -> tuple[str, str]:
    if flagged:
        return "error", t("triage_siu")
    if priority == "High":
        return "warning", t("triage_fast")
    if priority == "Medium":
        return "info", t("triage_std")
    return "success", t("triage_auto")


def show_banner(kind: str, msg: str) -> None:
    getattr(st, kind)(msg)


def render_clause_cards(results: list[dict]) -> None:
    for r in results:
        with st.container(border=True):
            main_title = r["title_id"] if LANG == "id" and r["title_id"] else r["title"]
            head, sim = st.columns([3, 2])
            head.markdown(f"**#{r['rank']} · {main_title}**")
            head.caption(label_name("category", r["category"], LANG))
            sim.progress(float(np.clip(r["score"], 0.0, 1.0)), text=f"{t('similarity')}: {r['score']:.2f}")
            st.markdown(f"**{t('original_clause')}** — {r['text']}")
            if r["text_id"]:
                st.markdown(f"**{t('translation')}** — {r['text_id']}")


def backend_banner(search: ClauseSearch) -> None:
    status = search.status
    if status.semantic:
        st.success(t("backend_ok", name=status.name))
    else:
        st.warning(t("backend_fallback", name=status.name))
    if status.errors:
        with st.expander(t("backend_errors")):
            for e in status.errors:
                st.code(e)


def search_ready_or_prompt(button_key: str) -> ClauseSearch | None:
    """Load the search model lazily (first visitor pays the download), instantly afterwards."""
    state = _search_state()
    if state["ready"]:
        return get_search()
    st.caption(t("load_model_hint"))
    if st.button(t("load_model"), key=button_key):
        with st.spinner(t("loading_model")):
            search = get_search()
        state["ready"] = True
        return search
    return None


def cm_figure(cm: list[list[int]], labels: list[str]):
    arr = np.array(cm)
    norm = arr / np.clip(arr.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{arr[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else "black")
    fig.tight_layout()
    return fig


def f1_figure(metrics: dict):
    names = [t(f"task_{k}") for k in TASKS]
    ours = [metrics["tasks"][k]["macro_f1"] for k in TASKS]
    ref = [REFERENCE_F1[k] for k in TASKS]
    x = np.arange(len(TASKS))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    b1 = ax.bar(x - 0.18, ours, 0.36, label=t("chart_ours"), color="#2563eb")
    b2 = ax.bar(x + 0.18, ref, 0.36, label=t("chart_ref"), color="#9ca3af")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0.80, 1.0)
    ax.set_ylabel("macro-F1")
    ax.set_title(t("chart_title"), fontsize=11)
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def class_display(task: str, label: str) -> str:
    if task == "suspicious":
        return t("lbl_suspicious") if str(label) == "1" else t("lbl_normal")
    return label_name(task, label, LANG) if task in ("category", "priority") else str(label)


# ----------------------------------------------------------------------- sidebar
LANG_CHOICES = {"Bahasa Indonesia": "id", "English": "en"}
with st.sidebar:
    st.markdown("## 🛡️ ClaimLens")
    choice = st.radio("Language / Bahasa", list(LANG_CHOICES), horizontal=True, key="ui_lang")
LANG = LANG_CHOICES[choice]

models = get_models()
with st.sidebar:
    st.caption(t("tagline"))
    threshold = st.slider(
        t("threshold"), 0.10, 0.95, float(models.threshold), 0.05, help=t("threshold_help"), key="thr"
    )
    st.divider()
    st.caption(f"{t('built_by')} **{__author__}**")

st.title("🛡️ ClaimLens")
st.caption(t("tagline"))

st.session_state.setdefault("claim_text", "")
st.session_state.setdefault("clause_query", "")


def _set_claim(text: str) -> None:
    st.session_state["claim_text"] = text


def _set_query(text: str) -> None:
    st.session_state["clause_query"] = text


tab_analyze, tab_clauses, tab_eval, tab_batch, tab_about = st.tabs(
    [t("tab_analyze"), t("tab_clauses"), t("tab_eval"), t("tab_batch"), t("tab_about")]
)

# -------------------------------------------------------------- tab 1: claim analysis
with tab_analyze:
    st.subheader(t("analyze_title"))
    st.markdown(f"**{t('try_samples')}**")
    for caption, samples in ((t("samples_id"), CLAIM_SAMPLES_ID), (t("samples_en"), CLAIM_SAMPLES_EN)):
        st.caption(caption)
        cols = st.columns(len(samples))
        for i, (lbl_id, lbl_en, narrative) in enumerate(samples):
            cols[i].button(
                lbl_id if LANG == "id" else lbl_en,
                key=f"sample_{caption}_{i}",
                on_click=_set_claim,
                args=(narrative,),
            )

    text = st.text_area(
        t("claim_label"), key="claim_text", height=140, max_chars=MAX_CHARS,
        placeholder=t("claim_placeholder"),
    ).strip()

    if not text:
        st.info(t("claim_empty"))
    else:
        res = models.predict(text, threshold)
        expl = models.explain_suspicious(text)
        detected = detect_language(text)
        lang_name = {"id": t("lang_id"), "en": t("lang_en")}.get(detected, t("lang_unknown"))
        st.caption(f"🌐 {t('lang_detected')}: **{lang_name}**")
        if detected == "unknown":
            st.warning(t("lang_warn"))

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(t("pred_category"), label_name("category", res["category"]["label"], LANG, bilingual=False))
            orig = f"{res['category']['label']} · " if LANG == "id" else ""
            st.caption(f"{orig}{pct(res['category']['confidence'])} {t('confidence')}")
        with c2:
            st.metric(t("pred_priority"), label_name("priority", res["priority"]["label"], LANG, bilingual=False))
            orig = f"{res['priority']['label']} · " if LANG == "id" else ""
            st.caption(f"{orig}{pct(res['priority']['confidence'])} {t('confidence')}")
        with c3:
            sus = res["suspicious"]
            st.metric(t("pred_suspicious"), pct(sus["score"]))
            flag_txt = t("flag_yes") if sus["flag"] else t("flag_no")
            st.caption(f"{flag_txt} ({t('threshold_is')} {pct(sus['threshold'])})")

        with st.expander(t("class_probs")):
            pc1, pc2 = st.columns(2)
            with pc1:
                st.markdown(f"**{t('pred_category')}**")
                for lab, p in res["category"]["probs"].items():
                    st.progress(float(p), text=f"{label_name('category', lab, LANG)} — {pct(p)}")
            with pc2:
                st.markdown(f"**{t('pred_priority')}**")
                for lab in PRIORITY_ORDER:
                    p = res["priority"]["probs"][lab]
                    st.progress(float(p), text=f"{label_name('priority', lab, LANG)} — {pct(p)}")

        st.markdown(f"#### {t('triage')}")
        kind, msg = triage_message(res["priority"]["label"], sus["flag"])
        show_banner(kind, msg)
        st.caption(t("triage_note"))

        st.markdown(f"#### {t('explain_title')}")
        st.markdown(t("explain_help"))
        show_calming = st.checkbox(t("show_calming"), value=True, key="show_calming")
        st.markdown(highlight_html(text, expl["tokens"], show_calming), unsafe_allow_html=True)

        e1, e2 = st.columns(2)
        with e1:
            st.markdown(f"**🔴 {t('trigger_words')}**")
            if expl["triggers"]:
                st.dataframe(
                    pd.DataFrame(expl["triggers"], columns=[t("col_word"), t("col_contrib")]).round(3),
                    hide_index=True,
                )
            else:
                st.caption(t("no_triggers"))
        with e2:
            st.markdown(f"**🟢 {t('calming_words')}**")
            if expl["calming"]:
                st.dataframe(
                    pd.DataFrame(expl["calming"], columns=[t("col_word"), t("col_contrib")]).round(3),
                    hide_index=True,
                )
            else:
                st.caption("—")

        with st.expander(t("raw_features")):
            st.caption(t("raw_features_note"))
            st.write(f"{t('intercept')}: {expl['intercept']:.3f}")
            feats = pd.DataFrame(expl["features"][:15]).rename(
                columns={"feature": "n-gram", "contribution": t("col_contrib")}
            )
            st.dataframe(feats.round(3), hide_index=True)

        st.divider()
        if st.button(t("find_clauses"), key="btn_claim_clauses"):
            with st.spinner(t("loading_model")):
                search = get_search()
            _search_state()["ready"] = True
            backend_banner(search)
            st.markdown(t("clauses_for_claim", cat=label_name("category", res["category"]["label"], LANG)))
            render_clause_cards(search.search(text, k=3, category=res["category"]["label"]))

# --------------------------------------------------------------- tab 2: clause search
with tab_clauses:
    st.subheader(t("clauses_title"))
    st.markdown(t("clauses_intro"))
    search = search_ready_or_prompt("btn_load_search")
    if search is not None:
        backend_banner(search)
        st.markdown(f"**{t('try_queries')}**")
        q_samples = QUERY_SAMPLES_ID + QUERY_SAMPLES_EN
        qcols = st.columns(4)
        for i, q in enumerate(q_samples):
            qcols[i % 4].button(q, key=f"qs_{i}", on_click=_set_query, args=(q,))

        query = st.text_input(t("query_label"), key="clause_query", placeholder=t("query_placeholder")).strip()
        cats = [None] + sorted(search.clauses["category"].unique())
        cat_choice = st.selectbox(
            t("filter_category"), cats,
            format_func=lambda c: t("all_categories") if c is None else label_name("category", c, LANG),
            key="clause_cat",
        )
        if not query:
            st.info(t("no_query"))
        else:
            results = search.search(query, k=3, category=cat_choice)
            st.markdown(f"#### {t('top3')}")
            render_clause_cards(results)

# ----------------------------------------------------------------- tab 3: evaluation
with tab_eval:
    metrics = get_metrics()
    st.subheader(t("eval_title"))
    st.caption(
        t("eval_protocol", p=metrics["protocol"], n=f"{metrics['n_rows']:,}",
          u=f"{metrics['n_unique_texts']:,}", d=f"{metrics['n_duplicate_rows']:,}")
    )

    rows = []
    for k in TASKS:
        m = metrics["tasks"][k]
        rows.append({
            t("tbl_task"): t(f"task_{k}"),
            t("tbl_macro"): round(m["macro_f1"], 3),
            t("tbl_ref"): REFERENCE_F1[k],
            t("tbl_delta"): round(m["macro_f1"] - REFERENCE_F1[k], 3),
            t("tbl_acc"): round(m["accuracy"], 3),
        })
    cA, cB = st.columns([2, 3])
    with cA:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    with cB:
        fig = f1_figure(metrics)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(t("chart_axis_note"))

    st.markdown(f"#### {t('detail_for')}")
    task = st.radio(
        t("detail_for"), list(TASKS), format_func=lambda k: t(f"task_{k}"), horizontal=True,
        key="eval_task", label_visibility="collapsed",
    )
    m = metrics["tasks"][task]
    labels_disp = [class_display(task, l) for l in m["labels"]]
    d1, d2 = st.columns([2, 3])
    with d1:
        st.markdown(f"**{t('conf_matrix')}**")
        fig = cm_figure(m["confusion_matrix"], labels_disp)
        st.pyplot(fig)
        plt.close(fig)
    with d2:
        st.markdown(f"**{t('per_class')}**")
        pc = pd.DataFrame(m["per_class"])
        pc["label"] = [class_display(task, l) for l in pc["label"]]
        pc = pc.rename(columns={
            "label": t("col_label"), "precision": t("col_precision"), "recall": t("col_recall"),
            "f1": t("col_f1"), "support": t("col_support"),
        })
        st.dataframe(pc, hide_index=True)
        if m.get("macro_f1_by_language"):
            st.markdown(f"**{t('by_language')}**")
            st.dataframe(
                pd.DataFrame([m["macro_f1_by_language"]]).rename(columns={"en": "EN", "id": "ID"}),
                hide_index=True,
            )
        if task == "suspicious" and m.get("fold_thresholds"):
            thr_txt = ", ".join(f"{x:.2f}" for x in m["fold_thresholds"])
            st.caption(t("thr_tuned", thr=thr_txt, f05=f"{m['macro_f1_at_0_5']:.3f}"))

    st.markdown(f"#### {t('data_overview')}")
    claims = get_claims()
    o1, o2, o3, o4 = st.columns(4)
    o1.caption(t("task_category"))
    o1.bar_chart(claims["category"].value_counts())
    o2.caption(t("task_priority"))
    o2.bar_chart(claims["priority"].value_counts().reindex(PRIORITY_ORDER))
    o3.caption(t("task_suspicious"))
    o3.bar_chart(claims["suspicious"].map({0: t("lbl_normal"), 1: t("lbl_suspicious")}).value_counts())
    o4.caption("EN / ID")
    o4.bar_chart(claims["language"].value_counts())

# ------------------------------------------------------------------- tab 4: batch
with tab_batch:
    st.subheader(t("batch_title"))
    st.markdown(t("batch_intro"))
    template = pd.DataFrame({"text": [CLAIM_SAMPLES_ID[1][2], CLAIM_SAMPLES_EN[1][2]]})
    st.download_button(
        t("batch_template"), template.to_csv(index=False).encode("utf-8"),
        file_name="claims_template.csv", mime="text/csv", key="dl_template",
    )
    up = st.file_uploader(t("batch_upload"), type=["csv"], key="batch_file")
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception:  # noqa: BLE001 - any parser error -> friendly message
            raw = pd.DataFrame()
        if raw.empty:
            st.error(t("batch_no_col"))
        else:
            default_col = next((c for c in raw.columns if str(c).lower() in ("text", "narrative", "narasi")), raw.columns[0])
            col = st.selectbox(t("batch_pick_col"), list(raw.columns), index=list(raw.columns).index(default_col))
            if len(raw) > MAX_BATCH_ROWS:
                st.caption(t("batch_limit", n=f"{MAX_BATCH_ROWS:,}"))
                raw = raw.head(MAX_BATCH_ROWS)
            texts = raw[col].fillna("").astype(str).str.strip()
            keep = texts.str.len() > 0
            out = models.predict_many(texts[keep].tolist(), threshold)
            extra = raw.loc[keep].drop(columns=[col]).reset_index(drop=True)
            out = pd.concat([out, extra], axis=1)
            st.success(t("batch_done", n=f"{len(out):,}") + f" {t('batch_flagged')}: {int(out['suspicious_flag'].sum()):,}")
            st.dataframe(out, hide_index=True)
            buf = io.StringIO()
            out.to_csv(buf, index=False)
            st.download_button(
                t("batch_download"), buf.getvalue().encode("utf-8-sig"),
                file_name="claimlens_predictions.csv", mime="text/csv", key="dl_results",
            )

# ------------------------------------------------------------------- tab 5: about
with tab_about:
    st.markdown(t("about_body"))
    st.markdown(f"**{t('about_stack')}:** Python · Streamlit · scikit-learn · fastembed (ONNX) · "
                "sentence-transformers model `paraphrase-multilingual-MiniLM-L12-v2` · matplotlib · pandas")
    st.markdown(f"**{t('built_by')}:** {__author__}")
