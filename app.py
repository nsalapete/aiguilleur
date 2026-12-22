"""Interactive demo: ``streamlit run app.py``."""

from __future__ import annotations

import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DEFAULT_CONFIG, ROOT, load_config, resolve
from src.gateway.service import GatewayService, NoTierAvailable, Result
from src.inference import RoutingEngine
from src.scoring import strip_reasoning

EXAMPLES = {
    "Easy extraction": "Extract the order number from this message. Reply with it only.\n"
                       "Hello, Awa here. My order 48213 should be delivered to Porto.",
    "Hard maths": "Compute (34 + 27) * 6 - 41 * 13. Answer with only the number.",
    "Code reading": "What does this Python code print? Answer with only the output.\n"
                    "total = 0\nfor i in range(7):\n    if i % 2 == 0:\n        total += i * 3\nprint(total)",
    "Tricky review (French)": "Cet avis est-il positive ou negative ? Réponds par un seul de ces mots.\n"
                              "On m'avait dit que la valise est superbe. Ce n'est pas du tout mon expérience.",
    "Open question (unlike training)": "Suggest a name for a small bakery near a train station.",
}
INK, TRACK, ACCENT = "#1f3a4d", "#c9d3d8", "#c8552b"

st.set_page_config(page_title="Aiguilleur", page_icon="🔀", layout="wide")


@st.cache_resource(show_spinner="Loading the router...")
def get_service(kind: str) -> GatewayService:
    """Create one service per router and keep it between reruns."""
    config = load_config(os.environ.get("AIGUILLEUR_CONFIG", DEFAULT_CONFIG))
    return GatewayService(config, engine=RoutingEngine.from_config(config, kind))


def bars(values: dict[str, float], highlight: str | None, threshold: float | None = None) -> go.Figure:
    """Horizontal probability bars with an optional threshold line."""
    names = list(values)
    figure = go.Figure(go.Bar(
        x=list(values.values()), y=names, orientation="h", text=[f"{v:.0%}" for v in values.values()],
        textposition="auto", marker_color=[ACCENT if n == highlight else TRACK for n in names],
        hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    if threshold is not None:
        figure.add_vline(x=threshold, line_dash="dot", line_color=INK)
    figure.update_layout(height=60 + 38 * len(names), margin=dict(l=0, r=0, t=8, b=0),
                         xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(autorange="reversed"))
    return figure


def highlight_words(influence: list[tuple[str, float]]) -> str:
    """Render words with a background proportional to their influence."""
    from html import escape

    top = max((abs(value) for _, value in influence), default=0) or 1
    spans = []
    for word, value in influence:
        colour = "31,122,90" if value > 0 else "200,85,43"
        spans.append(f'<span title="{value:+.3f}" style="background:rgba({colour},{0.55 * abs(value) / top:.2f});'
                     f'padding:2px 4px;border-radius:3px">{escape(word)}</span>')
    return '<div style="line-height:2.1">' + " ".join(spans) + "</div>"


def artifact_size(kind: str) -> float:
    """Size of the saved router in megabytes."""
    return sum(f.stat().st_size for f in (artifacts / kind).glob("*")) / 1e6


config = load_config(os.environ.get("AIGUILLEUR_CONFIG", DEFAULT_CONFIG))
artifacts = resolve(config["gateway"]["artifacts"])
available = [k for k in ("tfidf", "knn", "transformer") if (artifacts / k / "policy.json").exists()]
st.title("Aiguilleur")
st.write("Reads your prompt, guesses what it is for, and sends it to the cheapest model likely to get it right.")
if not available:
    st.error("No trained router found. Run `python -m src.training` first.")
    st.stop()

with st.sidebar:
    kind = st.selectbox("Router", available)
    try:
        service = get_service(kind)
    except (FileNotFoundError, ValueError) as problem:
        st.error(str(problem))
        st.stop()
    threshold = st.slider("Required confidence", 0.0, 1.0, float(service.engine.threshold), 0.01, key=f"t-{kind}",
                          help="Higher values favour quality, lower values favour cost.")
    model = st.selectbox("Model", ["auto", *service.tiers])
    st.metric("Router size", f"{artifact_size(kind):.1f} MB")
    if kind == "knn":
        st.caption("The kNN router also needs its MiniLM encoder (about 90 MB).")

try_tab, results_tab, usage_tab = st.tabs(["Try it", "Experiments", "Usage"])

with try_tab:
    choice = st.selectbox("Example", list(EXAMPLES))
    upload = st.file_uploader("Or upload a text file", type=["txt", "md"])
    try:
        default = upload.getvalue().decode("utf-8") if upload else EXAMPLES[choice]
    except UnicodeDecodeError:
        st.error("This file is not UTF-8 text.")
        default = ""
    prompt = st.text_area("Prompt", default, height=170, key=f"prompt-{choice}-{upload.file_id if upload else ''}")
    generate = st.checkbox("Also generate the answer", value=True,
                           help="The first call loads the model and is much slower.")
    if st.button("Route", type="primary"):
        messages = [{"role": "user", "content": prompt}]
        try:
            service.validate(messages, model)
            decision = service.decide(messages, threshold)
        except ValueError as problem:
            st.warning(str(problem))
            st.stop()
        used = decision.tier if model == "auto" else model
        left, right = st.columns(2)
        with left:
            st.subheader(f"Sent to: {used}")
            st.caption("Estimated chance that each model answers correctly. Dotted line: required confidence.")
            st.plotly_chart(bars(decision.probabilities, used, threshold), key="tiers")
        with right:
            st.subheader(f"Detected usage: {decision.usage or 'unknown'}")
            st.caption("Confidence over the usages seen in training.")
            st.plotly_chart(bars(decision.usage_probabilities, decision.usage), key="usages")
        if decision.usage_probabilities and max(decision.usage_probabilities.values()) < 0.5:
            st.info("This prompt looks unlike the training data: treat the decision with caution.")
        st.markdown(f"**What drove the estimate for {used}**")
        st.html(highlight_words(service.engine.word_influence(prompt, used)))
        st.caption("Green words raise the estimated chance of success, orange words lower it. First 60 words only.")
        if generate:
            st.markdown("**Answer**")
            box, text = st.empty(), ""
            try:
                with st.spinner("Generating..."):
                    for item in service.stream(messages, "demo", model=model, threshold=threshold):
                        if isinstance(item, Result):
                            result = item
                        else:
                            text += item
                            box.text(strip_reasoning(text) or "Reasoning...")
            except NoTierAvailable as problem:
                st.error(str(problem))
                st.stop()
            if not strip_reasoning(result.text):
                box.warning("The model used all its tokens while reasoning and gave no answer.")
            columns = st.columns(5)
            columns[0].metric("Answered by", result.tier)
            columns[1].metric("Routing", f"{decision.routing_ms:.0f} ms")
            columns[2].metric("First token", f"{result.first_token_ms:.0f} ms")
            columns[3].metric("Total", f"{result.latency_ms / 1000:.2f} s")
            columns[4].metric("Tokens", result.prompt_tokens + result.completion_tokens)
            if result.finish_reason == "length" and strip_reasoning(result.text):
                st.caption("The answer was cut at the token limit of this model.")
            if result.cached:
                st.caption("Served from the cache at no cost.")
            if result.fallbacks:
                st.warning("Unavailable models skipped: " + ", ".join(result.fallbacks))

with results_tab:
    path = ROOT / "results" / "metrics.json"
    if not path.exists():
        st.info("Run `python -m src.evaluation` to fill this page.")
    else:
        split = st.radio("Test set", ["test", "ood"], horizontal=True,
                         format_func={"test": "Known phrasings", "ood": "Unseen phrasings"}.get)
        rows = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["results"])
        rows = rows[rows["split"] == split]
        curves = pd.read_csv(ROOT / "results" / "curves.csv").query("split == @split")
        figure = go.Figure()
        for name, colour in {"tfidf": "#2f6f9f", "knn": "#8a6bb1", "transformer": ACCENT}.items():
            part = curves[curves["router"] == name].groupby("cost", as_index=False)["accuracy"].max()
            figure.add_scatter(x=part["cost"], y=part["accuracy"], name=name, mode="lines", line_color=colour)
        fixed = rows[~rows["router"].isin(["tfidf", "knn", "transformer"])]
        figure.add_scatter(x=fixed["cost"], y=fixed["accuracy"], text=fixed["router"], mode="markers+text",
                           textposition="top center", marker_color=INK, showlegend=False, cliponaxis=False)
        figure.update_layout(xaxis_title="Mean cost per request (price units per million requests)",
                             yaxis_title="Accuracy", yaxis_tickformat=".0%", height=460)
        st.plotly_chart(figure, key="curve")
        st.dataframe(rows[["router", "accuracy", "ci_low", "ci_high", "cost", "cost_saved_vs_best_tier",
                           "p_vs_best_tier", "usage_macro_f1"]], hide_index=True)

with usage_tab:
    group = st.radio("Group by", ["usage", "tier", "client"], horizontal=True)
    summary = service.store.summary(group)
    if summary:
        st.dataframe(pd.DataFrame(summary), hide_index=True)
    else:
        st.info("No request yet. Route a prompt with answer generation enabled.")
